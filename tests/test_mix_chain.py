"""Versions that come into a dataset picked by a rule by way of a module or a folder: what is fixed in them is not lost
when the rule is applied again (the other ways are in ``test_mixes``)."""

from __future__ import annotations

import pytest
from test_hidden_list import _download, _import
from test_modules import KEEP, LABELS, boxes_of, call, ended, install, start
from test_training import hub, release  # noqa: F401 (fixtures)

FIXED = [[1, 0.3, 0.3, 0.2, 0.2]]
AS_FIXED = [["car", 0.3, 0.3, 0.2, 0.2]]


@pytest.fixture
def mix(hub, release):  # noqa: F811
    """``mix`` v1, all of street's images."""
    dataset = hub.get(f"/api/releases/{release['id']}").json()["dataset"]["id"]
    body = {"recipe": {"sources": [{"dataset": dataset}]}, "dataset": "mix", "version": "v1"}
    made = hub.post(f"/api/projects/{release['project_id']}/mixes", json=body)
    assert made.status_code == 200, made.text
    return made.json()["release_id"]


def _names(hub, release_id: str) -> dict[str, int]:  # noqa: F811
    items = hub.get(f"/api/releases/{release_id}/items", params={"limit": 100}).json()["items"]
    return {i["file_name"]: i["id"] for i in items}


def _fix(hub, release_id: str, version: str, *names: str) -> str:  # noqa: F811
    ids = _names(hub, release_id)
    for name in names:
        saved = hub.put(f"/api/releases/{release_id}/items/{ids[name]}/labels", json={"boxes": FIXED})
        assert saved.status_code == 200, saved.text
    done = hub.post(f"/api/releases/{saved.json()['release_id']}/confirm", json={"version": version})
    assert done.status_code == 200, done.text
    return done.json()["release_id"]


def _again(hub, release_id: str, **body):  # noqa: F811
    return hub.post(f"/api/releases/{release_id}/again", json=body)


def test_a_modules_version_and_what_is_fixed_in_it_come_along(hub, mix):  # noqa: F811
    install(hub)
    labels = [LABELS[1], LABELS[0], {"name": "dog", "words": ["dog"], "from": {}}]  # the dataset's own classes
    keep = {"mode": "add", "map": {**KEEP["map"], "dog": ["dog"]}}
    run_id = start(hub, mix, labels=labels, compare=keep)
    assert ended(hub, run_id)["state"] == "done"
    rows = call(hub, "runs.images", id=run_id)["items"]
    decided = {"labels": [[1, 0.6, 0.6, 0.1, 0.1]], "hide": []}
    call(hub, "runs.decide", id=run_id, image=rows[0]["id"], decision=decided)
    v2 = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2"})["release"]
    assert hub.get(f"/api/releases/{v2}").json()["recipe"]["from"]["version"] == "v1"
    by_module = boxes_of(hub, v2)
    _fix(hub, v2, "v3", "val_0000.jpg", "val_0001.jpg")

    seen = _again(hub, mix, dry_run=True).json()
    assert seen["edits"]["images"] == seen["edits"]["put"] == 8 and seen["against"]["relabelled"] == 0
    made = _again(hub, mix).json()["release_id"]
    now = boxes_of(hub, made)
    assert now[rows[0]["name"]][2] == [["car", 0.6, 0.6, 0.1, 0.1]]  # what a person decided
    assert now["val_0000.jpg"][2] == now["val_0001.jpg"][2] == AS_FIXED  # what they fixed later
    rest = set(now) - {"val_0000.jpg", "val_0001.jpg"}
    assert {n: now[n][2] for n in rest} == {n: by_module[n][2] for n in rest}  # what the module found


def test_a_modules_version_of_other_classes_is_not_left_out_unsaid(hub, mix):  # noqa: F811
    install(hub)
    run_id = start(hub, mix, compare=KEEP)  # car and person, numbered otherwise
    assert ended(hub, run_id)["state"] == "done"
    v2 = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2"})["release"]
    _fix(hub, v2, "v3", "val_0000.jpg")
    seen = _again(hub, mix, dry_run=True).json()
    assert seen["edits"]["cannot"] == 8 and any("클래스 목록이 원래 데이터셋과 다릅니다" in note for note in seen["notes"])
    refused = _again(hub, mix)
    assert refused.status_code == 409 and "클래스 목록이 원래 데이터셋과 달라" in refused.json()["detail"]
    assert _again(hub, mix, edits="drop").status_code == 200


def test_a_folder_imported_into_a_mix_goes_on_with_its_rule(hub, release, mix, tmp_path):  # noqa: F811
    project = release["project_id"]
    folder = _download(hub, mix, tmp_path / "out", "yolo")
    fixed_first = _fix(hub, mix, "v2", "train_0000.jpg")
    # the folder is from before that fix: coming in again it does not undo it, nor counts as one
    v3 = _import(hub, project, folder, "mix", "v3")["result"]["release_id"]
    recipe = hub.get(f"/api/releases/{v3}").json()["recipe"]
    assert recipe["fixed"] == 1 and recipe["from"]["version"] == "v1"
    _fix(hub, v3, "v4", "val_0000.jpg")
    # labels changed outside, in the folder, are fixes like any
    label = next((folder / "labels").rglob("*val_0001.txt"))
    label.write_text("1 0.3 0.3 0.2 0.2\n")
    _import(hub, project, folder, "mix", "v5")
    made = _again(hub, fixed_first).json()
    now = boxes_of(hub, made["release_id"])
    fixed = ("train_0000.jpg", "val_0000.jpg", "val_0001.jpg")
    assert made["edits"]["images"] == 3 and all(now[n][2] == AS_FIXED for n in fixed)
