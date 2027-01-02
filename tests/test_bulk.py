"""한 번에 고치기: what a model check found, or several checks picked together, put right at once and put back."""

from __future__ import annotations

import json

import pytest
from sample_data import make_yolo
from sqlalchemy import select
from test_catalog import _import, hub  # noqa: F401  (the fixture)

from badamoa.hub import checks
from badamoa.hub.catalog_models import Item, ReleaseItem
from badamoa.hub.db import Database
from badamoa.hub.train_models import ModelJob, ModelVersion

A, B = [0, 0.3, 0.5, 0.3, 0.3], [1, 0.8, 0.5, 0.2, 0.3]
OFF, STRAY = [0, 0.41, 0.5, 0.3, 0.3], [1, 0.1, 0.1, 0.1, 0.1]
TINY = [0, 0.9, 0.9, 0.005, 0.1]  # 1.6 pixels wide


@pytest.fixture
def found(hub, settings, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")  # 320×240
    texts = {0: [A], 1: [OFF, B], 2: [A, B, STRAY], 3: [[1, *A[1:]], B], 4: [OFF, STRAY, TINY], 5: [A, B]}
    for n, boxes in texts.items():
        text = "".join(" ".join(map(str, b)) + "\n" for b in boxes)
        (root / "labels" / "train" / f"train_{n:04d}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "한 번에"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    database = Database(settings.database_url)
    with database.session() as db:
        of_version = select(Item).join(ReleaseItem, ReleaseItem.item_id == Item.id).where(ReleaseItem.release_id == v1)
        by_name = {i.file_name: (i.id, i.sha256) for i in db.scalars(of_version)}
        model = ModelVersion(project_id=project["id"], name="m", version=1, blob="0" * 64, trainer="yolo", task="detect")
        db.add(model)
        db.flush()
        op = ModelJob(model_id=model.id, kind="eval", release_id=v1, params={"split": "train"})
        db.add(op)
        db.flush()
        images = [
            {"image": by_name[f"train_{n:04d}.jpg"][1], "labels": [A, B], "scores": [0.97, 0.98]} for n in range(6)
        ]  # the same two objects on each
        checks.ingest(db, op, json.dumps({"images": images}).encode())
        op_id = op.id
    database.engine.dispose()
    return {"v1": v1, "op": op_id, "ids": [by_name[f"train_{n:04d}.jpg"][0] for n in range(6)]}


def _labels(hub, release, item):  # noqa: F811
    detail = hub.get(f"/api/releases/{release}/items/{item}").json()
    return sorted(next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])["boxes"])


def _ask(hub, release, body=None, ok=True, **query):  # noqa: F811
    path = f"/api/releases/{release}/tidy"
    if body is None:
        got = hub.get(path, params={"kind": "checks", **query})
    else:
        got = hub.post(path, params=query, json={"kind": "checks", **body})
    assert (got.status_code == 200) is ok, got.text
    return got.json()


@pytest.mark.parametrize(
    ("mistake", "at", "after"),
    [("extra", 0, [A, B]), ("shifted", 1, [A, B]), ("missed", 2, [A, B]), ("reclass", 3, [A, B])],
)
def test_one_check_at_once(hub, found, mistake, at, after):  # noqa: F811
    query = {"suspect": found["op"], "mistake": mistake}
    listed = hub.get(f"/api/releases/{found['v1']}/items", params=query).json()["items"]
    seen = _ask(hub, found["v1"], **query)
    assert seen["images"] == len(listed) and seen["by"] == {f"model:{mistake}": seen["boxes"]} and not seen["why"]
    assert {s["id"] for s in seen["samples"]} == {i["id"] for i in listed}
    shown = seen["samples"][0]["changes"][0]
    assert (shown["gone"] is None) == (mistake == "extra") and (shown["kept"] is None) == (mistake == "missed")
    done = _ask(hub, found["v1"], {}, **query)
    draft = done["release_id"]
    assert _labels(hub, draft, found["ids"][at]) == sorted(after) and done["images"] == len(listed)
    assert _labels(hub, draft, found["ids"][5]) == sorted([A, B])  # nothing was found there
    assert hub.get(f"/api/releases/{draft}/items", params=query).json()["total"] == 0  # none left
    (run,) = hub.get(f"/api/releases/{draft}/tidied").json()
    assert (run["kind"], run["images"], run["boxes"]) == ("checks", done["images"], done["boxes"])
    hub.post(f"/api/releases/{draft}/tidied/undo", json={"run": run["run"]}).raise_for_status()
    assert hub.get(f"/api/releases/{draft}/items", params=query).json()["total"] == len(listed)


def test_several_checks_together(hub, found):  # noqa: F811
    keys = ["model:extra", "model:missed", "model:shifted", "model:reclass", "rule:tiny", "rule:rare_class"]
    query = {"suspect": found["op"], "picks": ",".join(keys)}
    seen = _ask(hub, found["v1"], **query)
    assert set(seen["by"]) == set(keys) - {"rule:rare_class"} and seen["left_out"] == ["rule:rare_class"]
    only = _ask(hub, found["v1"], **query, only="model:shifted")
    assert set(only["by"]) == {"model:shifted"} and only["images"] == 2
    # what someone judged right for one of them stays, the others go on
    item = found["ids"][4]
    hub.put(f"/api/releases/{found['v1']}/items/{item}/let-be", json={"check": "missed"}).raise_for_status()
    done = _ask(hub, found["v1"], {}, **query)
    draft = done["release_id"]
    assert all(_labels(hub, draft, i) == sorted([A, B]) for i in (*found["ids"][:4], found["ids"][5]))
    assert _labels(hub, draft, item) == sorted([A, B, STRAY])

    def hidden(release, at):
        detail = hub.get(f"/api/releases/{release}/items/{at}").json()
        return next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])["hidden"]

    # what is taken away for having nothing there leaves a place to hide, or not
    assert [p[1:] for p in hidden(draft, item)] == [TINY[1:]]
    assert [p[1:] for p in hidden(draft, found["ids"][2])] == [STRAY[1:]]
    (run,) = hub.get(f"/api/releases/{draft}/tidied").json()
    hub.post(f"/api/releases/{draft}/tidied/undo", json={"run": run["run"]}).raise_for_status()
    assert hidden(draft, item) == []
    _ask(hub, draft, {"hide": False, "only": ["rule:tiny"]}, **query)
    assert hidden(draft, item) == [] and TINY not in _labels(hub, draft, item)
    _ask(hub, draft, {}, **query)
    assert _ask(hub, draft, {}, ok=False, **query)["detail"] == "한 번에 고칠 것이 없습니다."
    assert "없습니다" in _ask(hub, draft, ok=False, suspect=found["op"], picks="rule:rare_class")["detail"]


def test_what_a_person_fixed_is_left_alone(hub, found):  # noqa: F811
    query = {"suspect": found["op"], "mistake": "shifted"}
    item, mine = found["ids"][1], [0, 0.4, 0.5, 0.3, 0.3]
    draft = hub.put(f"/api/releases/{found['v1']}/items/{item}/labels", json={"boxes": [mine, B]}).json()["release_id"]
    seen = _ask(hub, draft, **query)
    assert (seen["images"], seen["fixed"]) == (1, 1)
    assert _ask(hub, draft, **query, by_hand=True)["images"] == 2
    # also once it is a version, and nothing is in progress
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    done = _ask(hub, draft, {}, **query)
    assert done["images"] == 1 and _labels(hub, done["release_id"], item) == sorted([mine, B])
    skipped = _ask(hub, done["release_id"], {"by_hand": True, "skip": [item]}, ok=False, **query)
    assert skipped["detail"] == "한 번에 고칠 것이 없습니다."
    assert _ask(hub, done["release_id"], {"by_hand": True}, **query)["images"] == 1
    assert _labels(hub, done["release_id"], item) == sorted([A, B])
