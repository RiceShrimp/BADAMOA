"""``hidden.json``: a folder's places to hide come in with its labels, and a download comes back as the very same version."""

from __future__ import annotations

import io
import json
import random
import shutil
import zipfile
from pathlib import Path

import httpx
import pytest
from sample_data import make_yolo
from test_hidden import _items, _now, _save
from test_training import _logs, _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.core.protocol import ImportBegin
from badamoa.hub import catalog
from badamoa.node import exporter, hidden_list, importer


def _import(hub, project: str, path: Path, dataset: str, version: str, ok: bool = True, **more):  # noqa: F811
    body = {"node_id": hub.node_id, "path": str(path), "dataset": dataset, "version": version, **more}
    job = _wait(hub, hub.post(f"/api/projects/{project}/imports", json=body).json()["id"])
    assert job["status"] == ("succeeded" if ok else "failed"), _logs(hub, job["id"])
    return job


def _download(hub, release_id: str, to: Path, fmt: str, **more) -> Path:  # noqa: F811
    asked = hub.post(f"/api/releases/{release_id}/exports", json={"format": fmt, "paint": False, **more})
    job = _wait(hub, asked.json()["id"])
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    url = hub.get(f"/api/releases/{release_id}/exports").json()[0]["download_url"]
    zipfile.ZipFile(io.BytesIO(httpx.get(str(hub.base_url).rstrip("/") + url).content)).extractall(to)
    return to


def _list(folder: Path, images: dict) -> Path:
    (folder / "hidden.json").write_text(json.dumps({"images": images}, ensure_ascii=False), encoding="utf-8")
    return folder


# ---- the list itself -------------------------------------------------------------------------------------------


def test_what_a_list_may_say_and_what_is_told_of(tmp_path):
    assert hidden_list.read(tmp_path) is None and hidden_list.survey(tmp_path) is None
    good = {"class": None, "box": [0.5, 0.5, 0.1234567, 0.2]}
    _list(
        tmp_path,
        {
            "images/a.jpg": [good, {"class": "car", "box": [0.1, 0.1, 0.1, 0.1]}],
            ".\\images\\b.jpg": [{"class": 3, "box": [0.5, 0.5, 0.1, 0.1]}, {"box": [960, 540, 100, 100]}, good],
            "c.jpg": [{"class": "car", "box": [0.5, 0.5, 0.1]}, {"class": "car", "box": [0.5, 0.5, 0, 0.1]}, "x"],
            "d.jpg": "x",
        },
    )
    listed = hidden_list.read(tmp_path)
    assert listed.places == {
        "images/a.jpg": [[None, 0.5, 0.5, 0.123457, 0.2], ["car", 0.1, 0.1, 0.1, 0.1]],
        "images/b.jpg": [[None, 0.5, 0.5, 0.123457, 0.2]],
    }
    assert listed.bad == 6 and len(listed.bad_examples) == 5 and "0~1 밖" in listed.bad_examples[1]
    assert hidden_list.survey(tmp_path) == {"images": 2, "places": 3, "bad": 6}
    for text in ("{half", "[]", '{"images": []}', '{"a.jpg": []}'):
        (tmp_path / "hidden.json").write_text(text)
        with pytest.raises(hidden_list.BadList, match="hidden.json"):
            hidden_list.read(tmp_path)
        assert "hidden.json" in hidden_list.survey(tmp_path)["error"]


def test_images_are_found_by_path_or_by_a_name_only_one_has(tmp_path):
    root = make_yolo(tmp_path / "ds")
    (root / "images" / "val" / "train_0000.jpg").write_bytes((root / "images" / "val" / "val_0000.jpg").read_bytes())
    place = [{"class": None, "box": [0.5, 0.5, 0.1, 0.1]}]
    _list(root, {"images/train/train_0001.jpg": place, "val_0001.jpg": place * 2, "train_0000.jpg": place, "no.jpg": place})
    found = importer.scan(root)
    said = importer.hide(found, root)
    assert {e.path.name: len(e.hidden) for e in found.entries if e.hidden} == {"train_0001.jpg": 1, "val_0001.jpg": 2}
    assert (said["images"], said["places"], said["unmatched"], said["unmatched_places"]) == (2, 3, 2, 2)
    assert said["unmatched_examples"] == ["train_0000.jpg", "no.jpg"]  # one of two images has the first name: which?


@pytest.mark.skipif(not hasattr(Path, "symlink_to"), reason="no links")
def test_split_folders_that_are_links_go_by_the_folders_own_names(tmp_path):
    root = make_yolo(tmp_path / "real")
    linked = tmp_path / "v2"
    (linked / "images").mkdir(parents=True)
    for split in ("train", "val"):
        (linked / "images" / split).symlink_to(root / "images" / split, target_is_directory=True)
    (linked / "data.yaml").write_text((root / "data.yaml").read_text())
    _list(linked, {"images/train/train_0000.jpg": [{"class": None, "box": [0.5, 0.5, 0.1, 0.1]}]})
    found = importer.scan(linked)
    assert importer.hide(found, linked)["images"] == 1


def test_a_list_alone_is_no_coco_dataset(tmp_path):
    root = make_yolo(tmp_path / "ds")
    (root / "data.yaml").unlink()
    _list(root, {"images/train/train_0000.jpg": []})
    assert importer.scan(root).format == "yolo"


def test_pixels_bring_the_very_label_back():
    rng = random.Random(5)
    for _ in range(4000):
        side, size = rng.choice([31, 320, 640, 1080, 1920, 3840]), round(rng.uniform(0.002, 0.4), 6)
        centre = round(rng.uniform(size / 2, 1 - size / 2), 6)
        start, length = exporter._pixels(centre, size, side)
        assert (round((start + length / 2) / side, 6), round(length / side, 6)) == (centre, size)
    assert exporter._pixels(0.5, 0.25, 640) == (240.0, 160.0)  # no more places than it takes


# ---- the whole way ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["yolo", "coco"])
def test_a_download_comes_back_as_the_same_version(hub, release, tmp_path, fmt):  # noqa: F811
    rng = random.Random(3)
    draft = release["id"]
    items = _items(hub, draft)

    def box(cls: int) -> list:  # six places, as a module's are, some up to the edge
        w, h = round(rng.uniform(0.05, 0.4), 6), round(rng.uniform(0.05, 0.4), 6)
        cx = round(rng.choice([w / 2, 1 - w / 2, rng.uniform(w / 2, 1 - w / 2)]), 6)
        return [cls, cx, round(rng.uniform(h / 2, 1 - h / 2), 6), w, h]

    for item in items[:6]:
        draft = _save(hub, draft, item["id"], hidden=[box(rng.choice([-1, 0, 1, 2])) for _ in range(4)])["release_id"]
    _six_places(hub, draft, box, items[0]["id"], items[7]["id"])
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    before = hub.get(f"/api/releases/{draft}").json()
    assert before["stats"]["hidden"] == {"items": 6, "places": 24}

    folder = _download(hub, draft, tmp_path / "zip", fmt)
    asked = hub.get(f"/api/nodes/{hub.node_id}/videos", params={"path": str(folder)}).json()
    assert asked["hidden"] == {"images": 6, "places": 24, "bad": 0}
    job = _import(hub, release["project_id"], folder, "다시", "v1")
    again = job["result"]["release_id"]
    after = hub.get(f"/api/releases/{again}").json()
    assert after["digest"] == before["digest"] and after["stats"]["hidden"] == before["stats"]["hidden"]
    assert {i["sha256"]: (i["boxes"], i.get("hidden")) for i in _full(hub, again)} == {
        i["sha256"]: (i["boxes"], i.get("hidden")) for i in _full(hub, draft)
    }
    said = after["stats"]["hidden_list"]
    assert (said["put"], said["put_images"], said["unmatched"], said["bad"]) == (24, 6, 0, 0) and "unread" not in said
    assert "가릴 곳 24곳을 이미지 6장에 넣었습니다" in _logs(hub, job["id"])
    (listed,) = [i for i in hub.get("/api/imports").json() if i["job_id"] == job["id"]]
    assert listed["hidden"]["put"] == 24
    # and in a project that has never seen these images
    other = hub.post("/api/projects", json={"name": f"딴 곳 {fmt}"}).json()["id"]
    there = _import(hub, other, folder, "처음", "v1")["result"]["release_id"]
    assert hub.get(f"/api/releases/{there}").json()["stats"]["hidden"] == before["stats"]["hidden"]
    assert [(i["boxes"], i.get("hidden")) for i in sorted(_full(hub, there), key=lambda i: i["sha256"])] == [
        (i["boxes"], i.get("hidden")) for i in sorted(_full(hub, draft), key=lambda i: i["sha256"])
    ]


def _six_places(hub, draft: str, box, *item_ids: int) -> None:  # noqa: F811
    """Labels kept to six places, as a module's result puts them in."""
    from badamoa.hub import drafts
    from badamoa.hub.catalog_models import LabelRevision, Release, ReleaseItem
    from badamoa.hub.db import Database

    with Database(f"sqlite:///{hub.hub_home / 'hub.db'}").session() as db:
        found = db.get(Release, draft)
        for item_id in item_ids:
            now = db.get(LabelRevision, db.get(ReleaseItem, (draft, item_id)).revision_id)
            fix = drafts.Fix(item_id, [box(0), box(1), box(2)], "model:x 1", [0, 1, 2], hidden=now.hidden or [])
            drafts.save_many(db, found, [fix])


def _full(hub, release_id: str) -> list[dict]:  # noqa: F811
    out = []
    for item in _items(hub, release_id):
        now = _now(hub, release_id, item["id"])
        sha = hub.get(f"/api/releases/{release_id}/items/{item['id']}").json()["sha256"]
        out.append({"sha256": sha, "boxes": sorted(now["boxes"]), "hidden": sorted(now["hidden"]), "split": item["split"]})
    return out


def test_the_same_folder_again_and_what_the_version_before_has(hub, release, tmp_path):  # noqa: F811
    project, folder = release["project_id"], tmp_path / "ds"
    ids = [i["id"] for i in _items(hub, release["id"])]
    here, there = [-1, 0.5, 0.5, 0.2, 0.2], [2, 0.3, 0.3, 0.1, 0.1]
    draft = _save(hub, release["id"], ids[0], hidden=[here, there])["release_id"]
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()

    # ---- a folder without a list knows nothing of places: they stay, and it is said
    job = _import(hub, project, folder, "street", "v3")
    v3 = job["result"]["release_id"]
    assert _now(hub, v3, ids[0])["hidden"] == [here, there]
    assert hub.get(f"/api/releases/{v3}").json()["stats"]["hidden_list"] == {"kept": 2, "kept_images": 1}
    assert "앞 버전의 가릴 곳 2곳(이미지 1장)을 이어 갑니다" in _logs(hub, job["id"])
    # an import into another dataset has no version before
    new = _import(hub, project, folder, "새것", "v1")["result"]["release_id"]
    assert "hidden" not in hub.get(f"/api/releases/{new}").json()["stats"]

    # ---- with a list, the list says it all: another image, a class nobody knows, one that is not there, a bad one
    named = {i["id"]: i for i in _items(hub, v3)}
    second = f"images/train/{named[ids[1]]['file_name']}"
    place = lambda name, *box: {"class": name, "box": list(box)}  # noqa: E731
    _list(folder, {
        second: [place("dog", 0.4, 0.4, 0.1, 0.1), place("tram", 0.6, 0.6, 0.1, 0.1), place("car", 7, 0, 1, 1)],
        "images/train/gone.jpg": [place(None, 0.5, 0.5, 0.1, 0.1)] * 3,
    })  # fmt: skip
    job = _import(hub, project, folder, "street", "v4")
    v4, log = job["result"]["release_id"], _logs(hub, job["id"])
    assert _now(hub, v4, ids[0])["hidden"] == []
    assert _now(hub, v4, ids[1])["hidden"] == [[2, 0.4, 0.4, 0.1, 0.1], [-1, 0.6, 0.6, 0.1, 0.1]]
    said = hub.get(f"/api/releases/{v4}").json()["stats"]["hidden_list"]
    assert (said["put"], said["unmatched"], said["unmatched_places"], said["bad"], said["unnamed"]) == (2, 1, 3, 1, 1)
    assert said["unmatched_examples"] == ["images/train/gone.jpg"] and said["unnamed_examples"] == ["tram"]
    for words in ("이미지 1장의 가릴 곳 3곳", "train/gone.jpg", "형식이 다른 가릴 곳 1곳", "이름(tram)의 가릴 곳 1곳"):
        assert words in log, log

    # ---- an empty list takes them all away; a broken one stops before a version is made
    _list(folder, {})
    v5 = _import(hub, project, folder, "street", "v5")["result"]["release_id"]
    assert "hidden" not in hub.get(f"/api/releases/{v5}").json()["stats"]
    assert hub.get(f"/api/releases/{v5}").json()["digest"] == hub.get(f"/api/releases/{release['id']}").json()["digest"]
    (folder / "hidden.json").write_text("{half")
    failed = _import(hub, project, folder, "street", "v6", ok=False)
    assert "hidden.json을 읽지 못했습니다" in _logs(hub, failed["id"])
    tree = hub.get(f"/api/projects/{project}/datasets").json()
    assert "v6" not in [r["version"] for d in tree for r in d["releases"]]


def test_a_folder_without_labels_goes_on_with_them_and_takes_its_list(hub, release, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "raw", seed=9)
    shutil.rmtree(root / "labels")
    (root / "data.yaml").unlink()
    project = release["project_id"]
    first = _import(hub, project, root, "raw", "v1", classes=["car", "person"])["result"]["release_id"]
    one, two, three = [i["id"] for i in _items(hub, first)][:3]
    draft = _save(hub, first, one, boxes=[[0, 0.2, 0.2, 0.1, 0.1]], hidden=[[1, 0.5, 0.5, 0.2, 0.2]])["release_id"]
    _save(hub, draft, two, boxes=[[1, 0.2, 0.2, 0.1, 0.1]])
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    names = {i["id"]: i["file_name"] for i in _items(hub, draft)}

    # no list: labels and places go on together
    v3 = _import(hub, project, root, "raw", "v3")["result"]["release_id"]
    assert _now(hub, v3, one) == _now(hub, draft, one)
    # a list: its places on the labels that go on, still the person's; an image it does not speak of goes on whole
    spoken = {f"images/train/{names[i]}": [{"class": "person", "box": [0.7, 0.7, 0.1, 0.1]}] for i in (two, three)}
    v4 = _import(hub, project, _list(root, spoken), "raw", "v4")["result"]["release_id"]
    assert _now(hub, v4, one)["hidden"] == [[1, 0.5, 0.5, 0.2, 0.2]]
    now = _now(hub, v4, two)
    assert now["boxes"] == [[1, 0.2, 0.2, 0.1, 0.1]] and now["hidden"] == [[1, 0.7, 0.7, 0.1, 0.1]]
    assert now["source"] == "human:admin"
    assert _now(hub, v4, three)["state"] == "unlabelled" and _now(hub, v4, three)["hidden"] == [[1, 0.7, 0.7, 0.1, 0.1]]
    # the same again: the same version
    v5 = _import(hub, project, root, "raw", "v5")["result"]["release_id"]
    assert hub.get(f"/api/releases/{v5}").json()["digest"] == hub.get(f"/api/releases/{v4}").json()["digest"]


def test_an_image_twice_and_one_that_cannot_be_read_are_told_of(hub, release, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "odd", seed=4)
    train = root / "images" / "train"
    shutil.copy(train / "train_0000.jpg", train / "train_9999.jpg")
    (train / "train_0003.jpg").write_bytes(b"not a picture")
    place = [{"class": None, "box": [0.5, 0.5, 0.1, 0.1]}]
    _list(root, {f"images/train/{n}.jpg": place * k for n, k in (("train_0000", 1), ("train_9999", 2), ("train_0003", 4))})
    job = _import(hub, release["project_id"], root, "odd", "v1")
    said = job["result"]["hidden"]
    assert said["places"] == 7 and said["put"] + said["twice"] == 3 and said["unread"] == 4
    assert "두 번 있어" in _logs(hub, job["id"]) and "읽지 못한 이미지의 가릴 곳: 4곳" in _logs(hub, job["id"])


def test_an_old_server_is_told_of(hub, release, tmp_path, settings):  # noqa: F811
    from badamoa.hub.db import Database
    from badamoa.hub.models import Job, Node

    with Database(settings.database_url).session() as db:
        node = db.get(Node, hub.node_id)
        project = release["project_id"]
        params = {"project_id": project, "dataset": "old", "version": "v1", "path": "/x"}
        db.add(Job(id="j", type="data.import", status="running", node_id=node.id, params=params))
        db.flush()
        node.agent_version = "0.123.0"
        catalog.import_begin(db, node, "j", ImportBegin(classes=["car"], format="yolo"))
        assert catalog.import_finish(db, node, "j")["hidden"] == {"not_read": "0.123.0"}
        db.rollback()
