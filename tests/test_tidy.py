"""한 번에 정리: of the boxes on one object one stays and the rest are deleted, in every image 검수 found; put back."""

from __future__ import annotations

from sample_data import make_yolo
from test_catalog import _import, hub  # noqa: F401  (the fixture)
from test_e2e import INIT, _rpc

from badamoa.hub.tidy import spare

A, A2, A3 = [0, 0.3, 0.3, 0.2, 0.2], [0, 0.301, 0.3, 0.2, 0.2], [0, 0.3, 0.301, 0.202, 0.2]
FAR, OTHER = [0, 0.7, 0.7, 0.2, 0.2], [1, 0.3, 0.3, 0.2, 0.2]


def test_one_box_of_each_object_stays():
    assert spare([A, FAR, A2], 0.95) == [(2, 0, 0.99)]  # as big as each other: the first drawn stays
    assert [(a, b) for a, b, _ in spare([A, A2, FAR, A3], 0.95)] == [(0, 3), (1, 3)]  # the biggest of three
    assert [(a, b) for a, b, _ in spare([A, A2, FAR, A3], 0.95, "small")] == [(1, 0), (3, 0)]
    assert spare([A, OTHER, FAR], 0.95) == []  # another class on it is another matter
    assert [a for a, *_ in spare([OTHER, A, OTHER, A2], 0.95)] == [2, 3] and spare([A, A2], 0.95, classes={1}) == []
    # a row of boxes each overlapping the next: what is deleted overlaps one that stays, never only a deleted one
    row = [[0, 0.3 + 0.005 * i, 0.5, 0.2, 0.2] for i in range(5)]
    gone = spare(row, 0.95)
    stay = {0, 1, 2, 3, 4} - {a for a, *_ in gone}
    assert all(b in stay and v >= 0.95 for _, b, v in gone) and spare([row[i] for i in sorted(stay)], 0.95) == []
    # an outline says more than a bare box, whichever is bigger
    outlined = [0, 0.3, 0.3, 0.198, 0.2, 0.2, 0.2, 0.4, 0.2, 0.4, 0.4]
    assert [(a, b) for a, b, _ in spare([A, outlined], 0.95)] == [(0, 1)]
    assert spare([[2], [2]], 0.95) == []  # an image's class


def _write(root, texts):
    for path in [*(root / "labels" / "train").iterdir(), *(root / "labels" / "val").iterdir()]:
        path.write_text("", encoding="utf-8")
    for name, boxes in texts.items():
        text = "".join(" ".join(str(v) for v in b) + "\n" for b in boxes)
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")


def test_every_image_found_is_put_right_and_back(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    near = [0, 0.72, 0.7, 0.2, 0.2]  # overlaps FAR by 0.82: two objects side by side
    _write(
        root,
        {
            "train_0000": [A, FAR, A2],
            "train_0001": [A, A2, OTHER, FAR],
            "train_0003": [FAR, near],
            "train_0004": [A, A2],
            "val_0000": [OTHER, [1, 0.302, 0.3, 0.2, 0.2]],
        },
    )
    project = hub.post("/api/projects", json={"name": "정리"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def items(release, **params):
        found = hub.get(f"/api/releases/{release}/items", params={"limit": 50, **params}).json()
        return {i["file_name"]: i for i in found["items"]}

    def look(**params):
        return hub.get(f"/api/releases/{v1}/tidy", params=params).json()

    def detail(name):
        return hub.get(f"/api/releases/{v1}/items/{items(v1)[name]['id']}").json()

    plan = look()
    assert (plan["images"], plan["boxes"], plan["solved"], plan["why"], plan["limit"]) == (4, 4, 0, "", 0.95)
    assert plan["samples"][0]["file_name"] == "val_0000.jpg" and plan["samples"][0]["overlap"] == 0.9802  # least first
    pair = plan["samples"][-1]["pairs"][0]
    assert pair["kept"][:2] == [0, 0.3] and pair["gone"][:2] == [0, 0.301]
    assert (look(rules="duplicate:0.8")["images"], look(split="val")["images"], look(classes="0")["images"]) == (5, 1, 3)
    assert hub.get(f"/api/releases/{v1}/tidied").json() == []  # looking changed nothing
    assert hub.get(f"/api/releases/{v1}/tidy", params={"keep": "both"}).status_code == 400

    # one judged right stays as it is; one is fixed by hand first, and one is left out
    hub.put(f"/api/releases/{v1}/items/{items(v1)['val_0000.jpg']['id']}/let-be", json={"check": "duplicate"})
    by_hand = items(v1)["train_0004.jpg"]["id"]
    assert hub.put(f"/api/releases/{v1}/items/{by_hand}/labels", json={"boxes": [A, FAR]}).status_code == 200
    assert (look()["images"], look()["solved"]) == (2, 1)
    before = detail("train_0001.jpg")
    left = items(v1)["train_0000.jpg"]["id"]
    done = hub.post(f"/api/releases/{v1}/tidy", json={"skip": [left]}).json()
    assert (done["images"], done["boxes"], done["edited"]) == (1, 1, 2)
    draft = done["release_id"]
    now = {name: [b[:3] for b in i["boxes"]] for name, i in items(draft).items()}
    assert now["train_0001.jpg"] == [A[:3], OTHER[:3], FAR[:3]]  # the others untouched, in their order
    assert len(now["train_0000.jpg"]) == 3 and len(now["val_0000.jpg"]) == 2 and len(now["train_0003.jpg"]) == 2
    assert items(v1)["train_0001.jpg"]["box_count"] == 4  # the version is as it was
    made = detail("train_0001.jpg")["revisions"][-1]
    assert made["source"] == done["run"] and made["source"].startswith("tidy:")
    assert made["labelled_classes"] == before["revisions"][-1]["labelled_classes"]

    # again for the one left out: its own run; both are listed, and each is put back by itself
    second = hub.post(f"/api/releases/{draft}/tidy", json={}).json()
    assert (second["images"], second["edited"]) == (1, 3)
    listed = hub.get(f"/api/releases/{v1}/tidied").json()
    assert [(r["run"], r["images"], r["boxes"]) for r in listed] == [(second["run"], 1, 1), (done["run"], 1, 1)]
    assert listed[0]["by"] and listed[0]["at"].endswith("Z") and listed[0]["release_id"] == draft
    assert hub.post(f"/api/releases/{v1}/tidy", json={}).status_code == 409  # nothing left
    assert hub.get(f"/api/releases/{draft}/items", params={"check": "duplicate"}).json()["total"] == 0
    back = hub.post(f"/api/releases/{v1}/tidied/undo", json={"run": done["run"]}).json()
    assert (back["images"], back["edited"]) == (1, 2)
    assert items(draft)["train_0001.jpg"]["box_count"] == 4 and items(draft)["train_0000.jpg"]["box_count"] == 2
    assert items(draft)["train_0004.jpg"]["box_count"] == 2  # fixed by hand: still
    assert hub.post(f"/api/releases/{v1}/tidied/undo", json={"run": done["run"]}).status_code == 404

    # what was fixed after a run stays when the run is put back
    hub.put(f"/api/releases/{draft}/items/{left}/labels", json={"boxes": [FAR]})
    assert hub.post(f"/api/releases/{v1}/tidied/undo", json={"run": second["run"]}).status_code == 404
    assert items(draft)["train_0000.jpg"]["box_count"] == 1

    # made a version: the run can no longer be put back, and the old version is not tidied any more
    hub.post(f"/api/releases/{v1}/tidy", json={})
    assert hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).status_code == 200
    assert hub.get(f"/api/releases/{draft}/tidied").json() == [] and look()["why"]
    assert hub.post(f"/api/releases/{v1}/tidy", json={}).status_code == 409


def test_whose_labels_they_were_is_kept(hub, tmp_path):  # noqa: F811
    """A person's labels tidied are still a person's: a training's list says so, and a module leaves them alone."""
    root = make_yolo(tmp_path / "ds")
    _write(root, {"train_0000": [A, FAR, A2], "train_0001": [A, A2]})
    project = hub.post("/api/projects", json={"name": "누구"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    ids = {i["file_name"]: i["id"] for i in hub.get(f"/api/releases/{v1}/items").json()["items"]}
    drawn = hub.put(f"/api/releases/{v1}/items/{ids['train_0000.jpg']}/labels", json={"boxes": [A, FAR, A2, OTHER]}).json()
    assert hub.post(f"/api/releases/{v1}/tidy", json={}).json()["images"] == 2
    last = {
        name: hub.get(f"/api/releases/{drawn['release_id']}/items/{ids[name]}").json()["revisions"][-1]
        for name in ("train_0000.jpg", "train_0001.jpg")
    }
    assert last["train_0000.jpg"]["origin"].startswith("human:") and last["train_0001.jpg"]["origin"] == ""
    assert last["train_0000.jpg"]["box_count"] == 3


def test_an_agent_looks_before_it_tidies(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    _write(root, {"train_0000": [A, FAR, A2]})
    project = hub.post("/api/projects", json={"name": "에이전트"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(**arguments):
        body = {"name": "tidy_duplicate_boxes", "arguments": {"release_id": v1, **arguments}}
        result = _rpc(hub, "tools/call", body, token).json()["result"]
        assert not result.get("isError"), result
        return result["structuredContent"]

    assert call()["boxes"] == 1 and hub.get(f"/api/releases/{v1}/tidied").json() == []
    done = call(dry_run=False)
    assert done["images"] == 1 and call(undo=done["run"])["images"] == 1
