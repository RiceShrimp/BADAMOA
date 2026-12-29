"""Places to hide: kept with an image's labels, painted grey in the copies trainings and evaluations read, never in
the registered files (``badamoa.node.paint``)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import httpx
import pytest
from PIL import Image
from sample_data import CLASSES, make_yolo
from test_e2e import INIT, _rpc
from test_training import _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)
from test_transfer import two_nodes  # noqa: F401 (fixture)

from badamoa.hub import catalog, checks, label_diff, training
from badamoa.node import exporter, paint

SPACE = [{"id": i, "name": name} for i, name in enumerate(CLASSES)]
RED = (200, 30, 30)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _item(root: Path, name: str, boxes, hidden, size=(200, 100), split="train", state=None, **save):
    """A registered image, red all over, as a training's manifest lists it."""
    path = root / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        Image.new("RGB", size, RED).save(path, **save)
    item = {
        "id": 1, "sha256": _sha(path), "rel_path": name, "bytes": path.stat().st_size, "location_id": "loc", "split": split,
        "width": size[0], "height": size[1], "state": state or ("labelled" if boxes else "background"), "boxes": boxes,
        "labelled_class_ids": [0, 1, 2],
    }  # fmt: skip
    return {**item, **({"hidden": hidden} if hidden else {})}


def _build(root: Path, items, out: str, fmt: str = "yolo", **options):
    given = exporter.ExportOptions(val_fraction=0, painted=root / "kept", **options)
    return exporter.BUILDERS[fmt](items, SPACE, {"loc": str(root / "src")}, root / out, given)


def _grey(path: Path) -> set[tuple[int, int]]:
    """The pixels painted grey (JPEG: as near as it keeps them)."""
    image = Image.open(path).convert("RGB")
    near = lambda p: all(abs(a - b) < 12 for a, b in zip(p, paint.GREY, strict=True))  # noqa: E731
    return {(x, y) for x in range(image.width) for y in range(image.height) if near(image.getpixel((x, y)))}


def _area(x1, y1, x2, y2) -> set[tuple[int, int]]:
    return {(x, y) for x in range(x1, x2) for y in range(y1, y2)}


# ---- fingerprints --------------------------------------------------------------------------------------


def test_fingerprints_change_only_with_places_to_hide():
    boxes = [[1, 0.5, 0.5, 0.2, 0.2], [0, 0.1, 0.1, 0.1, 0.1]]
    before = catalog._digest("s", "labelled", boxes)
    assert before == "b6adb41aaf7540443e2d78cc4cb36ac565a89917"  # as before there were places to hide
    assert catalog._digest("s", "labelled", boxes, []) == before == catalog._digest("s", "labelled", boxes, None)
    one, two = [-1, 0.5, 0.5, 0.1, 0.1], [0, 0.2, 0.2, 0.1, 0.1]
    assert len({before, *(catalog._digest("s", "labelled", boxes, h) for h in ([one], [two], [one, two]))}) == 4
    assert catalog._digest("s", "labelled", boxes, [one, two]) == catalog._digest("s", "labelled", boxes, [two, one])
    assert label_diff.places([one], [two, one]) == {"added": 1, "removed": 0}
    assert label_diff.places([one, two], [[0, *one[1:]]]) == {"added": 1, "removed": 2}


# ---- painting ------------------------------------------------------------------------------------------


def test_what_is_painted(tmp_path):
    """200 x 100 pixels: a place alone; one half under a label; a plate on a car; one of the car's own class."""
    car = [1, 0.25, 0.5, 0.4, 0.8]  # pixels 10..90 x 10..90
    cases = {
        "alone.jpg": ([], [[-1, 0.5, 0.5, 0.1, 0.2]], _area(90, 40, 110, 60)),
        "under.jpg": ([car], [[1, 0.45, 0.5, 0.2, 0.2]], _area(90, 40, 110, 60)),  # 70..110: the label stays visible
        "plate.jpg": ([car], [[0, 0.25, 0.75, 0.1, 0.1]], _area(40, 70, 60, 80)),
        "same.jpg": ([car], [[1, 0.25, 0.75, 0.1, 0.1]], set()),
    }
    items = [_item(tmp_path, n, b, h, quality=95, subsampling=0) for n, (b, h, _) in cases.items()]
    for n, item in enumerate(items):  # the same picture has one hash: tell them apart
        path = tmp_path / "src" / item["rel_path"]
        with path.open("ab") as f:
            f.write(bytes([n + 1]) + b"\xff\xd9")
        item.update(sha256=_sha(path), bytes=path.stat().st_size)
    before = {i["rel_path"]: _sha(tmp_path / "src" / i["rel_path"]) for i in items}
    summary = _build(tmp_path, items, "out")
    assert summary["painted"] == 3 and summary["items"]["train"] == 4 and summary["excluded"]["missing"] == 0
    for item in items:
        made = tmp_path / "out" / "images" / "train" / f"{item['sha256']}.jpg"
        assert _grey(made) == cases[item["rel_path"]][2], item["rel_path"]
        source = tmp_path / "src" / item["rel_path"]
        assert os.path.samefile(made, source) == (item["rel_path"] == "same.jpg")
        label = tmp_path / "out" / "labels" / "train" / f"{item['sha256']}.txt"
        assert len(label.read_text().splitlines()) == len(cases[item["rel_path"]][0])
    assert {n: _sha(tmp_path / "src" / n) for n in before} == before  # the registered files are as they were


def test_photos_on_their_side_other_formats_and_too_much_grey(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 200 x 100, shown 100 x 200
    turned = _item(tmp_path, "turned.jpg", [], [[-1, 0.1, 0.05, 0.2, 0.1]], exif=exif, quality=95, subsampling=0)
    alpha = _item(tmp_path, "alpha.png", [], [[-1, 0.5, 0.5, 0.1, 0.2]])
    Image.new("RGBA", (200, 100), (*RED, 128)).save(tmp_path / "src" / "alpha.png")
    alpha.update(sha256=_sha(tmp_path / "src" / "alpha.png"), bytes=(tmp_path / "src" / "alpha.png").stat().st_size)
    over = _item(tmp_path, "over.png", [], [[-1, 0.5, 0.5, 0.71, 0.71]])
    half = _item(tmp_path, "half.bmp", [], [[-1, 0.25, 0.5, 0.5, 1.0]])
    broken = _item(tmp_path, "broken.jpg", [], [[-1, 0.5, 0.5, 0.1, 0.1]], size=(300, 100))
    (tmp_path / "src" / "broken.jpg").write_bytes(b"not a picture" + b"\0" * (broken["bytes"] - 13))
    summary = _build(tmp_path, [turned, alpha, over, half, broken], "out")
    assert summary["painted"] == 3 and summary["excluded"] == {
        "unlabelled": 0, "partial": 0, "missing": 0, "over_half": 1, "unreadable": 1,
    }  # fmt: skip
    folder = tmp_path / "out" / "images" / "train"
    made = Image.open(folder / f"{turned['sha256']}.jpg")
    assert made.size == (100, 200) and made.getexif().get(0x0112) is None  # upright, as it is shown and labelled
    assert _grey(folder / f"{turned['sha256']}.jpg") == _area(0, 0, 20, 20)
    assert _grey(folder / f"{alpha['sha256']}.jpg") == _area(90, 40, 110, 60)
    assert len(_grey(folder / f"{half['sha256']}.jpg")) == 100 * 100  # exactly half still goes in
    assert not list(folder.glob(f"{over['sha256']}*")) and not list(folder.glob(f"{broken['sha256']}*"))


@pytest.mark.parametrize("fmt", ["yolo", "yolo-seg", "yolo-pose"])
def test_every_split_and_format_reads_the_painted_copy(tmp_path, fmt):
    rest = {"yolo": [], "yolo-seg": [0.1, 0.1, 0.3, 0.1, 0.3, 0.3], "yolo-pose": [0.2, 0.2, 2]}[fmt]
    box = [1, 0.2, 0.2, 0.2, 0.2, *rest]
    items = []
    for n, split in enumerate(("train", "val", "test")):
        items.append(_item(tmp_path, f"{split}.png", [box], [[0, 0.7, 0.7, 0.1, 0.1]], size=(200 + n, 100), split=split))
    summary = _build(tmp_path, items, "out", fmt)
    assert summary["painted"] == 3 and summary["items"] == {"train": 1, "val": 1, "test": 1}
    for item in items:
        assert _grey(tmp_path / "out" / "images" / item["split"] / f"{item['sha256']}.jpg")


def test_painted_copies_are_used_again_until_labels_or_places_change(tmp_path):
    place, moved = [[-1, 0.5, 0.5, 0.1, 0.2]], [[-1, 0.3, 0.5, 0.1, 0.2]]
    item = _item(tmp_path, "a.png", [[1, 0.1, 0.1, 0.1, 0.1]], place)
    kept = lambda: sorted(p for p in (tmp_path / "kept").rglob("*") if p.is_file())  # noqa: E731
    _build(tmp_path, [item], "one")
    (copy,) = kept()
    os.utime(copy, (1, 1))
    first = copy.stat().st_ino
    _build(tmp_path, [item], "two")
    assert kept() == [copy] and copy.stat().st_ino == first and copy.stat().st_mtime > 1  # linked again, not made again
    # the same image in a version with another place, and with a label over the place: copies of their own
    _build(tmp_path, [{**item, "hidden": moved}], "three")
    _build(tmp_path, [{**item, "boxes": [[1, 0.5, 0.5, 0.05, 0.1]]}], "four")
    assert len(kept()) == 3
    grey = {out: _grey(next((tmp_path / out / "images" / "train").iterdir())) for out in ("one", "two", "three", "four")}
    assert grey["one"] == grey["two"] == _area(90, 40, 110, 60) and grey["three"] == _area(50, 40, 70, 60)
    assert grey["four"] < grey["one"] and not grey["four"] & _area(96, 46, 104, 54)  # the label's box stays visible
    # code that writes into its own folder, or a copy swept away, touches neither the original nor another training
    source = tmp_path / "src" / "a.png"
    assert _sha(source) == item["sha256"]
    assert paint.sweep([tmp_path / "kept"], 0)[0] == 3 and not kept()
    assert _grey(next((tmp_path / "one" / "images" / "train").iterdir())) == grey["one"]


def test_a_copy_received_from_another_server_goes_with_its_painted_ones(tmp_path):
    item = _item(tmp_path, "a.png", [], [[-1, 0.5, 0.5, 0.1, 0.2]])
    _build(tmp_path, [item], "one")
    assert paint.usage([tmp_path / "kept"])[1] == 1
    assert paint.forget([tmp_path / "kept"], {"0" * 64}) == 0 and paint.forget([tmp_path / "kept"], {item["sha256"]}) == 1


# ---- downloads --------------------------------------------------------------------------------------------


def test_downloads_are_painted_or_say_what_is_not(tmp_path):
    place = [[1, 0.5, 0.5, 0.1, 0.2], [-1, 0.9, 0.5, 0.1, 0.2]]
    exif = Image.Exif()
    exif[0x0112] = 6
    items = [
        _item(tmp_path, "a.png", [[0, 0.1, 0.1, 0.1, 0.1]], place),
        _item(tmp_path, "b.jpg", [[0, 0.1, 0.1, 0.1, 0.1]], [], size=(120, 100)),
        _item(tmp_path, "c.jpg", [[0, 0.8, 0.8, 0.1, 0.1]], place[:1], size=(140, 100), exif=exif),
    ]
    header = {"dataset": "d", "version": "v", "classes": SPACE, "locations": {"loc": str(tmp_path / "src")}}

    def archive(name: str, **options):
        summary = exporter.write_archive(iter(items), header, tmp_path / name, options.pop("fmt", "yolo"), **options)
        return summary, zipfile.ZipFile(tmp_path / name)

    done, bundle = archive("painted.zip", painting=tmp_path / "kept")
    assert done["painted"] == 2 and "hidden.json" not in bundle.namelist()
    assert {n for n in bundle.namelist() if n.startswith("images/")} == {f"images/train/{n}.jpg" for n in "abc"}
    (tmp_path / "a.jpg").write_bytes(bundle.read("images/train/a.jpg"))
    assert _grey(tmp_path / "a.jpg") == _area(90, 40, 110, 60) | _area(170, 40, 190, 60)
    assert "칠한 이미지: 2개" in bundle.read("README.txt").decode()
    done, bundle = archive("coco.zip", fmt="coco", painting=tmp_path / "kept")
    images = {i["file_name"]: i for i in json.loads(bundle.read("annotations/instances_train.json"))["images"]}
    assert (images["c.jpg"]["width"], images["c.jpg"]["height"]) == (100, 140)  # upright, as its copy is
    for options in ({}, {"images": False, "painting": tmp_path / "kept"}):
        done, bundle = archive("plain.zip", **options)
        listed = json.loads(bundle.read("hidden.json"))["images"]
        assert done["covered"] == 2 and "painted" not in done
        assert listed["images/train/a.png"] == [{"class": "car", "box": place[0][1:]}, {"class": None, "box": place[1][1:]}]
        if not options:
            assert bundle.read("images/train/a.png") == (tmp_path / "src" / "a.png").read_bytes()


# ---- 검수 ---------------------------------------------------------------------------------------------------


def test_what_a_model_finds_in_a_hidden_place_is_no_mistake_of_the_labels():
    truth = [[0, 0.2, 0.2, 0.2, 0.2]]
    found = [[0, 0.2, 0.2, 0.2, 0.2], [1, 0.7, 0.7, 0.1, 0.1], [1, 0.4, 0.7, 0.1, 0.1]]
    scores = [0.99, 0.99, 0.99]
    assert checks.judge(found, scores, truth)["extra"] == [1, 2]
    assert checks.judge(found, scores, truth, hidden=[[-1, 0.7, 0.7, 0.3, 0.3]])["extra"] == [2]
    assert checks.judge(found, scores, truth, hidden=[[-1, 0.79, 0.7, 0.1, 0.1]])["extra"] == [1, 2]  # it only touches it
    # a label over a hidden place is judged as ever
    assert checks.judge([], [], truth, hidden=[[-1, 0.2, 0.2, 0.5, 0.5]])["missed"] == [0]


# ---- the whole way on a Hub ------------------------------------------------------------------------------------

PLACE = [-1, 0.5, 0.5, 0.2, 0.2]


def _items(hub, release_id: str, **params):  # noqa: F811
    listed = hub.get(f"/api/releases/{release_id}/items", params={"limit": 100, **params}).json()["items"]
    return sorted(listed, key=lambda i: i["id"])


def _now(hub, release_id: str, item_id: int) -> dict:  # noqa: F811
    detail = hub.get(f"/api/releases/{release_id}/items/{item_id}").json()
    return next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])


def _save(hub, release_id: str, item_id: int, **body):  # noqa: F811
    body.setdefault("boxes", _now(hub, release_id, item_id)["boxes"])
    resp = hub.put(f"/api/releases/{release_id}/items/{item_id}/labels", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _sources(hub, tmp_path) -> dict[str, str]:  # noqa: F811
    return {p.name: _sha(p) for p in (tmp_path / "ds" / "images").rglob("*.jpg")}


def test_hidden_places_follow_the_labels_everywhere(hub, release, tmp_path):  # noqa: F811
    v1 = release["id"]
    items = _items(hub, v1)
    a, b, c = (i["id"] for i in items[:3])
    base = hub.get(f"/api/releases/{v1}").json()
    assert "hidden" not in base["stats"] and all("hidden" not in i for i in items)
    before = _sources(hub, tmp_path)

    # ---- a person hides places; whoever saves without knowing of them leaves them; [] takes them away
    draft = _save(hub, v1, a, hidden=[PLACE, [1, 0.9, 0.9, 0.4, 0.4]])["release_id"]
    assert _now(hub, draft, a)["hidden"] == [PLACE, [1, 0.85, 0.85, 0.3, 0.3]]  # kept inside the image
    _save(hub, draft, a, boxes=[[0, 0.2, 0.2, 0.1, 0.1]])
    assert len(_now(hub, draft, a)["hidden"]) == 2
    for body in ({"hidden": [[7, 0.5, 0.5, 0.1, 0.1]]}, {"hidden": [[-1, 0.5]]}):
        path = f"/api/releases/{draft}/items/{a}/labels"
        assert hub.put(path, json={"boxes": [], **body}).status_code == 400
    _save(hub, draft, b, hidden=[[2, 0.5, 0.5, 0.2, 0.2]])
    _save(hub, draft, c, hidden=[PLACE])
    _save(hub, draft, c, hidden=[])
    assert not _now(hub, draft, c)["hidden"]

    # ---- the grid, its filter, what changed
    marked = {i["id"]: i for i in _items(hub, draft)}
    assert marked[b]["hidden"] == [[2, 0.5, 0.5, 0.2, 0.2]] and marked[b]["change"]["hidden"] == 1
    assert [i["id"] for i in _items(hub, draft, hidden="yes")] == [a, b] and len(_items(hub, draft, hidden="no")) == 6
    assert hub.get(f"/api/releases/{draft}/items", params={"hidden": "maybe"}).status_code == 400
    changes = hub.get(f"/api/releases/{draft}/changes").json()
    assert changes["hidden"] == {"added": 3, "removed": 0, "images": 2} and changes["boxes"]["moved"] == 0
    assert [i["id"] for i in _items(hub, draft, edited=True, changed="hidden")] == [a, b]
    revert = hub.post(f"/api/releases/{draft}/items/{a}/revert").json()
    assert _now(hub, draft, a)["hidden"] == [] and revert["edited"] >= 1
    _save(hub, draft, a, hidden=[PLACE])

    # ---- a version of it, and versions made from that
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    v2 = hub.get(f"/api/releases/{draft}").json()
    assert v2["stats"]["hidden"] == {"items": 2, "places": 2} and v2["digest"] != base["digest"]
    compared = hub.get(f"/api/releases/{draft}/compare/{v1}")
    compared = compared if compared.status_code == 200 else hub.get(f"/api/releases/{draft}/compare", params={"other": v1})
    assert compared.json()["hidden"] == {"added": 2, "removed": 0, "images": 2}
    assert (compared.json()["release"]["hidden"], compared.json()["other"]["hidden"]) == (2, 0)

    def made(**body) -> str:
        resp = hub.post("/api/releases", json={"sources": [draft], **body})
        assert resp.status_code == 200, resp.text
        return resp.json()["release_id"]

    merged = made(version="합침", dataset="다른", sources=[draft, v1])  # the first version's labels win
    assert len(_items(hub, merged, hidden="yes")) == 2
    assert len(_items(hub, made(version="뺀 것", dataset="다른", filter={"hidden": "yes"}, exclude=True))) == 6
    dropped = made(version="개 뺌", dataset="다른", classes={"2": ""})  # dog goes: its place stays, of no class
    assert _now(hub, dropped, b)["hidden"] == [[-1, 0.5, 0.5, 0.2, 0.2]] and _now(hub, dropped, a)["hidden"] == [PLACE]
    renamed = made(version="차로", dataset="다른", classes={"2": "car"})
    assert _now(hub, renamed, b)["hidden"] == [[1, 0.5, 0.5, 0.2, 0.2]]

    # ---- moved to another project, with images another dataset holds too: copies take the places along
    target = hub.post("/api/projects", json={"name": "새 집"}).json()["id"]
    dataset = hub.get(f"/api/releases/{draft}").json()["dataset"]["id"]
    digest = v2["digest"]
    hub.post(f"/api/datasets/{dataset}/move", json={"project_id": target}).raise_for_status()
    assert hub.get(f"/api/releases/{draft}").json()["digest"] == digest
    assert sorted(i["hidden"][0][0] for i in _items(hub, draft, hidden="yes")) == [-1, 2]
    assert _sources(hub, tmp_path) == before


def test_trainings_evaluations_and_downloads_paint_and_old_servers_are_refused(hub, release, tmp_path, settings):  # noqa: F811
    from badamoa.hub.db import Database
    from badamoa.hub.models import Node

    before = _sources(hub, tmp_path)
    items = _items(hub, release["id"])
    for item in items[:3] + items[-1:]:
        draft = _save(hub, release["id"], item["id"], hidden=[PLACE])["release_id"]
        release["id"] = draft
    _save(hub, draft, items[4]["id"], boxes=[], hidden=[[-1, 0.5, 0.5, 0.9, 0.9]])  # more than half
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    asked = hub.post("/api/runs/check", json={"release_id": draft, "template": "dummy", "gpus": 0}).json()
    assert asked["problems"] == [] and any("5장은 애매한 곳을 회색으로 칠해" in n for n in asked["notes"]), asked

    run, job = _train(hub, {"id": draft})
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    done = hub.get(f"/api/runs/{run['id']}").json()
    assert done["export"]["painted"] == 4 and done["export"]["excluded"]["over_half"] == 1
    assert "회색으로 칠한 이미지 4장" in _logs(hub, job["id"]) and "절반 넘게 가려야 함 1장" in _logs(hub, job["id"])
    kept = [p for p in (hub.node_home / "cache" / "painted").rglob("*") if p.is_file()]
    assert len(kept) == 4 and _sources(hub, tmp_path) == before

    # ---- an evaluation reads the same copies
    model = done["model"]["id"]
    op = hub.post(f"/api/models/{model}/eval", json={"release_id": draft, "split": "val", "gpus": 0}).json()
    job = _wait(hub, op["job_id"])
    assert job["status"] == "succeeded" and "회색으로 칠한 이미지" in _logs(hub, op["job_id"]), _logs(hub, op["job_id"])
    assert sorted(kept) == sorted(p for p in (hub.node_home / "cache" / "painted").rglob("*") if p.is_file())

    # ---- a download, painted unless asked otherwise
    base = str(hub.base_url).rstrip("/")
    for paints, painted, covered in ((None, 4, 0), (False, 0, 5)):
        body = {"format": "yolo", **({} if paints is None else {"paint": paints})}
        job = _wait(hub, hub.post(f"/api/releases/{draft}/exports", json=body).json()["id"])
        assert job["status"] == "succeeded", _logs(hub, job["id"])
        listed = hub.get(f"/api/releases/{draft}/exports").json()[0]
        assert (listed["painted"], listed["covered"], listed["paint"]) == (painted, covered, paints is None)
        bundle = zipfile.ZipFile(io.BytesIO(httpx.get(base + listed["download_url"]).content))
        assert ("hidden.json" in bundle.namelist()) == (paints is False)

    # ---- a server that does not know how: told so before anything starts, and turned away if it asks all the same
    with Database(settings.database_url).session() as db:
        node = db.get(Node, hub.node_id)
        found = catalog.get_release(db, draft)
        assert training.cannot_hide(found, node) == ""
        old = Node(name="old-server", agent_version="0.123.0", roles=["compute"])
        why = training.cannot_hide(found, old)
        assert "5장" in why and "0.124.0 이상으로 업데이트" in why
        first = db.query(catalog.Release).filter_by(version="v1").one()
        assert training.cannot_hide(first, old) == ""  # nothing to hide there: as before
        with pytest.raises(Exception, match="칠할 줄 모릅니다"):
            training.require_painting(db, found, False)
        training.require_painting(db, found, True)
        training.require_painting(db, first, False)


def test_images_received_from_another_server_are_painted_too(two_nodes, tmp_path):  # noqa: F811
    client = two_nodes
    data, worker = client.data.config.node_id, client.train.config.node_id
    project = client.post("/api/projects", json={"name": "받아서 칠하기"}).json()
    body = {"node_id": data, "path": str(make_yolo(tmp_path / "ds")), "dataset": "street", "version": "v1"}
    job = _wait(client, client.post(f"/api/projects/{project['id']}/imports", json=body).json()["id"])
    v1 = job["result"]["release_id"]
    draft = _save(client, v1, _items(client, v1)[0]["id"], hidden=[PLACE])["release_id"]
    client.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    before = _sources(client, tmp_path)
    run = client.post("/api/runs", json={"release_id": draft, "template": "dummy", "gpus": 0, "nodes": [worker]}).json()
    assert _wait(client, run["job_id"])["status"] == "succeeded", _logs(client, run["job_id"])
    assert client.get(f"/api/runs/{run['id']}").json()["export"]["painted"] == 1
    received = {p.stem: _sha(p) for p in (client.train.home / "cache" / "images").rglob("*.jpg")}
    assert len(received) == 8 and all(name == sha for name, sha in received.items())  # each still what its name says
    assert _sources(client, tmp_path) == before
    # the copy the server received goes, and the painted one made of it
    assert client.delete(f"/api/releases/{draft}/copies/{worker}").status_code == 200
    for job in client.get("/api/jobs?limit=5").json():
        _wait(client, job["id"])
    assert not [p for p in (client.train.home / "cache").rglob("*.jpg")]


def test_agents_see_hidden_places_and_do_not_lose_them(hub, release):  # noqa: F811
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(name, **arguments):
        res = _rpc(hub, "tools/call", {"name": name, "arguments": arguments}, token).json()["result"]
        assert not res.get("isError"), res
        return res["structuredContent"]

    item = _items(hub, release["id"])[0]["id"]
    saved = call("fix_labels", release_id=release["id"], item_id=item, boxes=[[0, 0.2, 0.2, 0.1, 0.1]], hidden=[PLACE])
    assert saved["hidden_count"] == 1
    draft = saved["release_id"]
    saved = call("fix_labels", release_id=draft, item_id=item, boxes=[[1, 0.2, 0.2, 0.1, 0.1]])  # says nothing of them
    assert saved["hidden_count"] == 1
    detail = call("get_release_item", release_id=draft, item_id=item)
    assert next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])["hidden"] == [PLACE]
    listed = call("list_release_items", release_id=draft, hidden="yes")
    assert [(i["id"], i["hidden"]) for i in listed["items"]] == [(item, [PLACE])]
    assert call("fix_labels", release_id=draft, item_id=item, boxes=[], hidden=[])["hidden_count"] == 0
