"""``image_info.csv``: cameras, sites, times and where labels came from, one row an image. With a folder, back out with a
download, and onto a version registered before."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
from pathlib import Path

import pytest
from sample_data import CLASSES, make_yolo
from test_hidden_list import _download, _import
from test_training import ALL, SPACE, _items, _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.core import image_info
from badamoa.hub import training
from badamoa.node import exporter, importer


def _write(folder: Path, *rows: str, head: str = "file,camera,site,taken_at,label_source") -> Path:
    (folder / image_info.CSV).write_text("\n".join([head, *rows]) + "\n", encoding="utf-8")
    return folder


def _infos(hub, release_id: str) -> dict[str, tuple]:  # noqa: F811
    text = hub.get(f"/api/releases/{release_id}/items/list").content.decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(text))
    return {Path(r["path"]).name: (r["camera"], r["site"], r["taken_at"], r["label_source"]) for r in rows}


# ---- the list itself -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("2026-05-01 13:20:05", "2026-05-01T13:20:05"),
        ("2026:05:01 13:20:05", "2026-05-01T13:20:05"),  # a camera's own
        ("2026.5.1 13:20", "2026-05-01T13:20:00"),
        ("2026/5/1", "2026-05-01T00:00:00"),
        ("2026-05-01T13:20:05.123+09:00", "2026-05-01T13:20:05"),  # the clock where it was taken
        ("2026-05-01 오후 1:20", "2026-05-01T13:20:00"),
        ("2026-05-01 12:05 AM", "2026-05-01T00:05:00"),
    ],
)
def test_times_as_people_write_them(text, said):
    assert image_info.moment(text).isoformat() == said


@pytest.mark.parametrize("text", ["어제", "2026-13-01", "13:20", "2026-05-01 25:00", "2026-05-01 오후 13:20", "46143.5"])
def test_what_is_no_time(text):
    with pytest.raises(ValueError):
        image_info.moment(text)


def test_a_spreadsheets_list_is_read_however_it_was_saved():
    rows = "파일;카메라;사이트;찍은 때;메모\na.jpg;정문;북쪽;2026-05-01 13:20;x\nb.jpg;-;;;\n"
    for data in (rows.encode("cp949"), rows.encode("utf-8-sig"), rows.replace(";", "\t").replace("\n", "\r\n").encode()):
        listed = image_info.parse(data)
        assert [(r.file, r.info) for r in listed.rows] == [
            ("a.jpg", {"camera": "정문", "site": "북쪽", "taken_at": "2026-05-01T13:20:00"}),
            ("b.jpg", {"camera": ""}),  # said to have none; the empty cells say nothing
        ]
        assert listed.unknown == ["메모"] and not listed.bad
    listed = image_info.parse(json.dumps({"images": {"a.jpg": {"camera": 3, "site": None, "x": 1}, "b.jpg": 7}}).encode())
    assert listed.rows[0].info == {"camera": "3", "site": ""} and listed.unknown == ["x"] and listed.bad == 1


def test_what_cannot_be_read_says_why():
    for data, why in (
        (b"", "비어"), (b"camera,site\nx,y\n", "file 열이 없습니다"), (b"file,note\na.jpg,x\n", "정보의 열이 없습니다"),
        (b"{half", "JSON"), (b'{"images": []}', "형식"), (b"file,camera\na.jpg,\n", "적힌 것이 없습니다"),
        (b"\xff\xfe\x00\xff", "글자를 읽을 수"),
    ):  # fmt: skip
        with pytest.raises(image_info.BadList, match=why):
            image_info.parse(data)


# ---- with a folder ---------------------------------------------------------------------------------------------


def test_rows_find_their_images_and_the_rest_is_told(tmp_path):
    root = make_yolo(tmp_path / "ds")
    shutil.copy(root / "images/val/val_0000.jpg", root / "images/val/train_0000.jpg")
    _write(
        root, "images/train/train_0001.jpg,c1,s1,2026-05-01 10:00,손", "val_0001.jpg,c2,,,", "train_0000.jpg,c3,,,",
        "no.jpg,c4,,,", "images\\train\\train_0002.jpg,c5,,언젠가,", "val_0001.jpg,c6,,,", ",c7,,,",
    )  # fmt: skip
    found = importer.scan(root)
    said = importer.inform(found, root)
    assert {e.path.name: e.info.get("camera") for e in found.entries if e.info} == {
        "train_0001.jpg": "c1", "val_0001.jpg": "c6", "train_0002.jpg": "c5",
    }  # fmt: skip
    assert (said["images"], said["unmatched"], said["several"], said["twice"], said["bad"]) == (3, 1, 1, 1, 2)
    words = " ".join(image_info.in_words(said))
    assert "예: no.jpg" in words and "예: train_0000.jpg" in words and "언젠가" in words
    assert image_info.survey(root)["fields"] == ["camera", "site", "taken_at", "label_source"]


def test_an_image_listed_twice_is_not_also_missing(tmp_path):
    root = _write(make_yolo(tmp_path / "ds"), "images/train/train_0001.jpg,c1,,,", "train_0001.jpg,c2,,,")
    found = importer.scan(root)
    said = importer.inform(found, root)
    assert (said["images"], said["twice"]) == (1, 1) and "unmatched" not in said
    assert {e.info["camera"] for e in found.entries if e.info} == {"c1"}


def test_a_list_goes_in_with_a_folder_and_comes_back_with_a_download(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "p"}).json()["id"]
    root = _write(
        make_yolo(tmp_path / "ds"), "images/train/train_0000.jpg,정문,북쪽,2026-05-01 13:20:00,검수함",
        "train_0001.jpg,후문,북쪽,,", "gone.jpg,x,y,,",
    )  # fmt: skip
    job = _import(hub, project, root, "street", "v1")
    said = job["result"]["info"]
    assert said["images"] == 2 and said["unmatched"] == 1
    first = job["result"]["release_id"]
    infos = _infos(hub, first)
    assert infos["train_0000.jpg"] == ("정문", "북쪽", "2026-05-01 13:20:00", "검수함")
    assert infos["train_0001.jpg"][:3] == ("후문", "북쪽", "") and infos["val_0000.jpg"][:3] == ("", "", "")
    stats = hub.get(f"/api/releases/{first}").json()["stats"]
    assert stats["cameras"] == ["정문", "후문"] and stats["sites"] == ["북쪽"] and stats["label_sources"] == {"검수함": 1}
    assert stats["info_list"]["images"] == 2

    # out and in again, into another project: the same
    out = _download(hub, first, tmp_path / "out", "yolo")
    with (out / image_info.CSV).open(encoding="utf-8-sig") as f:
        rows = {Path(r["file"]).name: r for r in csv.DictReader(f)}
    assert len(rows) == 2 and {r["camera"] for r in rows.values()} == {"정문", "후문"}
    other = hub.post("/api/projects", json={"name": "q"}).json()["id"]
    back = _import(hub, other, out, "street", "v1")["result"]["release_id"]
    known = lambda infos: sorted(v for v in infos.values() if v[0])  # noqa: E731
    assert known(_infos(hub, back)) == known(infos)
    assert hub.get(f"/api/releases/{back}").json()["stats"]["cameras"] == ["정문", "후문"]

    # a list that cannot be read stops the import before anything is registered
    (root / image_info.CSV).write_text("camera\nx\n")
    job = _import(hub, project, root, "street", "v2", ok=False)
    said = _logs(hub, job["id"])
    assert "image_info.csv" in said and "file 열" in said and "빼고 가져오기" in said
    # a folder nobody may change: without it
    job = _import(hub, project, root, "street", "v2", skip_info=True)
    stats = hub.get(f"/api/releases/{job['result']['release_id']}").json()["stats"]
    assert "info_list" not in stats and stats["cameras"] == ["정문", "후문"]  # the images are known from before


# ---- onto a version registered before --------------------------------------------------------------------------


def _put(hub, release_id: str, text: str | bytes, dry_run: bool = False):  # noqa: F811
    data = text.encode() if isinstance(text, str) else text
    return hub.post(f"/api/releases/{release_id}/info", params={"dry_run": dry_run}, content=data)


def test_a_list_goes_onto_a_version_there_already(hub, release, tmp_path):  # noqa: F811
    rid = release["id"]
    text = "file,camera,site,taken_at,label_source\n" + "".join(
        f"{split}_{i:04d}.jpg,cam-{i % 2},north,2026-05-0{i + 1},hand\n" for split in ("train", "val") for i in range(2)
    )
    seen = _put(hub, rid, text + "none.jpg,x,,,\n", dry_run=True).json()
    assert seen["images"] == seen["changed"] == 4 and seen["unmatched"] == 1 and "none.jpg" in seen["words"][0]
    assert seen["fields"] == {"camera": 4, "site": 4, "taken_at": 4, "label_source": 4}
    assert _infos(hub, rid)["train_0000.jpg"][0] == ""  # only told so far
    digest = hub.get(f"/api/releases/{rid}").json()["digest"]
    assert _put(hub, rid, text).json()["changed"] == 4
    assert _infos(hub, rid)["train_0001.jpg"] == ("cam-1", "north", "2026-05-02 00:00:00", "hand")
    now = hub.get(f"/api/releases/{rid}").json()
    assert now["stats"]["cameras"] == ["cam-0", "cam-1"] and now["stats"]["label_sources"] == {"hand": 4}
    assert now["digest"] == digest  # images and labels are what they were
    assert _put(hub, rid, text).json()["changed"] == 0  # once more: nothing new

    # the version's own list, taken down, filled in and put back (by hash and number, whatever its path says)
    rows = list(csv.DictReader(io.StringIO(hub.get(f"/api/releases/{rid}/items/list").content.decode("utf-8-sig"))))
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]))
    writer.writeheader()
    writer.writerows([{**r, "path": "elsewhere/" + r["path"], "site": "south"} for r in rows])
    said = _put(hub, rid, out.getvalue()).json()
    assert said["images"] == said["changed"] == 8 and "unmatched" not in said and "unknown" not in said
    assert {v[1] for v in _infos(hub, rid).values()} == {"south"}
    assert _put(hub, rid, "file,site\nval_0000.jpg,-\n").json()["changed"] == 1 and _infos(hub, rid)["val_0000.jpg"][1] == ""

    # another version with the same images knows it too, and says so
    body = {"sources": [rid], "version": "v2"}
    v2 = hub.post("/api/releases", json=body).json()["release_id"]
    _put(hub, rid, "file,camera\ntrain_0000.jpg,moved\n")
    assert "moved" in hub.get(f"/api/releases/{v2}").json()["stats"]["cameras"]

    # an image named three ways: once each for people, none of them "no such image"
    sha = rows[0]["sha256"]
    name = Path(rows[0]["path"]).name
    said = _put(hub, rid, f"file,sha256,site\n{name},,a\n{rows[0]['path']},,b\n,{sha},c\n{name},,d\n", dry_run=True).json()
    assert said["images"] == 1 and said["twice"] == 3 and "unmatched" not in said, said

    bad = _put(hub, rid, "camera\nx\n")
    assert bad.status_code == 400 and "file 열" in bad.json()["detail"]
    assert _put(hub, "nope", text).status_code == 404

    # several cameras at once
    listed = hub.get(f"/api/releases/{rid}/items", params={"camera": ["cam-1", "moved"]}).json()
    assert listed["total"] == 3
    counts = {c["name"]: c["images"] for c in hub.get(f"/api/releases/{rid}/cameras").json()}
    assert counts == {"": 4, "cam-0": 1, "cam-1": 2, "moved": 1}


# ---- linked folders, one split, a version of test only -----------------------------------------------------------


@pytest.mark.parametrize("yaml", [True, False])
def test_labels_are_the_imported_folders_when_its_images_are_a_link(tmp_path, yaml):
    real = make_yolo(tmp_path / "real")
    mine = tmp_path / "mine"
    (mine / "images").mkdir(parents=True)
    try:
        for split in ("train", "val"):
            os.symlink(real / "images" / split, mine / "images" / split, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("links cannot be made here")
    if yaml:
        shutil.copy(real / "data.yaml", mine / "data.yaml")
        where = {e.path.name: e.boxes for e in importer.scan(mine).entries}
        assert len(where) == 8 and len([b for b in where.values() if b]) == 6  # none here: those where the link leads
    for split in ("train", "val"):
        (mine / "labels" / split).mkdir(parents=True)
        for image in (real / "images" / split).iterdir():
            (mine / "labels" / split / f"{image.stem}.txt").write_text("2 0.5 0.5 0.25 0.25\n")
    found = importer.scan(mine)
    assert len(found.entries) == 8 and all(e.boxes == [[2, 0.5, 0.5, 0.25, 0.25]] for e in found.entries)


def test_a_version_of_test_images_only_is_told_before_a_training_starts(hub, release):  # noqa: F811
    made = hub.post("/api/releases", json={"sources": [release["id"]], "version": "held", "split": {"test": 1}})
    assert made.status_code == 200, made.text
    held = made.json()["release_id"]
    resp = hub.post("/api/runs", json={"release_id": held, "template": "dummy", "params": {}, "gpus": 0})
    assert resp.status_code == 400 and "train에 라벨된 이미지가 없어" in resp.json()["detail"]


def test_an_evaluation_of_one_split_lays_out_only_that(hub, release, monkeypatch, tmp_path):  # noqa: F811
    run, _ = _train(hub, release)
    model = hub.get(f"/api/runs/{run['id']}").json()["model"]["id"]
    sent: list[str] = []
    ask = training.release_manifest

    def heard(*args, **kw):
        page = ask(*args, **kw)
        sent.extend(item["split"] for item in page["items"])
        return page

    monkeypatch.setattr(training, "release_manifest", heard)
    asked = hub.post(f"/api/models/{model}/eval", json={"release_id": release["id"], "split": "val", "gpus": 0}).json()
    job = _wait(hub, asked["job_id"])
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    assert sent == ["val", "val"]  # the six of train are neither laid out nor painted


@pytest.mark.parametrize("split", ["val", "test"])
def test_data_of_one_split_is_whole_for_code_that_wants_train_and_val(tmp_path, split):
    options = exporter.ExportOptions(val_fraction=0, keep_splits=True)
    items, locations = _items(tmp_path, [("a", split, "labelled", [[1, 0.5, 0.5, 0.2, 0.2]], ALL)])
    exporter.build(items, SPACE, locations, tmp_path / "det", options)
    config = importer.parse_yolo_yaml((tmp_path / "det" / "data.yaml").read_text())
    assert (tmp_path / "det" / config["train"]).is_dir() and (tmp_path / "det" / config["val"]).is_dir()
    exporter.build_imagefolder(items, SPACE, locations, tmp_path / "cls", options)
    for folder in ("train", split):
        assert len(list((tmp_path / "cls" / folder).iterdir())) == len(CLASSES)
