"""An import says what it could not read, and never calls an image background because its labels made no sense."""

from __future__ import annotations

import csv
import io
import json

import pytest
from PIL import Image
from sample_data import CLASSES, make_imagefolder, make_yolo
from test_catalog import _import, _start_import, _wait_import, hub  # noqa: F401  (the fixture)
from test_import_pause import _claim, _item, _node

from badamoa.core import import_notes
from badamoa.node import importer


def _files(found):
    return [tuple(row) for page in found.notes.pages() for row in page]


def _states(found):
    return {e.path.stem: (e.state, len(e.boxes), e.label_file) for e in found.entries}


def _strange(root):
    """A YOLO folder with every kind of label file nobody can read, beside good ones."""
    make_yolo(root)  # train_0001: an empty label file, train_0002: none
    labels = root / "labels" / "train"
    (labels / "train_0000.txt").write_text("person 0.5 0.5 0.2 0.2\ncar 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    (labels / "train_0003.txt").write_text("0,0.5,0.5,0.2,0.2\n", encoding="utf-8")
    (labels / "train_0004.txt").write_text("0 0.5 0.5 0.2 0.2\ndog 0.3 0.3 0.1 0.1\n1 0.4\n", encoding="utf-8")
    (labels / "train_0005.txt").write_text("6 0.5 0.5 0.2 0.2\n6 0.2 0.2 0.1 0.1\n1 0.7 0.7 0.1 0.1\n", encoding="utf-8")
    return root


# ---- the readers ------------------------------------------------------------------------------


def test_yolo_labels_nobody_can_read_are_not_background(tmp_path):
    found = importer.scan(_strange(tmp_path / "ds"))
    states = _states(found)
    assert states["train_0000"] == ("unlabelled", 0, "unread") and states["train_0003"] == ("unlabelled", 0, "unread")
    assert states["train_0004"] == ("labelled", 1, "")  # the line that can be read stays
    assert states["train_0001"] == ("background", 0, "") and states["train_0002"] == ("background", 0, "none")
    assert found.classes == [*CLASSES, "class_3", "class_4", "class_5", "class_6"]

    told = found.notes.summary()
    assert (told["unread"], told["lines"], told["bad"], told["none"], told["none_as"]) == (2, 1, 2, 1, "background")
    assert told["numbers"] == [[6, 2]] and told["made"] == {"names": ["class_3", "class_6"], "count": 4}
    listed = {file: (kind, detail) for kind, file, detail in _files(found)}
    assert listed["labels/train/train_0000.txt"][0] == "unread" and "person 0.5" in listed["labels/train/train_0000.txt"][1]
    assert "쉼표" in listed["labels/train/train_0003.txt"][1] and listed["labels/train/train_0004.txt"][0] == "lines"
    assert listed["labels/train/train_0005.txt"] == ("class", "6번 2개")
    words = " ".join(line["text"] for line in import_notes.lines(told))
    assert "라벨을 읽지 못한 이미지 2장" in words and "6번(라벨 2개)" in words and "class_3 ~ class_6" in words

    # an image to label by the rule asked for; the unreadable ones are that by any rule
    background = _states(importer.scan(tmp_path / "ds", unlabelled="background"))
    assert background["train_0000"][0] == "unlabelled" and background["train_0002"][0] == "background"
    assert _states(importer.scan(tmp_path / "ds", unlabelled="unlabelled"))["train_0002"][0] == "unlabelled"


@pytest.mark.parametrize(
    ("text", "state", "boxes"),
    [
        ("\ufeff0 0.5 0.5 0.2 0.2\n", "labelled", 1),  # Notepad's mark at the start is no part of the class
        ("\n  \n", "background", 0),
        ("0 320 240 50 60\n", "unlabelled", 0),  # pixels
        ("0 1.02 0.5 0.2 0.2\n", "labelled", 1),  # an object cut off at the edge
        ("0.51 0.5 0.2 0.2 0.9\n", "unlabelled", 0),  # no class
        ("-1 0.5 0.5 0.2 0.2\n", "unlabelled", 0),
        ("99999999 0.5 0.5 0.2 0.2\n", "unlabelled", 0),  # no list of a hundred million classes
        ("0 nan 0.5 0.2 0.2\n", "unlabelled", 0),
        ("inf 0.5 0.5 0.2 0.2\n", "unlabelled", 0),
        ("0 0.1 0.1 0.4 0.1 0.4 0.4\n", "labelled", 1),  # an outline
        ("0 10 10 400 10 400 400\n", "unlabelled", 0),  # one in pixels
    ],
)
def test_one_label_file(tmp_path, text, state, boxes):
    (tmp_path / "a.txt").write_text(text, encoding="utf-8")
    label = importer._read_yolo_label(tmp_path / "a.txt")
    assert (label.state, len(label.boxes)) == (state, boxes) and bool(label.why) == (state == "unlabelled")


def test_classes_named_by_number_keep_their_numbers(tmp_path):
    root = make_yolo(tmp_path / "ds")
    text = (root / "data.yaml").read_text(encoding="utf-8")
    (root / "data.yaml").write_text(text.replace("  0: person\n", ""), encoding="utf-8")
    found = importer.scan(root)
    assert found.classes == ["class_0", "car", "dog"]  # not car taken for the first and dog for the second


def test_train_and_val_in_one_folder_count_once(tmp_path):
    root = make_yolo(tmp_path / "ds")
    (root / "data.yaml").write_text(f"train: images\nval: images\nnames: [{', '.join(CLASSES)}]\n", encoding="utf-8")
    (root / "images" / "val" / "val_0000.jpg").write_bytes(b"no picture")
    found = importer.scan(root)
    assert len(found.entries) == 8 and {e.split for e in found.entries} == {"train"}
    assert found.notes.said["same"] == [{"splits": ["train", "val"], "into": "train", "folder": "images"}]
    items, broken = zip(*importer.chunks(found, root), strict=True)
    assert sum(map(len, items)) == 7
    assert [tuple(b) for part in broken for b in part] == [("images/val/val_0000.jpg", "이미지로 읽을 수 없음")]

    # one inside the other: its images are its own only. And a folder that is not there
    text = "train: images\nval: images/val\ntest: images/test\nnames: [a, b, c]\n"
    (root / "data.yaml").write_text(text, encoding="utf-8")
    found = importer.scan(root)
    assert sorted(e.split for e in found.entries) == ["train"] * 6 + ["val"] * 2
    said = found.notes.said
    assert said["inside"] == [{"split": "val", "of": "train"}] and said["gone"] == [["test", "images/test"]]


def test_coco_labels_nobody_can_read(tmp_path):
    root = tmp_path / "coco"
    (root / "annotations").mkdir(parents=True)
    for n in range(5):
        Image.new("RGB", (100, 50), (40 * n, 90, 60)).save(root / f"{n}.jpg")
    images = [{"id": n, "file_name": f"{n}.jpg", "width": 100, "height": 50} for n in range(6)]
    images[4] |= {"width": 0}
    labels = [
        {"image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 20]},
        {"image_id": 0, "category_id": 7, "bbox": [10, 10, 20, 20]},  # beside one that is right
        {"image_id": 1, "category_id": 7, "bbox": [10, 10, 20, 20]},  # nothing but a class that is not there
        {"image_id": 2, "category_id": 1, "bbox": ["x", 10, 20, 20]},
        {"image_id": 4, "category_id": 1, "bbox": [10, 10, 20, 20]},  # of an image without a size
        {"image_id": 99, "category_id": 1, "bbox": [10, 10, 20, 20]},
    ]
    data = {"images": images, "annotations": labels, "categories": [{"id": 1, "name": "cat"}]}
    (root / "annotations" / "instances_train.json").write_text(json.dumps(data), encoding="utf-8")
    captions = {"images": images[:4], "annotations": [{"image_id": 0, "caption": "a cat"}]}  # another list of the same
    (root / "annotations" / "captions_train.json").write_text(json.dumps(captions), encoding="utf-8")
    (root / "annotations" / "instances_val.json").write_text('{"images": [', encoding="utf-8")
    found = importer.scan(root)
    assert {k: v[0] for k, v in _states(found).items()} == {
        "0": "labelled", "1": "unlabelled", "2": "unlabelled", "3": "background", "4": "unlabelled",
    }  # fmt: skip
    told = found.notes.summary()
    assert (told["unread"], told["class"], told["missing"], told["list"]) == (3, 2, 1, 3)
    assert told["numbers"] == [[7, 2]] and "made" not in told and found.classes == ["cat"]
    assert ("missing", "5.jpg") in {(kind, file) for kind, file, _ in _files(found)}


def test_labels_in_a_form_that_is_not_read(tmp_path):
    voc = tmp_path / "voc"
    (voc / "JPEGImages").mkdir(parents=True)
    (voc / "Annotations").mkdir()
    for n in range(3):
        Image.new("RGB", (40, 30), (80 * n, 0, 0)).save(voc / "JPEGImages" / f"{n}.jpg")
        (voc / "Annotations" / f"{n}.xml").write_text("<annotation/>", encoding="utf-8")
    found = importer.scan(voc)  # its folder of images is no class
    assert (found.format, {e.state for e in found.entries}) == ("yolo", {"unlabelled"})
    assert found.notes.summary()["other"] == {".xml": 3} and "COCO" in import_notes.lines(found.notes.summary())[0]["text"]


def test_images_outside_the_class_folders(tmp_path):
    root = make_imagefolder(tmp_path / "cls")
    Image.new("RGB", (20, 20)).save(root / "train" / "lost.jpg")
    found = importer.scan(root)
    assert found.format == "imagefolder" and len(found.entries) == 18
    assert _files(found) == [("outside", "train/lost.jpg", "")]


# ---- the whole way ----------------------------------------------------------------------------------


def test_what_came_in_is_said_and_no_label_is_not_background(hub, tmp_path):  # noqa: F811
    root = _strange(tmp_path / "ds")
    (root / "images" / "val" / "val_0001.jpg").write_bytes(b"no picture")
    project = hub.post("/api/projects", json={"name": "가져온 것"}).json()["id"]
    job = _start_import(hub, project, root, "v1")
    v1 = _wait_import(hub, job)

    # ---- the job's answer, the list of imports and the version say the same
    said = hub.get(f"/api/releases/{v1}/came-in").json()
    assert said["states"] == {"labelled": 3, "background": 2, "unlabelled": 2} and said["splits"] == {"train": 6, "val": 1}
    assert said["no_label"] == {"background": 1} and said["files"] == 5
    assert [line["kind"] for line in said["lines"]] == ["unread", "lines", "class", "broken"]
    assert said["lines"][3]["files"] == [["images/val/val_0001.jpg", "이미지로 읽을 수 없음"]]
    result = hub.get(f"/api/jobs/{job['id']}").json()["result"]
    assert result["came_in"] == {k: v for k, v in said.items() if k not in ("place", "imported")}
    listed = next(i for i in hub.get("/api/imports").json() if i["job_id"] == job["id"])
    assert listed["came_in"] == result["came_in"]

    # ---- the files, a page or all of them
    page = hub.get(f"/api/releases/{v1}/import-notes", params={"kind": "unread", "limit": 1}).json()
    assert page["total"] == 2 and page["files"][0]["file"] == "labels/train/train_0000.txt"
    assert hub.get(f"/api/releases/{v1}/import-notes", params={"kind": "nope"}).status_code == 400
    sheet = hub.get(f"/api/releases/{v1}/import-notes", params={"format": "csv"})
    rows = list(csv.DictReader(io.StringIO(sheet.content.decode("utf-8-sig"))))
    last = {"kind": "열 수 없는 이미지", "file": "images/val/val_0001.jpg", "detail": "이미지로 읽을 수 없음"}
    assert len(rows) == 5 and rows[-1] == last

    # ---- nothing uses the version yet: it changes in place, and back to exactly what it was
    before = hub.get(f"/api/releases/{v1}").json()
    assert said["place"]["where"] == "here"
    turned = hub.post(f"/api/releases/{v1}/no-label", json={"to": "unlabelled"}).json()
    assert turned == {"where": "here", "release_id": v1, "images": 1, "to": "unlabelled"}
    now = hub.get(f"/api/releases/{v1}").json()
    assert now["stats"]["states"] == {"labelled": 3, "background": 1, "unlabelled": 3} and now["digest"] != before["digest"]
    assert hub.get(f"/api/releases/{v1}/came-in").json()["turned"]["images"] == 1
    assert hub.post(f"/api/releases/{v1}/no-label", json={"to": "unlabelled"}).status_code == 400  # none left
    hub.post(f"/api/releases/{v1}/no-label", json={"to": "background"})
    again = hub.get(f"/api/releases/{v1}").json()
    assert (again["digest"], again["stats"]) == (before["digest"], before["stats"])

    # ---- once something rests on it, it does not change: the work in progress takes it
    made = hub.post("/api/label-sets", json={"release_id": v1, "name": "묶음", "filter": {"split": "val"}})
    assert made.status_code == 200
    place = hub.get(f"/api/releases/{v1}/came-in").json()["place"]
    assert (place["where"], place["users"], place["turned"]) == ("draft", ["라벨링 묶음 1개"], 0)
    turned = hub.post(f"/api/releases/{v1}/no-label", json={}).json()
    assert (turned["where"], turned["images"]) == ("draft", 1) and turned["release_id"] != v1
    assert hub.get(f"/api/releases/{v1}").json()["digest"] == before["digest"]
    assert hub.get(f"/api/releases/{turned['release_id']}").json()["stats"]["states"]["unlabelled"] == 3
    assert hub.get(f"/api/releases/{v1}/came-in").json()["place"]["turned"] == 1
    back = hub.post(f"/api/releases/{v1}/no-label", json={"to": "background"}).json()
    assert back["where"] == "draft" and hub.get(f"/api/releases/{v1}").json()["draft"]["edited"] == 0
    hub.post(f"/api/releases/{v1}/no-label", json={})
    v2 = hub.post(f"/api/releases/{turned['release_id']}/confirm", json={"version": "v2"}).json()["release_id"]
    assert hub.get(f"/api/releases/{v2}").json()["stats"]["states"] == {"labelled": 3, "background": 1, "unlabelled": 3}
    refused = hub.post(f"/api/releases/{v1}/no-label", json={})  # an older version is not where labels are fixed
    assert refused.status_code == 409 and "v2" in refused.json()["detail"]
    assert hub.get(f"/api/releases/{v1}").json()["digest"] == before["digest"]


def test_a_new_version_does_not_carry_on_a_background_nobody_said(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "이어받기"}).json()["id"]
    v1 = _import(hub, project, root, "v1")
    assert hub.get(f"/api/releases/{v1}").json()["stats"]["states"]["background"] == 2
    (root / "labels" / "train" / "train_0001.txt").write_text("person 0.5 0.5 0.1 0.1\n", encoding="utf-8")  # was empty
    (root / "labels" / "train" / "train_0000.txt").write_text("person 0.5 0.5 0.1 0.1\n", encoding="utf-8")  # had labels
    v2 = _import(hub, project, root, "v2", unlabelled="unlabelled")
    said = hub.get(f"/api/releases/{v2}/came-in").json()
    # the one without a label file and the one that was empty are to be labelled; the labels of v1 go on
    assert said["states"] == {"labelled": 6, "background": 0, "unlabelled": 2} and said["no_label"] == {"unlabelled": 1}
    assert [line["kind"] for line in said["lines"]] == ["unread", "carried"]
    assert "앞 버전의 라벨을 이어받은 1장 빼고" in said["lines"][0]["text"]


def test_an_older_node_and_a_resumed_import(client, admin):
    node_id, node = _node(client, admin)
    project = client.post("/api/projects", json={"name": "등록"}, headers=admin).json()["id"]

    def start(dataset):
        body = {"node_id": node_id, "path": f"/data/{dataset}", "dataset": dataset, "version": "v1"}
        client.post(f"/api/projects/{project}/imports", json=body, headers=admin)
        job = _claim(client, node)
        return job, f"/api/agent/jobs/{job}/import"

    # ---- a node that does not know of any of this: everything as before, and the version says it was not told
    job, base = start("old")
    begun = client.post(base + "/begin", json={"classes": ["car"], "total": 2, "format": "yolo"}, headers=node).json()
    assert "notes" not in begun
    client.post(base + "/items", json={"items": [_item(1)], "skipped": 1}, headers=node)
    done = client.post(base + "/finish", json={}, headers=node).json()
    assert [line["kind"] for line in done["came_in"]["lines"]] == ["broken", "not_told"] and done["items"] == 1
    client.post(f"/api/agent/jobs/{job}/complete", json={"status": "succeeded", "result": done}, headers=node)

    # ---- paused after a broken picture was met: gone on with, its node tells of everything again, counted once
    job, base = start("new")
    begin = {"classes": ["car"], "total": 3, "format": "yolo", "told": {"unread": 1}}
    begun = client.post(base + "/begin", json=begin, headers=node).json()
    assert begun["notes"] is True
    unread = [["unread", "labels/9.txt", "1번째 줄"], ["what", "is", "this"]]
    assert client.post(base + "/notes", json={"rows": unread}, headers=node).status_code == 200
    broken = {"skipped": 1, "broken": [["images/bad.jpg", "빈 파일"]]}
    client.post(base + "/items", json={"items": [_item(1)], **broken}, headers=node)
    client.post(f"/api/imports/{job}/pause", headers=admin)
    client.post(f"/api/agent/jobs/{job}/complete", json={"status": "canceled", "result": {}}, headers=node)
    client.post(f"/api/imports/{job}/resume", headers=admin)
    base = f"/api/agent/jobs/{_claim(client, node)}/import"
    client.post(base + "/begin", json=begin, headers=node)
    client.post(base + "/notes", json={"rows": unread[:1]}, headers=node)
    client.post(base + "/items", json={"items": [_item(2)], **broken}, headers=node)
    said = client.post(base + "/finish", json={}, headers=node).json()["came_in"]
    assert said["files"] == 2
    texts = [line["text"] for line in said["lines"] if line["kind"] == "broken"]
    assert texts == ["열 수 없는 이미지 1개는 넣지 않았습니다."]
    listed = client.get(f"/api/releases/{begun['release_id']}/import-notes", headers=admin).json()
    assert [f["file"] for f in listed["files"]] == ["labels/9.txt", "images/bad.jpg"]


def test_many_files_told_of_stay_out_of_memory_and_of_one_row(tmp_path):
    notes = import_notes.Notes()
    for n in range(60_000):
        notes.add("unread", f"labels/train/{n:07d}.txt", "1번째 줄: 숫자가 아닌 값 — person 0.5 0.5 0.1 0.1")
        notes.number(n)
    assert notes._file._rolled  # on disk
    assert len(json.dumps(notes.summary())) < 10_000 and len(notes.numbers) == import_notes.MOST_NUMBERS
    pages = [len(page) for page in notes.pages()]
    assert sum(pages) == 60_000 and max(pages) == import_notes.PAGE
