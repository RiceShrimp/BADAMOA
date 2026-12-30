"""모델 박스가 더 맞는 라벨: a label whose sides are off the box several kinds of models draw alike; 한 번에 바꾸기."""

from __future__ import annotations

import json

import pytest
from sample_data import make_yolo
from sqlalchemy import select
from test_catalog import _import, hub  # noqa: F401  (the fixture)
from test_e2e import INIT, _rpc
from test_web_engine import node  # noqa: F401  (the fixture)

from badamoa.hub import checks, fit
from badamoa.hub.fit import HINT, LIKELY, SURE, Drawn, kind_of

W = H = 1000


def box(left, top, right, bottom, cls=0, w=W, h=H):
    return [cls, (left + right) / 2 / w, (top + bottom) / 2 / h, (right - left) / w, (bottom - top) / h]


def by(kind, *boxes, score=0.95, known=()):
    scores = score if isinstance(score, list) else [score] * len(boxes)
    return Drawn(list(boxes), scores, frozenset({kind} - {""} if isinstance(kind, str) else kind), set(known))


def judged(label, *drawn, others=(), hidden=None, size=(W, H), **rule):
    return [f for f in fit.judge([label, *others], list(drawn), hidden=hidden, size=size, **rule) if f.label == 0]


GOOD = box(300, 300, 500, 400)  # 200 wide, 100 high
CUT = box(320, 300, 500, 400)  # its left side cut off by a tenth of the width: they overlap 0.9


# ---- the rules, one by one ---------------------------------------------------------------------------------------


def test_one_side_off_is_enough_and_each_side_goes_by_its_own_length():
    (found,) = judged(CUT, by("a", GOOD), by("b", GOOD), by("c", GOOD))
    assert (found.level, found.off, found.spread, found.who, found.apart) == (SURE, 0.1, 0.0, 0b111, 0)
    assert found.box == GOOD[1:]
    # 6 % of the object: 12 px of its 200 across, 6 px of its 100 down
    three = [by(k, GOOD) for k in "abc"]
    off = lambda *sides: [f.off > checks.FIT_RULE["fit_off"] for f in judged(box(*sides), *three)] == [True]  # noqa: E731
    assert not off(312, 300, 500, 400) and off(313, 300, 500, 400)
    assert not off(300, 306, 500, 400) and off(300, 307, 500, 400)
    assert off(300, 300, 520, 400) and off(300, 300, 500, 410)  # too large is off as well
    assert judged(GOOD, *three) == []


def test_a_small_object_is_forgiven_three_pixels():
    small = by("a", box(100, 100, 120, 120))
    assert judged(box(103, 100, 120, 120), small) == []  # 3 px are 15 % of it
    assert judged(box(104, 100, 120, 120), small)[0].off == 0.2


def test_the_reference_is_the_middle_one_side_by_side():
    drawn = [by("a", box(296, 300, 500, 400)), by("b", box(300, 302, 504, 400)), by("c", box(301, 301, 501, 398))]
    (found,) = judged(box(340, 300, 500, 400), *drawn)
    left, top = found.box[0] - found.box[2] / 2, found.box[1] - found.box[3] / 2
    right, bottom = found.box[0] + found.box[2] / 2, found.box[1] + found.box[3] / 2
    assert [round(v * W) for v in (left, top, right, bottom)] == [300, 301, 501, 400]  # of no single model
    two = judged(box(340, 300, 500, 400), by("a", box(296, 300, 500, 400)), by("b", box(300, 300, 500, 400)))
    assert round((two[0].box[0] - two[0].box[2] / 2) * W) == 298  # of two: halfway


def test_opinions_agree_within_five_percent_of_the_object():
    label = box(340, 300, 500, 400)
    same = lambda shift: judged(label, *[by(k, box(300 + d, 300, 500, 400)) for k, d in zip("abc", (0, 0, shift))])  # noqa: B905, E731
    assert same(10)[0].level == SURE  # 10 of 200 px
    assert same(11)[0].level == LIKELY and same(11)[0].who == 0b011  # the third is out, two kinds still say the same
    # two that draw it differently say nothing, however sure both are
    assert judged(label, by("a", GOOD), by("b", box(330, 300, 500, 400))) == []
    # of four, two against two is no majority
    far = box(330, 300, 500, 400)
    assert judged(label, by("a", GOOD), by("b", GOOD), by("c", far), by("d", far)) == []
    # on a small object 2 px are the same side, though a tenth of it
    tiny = [by("a", box(100, 100, 120, 120)), by("b", box(104, 100, 120, 120))]  # each 2 px from the middle
    assert judged(box(108, 100, 120, 120), *tiny)[0].level == LIKELY


def test_how_sure_it_is_goes_by_kinds_not_by_number():
    level = lambda *drawn: [f.level for f in judged(CUT, *drawn)]  # noqa: E731
    assert level(by("a", GOOD), by("b", GOOD), by("c", GOOD)) == [SURE]
    assert level(by("a", GOOD), by("a", GOOD), by("a", GOOD), by("a", GOOD)) == [LIKELY]  # four of one kind are one voice
    assert level(by("a", GOOD), by("b", GOOD), by("a", GOOD)) == [LIKELY]
    # two kinds need not be sure, two of one kind both have to be, one alone as well
    assert level(by("a", GOOD, score=0.6), by("b", GOOD, score=0.55)) == [LIKELY]
    assert level(by("a", GOOD, score=0.95), by("a", GOOD, score=0.89)) == [HINT]
    assert level(by("a", GOOD, score=0.8), by("a", GOOD, score=0.8)) == []
    assert level(by("a", GOOD, score=0.9)) == [HINT] and level(by("a", GOOD, score=0.89)) == []
    assert level(by("a", GOOD), by("b", GOOD, score=0.4)) == [HINT]  # what a model is not sure of is no opinion
    assert level(by("a", GOOD), None, by("c", GOOD)) == [LIKELY]  # one that did not see the image has none
    # a labeler that ran several models together is one more kind only if it shares none; one that gives no score may agree
    assert level(by("a", GOOD), by({"a", "b"}, GOOD, score=None)) == [HINT]
    assert level(by("a", GOOD), by({"b", "c"}, GOOD, score=None)) == [LIKELY]
    assert level(by("", GOOD), by("b", GOOD)) == [LIKELY]  # (two sure models, whatever the unknown one is)
    assert level(by("", GOOD, score=0.6), by("b", GOOD, score=0.6)) == []


def test_what_is_no_plain_correction_is_set_apart():
    three = [by(k, GOOD) for k in "abc"]
    why = lambda label=CUT, **more: fit.reasons(judged(label, *three, **more)[0].apart)  # noqa: E731
    assert why(others=[box(320, 460, 500, 600)]) == []
    # 5 % of the object is 1,000 of its 20,000 px²
    assert why(others=[box(490, 300, 700, 400)]) == [] and why(others=[box(489, 300, 700, 400)]) == ["covered"]
    assert why(others=[box(489, 300, 700, 400, cls=1)]) == ["covered"]  # whatever it is
    # the models' box takes in most of a neighbour the label leaves out
    assert why(others=[box(302, 310, 318, 390)]) == ["covered", "neighbour"]
    # a place to hide touching either box
    assert why(hidden=[[-1, 0.31, 0.35, 0.02, 0.1]]) == ["hidden"]  # where the label stops, the grey begins
    assert why(hidden=[[-1, 0.8, 0.8, 0.1, 0.1]]) == []
    # at the picture's edge
    edge = [by(k, box(0, 300, 200, 400)) for k in "abc"]
    assert fit.reasons(judged(box(20, 300, 200, 400), *edge)[0].apart) == ["edge"]
    inner = [by(k, box(10, 300, 210, 400)) for k in "abc"]
    assert fit.reasons(judged(box(30, 300, 210, 400), *inner)[0].apart) == []


def test_only_boxes_of_the_same_object_and_class_are_compared():
    other = box(300, 300, 500, 400, cls=1)
    assert judged(CUT, by("a", other), by("b", other)) == []
    assert judged(CUT, by("a", box(100, 300, 300, 400)), by("b", box(100, 300, 300, 400))) == []
    assert judged(CUT, by("a", GOOD, known=[1]), by("b", GOOD, known=[0]))[0].who == 0b10  # it never learned the class
    # a prediction nearer another label is of that one
    beside = box(300, 300, 480, 400)
    assert judged(box(380, 300, 560, 400), by("a", beside), others=[beside]) == []
    # sizes nobody noted, images without boxes
    assert judged(CUT, by("a", GOOD), size=None)[0].off == 0.1
    assert fit.judge([[2]], [by("a", GOOD)]) == [] and fit.judge([], [by("a", GOOD)]) == []


def test_the_kind_of_a_model():
    assert {kind_of("yolo11n"), kind_of("YOLO26-s"), kind_of("yolov8m.pt")} == {"YOLO"}
    assert kind_of("rfdetr-medium") == kind_of("RF-DETR") == "RF-DETR" != kind_of("rtdetr-l")
    assert kind_of("fasterrcnn_resnet50_fpn") == kind_of("", "maskrcnn") == "R-CNN"
    assert kind_of("best", "my-template", "trainer") == "my-template"  # a file's name says nothing
    assert kind_of("best", "", "") == ""


def test_the_thresholds_are_kept_within_what_is_known():
    assert {k: checks.rule()[k] for k in checks.FIT_RULE} == checks.FIT_RULE  # older callers name none of them
    asked = checks.rule(fit_conf=0.1, fit_same=1, fit_off=0, fit_levels="x23", others="a,b")
    assert [asked[k] for k in ("fit_conf", "fit_same", "fit_off", "fit_levels", "others")] == [0.5, 0.1, 0.04, "32", "a,b"]


# ---- through the Hub ---------------------------------------------------------------------------------------------

SIZE = (320, 240)  # of the sample images
RIGHT = box(100, 60, 200, 160, w=320, h=240)
LOOSE = box(80, 60, 200, 160, w=320, h=240)  # a fifth too wide; they overlap 0.83
OFF = box(100, 60, 150, 160, w=320, h=240)  # overlaps 0.5: 박스가 어긋난 라벨 has it
FAR = box(230, 60, 300, 160, 1, 320, 240)
TEXTS = {
    "train_0000": [LOOSE, FAR],  # everybody says otherwise
    "train_0001": [LOOSE],  # two kinds do
    "train_0002": [LOOSE],  # one model does
    "train_0003": [RIGHT],
    "train_0004": [LOOSE, box(90, 60, 110, 160, 1, 320, 240)],  # another label lies on a tenth of the object
    "val_0000": [OFF],
}


def _write(root, texts):
    for path in [*(root / "labels" / "train").iterdir(), *(root / "labels" / "val").iterdir()]:
        path.write_text("", encoding="utf-8")
    for name, boxes in texts.items():
        text = "".join(" ".join(map(str, b)) + "\n" for b in boxes)
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")


@pytest.fixture()
def looked_at(hub, settings, tmp_path):  # noqa: F811
    """A version, the images by name, and a way to add an evaluation of it."""
    from badamoa.hub.catalog_models import Item, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")
    _write(root, TEXTS)
    project = hub.post("/api/projects", json={"name": "박스"}).json()["id"]
    v1 = _import(hub, project, root, "v1")
    database = Database(settings.database_url)
    with database.session() as db:
        of = select(Item).join(ReleaseItem, ReleaseItem.item_id == Item.id).where(ReleaseItem.release_id == v1)
        names = {i.file_name.split(".")[0]: (i.id, i.sha256) for i in db.scalars(of)}

    def evaluate(name, arch, drawn, score=0.95, op_id=None):
        with database.session() as db:
            model = db.scalar(select(ModelVersion).where(ModelVersion.name == name))
            if model is None:
                model = ModelVersion(project_id=project, name=name, version=1, blob="0" * 64, arch=arch, task="detect")
                db.add(model)
                db.flush()
            op = db.get(ModelJob, op_id) if op_id else ModelJob(model_id=model.id, kind="eval", release_id=v1, params={})
            db.add(op)
            db.flush()
            images = [{"image": names[n][1], "labels": b, "scores": [score] * len(b)} for n, b in drawn.items()]
            checks.ingest(db, op, json.dumps({"images": images}).encode())
            return op.id

    yield {"v1": v1, "ids": {n: i for n, (i, _) in names.items()}, "evaluate": evaluate, "db": database}
    database.engine.dispose()


EVERY = {n: [RIGHT, FAR] if n == "train_0000" else [RIGHT] for n in TEXTS}


def _less(*without):
    return {n: ([] if n in without else b) for n, b in EVERY.items()}


def test_the_check_through_the_hub(hub, looked_at, monkeypatch):  # noqa: F811
    monkeypatch.setattr(fit, "FEW", 0)
    v1, ids, evaluate = looked_at["v1"], looked_at["ids"], looked_at["evaluate"]
    first = evaluate("one", "yolo11n", EVERY)

    def card(**asked):
        return hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first, **asked}).json()

    def names(**asked):
        view = {"suspect": first, "mistake": "fit", **asked}
        found = hub.get(f"/api/releases/{v1}/items", params=view).json()["items"]
        return [i["file_name"].split(".")[0] for i in found]

    def sure(found):
        return {one["name"]: (one["images"], one["labels"]) for one in found["sure"]}

    # one model: a hint, and it says so
    alone = card()
    assert len(alone["opinions"]) == 1 and alone["opinions"][0]["images"] == 6
    assert alone["choices"] == [] and alone["rule"]["fit_levels"] == "1"
    assert (alone["images"], alone["judging"]) == (3, None)
    assert sure(alone) == {"확실": (0, 0), "유력": (0, 0), "참고": (3, 3)}
    # with other kinds the same labels move up
    second = evaluate("two", "rfdetr-medium", _less("train_0002"))
    third = evaluate("three", "fasterrcnn_resnet50_fpn", _less("train_0001", "train_0002"))
    now = card()
    assert [o["id"] for o in now["opinions"]][0] == first and {o["id"] for o in now["opinions"]} == {first, second, third}
    assert [o["kinds"] for o in now["choices"]] == [["R-CNN"], ["RF-DETR"]] and not now["chosen"]
    assert sure(now) == {"확실": (1, 1), "유력": (1, 1), "참고": (1, 1)}
    assert (now["images"], now["labels"], now["rule"]["fit_levels"]) == (2, 2, "32")
    assert names() == ["train_0000", "train_0001"]  # the surest first
    assert names(fit_levels="1") == ["train_0002"] and names(fit_levels="3") == ["train_0000"]
    # what is set apart, by a switch
    assert (now["apart"]["images"], now["apart"]["covered"], now["apart"]["edge"]) == (1, 1, 0)
    assert (card(fit_apart=True)["images"], names(fit_apart=True)) == (3, ["train_0000", "train_0004", "train_0001"])
    # the one an overlap finds already is not counted twice
    shifted = {"suspect": first, "mistake": "shifted"}
    listed = hub.get(f"/api/releases/{v1}/items", params=shifted).json()["items"]
    assert [i["file_name"] for i in listed] == ["val_0000.jpg"]
    # thresholds, classes
    assert dict(map(tuple, now["levels"])) == {0.04: 2, 0.05: 2, 0.06: 2, 0.08: 2, 0.1: 2, 0.15: 2, 0.2: 0}
    assert card(fit_off=0.25)["images"] == 0 and names(fit_off=0.25) == [] and names(classes="1") == []
    # what the picture view draws
    one = hub.get(f"/api/releases/{v1}/items", params={"suspect": first, "mistake": "fit"}).json()["items"][0]["qa"]
    assert one["boxes"] == [0] and one["predicted"][0] == pytest.approx(RIGHT, abs=1e-5) and one["level"] == [3]
    assert one["off"] == [pytest.approx(0.2, abs=1e-3)] and one["who"] == [[0, 1, 2]] and one["apart"] == [[]]
    # together with another check
    both = {"suspect": first, "picks": "model:fit,model:shifted"}
    found = hub.get(f"/api/releases/{v1}/items", params=both).json()
    assert found["total"] == 3 and {k for i in found["items"] for k in i["qa_by"]} == {"model:fit", "model:shifted"}
    # chosen by hand
    pair = card(others=second)
    assert {o["id"] for o in pair["opinions"]} == {first, second} and pair["chosen"] and sure(pair)["유력"] == (2, 2)
    assert len(card(others="none")["opinions"]) == 1
    bad = hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first, "others": "nobody"})
    assert bad.status_code == 404
    # 문제 없음: for these labels
    keep = hub.put(f"/api/releases/{v1}/items/{ids['train_0000']}/let-be", json={"check": "fit"})
    assert keep.status_code == 200 and names() == ["train_0001"] and names(let_be="true") == ["train_0000"]
    assert (card()["images"], card()["let_be"]) == (1, 1)
    # handed out and downloaded as listed
    made = hub.post(
        "/api/label-sets",
        json={"release_id": v1, "name": "박스 고치기", "filter": {"suspect": first, "mistake": "fit", "fit_levels": "321"}},
    )
    assert made.status_code == 200, made.text
    assert made.json()["items"] == 2
    listed = hub.get(f"/api/releases/{v1}/items/list", params={"suspect": first, "mistake": "fit", "format": "txt"})
    assert listed.status_code == 200 and "train_0001" in listed.text and "train_0000" not in listed.text
    # the board of all datasets, by the newest evaluation: nothing until it was looked at, and it waits for nothing
    board = lambda: hub.get("/api/boards/review").json()["datasets"][0]["evaluation"]  # noqa: E731
    assert board()["id"] == third and board()["fit"] is None
    assert hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": third}).json()["images"] == board()["fit"] == 1
    monkeypatch.setattr(fit, "FEW", 200)  # some just fixed: looked at on the way
    fixed = hub.put(f"/api/releases/{v1}/items/{ids['train_0003']}/labels", json={"boxes": [LOOSE]})
    assert fixed.status_code == 200 and board()["fit"] == 2


def test_what_is_kept_follows_the_labels_and_the_opinions(hub, looked_at):  # noqa: F811
    from badamoa.hub.catalog_models import BoxFit, BoxFitImage, BoxFitLook

    v1, ids, evaluate, database = (looked_at[k] for k in ("v1", "ids", "evaluate", "db"))
    first = evaluate("one", "yolo11n", EVERY)
    second = evaluate("two", "rfdetr-medium", {"train_0000": [RIGHT], "train_0003": [RIGHT], "train_0004": [RIGHT]})
    third = evaluate("three", "ssd300", EVERY)

    def total(op=first, release=v1, **asked):
        return hub.get(f"/api/releases/{release}/qa/fit", params={"suspect": op, **asked}).json()

    def kept(table):
        with database.session() as db:
            return len(db.scalars(select(table)).all())

    assert total(others=f"{second},{third}")["sure"][0]["images"] == 1
    # an opinion that comes to more images later: only those are looked at again
    evaluate("two", "rfdetr-medium", {"train_0001": [RIGHT]}, op_id=second)
    assert total(others=f"{second},{third}")["sure"][0]["images"] == 2
    # one sent again draws something else now
    evaluate("three", "ssd300", {"train_0001": []}, op_id=third)
    assert total(others=f"{second},{third}")["sure"][0]["images"] == 1
    # labels that change are looked at again, the rest is not
    before = kept(BoxFitImage)
    fixed = hub.put(
        f"/api/releases/{v1}/items/{ids['train_0000']}/labels",
        json={"boxes": [RIGHT, FAR]},
    )
    assert fixed.status_code == 200, fixed.text
    assert total(release=fixed.json()["release_id"], others=f"{second},{third}")["sure"][0]["images"] == 0
    assert kept(BoxFitImage) == before + 1
    # an evaluation that is deleted takes what was found with it along
    assert hub.delete(f"/api/model-ops/{second}").status_code == 200
    assert (kept(BoxFitLook), kept(BoxFitImage), kept(BoxFit)) == (0, 0, 0)
    assert hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": "nobody"}).status_code == 404


def test_many_images_are_looked_at_in_the_background(hub, looked_at, monkeypatch):  # noqa: F811
    v1, evaluate = looked_at["v1"], looked_at["evaluate"]
    first = evaluate("one", "yolo11n", EVERY)
    evaluate("two", "rfdetr-medium", EVERY)
    monkeypatch.setattr(fit, "AT_ONCE", 0)
    monkeypatch.setattr(fit, "CHUNK", 1)
    told = hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first}).json()
    assert told["judging"]["total"] == 6 and told["images"] is None and len(told["opinions"]) == 2
    # a list made for good waits for it
    plan = hub.get(f"/api/releases/{v1}/tidy", params={"kind": "fit", "suspect": first, "level": "32"}).json()
    assert plan["images"] == 3
    assert hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first}).json()["images"] == 3


def test_all_of_them_take_the_box_and_give_it_back(hub, looked_at):  # noqa: F811
    v1, ids, evaluate = looked_at["v1"], looked_at["ids"], looked_at["evaluate"]
    first = evaluate("one", "yolo11n", EVERY)
    ask = {"kind": "fit", "suspect": first}

    def look(**more):
        return hub.get(f"/api/releases/{v1}/tidy", params={**ask, **more})

    alone = look()
    assert alone.status_code == 409 and "모델 하나만" in alone.json()["detail"]  # one model's word is not enough
    evaluate("two", "rfdetr-medium", _less("train_0002"))
    evaluate("three", "ssd300", _less("train_0001", "train_0002"))
    assert look(level="1").status_code == 400 and look(level="321").status_code == 400  # 참고: never at once
    plan = look().json()
    assert (plan["images"], plan["boxes"], plan["level"], plan["apart"], plan["why"]) == (1, 1, "3", False, "")
    more = look(level="32").json()
    assert (more["images"], more["boxes"]) == (2, 2)
    assert more["samples"][0]["file_name"] == "train_0001.jpg"  # the less sure one is looked at first
    swap = more["samples"][0]["swaps"][0]
    assert swap["label"] == pytest.approx(LOOSE, abs=1e-5) and swap["box"] == pytest.approx(RIGHT, abs=1e-5)
    assert hub.get(f"/api/releases/{v1}/tidied").json() == []

    done = hub.post(f"/api/releases/{v1}/tidy", params={"suspect": first}, json={"kind": "fit", "level": "32"}).json()
    assert (done["images"], done["boxes"]) == (2, 2)

    def labels(name):
        item = hub.get(f"/api/releases/{done['release_id']}/items/{ids[name]}").json()
        return next(r for r in item["revisions"] if r["id"] == item["revision_id"])["boxes"]

    assert labels("train_0000")[0] == pytest.approx(RIGHT, abs=1e-5)  # the class and the other labels stay
    assert labels("train_0000")[1] == pytest.approx(FAR, abs=1e-5) and labels("train_0002")[0][3] > RIGHT[3]
    (run,) = hub.get(f"/api/releases/{v1}/tidied").json()
    assert (run["kind"], run["images"], run["boxes"], run["run"]) == ("fit", 2, 2, done["run"])
    assert run["at"].startswith("20") and run["at"].endswith("Z")
    assert look(level="32").json()["images"] == 0 and look(level="32").json()["solved"] == 2

    # one a person changes since keeps that, the rest goes back as a whole
    fixed = hub.put(
        f"/api/releases/{v1}/items/{ids['train_0001']}/labels",
        json={"boxes": [box(85, 60, 200, 160, w=320, h=240)]},
    )
    assert fixed.status_code == 200, fixed.text
    assert hub.get(f"/api/releases/{v1}/tidied").json()[0]["images"] == 1
    back = hub.post(f"/api/releases/{v1}/tidied/undo", json={"run": done["run"]}).json()
    assert back["images"] == 1 and labels("train_0000")[0] == pytest.approx(LOOSE, abs=1e-5)
    # ... and what they drew is their word: it is not changed at once again, though it is still off
    again = look(level="32").json()
    assert (again["images"], again["fixed"]) == (1, 1)


def test_through_mcp(hub, looked_at):  # noqa: F811
    v1, evaluate = looked_at["v1"], looked_at["evaluate"]
    first = evaluate("one", "yolo11n", EVERY)
    evaluate("two", "rfdetr-medium", EVERY)
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(tool, **arguments):
        answer = _rpc(hub, "tools/call", {"name": tool, "arguments": arguments}, token).json()["result"]
        assert not answer.get("isError"), answer
        return answer["structuredContent"]

    assert call("get_label_checks", release_id=v1)["fit"]["images"] == 3
    listed = call("list_release_items", release_id=v1, suspect=first, mistake="fit", fit_levels="2")
    assert listed["total"] == 3
    plan = call("refit_boxes", release_id=v1, suspect=first, level="32")
    assert plan["images"] == 3
    done = call("refit_boxes", release_id=v1, suspect=first, level="32", dry_run=False)
    assert done["boxes"] == 3 and call("refit_boxes", release_id=v1, suspect=first, undo=done["run"])["images"] == 3


def test_a_picture_says_which_sides_are_off(node):  # noqa: F811
    said = node(
        "modelBox.ts",
        """
        const box = (l, t, r, b) => [0, (l + r) / 2 / 1000, (t + b) / 2 / 500, (r - l) / 1000, (b - t) / 500];
        return m.sidesOff(box(110, 95, 200, 200), box(100, 100, 200, 208), 1000, 500);
        """,
    )
    assert said == ["왼쪽 10px 모자람", "위 5px 넘침", "아래 8px 모자람"]


def test_older_ways_of_looking_and_lost_opinions_go_at_the_start(looked_at, hub):  # noqa: F811
    from badamoa.hub.catalog_models import BoxFitImage, BoxFitLook, Release

    v1, evaluate, database = looked_at["v1"], looked_at["evaluate"], looked_at["db"]
    first = evaluate("one", "yolo11n", EVERY)
    assert hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first}).json()["images"] == 3
    with database.session() as db:
        fit.start(db)
        assert db.scalar(select(BoxFitLook.id)) is not None  # nothing old: it stays
        db.scalar(select(BoxFitLook)).key = "0:x"
        db.flush()
        fit.start(db)
        assert db.scalar(select(BoxFitLook.id)) is None and db.scalar(select(BoxFitImage.item_id)) is None
        db.commit()
        # looked at ahead, in the background: the newest evaluation of the newest version
        assert fit.fill_runs(db) and not fit.fill_runs(db)
        assert fit.kept(db, db.get(Release, v1), first) == 3


def test_what_a_labeler_found_there_already_is_no_opinion():
    held = [[0, *CUT[1:]], [1, *GOOD[1:]], [0, *GOOD[1:]]]
    row = {"labels": held, "by": ["original", "model", "model"], "scores": [None, 0.7, None]}
    found = [{"kind": "shift", "label": 0, "box": GOOD[1:], "score": 0.9}, {"kind": "missing", "label": 1, "box": CUT[1:]}]
    labels, scores = fit._by_labeler(json.dumps(row), json.dumps(found), ("a", "b"), {"a": 5, "b": 6})
    assert labels == [[6, *GOOD[1:]], [5, *GOOD[1:]], [5, *GOOD[1:]]] and scores == [0.7, None, None]
    assert fit._by_labeler(row, [], ("a", "x"), {"a": 5})[0] == [[5, *GOOD[1:]]]  # a class the dataset has not


def test_an_autolabel_run_is_an_opinion_of_the_kinds_it_ran(hub, looked_at):  # noqa: F811
    from badamoa.hub.catalog_models import Release, ReleaseItem
    from badamoa.hub.models import Node
    from badamoa.hub.module_models import ModuleDescription, ModuleRun, ModuleRunItem

    v1, ids, evaluate, database = (looked_at[k] for k in ("v1", "ids", "evaluate", "db"))
    first = evaluate("one", "yolo11n", EVERY)
    names = [{"name": c["name"]} for c in hub.get(f"/api/releases/{v1}").json()["label_space"]["classes"]]
    with database.session() as db:
        release = db.get(Release, v1)
        members = select(ReleaseItem.item_id, ReleaseItem.revision_id).where(ReleaseItem.release_id == v1)
        revisions = dict(db.execute(members).all())
        node = db.scalar(select(Node))
        if node is None:
            node = Node(name="here")
            db.add(node)
            db.flush()
        about = {"models": [{"id": "finder", "name": "Finder", "family": "sam"}, {"id": "again", "family": "YOLO"}]}
        db.add(ModuleDescription(module="labeler", node_id=node.id, blob="0" * 64, description=about))
        project = hub.get("/api/projects").json()[0]["id"]
        made = []
        for models in (["finder"], ["again"]):
            asked = {"models": models, "labels": names}
            run = ModuleRun(
                module="labeler", project_id=project, dataset_id=release.dataset_id, release_id=v1, name="run", request=asked
            )
            db.add(run)
            db.flush()
            made.append(run.id)
            for name, item in ids.items():
                if name in TEXTS:
                    row = {"labels": [RIGHT], "by": ["model"], "scores": [None]}
                    db.add(ModuleRunItem(run_id=run.id, item_id=item, revision_id=revisions[item], done=True, row=row))
    look = lambda **more: hub.get(f"/api/releases/{v1}/qa/fit", params={"suspect": first, **more}).json()  # noqa: E731
    told = look()
    # the labeler of another kind by itself; the one of the basis's kind is there to be chosen
    assert [o["id"] for o in told["opinions"]] == [first, made[0]] and {o["id"] for o in told["choices"]} == set(made)
    assert told["opinions"][1]["name"] == "Finder" and told["opinions"][1]["kinds"] == ["sam"]
    assert told["sure"][1]["images"] == 3 and told["images"] == 3
    # one of the same kind that does not say how sure it is lifts nothing
    assert look(others=made[1])["sure"][1]["images"] == 0 and look(others=made[1], fit_levels="1")["images"] == 3
