"""Label checks (검수): rules that find labels which are probably missing or wrong."""

from __future__ import annotations

import pytest
from sample_data import make_yolo
from test_catalog import _import, hub  # noqa: F401  (the fixture)
from test_e2e import INIT, _rpc

from badamoa.hub import pipelines

LABELS = {
    "train_0000": "0 0.5 0.5 0.3 0.3\n0 0.505 0.5 0.3 0.3\n",  # the same object boxed twice
    "train_0001": "",  # background
    "train_0003": "0 0.3 0.3 0.2 0.2\n1 0.3 0.3 0.2 0.21\n",  # one object, two classes
    "train_0004": "1 0.5 0.5 0.005 0.2\n",  # 1.6 pixels wide
    "train_0005": "1 0.5 0.5 1.0 1.0\n",  # the whole image
    "val_0000": "2 0.5 0.5 0.2 0.2\n",  # the only "dog" in the dataset
    "val_0001": "1 0.4 0.4 0.2 0.2\n",
}


def _counts(client, release_id):
    return {c["id"]: c["images"] for c in client.get(f"/api/releases/{release_id}/qa").json()["checks"]}


def test_rules_flag_duplicates_class_overlaps_tiny_huge_and_rare(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")  # 320×240; train_0002 has no label file (background here)
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "검수"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    summary = hub.get(f"/api/releases/{v1}/qa").json()
    assert {c["id"]: c["group"] for c in summary["checks"]}["rare_class"] == "wrong"
    assert _counts(hub, v1) == {
        "unlabelled": 0,
        "duplicate": 1,
        "class_overlap": 1,
        "rare_class": 1,
        "tiny": 1,
        "huge": 1,
    }
    flagged = hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate"}).json()
    assert flagged["total"] == 1 and flagged["items"][0]["file_name"] == "train_0000.jpg"
    assert flagged["items"][0]["qa"] == {
        "check": "duplicate",
        "boxes": [0, 1],
        "note": "person 2개 겹침",
        "limit": 0.95,  # a screen that fixes labels judges them again by it
    }
    assert [b[:3] for b in flagged["items"][0]["marks"]] == [[0, 0.5, 0.5], [0, 0.505, 0.5]]  # for its thumbnail
    rare = hub.get(f"/api/releases/{v1}/items", params={"check": "rare_class"}).json()["items"]
    assert [(i["file_name"], i["qa"]["note"]) for i in rare] == [("val_0000.jpg", "dog")]
    # 검수 narrows what a check found like the dataset screen: by split, by name, by label state
    by = lambda **f: hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate", **f}).json()["total"]  # noqa: E731
    assert (by(split="train"), by(split="val"), by(q="train_0000"), by(q="val_"), by(state="background")) == (1, 0, 1, 0, 0)
    # each note names the classes involved, so the list says which labels to look at
    notes = {
        check: hub.get(f"/api/releases/{v1}/items", params={"check": check}).json()["items"][0]["qa"]["note"]
        for check in ("class_overlap", "tiny", "huge")
    }
    assert notes == {"class_overlap": "car ↔ person 겹침", "tiny": "car 1개", "huge": "car 1개"}
    assert hub.get(f"/api/releases/{v1}/items", params={"check": "nope"}).status_code == 400

    # ---- fixing in the work in progress: its checks follow the fix
    item = flagged["items"][0]["id"]
    fixed = hub.put(f"/api/releases/{v1}/items/{item}/labels", json={"boxes": [[0, 0.5, 0.5, 0.3, 0.3]]})
    draft = fixed.json()["release_id"]
    assert _counts(hub, draft)["duplicate"] == 0 and _counts(hub, v1)["duplicate"] == 1  # the version stays as it was

    # ---- a labeling set of what a check found
    made = hub.post("/api/label-sets", json={"release_id": draft, "name": "작은 박스", "filter": {"check": "tiny"}}).json()
    assert made["items"] == 1


def test_let_be_follows_the_labels_and_versions_keep_their_review(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "검수 기록"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def check(release_id, check_id):
        return next(c for c in hub.get(f"/api/releases/{release_id}/qa").json()["checks"] if c["id"] == check_id)

    # ---- "문제 없음": the two boxes really are two objects; the check stops counting the image
    twice = hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate"}).json()["items"][0]["id"]
    body = {"check": "duplicate", "note": "실제로 겹쳐 선 두 사람"}
    judged = hub.put(f"/api/releases/{v1}/items/{twice}/let-be", json=body)
    assert judged.status_code == 200, judged.text
    assert judged.json()["let_be"]["note"] == "실제로 겹쳐 선 두 사람" and judged.json()["let_be"]["by"] == "admin"
    assert (check(v1, "duplicate")["images"], check(v1, "duplicate")["let_be"]) == (0, 1)
    assert hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate"}).json()["total"] == 0
    kept = hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate", "let_be": True}).json()["items"]
    assert [i["id"] for i in kept] == [twice] and kept[0]["let_be"]["note"] == "실제로 겹쳐 선 두 사람"
    assert hub.put(f"/api/releases/{v1}/items/{twice}/let-be", json={"check": "nope"}).status_code == 400

    # ---- a fix in the work in progress: the judgement follows the unchanged labels; the preview says what was done
    tiny = hub.get(f"/api/releases/{v1}/items", params={"check": "tiny"}).json()["items"][0]["id"]
    draft = hub.put(f"/api/releases/{v1}/items/{tiny}/labels", json={"boxes": []}).json()["release_id"]
    assert (check(draft, "duplicate")["images"], check(draft, "tiny")["images"]) == (0, 0)
    preview = hub.get(f"/api/releases/{draft}/review").json()
    assert preview["preview"] and not preview["recorded"] and preview["base"]["version"] == "v1"
    assert preview["before"]["groups"]["boxes"] == 2 and preview["after"]["groups"]["boxes"] == 1  # tiny fixed, huge left
    assert preview["before"]["checks"]["tiny"] == 1 and preview["after"]["checks"]["tiny"] == 0
    assert (preview["fixed"], preview["fixed_flagged"], preview["let_be"], preview["people"]) == (1, 1, 1, ["admin"])

    # ---- confirmed: the version keeps the record; the list of versions says which ones have one
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"})
    record = hub.get(f"/api/releases/{draft}/review").json()
    assert record["recorded"] and record["after"]["groups"]["boxes"] == 1 and record["let_be"] == 1
    imported = hub.get(f"/api/releases/{v1}/review").json()
    assert not imported["recorded"] and imported["now"]["groups"]["boxes"] == 2
    tree = hub.get(f"/api/projects/{project['id']}/datasets").json()
    listed = {r["version"]: r.get("review") for d in tree for r in d["releases"]}
    assert listed["v2"] == {"recorded": True, "open": 3} and listed["v1"]["recorded"] is False

    # ---- labels changed later: the judgement no longer holds, the check counts the image again
    moved = [[0, 0.5, 0.5, 0.3, 0.3], [0, 0.502, 0.502, 0.3, 0.3]]  # IoU 0.97: the same object (0.95 and up)
    again = hub.put(f"/api/releases/{draft}/items/{twice}/labels", json={"boxes": moved}).json()["release_id"]
    assert check(again, "duplicate")["images"] == 1 and check(draft, "duplicate")["images"] == 0

    # ---- taken back: counted again where it was let be
    assert hub.delete(f"/api/releases/{v1}/items/{twice}/let-be", params={"check": "duplicate"}).status_code == 200
    assert (check(v1, "duplicate")["images"], check(v1, "duplicate")["let_be"]) == (1, 0)


def test_let_be_while_fixing_holds_for_the_labels_fixed_too(hub, tmp_path):  # noqa: F811
    """An image fixed in part and judged right for the rest, seen from the version: neither the version nor the work in
    progress asks again. Labels that are not the work in progress's are not judged with it."""
    root = make_yolo(tmp_path / "ds")
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "고치는 중"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    asked = lambda release: _counts(hub, release)["duplicate"]  # noqa: E731
    twice = hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate"}).json()["items"][0]["id"]
    # a third label added; the two on one object stay
    boxes = [[0, 0.5, 0.5, 0.3, 0.3], [0, 0.505, 0.5, 0.3, 0.3], [1, 0.1, 0.1, 0.1, 0.1]]
    saved = hub.put(f"/api/releases/{v1}/items/{twice}/labels", json={"boxes": boxes}).json()
    draft, path = saved["release_id"], f"/api/releases/{v1}/items/{twice}/let-be"
    assert (asked(v1), asked(draft)) == (1, 1)
    # labels fixed again since by someone else: the ones looked at are not the work in progress's any more
    hub.put(path, json={"check": "duplicate", "revision_id": saved["revision_id"] + 1000}).raise_for_status()
    assert (asked(v1), asked(draft)) == (0, 1)
    hub.put(path, json={"check": "duplicate", "revision_id": saved["revision_id"]}).raise_for_status()
    assert (asked(v1), asked(draft)) == (0, 0)
    hub.delete(path, params={"check": "duplicate", "revision_id": saved["revision_id"]}).raise_for_status()
    assert (asked(v1), asked(draft)) == (1, 1)


def test_the_class_filter_narrows_findings_by_their_own_class(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    labels = {
        "train_0000": "0 0.5 0.5 0.005 0.2\n2 0.3 0.3 0.2 0.2\n",  # a tiny person beside a dog of a normal size
        "train_0001": "1 0.5 0.5 0.005 0.2\n",  # a tiny car
        "train_0003": "2 0.6 0.6 0.2 0.2\n",
    }
    for name, text in labels.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "검수 클래스"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def tiny(classes: str):
        found = hub.get(f"/api/releases/{v1}/items", params={"check": "tiny", "classes": classes}).json()
        return sorted((i["file_name"], tuple(i["qa"]["boxes"])) for i in found["items"])

    assert tiny("") == [("train_0000.jpg", (0,)), ("train_0001.jpg", (0,))]
    assert tiny("2") == []  # train_0000 holds a dog, but its tiny box is a person
    assert tiny("0") == [("train_0000.jpg", (0,))]
    assert tiny("0,1") == [("train_0000.jpg", (0,)), ("train_0001.jpg", (0,))]

    # outside a check: the images holding any of them, as the dataset screen
    def names(**params):
        found = hub.get(f"/api/releases/{v1}/items", params={**params, "limit": 200}).json()["items"]
        return {i["file_name"] for i in found}

    assert names(classes="1,2") == names(class_id=1) | names(class_id=2)
    assert {"train_0000.jpg", "train_0001.jpg", "train_0003.jpg"} <= names(classes="1,2")


def test_a_model_check_counts_as_fiftyone_does():
    """FiftyOne's compute_mistakenness: boxes paired whatever their classes (IoU 0.5, the surest first); an unpaired
    prediction counts only when the model is sure (over 0.95), a pair of other classes only when it is sure of its
    own (each with its own threshold), and a label paired with none when no prediction overlaps it by the IoU asked
    (0.01 by default: the model put nothing near it; 0.95 takes about every unpaired label, as FiftyOne), however
    small."""
    from badamoa.hub import checks
    from badamoa.hub.checks import DEFAULT_RULE

    def judge(*args, **more):  # what it found by kind (박스가 어긋난 라벨: its own test)
        found = checks.judge(*args, **more)
        return {kind: found[kind] for kind in ("found", "extra", "missed", "reclass")}

    rule = {"conf": 0.95, "min_area": 0.001}
    person, bike = [0, 0.5, 0.5, 0.2, 0.2], [1, 0.2, 0.2, 0.1, 0.1]
    truth = [person, bike]

    # the same box, the same class: found; the other label nothing touches: missed
    assert judge([person], [0.9], truth, rule) == {"found": [0], "extra": [], "missed": [1], "reclass": []}
    # an object no label has: only a sure one is a missing label (0.97), an unsure one (0.6) is the model's own error
    assert judge([person, bike, [2, 0.8, 0.8, 0.1, 0.1]], [0.9, 0.9, 0.97], truth, rule)["extra"] == [2]
    assert judge([person, bike, [2, 0.8, 0.8, 0.1, 0.1]], [0.9, 0.9, 0.6], truth, rule)["extra"] == []
    # the right box, another class: the label's class may be wrong only when the model is sure; never missed twice
    other = [1, 0.5, 0.5, 0.2, 0.2]
    assert judge([other], [0.98], truth[:1], rule) == {"found": [], "extra": [], "missed": [], "reclass": [0]}
    assert judge([other], [0.7], truth[:1], rule) == {"found": [], "extra": [], "missed": [], "reclass": []}
    # an imprecise box (IoU 0.32 with the label, too little to pair): the model came near, so the label is not
    # counted at 0.01 (the default) or 0.1, it is at 0.95; one nothing touches is counted however small, unless a
    # size cut is asked for (under 0.1% of the image)
    assert judge([[0, 0.56, 0.56, 0.2, 0.2]], [0.5], [person], rule)["missed"] == []
    assert judge([[0, 0.56, 0.56, 0.2, 0.2]], [0.5], [person], {**rule, "missed_iou": 0.1})["missed"] == []
    assert judge([[0, 0.56, 0.56, 0.2, 0.2]], [0.5], [person], {**rule, "missed_iou": 0.95})["missed"] == [0]
    assert judge([[0, 0.56, 0.56, 0.2, 0.2]], [0.5], [person], {**rule, "missed_iou": 0.4})["missed"] == [0]
    assert judge([], [], [[0, 0.5, 0.5, 0.02, 0.02]], DEFAULT_RULE)["missed"] == [0]
    assert judge([], [], [[0, 0.5, 0.5, 0.02, 0.02]], rule)["missed"] == []
    assert judge([], [], [[0, 0.5, 0.5, 0.05, 0.05]], rule)["missed"] == [0]
    # a class the model never learned is not its to judge
    assert judge([], [], truth, rule, known={0})["missed"] == [0]
    # classification: the class it gives against the image's own, when it is sure
    assert judge([[3]], [0.99], [[1]], rule)["reclass"] == [0] and judge([[3]], [0.8], [[1]], rule)["reclass"] == []
    # another class has its own threshold: sure enough of it at 0.7, not at 0.95, whatever ``conf`` is
    assert judge([other], [0.8], truth[:1], {**rule, "reclass_conf": 0.7})["reclass"] == [0]
    assert judge([other], [0.8], truth[:1], {**rule, "conf": 0.5, "reclass_conf": 0.95})["reclass"] == []
    assert judge([[1]], [0.6], [[1]], rule)["found"] == [0]


def test_a_label_whose_box_is_off_is_one_problem_not_two():
    """박스가 어긋난 라벨: a label and a prediction of one object that hardly overlap are paired all the same (IoU under
    0.5 used to split them into an object no label has and a label not found), without taking a neighbour for it."""
    from badamoa.hub.checks import judge, rule

    size = (1000, 1000)
    at = lambda *found, score=0.97, conf=0.5, **limits: judge(  # noqa: E731
        [list(f) for f in found], [score] * len(found), truth, rule(conf=conf, missed_iou=0.95, **limits), None, None, size
    )
    # overlapping well: nothing is off; at a stricter threshold the same pair is
    truth = [[0, 0.5, 0.5, 0.2, 0.2]]
    assert at([0, 0.51, 0.5, 0.2, 0.2])["shifted"] == []
    assert at([0, 0.52, 0.5, 0.2, 0.2], box_iou=0.9)["shifted"] == [0]
    # a third of its width off: IoU 0.48, paired by no one before; now that one problem only
    off = at([0, 0.57, 0.5, 0.2, 0.2])
    assert (off["shifted"], off["extra"], off["missed"]) == ([0], [], []) and off["pairs"][0][0] == 0
    assert off["pairs"][0][2] == 0  # neither lies in the other
    # another class at that place is not taken for it, nor is a box the model is unsure of judged
    assert at([1, 0.57, 0.5, 0.2, 0.2])["shifted"] == [] and at([1, 0.57, 0.5, 0.2, 0.2])["extra"] == [0]
    assert at([0, 0.57, 0.5, 0.2, 0.2], score=0.4)["shifted"] == []

    # two cars side by side: the model found the left one, only the right one is labelled. Two problems, not a box off
    truth = [[0, 0.5, 0.5, 0.2, 0.2]]
    beside = at([0, 0.39, 0.5, 0.2, 0.2])  # IoU 0.29
    assert (beside["shifted"], beside["extra"], beside["missed"]) == ([], [0], [0])
    # a prediction nearer another label is that one's (here a second box on it), whatever it overlaps besides
    truth = [[0, 0.5, 0.5, 0.2, 0.2], [0, 0.62, 0.5, 0.2, 0.2]]
    twice = at([0, 0.62, 0.5, 0.2, 0.2], [0, 0.585, 0.5, 0.2, 0.2])
    assert (twice["found"], twice["shifted"], twice["extra"]) == ([1], [], [1])
    # one prediction around both cars says nothing of either's box
    assert at([0, 0.56, 0.5, 0.36, 0.24])["shifted"] == []

    # one box in the other (the whole object against what can be seen of it): found from further, and said apart
    truth = [[0, 0.5, 0.5, 0.4, 0.2]]
    part = at([0, 0.36, 0.5, 0.12, 0.2])  # the visible third of the label
    assert part["shifted"] == [0] and part["pairs"][0][2] == 1 and part["extra"] == part["missed"] == []
    assert at([0, 0.36, 0.5, 0.12, 0.2], box_inside=False)["shifted"] == []
    truth = [[0, 0.36, 0.5, 0.12, 0.2]]
    assert at([0, 0.5, 0.5, 0.4, 0.2])["pairs"][0][2] == 2  # the other way round

    # small and big objects by one measure: two pixels off each edge is a wobble on any size (plain IoU 0.62 on a
    # 16-pixel box), a quarter of the width off is a mistake on a big one and seven pixels on a small one too
    truth = [[0, 0.5, 0.5, 0.016, 0.016]]
    assert at([0, 0.502, 0.502, 0.016, 0.016])["shifted"] == []
    assert at([0, 0.507, 0.5, 0.016, 0.016])["shifted"] == [0]
    truth = [[0, 0.5, 0.5, 0.4, 0.4]]
    assert at([0, 0.6, 0.5, 0.4, 0.4])["shifted"] == [0]

    # a place to hide: nobody could tell what is there
    truth = [[0, 0.5, 0.5, 0.2, 0.2]]
    there = [[-1, 0.5, 0.5, 0.4, 0.4]]
    assert judge([[0, 0.55, 0.5, 0.2, 0.2]], [0.97], truth, rule(), None, there, size)["shifted"] == []


def test_a_threshold_that_suits_the_model():
    """From how often an evaluation's predictions match the labels: the lowest score from which 98% are right while
    the model still finds half the labels — whatever 0.95 means to it; against labels with objects left out, where it
    is about as good as it gets, said so."""
    from badamoa.hub import checks

    def curve(bins, labels):
        out = checks._empty_curve()
        for at, (right, wrong) in bins.items():
            out["right"][at], out["all"][at] = right, right + wrong
        return {**out, "labels": labels}

    # hardly ever over 0.95, right 98% of the time from 0.5 up
    modest = checks.recommend(curve({30: (100, 300), 50: (300, 9), 60: (400, 8), 70: (200, 1), 96: (3, 0)}, 1200))
    assert modest["best"]["conf"] == 0.5 and modest["best"]["precision"] >= 0.98 and not modest["sparse"]
    assert modest["best"]["recall"] == round(903 / 1200, 4)
    assert all(0.25 <= conf <= 0.99 for conf, *_ in modest["points"])
    # what lies just over a threshold is told apart from all over it: a quarter at 0.3, though most over it are right
    low = next(p for p in modest["points"] if p[0] == 0.3)
    assert low[3] == 0.25 and low[1] > 0.7
    # 98% only where it finds next to nothing: 95% with most of the labels says more
    wide = checks.recommend(curve({40: (500, 30), 90: (60, 0)}, 700))
    assert wide["best"]["conf"] < 0.9 and wide["best"]["precision"] < 0.98
    # three in ten objects have no label: its surest predictions match no better than 70%
    sparse = checks.recommend(curve({30: (50, 200), 60: (350, 150), 80: (350, 150)}, 900))
    assert sparse["sparse"] and sparse["best"]["conf"] > 0.3 and 0.69 <= sparse["best"]["precision"] <= 0.71
    # too few predictions, or none right: nothing to say
    assert checks.recommend(curve({90: (5, 0)}, 10))["best"] is None
    assert checks.recommend(curve({90: (1, 99)}, 100))["best"] is None
    assert checks.recommend(checks._empty_curve())["best"] is None


def test_model_checks_stay_on_the_review_screen_after_they_end(hub, settings, tmp_path):  # noqa: F811
    """검수 keeps its model checks like a training's record: each one after it ends, the failed one with why, on
    which server, how long, who started it, and the images it had sent to that server first; the log is the job's."""
    from datetime import timedelta

    from badamoa.hub.db import Database, utcnow
    from badamoa.hub.models import Job
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "검수 기록"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    me = hub.get("/api/auth/me").json()
    database = Database(settings.database_url)
    with database.session() as db:
        now = utcnow()
        model = ModelVersion(project_id=project["id"], name="det", version=1, blob="0" * 64, trainer="yolo", task="detect")
        db.add(model)
        db.flush()
        sent = Job(type="data.sync", params={"release_id": v1}, status="succeeded", target_node_id=hub.node_id,
                   node_id=hub.node_id, started_at=now - timedelta(minutes=5),
                   finished_at=now - timedelta(minutes=3))  # fmt: skip
        db.add(sent)
        db.flush()
        failed = Job(type="model.run", params={}, status="failed", error="CUDA out of memory", node_id=hub.node_id,
                     requirements={"after": sent.id}, started_at=now - timedelta(minutes=3),
                     finished_at=now - timedelta(minutes=2))  # fmt: skip
        done = Job(type="model.run", params={}, status="succeeded", node_id=hub.node_id,
                   started_at=now - timedelta(hours=1, minutes=2), finished_at=now - timedelta(hours=1))  # fmt: skip
        db.add_all([failed, done])
        db.flush()
        db.add_all(
            [
                ModelJob(
                    model_id=model.id,
                    kind="eval",
                    release_id=v1,
                    params={"split": "val"},
                    job_id=done.id,
                    created_by=me["id"],
                    created_at=now - timedelta(hours=1, minutes=3),
                ),  # fmt: skip
                ModelJob(
                    model_id=model.id,
                    kind="eval",
                    release_id=v1,
                    params={"split": "val", "splits": ["val", "test"]},
                    job_id=failed.id,
                    created_by=me["id"],
                    created_at=now - timedelta(minutes=6),
                ),  # fmt: skip
            ]
        )
    database.engine.dispose()

    rows = hub.get(f"/api/releases/{v1}/qa/history").json()
    assert [r["status"] for r in rows] == ["failed", "succeeded"]  # the newest first, kept after they ended
    newest, older = rows
    assert (newest["error"], newest["node_name"], newest["by"]) == ("CUDA out of memory", "data-node", "admin")
    assert newest["splits"] == ["val", "test"] and newest["model"]["name"] == "det"
    assert newest["duration_s"] == 60 and older["duration_s"] == 120
    assert newest["sent"]["status"] == "succeeded" and newest["sent"]["node_name"] == "data-node"
    assert newest["sent"]["duration_s"] == 120 and older["sent"] is None
    assert older["basis"] is False  # it kept no per-image predictions: no model basis
    assert hub.get(f"/api/jobs/{newest['job_id']}/logs").status_code == 200


def test_a_model_checks_counts_move_with_the_thresholds(hub, settings, tmp_path):  # noqa: F811
    """Counts an older Hub stored as the template gave them are counted again at the start. FiftyOne's thresholds
    count by default; a screen asks for others and sees the counts at each level beside: an object no label has at
    0.9 is not one at FiftyOne's 0.95, it is at 0.8."""
    from sqlalchemy import select

    from badamoa.hub import checks
    from badamoa.hub.catalog_models import ItemPrediction, LabelRevision, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.models import HubSetting
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "셈"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    database = Database(settings.database_url)
    with database.session() as db:
        rows = db.execute(
            select(ReleaseItem.item_id, LabelRevision.boxes)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == v1)
        ).all()
        item_id, boxes = next((i, b) for i, b in rows if b)
        model = ModelVersion(project_id=project["id"], name="m", version=1, blob="0" * 64, trainer="yolo", task="detect")
        db.add(model)
        db.flush()
        op = ModelJob(model_id=model.id, kind="eval", release_id=v1, params={"split": "val"})
        db.add(op)
        db.flush()
        away = [0, 0.01, 0.01, 0.01, 0.01]  # a corner no label is at
        touching = [[b[0], *b[1:5]] for b in boxes]  # every label touched (paired, same class)
        db.add(ItemPrediction(op_id=op.id, item_id=item_id, labels=[*touching, away], scores=[0.99] * len(boxes) + [0.9],
                              found=0, missed=7, extra=7, wrong=14))  # fmt: skip
        op_id = op.id
    with database.session() as db:
        marked = db.get(HubSetting, checks.RULE_KEY)  # this Hub counted at its start: as a Hub before 0.89.0, it had not
        if marked is not None:
            db.delete(marked)
        db.flush()
        assert checks.recount_if_needed(db) == 1 and checks.recount_if_needed(db) == 0  # once, then it is counted
        row = db.get(ItemPrediction, (op_id, item_id))
        assert (row.found, row.missed, row.extra, row.reclass, row.wrong) == (len(boxes), 0, 0, 0, 0)
        assert (row.extra_top, row.reclass_top, row.missed_area) == (0.9, 0.0, 0.0)  # the values any threshold counts by
    database.engine.dispose()

    fiftyone = hub.get(f"/api/releases/{v1}/qa").json()
    # FiftyOne's: no size cut for a label the model did not find (0.95.0)
    defaults = {"conf": 0.95, "reclass_conf": 0.95, "missed_iou": 0.01, "min_area": 0.0, "box_iou": 0.7, "box_inside": 1.0}
    defaults |= {"class_iou": 0.95}
    defaults["box_conf"] = 0.5
    assert fiftyone["rule"] == {**defaults, "defaults": defaults}
    first = fiftyone["evaluations"][0]
    assert (first["extra"], first["reclass"], first["missed"]) == (0, 0, 0)
    # beside the chosen threshold, the count at each level: the corner box (0.9) counts up to 0.9
    assert dict(map(tuple, first["levels"]["extra"])) == {0.5: 1, 0.7: 1, 0.8: 1, 0.9: 1, 0.95: 0, 0.99: 0}
    lower = hub.get(f"/api/releases/{v1}/qa", params={"conf": 0.8}).json()
    assert lower["rule"]["conf"] == 0.8 and lower["evaluations"][0]["extra"] == 1
    # each card its own threshold: another class's confidence and the IoU a label must be overlapped by
    apart = hub.get(f"/api/releases/{v1}/qa", params={"reclass_conf": 0.3, "missed_iou": 0.2}).json()["rule"]
    assert (apart["conf"], apart["reclass_conf"], apart["missed_iou"]) == (0.95, 0.3, 0.2)
    assert [v for v, _ in first["levels"]["missed"]] == [0.01, 0.1, 0.3, 0.5, 0.7, 0.95]
    found = hub.get(f"/api/releases/{v1}/items", params={"suspect": op_id, "mistake": "extra", "conf": 0.8}).json()
    assert [i["id"] for i in found["items"]] == [item_id] and found["items"][0]["check"]["extra"] == 1
    # the object no label has, framed in 검수 as a rule check's labels are: the model's box, how sure, its class
    framed = {"boxes": [], "predicted": [[0, 0.01, 0.01, 0.01, 0.01]], "scores": [0.9], "note": "person 0.90"}
    assert found["items"][0]["qa"] == framed
    assert hub.get(f"/api/releases/{v1}/items", params={"suspect": op_id, "mistake": "extra"}).json()["total"] == 0
    assert hub.get(f"/api/releases/{v1}/qa", params={"conf": 0.01}).json()["rule"]["conf"] == 0.25  # kept from 0.25


def test_a_box_around_two_objects_is_told_apart():
    """Two objects side by side that the model saw as one: its box is off each label's, but no better than it."""
    from badamoa.hub.checks import _labelled_already, _pairing, _takes_in

    left, right, both = [0, 0.4, 0.5, 0.2, 0.2], [0, 0.6, 0.5, 0.2, 0.2], [0, 0.5, 0.5, 0.41, 0.2]
    assert _takes_in(both[1:5], 0, [left, right]) and _takes_in(both[1:5], 1, [left, [1, *right[1:]]])
    assert not _takes_in(both[1:5], 0, [left])  # nothing else is labelled there
    # neither is it an object without a label, which taking it would make of it; one around a single other is
    size = (1000, 1000)
    assert [i for i, _ in _labelled_already([both], [0.9], [left, right], set(), size)] == [0]
    assert _labelled_already([[0, 0.5, 0.5, 0.9, 0.9]], [0.9], [left, [1, *right[1:]]], set(), size) == []
    # a neighbour that covers part of it is in both boxes alike
    near = [0, 0.52, 0.5, 0.2, 0.2]
    assert not _takes_in([0.42, 0.5, 0.24, 0.22], 0, [left, near])
    # the object no label has is not looked for among those far off a label
    paired = _pairing([[0, 0.47, 0.5, 0.2, 0.2], [0, 0.8, 0.8, 0.1, 0.1]], [0.9, 0.9], [left], None, None, (1000, 1000))
    assert paired["joined"] == [(0, 0)] and paired["scored"] == [(0.9, False), (0.9, False)]


def test_boxes_that_are_off_are_listed_let_be_and_handed_out(hub, settings, tmp_path):  # noqa: F811
    """박스가 어긋난 라벨 through the Hub: counted and listed at its threshold with the label and the model's box of the
    same object, those one in the other told apart, let be like any finding, handed out at the thresholds on screen;
    beside it the threshold that suits the model."""
    import json

    from sqlalchemy import select

    from badamoa.hub import checks
    from badamoa.hub.catalog_models import CheckCurve, Item, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")  # 320×240
    texts = {
        "train_0000": "0 0.5 0.5 0.3 0.3\n1 0.15 0.15 0.1 0.1\n",  # the first drawn off the model's
        "train_0001": "0 0.5 0.5 0.6 0.4\n",  # the whole object; the model draws what can be seen
        "train_0002": "0 0.5 0.5 0.3 0.3\n",
        "train_0003": "0 0.5 0.5 0.3 0.3\n",  # and an object without a label
    }
    for path in [*(root / "labels" / "train").iterdir(), *(root / "labels" / "val").iterdir()]:
        path.write_text(texts.get(path.stem, ""), encoding="utf-8")
    for name, text in texts.items():
        (root / "labels" / "train" / f"{name}.txt").write_text(text, encoding="utf-8")
    predictions = {
        "train_0000.jpg": [[0, 0.62, 0.5, 0.3, 0.3], [1, 0.15, 0.15, 0.1, 0.1]],
        "train_0001.jpg": [[0, 0.3, 0.5, 0.2, 0.4]],
        "train_0002.jpg": [[0, 0.5, 0.5, 0.3, 0.3]],
        "train_0003.jpg": [[0, 0.5, 0.5, 0.3, 0.3], [1, 0.1, 0.1, 0.1, 0.1]],
    }
    project = hub.post("/api/projects", json={"name": "어긋남"}).json()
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
            {"image": by_name[name][1], "labels": boxes, "scores": [0.8] * len(boxes)} for name, boxes in predictions.items()
        ]
        assert checks.ingest(db, op, json.dumps({"images": images}).encode()) == 4
        kept = db.get(CheckCurve, op.id).data
        # a box far off its label's is not right either (two of them here): what a threshold is recommended by
        assert (sum(kept["all"]), sum(kept["right"]), kept["labels"]) == (6, 3, 5)
        checks.ingest(db, op, json.dumps({"images": images[:2]}).encode())  # sent again: counted once all the same
        db.expire_all()
        assert db.get(CheckCurve, op.id).data == kept
        op_id = op.id
    database.engine.dispose()
    off, part = by_name["train_0000.jpg"][0], by_name["train_0001.jpg"][0]

    def seen(**limits):
        return hub.get(f"/api/releases/{v1}/qa", params=limits).json()["evaluations"][0]

    first = seen()
    # one problem each, not an object without a label and a label not found besides
    assert (first["shifted"], first["shifted_inside"], first["extra"], first["missed"]) == (2, 1, 0, 0)
    assert dict(map(tuple, first["levels"]["shifted"])) == {0.4: 1, 0.5: 2, 0.6: 2, 0.7: 2, 0.8: 2, 0.9: 2}
    assert seen(box_inside=False)["shifted"] == 1 and seen(box_iou=0.4)["shifted"] == 1
    assert first["precision"]["best"] is None and first["precision"]["labels"] == 5  # six predictions say nothing
    view = {"suspect": op_id, "mistake": "shifted"}
    listed = hub.get(f"/api/releases/{v1}/items", params=view).json()["items"]
    assert [i["id"] for i in listed] == [part, off]  # the farthest off first
    marks = listed[1]["qa"]
    assert marks["boxes"] == [0] and marks["predicted"] == [[0, 0.62, 0.5, 0.3, 0.3]] and marks["scores"] == [0.8]
    assert (marks["covers"], marks["inside"]) == ([False], [0])
    assert 0.4 < marks["ious"][0] < 0.5 and marks["note"].startswith("신뢰도 0.80 IoU 0.4")
    assert listed[0]["qa"]["inside"] == [1] and "모델 박스가 라벨 안" in listed[0]["qa"]["note"]
    assert listed[1]["check"]["shifted"] == 1
    # by class, and picked together with another check
    of = lambda **f: hub.get(f"/api/releases/{v1}/items", params={**view, **f}).json()["total"]  # noqa: E731
    assert (of(classes="0"), of(classes="1"), of(box_inside=False), of(box_iou=0.4)) == (2, 0, 1, 1)
    both = {"suspect": op_id, "picks": "model:shifted,model:extra", "conf": 0.7}
    found = {i["id"]: sorted(i["qa_by"]) for i in hub.get(f"/api/releases/{v1}/items", params=both).json()["items"]}
    assert found == {off: ["model:shifted"], part: ["model:shifted"], by_name["train_0003.jpg"][0]: ["model:extra"]}

    # the image's own screen does not offer it as an object without a label besides
    (run,) = hub.get(f"/api/releases/{v1}/items/{off}/prediction-runs").json()
    assert run["same"] == [[0, 0]]
    assert run["pairs"] == [[1, 1, 0], [0, 0, 0]]  # the boxes labels can take: with no threshold, the near one too

    # let be: not counted, listed apart
    done = hub.put(f"/api/releases/{v1}/items/{part}/let-be", json={"check": "shifted", "note": "가려진 물체"})
    assert done.status_code == 200, done.text
    after = seen()
    assert (after["shifted"], after["shifted_let_be"], after["shifted_inside"]) == (1, 1, 0)
    assert of(let_be=True) == 1
    # handed out as listed: at the thresholds set on the screen, without what was let be
    hand = lambda **f: hub.post(  # noqa: E731
        "/api/label-sets", json={"release_id": v1, "name": "묶음", "filter": {"suspect": op_id, **f}}
    )
    assert hand(mistake="shifted").json()["items"] == 1
    assert hand(mistake="extra").status_code == 400  # none at 0.95 ...
    assert hand(mistake="extra", conf=0.7).json()["items"] == 1  # ... one at 0.7
    assert hand(picks=["model:shifted", "model:extra"], conf="0.7").json()["items"] == 2

    # an agent sees and asks for the same
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(name, **arguments):
        res = _rpc(hub, "tools/call", {"name": name, "arguments": {"release_id": v1, **arguments}}, token).json()["result"]
        assert not res.get("isError"), res
        return res["structuredContent"]

    (told,) = call("get_label_checks", box_iou=0.6)["evaluations"]
    assert (told["shifted"], told["shifted_let_be"], told["precision"]["best"]) == (1, 1, None)
    assert "points" not in told["precision"]
    (one,) = call("list_release_items", suspect=op_id, mistake="shifted")["items"]
    assert one["id"] == off and one["qa"]["ious"] == marks["ious"]
    call("let_be_label_check", item_id=off, check="shifted")
    assert seen()["shifted"] == 0


def test_boxes_that_are_off_come_by_how_sure_the_model_is(hub, settings, tmp_path, monkeypatch):  # noqa: F811
    """박스가 어긋난 라벨: the surest of the model's boxes first, whatever the overlap, and from how sure on can be asked
    for. Evaluations from before that are filled in when they are looked at: in the background when they are many."""
    import json

    from sqlalchemy import select, update

    from badamoa.hub import checks
    from badamoa.hub.catalog_models import CheckCurve, Item, ItemPrediction, Release, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")  # 320×240
    text = "0 0.3 0.5 0.3 0.3\n0 0.8 0.5 0.2 0.3\n"
    for n in range(6):
        (root / "labels" / "train" / f"train_{n:04d}.txt").write_text(text, encoding="utf-8")
    right, far, near = [0, 0.8, 0.5, 0.2, 0.3], [0, 0.41, 0.5, 0.3, 0.3], [0, 0.37, 0.5, 0.3, 0.3]  # IoU 0.46, 0.62
    said = {
        "train_0000.jpg": ([far, right], [0.55, 0.9]),
        "train_0001.jpg": ([near, right], [0.93, 0.9]),
        "train_0002.jpg": ([far, right], [0.75, 0.9]),
        "train_0003.jpg": ([near, right], [0.78, 0.9]),
        "train_0004.jpg": ([far, [0, 0.86, 0.5, 0.2, 0.3]], [0.62, 0.85]),  # both off
        "train_0005.jpg": ([far, right], [0.4, 0.9]),  # not sure at all
    }
    project = hub.post("/api/projects", json={"name": "확신도"}).json()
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
        images = [{"image": by_name[n][1], "labels": boxes, "scores": scores} for n, (boxes, scores) in said.items()]
        checks.ingest(db, op, json.dumps({"images": images}).encode())
        op_id = op.id
    names = {i: n for n, (i, _) in by_name.items()}

    def listed(**limits):
        found = hub.get(f"/api/releases/{v1}/items", params={"suspect": op_id, "mistake": "shifted", **limits}).json()
        return [names[i["id"]][6:10] for i in found["items"]]

    def told(**limits):
        found = hub.get(f"/api/releases/{v1}/qa", params=limits).json()
        return found["evaluations"][0], found["filling"]

    # by tenths of how sure it is, and of those alike the farthest off
    order = ["0001", "0004", "0002", "0003", "0000"]
    assert listed() == order
    assert listed(box_conf=0.7) == order[:4] and listed(box_conf=0.9) == order[:1]
    assert listed(box_conf=0.7, box_iou=0.5) == ["0002"]
    first, filling = told()
    assert first["shifted"] == 5 and first["box_confs"] == [[0.5, 5], [0.6, 4], [0.7, 4], [0.8, 2], [0.9, 1]] and not filling
    strict, _ = told(box_conf=0.8)
    assert strict["shifted"] == 2 and dict(map(tuple, strict["levels"]["shifted"]))[0.5] == 0
    two = hub.get(f"/api/releases/{v1}/items", params={"suspect": op_id, "mistake": "shifted", "q": "train_0004"}).json()
    marks = two["items"][0]["qa"]
    assert marks["boxes"] == [1, 0] and marks["scores"] == [0.85, 0.62] and marks["note"].startswith("신뢰도 0.85 IoU 0.5")
    body = {"release_id": v1, "name": "확실한 것", "filter": {"suspect": op_id, "mistake": "shifted", "box_conf": 0.8}}
    assert hub.post("/api/label-sets", json=body).json()["items"] == 2

    def before():  # as an evaluation of an older version left it
        with database.session() as db:
            db.execute(update(ItemPrediction).values(box_near_by=None, box_inside_by=None, class_by=None))
            curve = db.get(CheckCurve, op_id)
            curve.data = {k: v for k, v in curve.data.items() if k != checks.MARK}

    before()
    assert listed() == order  # few images: filled in as they are listed
    before()
    assert listed(box_conf=0.8) == order[:2]
    before()
    assert told() == (first, None) and listed() == order  # few images: at once
    before()
    monkeypatch.setattr(checks, "AT_ONCE", 1)
    assert told()[1] == {"done": 0, "total": 5}  # the images with a box off
    with database.session() as db:
        assert checks.ready(db, db.get(Release, v1), wait=True) is None
    assert told() == (first, None) and listed() == order
    database.engine.dispose()


def test_the_checks_tell_how_far_they_got(hub, tmp_path, settings, monkeypatch):  # noqa: F811
    """While a version's checks run (the first time 검수 opens a big one), how far they got is there to read: the
    step and the images judged of those with labels; nothing once they end."""
    from badamoa.hub import qa
    from badamoa.hub.catalog_models import Release
    from badamoa.hub.db import Database

    root = make_yolo(tmp_path / "ds")  # 8 images, 6 with boxes
    project = hub.post("/api/projects", json={"name": "진행"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    seen = []
    measure = qa._measure

    def watched(*args, **kwargs):
        seen.append(qa.progress(v1))
        return measure(*args, **kwargs)

    monkeypatch.setattr(qa, "_measure", watched)
    monkeypatch.setattr(qa, "_fingerprint", lambda db, release: "changed")  # checked again
    database = Database(settings.database_url)
    with database.session() as db:
        qa.run(db, db.get(Release, v1))
    database.engine.dispose()
    assert [(p["running"], p["step"], p["done"], p["total"]) for p in seen[:1]] == [(True, "read", 0, 6)]
    assert len(seen) == 6 and qa.progress(v1) == {"running": False}
    assert hub.get(f"/api/releases/{v1}/qa/progress").json() == {"running": False}


def test_a_version_checked_twice_at_once_is_checked_once(hub, tmp_path, settings, monkeypatch):  # noqa: F811
    """검수 opened while the Hub's background loop checks the same version: the second waits and reads the first's
    result (both used to check it, and the second failed keeping it: UNIQUE constraint failed: qa_runs)."""
    import threading
    import time

    from badamoa.hub import qa
    from badamoa.hub.catalog_models import Release
    from badamoa.hub.db import Database

    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "동시에"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    assert hub.get(f"/api/releases/{v1}/qa").status_code == 200  # checked once as it is
    # which version each image is measured for: the Hubs of the tests before live on for up to 20 seconds, and the
    # background loop of one may check a version of its own meanwhile
    calls, at, measure, run_one = [], threading.local(), qa._measure, qa._run

    def noted(db, release, mine):
        at.release = release.id
        return run_one(db, release, mine)

    def slow(*args, **kwargs):
        calls.append((at.release, threading.current_thread().name))
        time.sleep(0.05)
        return measure(*args, **kwargs)

    monkeypatch.setattr(qa, "_run", noted)
    monkeypatch.setattr(qa, "_measure", slow)
    monkeypatch.setattr(qa, "_fingerprint", lambda db, release: "labels changed")
    database = Database(settings.database_url)
    ended: list[object] = []

    def check():
        try:
            with database.session() as db:
                ended.append(qa.run(db, db.get(Release, v1)).fingerprint)
        except Exception as e:  # noqa: BLE001 - told below
            ended.append(e)

    first = threading.Thread(target=check)
    first.start()
    while not qa.progress(v1)["running"]:
        time.sleep(0.01)
    second = threading.Thread(target=check)
    second.start()
    first.join(30)
    second.join(30)
    database.engine.dispose()
    assert ended == ["labels changed", "labels changed"]
    assert len([1 for release, _ in calls if release == v1]) == 6, calls  # its 6 images with labels, once


def test_several_checks_at_once(hub, tmp_path):  # noqa: F811
    """검수 with several checks picked: the images any of them found, the ones most found first, each saying what
    each check found on it; a labeling set of them; a check that is not one is refused."""
    root = make_yolo(tmp_path / "ds")
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "여럿"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    names = {i["id"]: i["file_name"] for i in hub.get(f"/api/releases/{v1}/items", params={"limit": 200}).json()["items"]}

    both = hub.get(f"/api/releases/{v1}/items", params={"picks": "rule:duplicate,rule:tiny,rule:huge"}).json()
    assert both["total"] == 3
    marked = {names[i["id"]]: sorted(i["qa_by"]) for i in both["items"]}
    assert marked == {
        "train_0000.jpg": ["rule:duplicate"],
        "train_0004.jpg": ["rule:tiny"],
        "train_0005.jpg": ["rule:huge"],
    }
    first = next(i for i in both["items"] if names[i["id"]] == "train_0000.jpg")
    assert first["qa_by"]["rule:duplicate"]["boxes"] == [0, 1] and "qa" not in first
    # an image two of them found comes first
    two = hub.get(f"/api/releases/{v1}/items", params={"picks": "rule:class_overlap,rule:rare_class,rule:tiny"}).json()
    assert two["total"] >= 2 and len(two["items"][0]["qa_by"]) >= len(two["items"][-1]["qa_by"])
    assert hub.get(f"/api/releases/{v1}/items", params={"picks": "rule:nope"}).status_code == 400

    body = {"release_id": v1, "name": "여러 검사", "filter": {"picks": ["rule:duplicate", "rule:tiny"]}, "part_size": 10}
    made = hub.post("/api/label-sets", json=body)
    assert made.status_code == 200, made.text
    assert made.json()["items"] == 2


def test_an_image_two_checks_found_and_judged_right_for_one_stays_for_the_other(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    for path in [*(root / "labels" / "train").iterdir(), *(root / "labels" / "val").iterdir()]:
        path.write_text("", encoding="utf-8")
    both = LABELS["train_0000"] + LABELS["train_0004"]  # an object boxed twice, and a box 1.6 pixels wide
    (root / "labels" / "train" / "train_0000.txt").write_text(both, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "둘에 걸림"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def found(**params):
        page = hub.get(f"/api/releases/{v1}/items", params={"picks": "rule:duplicate,rule:tiny", **params}).json()
        return [sorted(i["qa_by"]) for i in page["items"]]

    assert found() == [["rule:duplicate", "rule:tiny"]] and found(let_be=True) == []
    item = hub.get(f"/api/releases/{v1}/items", params={"check": "tiny"}).json()["items"][0]["id"]
    hub.put(f"/api/releases/{v1}/items/{item}/let-be", json={"check": "duplicate"}).raise_for_status()
    assert found() == [["rule:tiny"]] and found(let_be=True) == [["rule:duplicate"]]


def test_box_checks_count_at_the_thresholds_asked_for(hub, tmp_path):  # noqa: F811
    """The box checks count at the thresholds 검수 asks for (IoU 0.95 · 3 px · 98% by default), with the counts at
    each level beside; the images and the labels framed follow."""
    root = make_yolo(tmp_path / "ds")
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "임계값"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def checks_at(rules=""):
        return {c["id"]: c for c in hub.get(f"/api/releases/{v1}/qa", params={"rules": rules}).json()["checks"]}

    plain = checks_at()  # train_0000: two boxes of a class at IoU 0.97; train_0004: 1.6 px wide; train_0005: all of it
    assert (plain["duplicate"]["limit"], plain["duplicate"]["images"]) == (0.95, 1) and "0.95" in plain["duplicate"]["hint"]
    assert (plain["tiny"]["images"], plain["huge"]["images"]) == (1, 1)
    assert dict(map(tuple, plain["duplicate"]["levels"]))[0.99] == 0 and dict(map(tuple, plain["tiny"]["levels"]))[1] == 0
    strict = checks_at("duplicate:0.99,tiny:1,huge:0.999")
    assert (strict["duplicate"]["images"], strict["tiny"]["images"], strict["huge"]["images"]) == (0, 0, 1)
    assert "IoU 0.99" in strict["duplicate"]["hint"] and checks_at("duplicate:7")["duplicate"]["limit"] == 0.99  # bounded

    def listed(rules):
        return hub.get(f"/api/releases/{v1}/items", params={"check": "duplicate", "rules": rules}).json()

    assert listed("duplicate:0.99")["total"] == 0
    loose = listed("duplicate:0.9")
    assert loose["total"] == 1 and loose["items"][0]["qa"]["boxes"] == [0, 1] and "겹침" in loose["items"][0]["qa"]["note"]
    assert loose["items"][0]["qa"]["limit"] == 0.9


def test_the_list_on_screen_downloads_as_csv_or_txt(hub, tmp_path):  # noqa: F811
    """What the version screen or 검수 lists under its conditions, every image of it, as a file."""
    import csv
    import io

    root = make_yolo(tmp_path / "ds")
    for name, text in LABELS.items():
        (root / "labels" / name.split("_")[0] / f"{name}.txt").write_text(text, encoding="utf-8")
    project = hub.post("/api/projects", json={"name": "목록"}).json()
    v1 = _import(hub, project["id"], root, "v1")

    def rows(**params):
        got = hub.get(f"/api/releases/{v1}/items/list", params={"format": "csv", **params})
        assert got.status_code == 200, got.text
        assert got.headers["content-type"].startswith("text/csv") and "attachment" in got.headers["content-disposition"]
        text = got.content.decode("utf-8-sig")  # a BOM: Excel reads the Korean
        listed = list(csv.DictReader(io.StringIO(text)))
        assert int(got.headers["x-images"]) == len(listed)
        return listed

    every = rows()
    assert len(every) == 8 and every[0]["dataset"] and every[0]["version"] == "v1"
    first = next(r for r in every if r["file_name"] == "train_0000.jpg")
    assert first["split"] == "train" and first["state"] == "labelled" and first["boxes"] == "2"
    assert first["classes"] == "person 2" and first["width"] == "320" and first["server"]
    assert first["path"].replace("\\", "/").endswith("ds/images/train/train_0000.jpg")
    # the version screen's filters
    assert {r["split"] for r in rows(split="val")} == {"val"} and len(rows(split="val")) == 2
    assert [r["file_name"] for r in rows(q="train_000", state="background")] == ["train_0001.jpg", "train_0002.jpg"]
    # 검수: one check, and several at once (the images any of them found)
    assert [r["file_name"] for r in rows(check="duplicate")] == ["train_0000.jpg"]
    assert sorted(r["file_name"] for r in rows(picks="rule:duplicate,rule:tiny")) == ["train_0000.jpg", "train_0004.jpg"]
    # txt: the paths only, one a line
    txt = hub.get(f"/api/releases/{v1}/items/list", params={"format": "txt", "check": "duplicate"})
    assert txt.text.splitlines() == [first["path"]]
    assert hub.get(f"/api/releases/{v1}/items/list", params={"format": "xlsx"}).status_code == 400
    # the page the screen shows comes out as before
    page = hub.get(f"/api/releases/{v1}/items", params={"split": "val", "limit": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1


def test_what_the_checks_found_is_written_a_step_at_a_time(hub, tmp_path, settings, monkeypatch):  # noqa: F811
    from badamoa.hub import catalog, qa
    from badamoa.hub.catalog_models import QaResult, QaRun, QaScore
    from badamoa.hub.db import Database

    project = hub.post("/api/projects", json={"name": "나눠 쓰기"}).json()
    v1 = _import(hub, project["id"], make_yolo(tmp_path / "ds", train=20, size=(20, 14)), "v1")  # nearly all are tiny boxes
    with Database(settings.database_url).session() as db:

        def written() -> tuple:
            found = [(r.check, r.item_id, r.boxes, r.note) for r in db.query(QaResult).filter_by(release_id=v1)]
            scores = [(r.check, r.item_id, r.score, r.labels) for r in db.query(QaScore).filter_by(release_id=v1)]
            return sorted(found), sorted(scores), dict(db.get(QaRun, v1).counts)

        release = catalog.get_release(db, v1)
        qa.run(db, release)
        db.commit()
        whole = written()
        assert len(whole[1]) > 10
        # ---- small steps give the same, over what is there already
        monkeypatch.setattr(qa, "STEP", 3)
        db.get(QaRun, v1).fingerprint = "older labels"
        db.commit()
        steps = []
        monkeypatch.setattr(qa.time, "sleep", steps.append)
        assert qa.is_fresh(db, release) is False
        qa.run(db, release)
        assert written() == whole and len(steps) > len(whole[1]) / 3 and qa.is_fresh(db, release)
        db.commit()

        # ---- a Hub that stops in the middle leaves nothing that passes for done, and the next one makes it anew
        db.get(QaRun, v1).fingerprint = "older labels"
        db.commit()

        def stops(_):
            raise KeyboardInterrupt

        monkeypatch.setattr(qa.time, "sleep", stops)
        with pytest.raises(KeyboardInterrupt):
            qa.run(db, release)
        db.rollback()
        db.expire_all()
        assert db.get(QaRun, v1).fingerprint.startswith(qa.WRITING) and not qa.is_fresh(db, release)
        monkeypatch.setattr(qa.time, "sleep", lambda _: None)
        assert qa.fill_runs(db) == 1 and written() == whole and qa.fill_runs(db) == 0

        # ---- inside a savepoint all of it is one step, kept or undone with the rest
        db.get(QaRun, v1).fingerprint = "older labels"
        db.commit()
        steps.clear()
        monkeypatch.setattr(qa.time, "sleep", steps.append)
        with pipelines._savepoint(db) as point:
            qa.run(db, release)
            assert written() == whole and not steps
            point.rollback()
        db.rollback()
        db.expire_all()
        assert db.get(QaRun, v1).fingerprint == "older labels"


def test_what_is_fixed_leaves_a_model_checks_list_by_itself(hub, settings, tmp_path, monkeypatch):  # noqa: F811
    """A model's findings are of the labels as they are in the version looked at, not of those it was evaluated with:
    fixed and saved, an image leaves the lists and the counts of the work in progress (and of the version made of it)
    without 문제 없음; the version evaluated stays as it was; a label made wrong since is found."""
    import json

    from sqlalchemy import func, select

    from badamoa.hub import checks
    from badamoa.hub.catalog_models import Item, ItemRecheck, Release, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import ModelJob, ModelVersion

    root = make_yolo(tmp_path / "ds")  # 320×240
    truth, extra = "0 0.5 0.5 0.3 0.3\n", "1 0.1 0.1 0.1 0.1\n"
    for n, text in enumerate([truth, truth + extra, truth, truth]):
        (root / "labels" / "train" / f"train_{n:04d}.txt").write_text(text, encoding="utf-8")
    drawn = [0, 0.5, 0.5, 0.3, 0.3]
    said = {
        "train_0000.jpg": [[0, 0.62, 0.5, 0.3, 0.3]],  # the label's box is off
        "train_0001.jpg": [drawn],  # a label it does not find
        "train_0002.jpg": [drawn, [1, 0.1, 0.1, 0.1, 0.1]],  # an object without a label
        "train_0003.jpg": [drawn],  # nothing
    }
    project = hub.post("/api/projects", json={"name": "고친 것"}).json()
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
        images = [{"image": by_name[n][1], "labels": boxes, "scores": [0.97] * len(boxes)} for n, boxes in said.items()]
        checks.ingest(db, op, json.dumps({"images": images}).encode())
        op_id = op.id
    off, stray, bare, fine = (by_name[f"train_{n:04d}.jpg"][0] for n in range(4))

    def listed(release, **asked):
        found = hub.get(f"/api/releases/{release}/items", params={"suspect": op_id, **asked}).json()
        assert found["total"] == len(found["items"])
        # whatever is listed has something to show
        assert not (asked.get("mistake") or asked.get("picks")) or all(i.get("qa") or i.get("qa_by") for i in found["items"])
        return {i["id"] for i in found["items"]}

    def counts(release):
        found = hub.get(f"/api/releases/{release}/qa").json()["evaluations"][0]
        return {kind: found[kind] for kind in ("shifted", "missed", "extra")}

    def board():  # the first screen's numbers, kept while nothing changed: of the work in progress, or the newest version
        (card,) = hub.get("/api/boards/review").json()["datasets"]
        return {kind: card["evaluation"][kind] for kind in ("shifted", "missed", "extra")}

    def fix(release, item, boxes):
        at = hub.get(f"/api/releases/{release}/items/{item}").json()["edit"]["revision_id"]
        body = {"boxes": boxes, "hidden": [], "parent_revision_id": at}
        res = hub.put(f"/api/releases/{release}/items/{item}/labels", json=body)
        assert res.status_code == 200, res.text
        return res.json()["release_id"]

    kinds = {"shifted": off, "missed": stray, "extra": bare}
    assert counts(v1) == board() == board() == {"shifted": 1, "missed": 1, "extra": 1}
    draft = fix(v1, off, [[0, 0.61, 0.5, 0.3, 0.3]])
    assert counts(draft) == {"shifted": 0, "missed": 1, "extra": 1} and listed(draft, mistake="shifted") == set()
    assert listed(draft, picks="model:shifted,model:missed") == {stray}  # several checks at once
    fix(draft, stray, [drawn])
    assert counts(draft) == board() == {"shifted": 0, "missed": 0, "extra": 1}
    fix(draft, bare, [drawn, [1, 0.1, 0.1, 0.1, 0.1]])
    assert counts(draft) == board() == {"shifted": 0, "missed": 0, "extra": 0}
    for kind, item in kinds.items():
        assert listed(draft, mistake=kind) == listed(draft, mistake=kind, classes="0,1") == set()
        assert listed(v1, mistake=kind) == {item}  # its labels are as they were
    assert counts(v1) == {"shifted": 1, "missed": 1, "extra": 1}

    # a label made wrong since is found, and handed out; put right again it is gone
    fix(draft, fine, [[0, 0.62, 0.5, 0.3, 0.3]])
    assert counts(draft)["shifted"] == board()["shifted"] == 1 and listed(draft, mistake="shifted") == {fine}
    assert listed(draft, mistake="shifted", classes="0") == {fine} and listed(draft, mistake="shifted", classes="1") == set()
    body = {"release_id": draft, "name": "묶음", "filter": {"suspect": op_id, "mistake": "shifted"}}
    assert hub.post("/api/label-sets", json=body).json()["items"] == 1
    hub.put(f"/api/releases/{draft}/items/{fine}/let-be", json={"check": "shifted"})  # judged right: of these labels only
    assert counts(draft)["shifted"] == board()["shifted"] == 0
    assert listed(draft, mistake="shifted", let_be=True) == {fine}
    hub.delete(f"/api/releases/{draft}/items/{fine}/let-be", params={"check": "shifted"})  # taken back
    assert counts(draft)["shifted"] == board()["shifted"] == 1
    hub.put(f"/api/releases/{draft}/items/{fine}/let-be", json={"check": "shifted"})
    assert board()["shifted"] == 0
    fix(draft, fine, [[0, 0.61, 0.5, 0.3, 0.3]])
    assert counts(draft)["shifted"] == 1

    # many at once go in the background; the old list stays on screen until then
    with database.session() as db:
        checks.forget(db, [op_id])
    monkeypatch.setattr(checks, "AT_ONCE", 1)
    assert hub.get(f"/api/releases/{draft}/qa").json()["filling"] == {"done": 0, "total": 4}
    with database.session() as db:
        assert checks.ready(db, db.get(Release, draft), wait=True) is None
    assert counts(draft) == {"shifted": 1, "missed": 0, "extra": 0}

    # made a version, it counts the same, also once the evaluation is sent again (split by split)
    made = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"})
    assert made.status_code in (200, 201), made.text
    assert counts(draft) == {"shifted": 1, "missed": 0, "extra": 0} and listed(draft, mistake="shifted") == {fine}
    monkeypatch.setattr(checks, "AT_ONCE", 100)
    with database.session() as db:
        for part in (images[:2], images[2:]):
            checks.ingest(db, db.get(ModelJob, op_id), json.dumps({"images": part}).encode())
            db.commit()
            assert checks.ready(db, db.get(Release, draft)) is None
    assert counts(draft) == {"shifted": 1, "missed": 0, "extra": 0} and listed(draft, mistake="missed") == set()
    # the same images predicted otherwise: as many of them, the numbers new all the same
    assert board()["extra"] == 0
    images[3]["labels"], images[3]["scores"] = [*images[3]["labels"], [1, 0.9, 0.9, 0.1, 0.1]], [0.97, 0.97]
    with database.session() as db:
        checks.ingest(db, db.get(ModelJob, op_id), json.dumps({"images": images}).encode())
    assert counts(draft)["extra"] == board()["extra"] == 1
    # the evaluation deleted, nothing of it is left
    assert hub.delete(f"/api/model-ops/{op_id}").status_code in (200, 204)
    with database.session() as db:
        assert db.scalar(select(func.count()).select_from(ItemRecheck)) == 0
    database.engine.dispose()


def test_every_setting_lists_what_judging_each_image_finds(hub, settings, tmp_path):  # noqa: F811
    """The stored values answer any setting, by the hundredth: what SQL lists is what looking at each image finds."""
    import json
    import random

    from sqlalchemy import select

    from badamoa.hub import checks
    from badamoa.hub.catalog_models import Item, ItemPrediction, ReleaseItem
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import ModelJob, ModelVersion

    chance = random.Random(7)
    root = make_yolo(tmp_path / "ds", train=40)
    drawn = {}
    for n in range(40):
        labels, said = [], []
        for at in (0.2, 0.5, 0.8):
            size = chance.choice((0.1, 0.2))
            labels.append([chance.randrange(2), at, 0.5, size, size])
            off = chance.choice((0.0, 0.01, 0.02, 0.05)) * size * 5
            wide = size * chance.choice((1, 1, 1.05, 0.5))
            said.append(([chance.randrange(2), at + off, 0.5, wide, size], round(chance.uniform(0.3, 1), 4)))
        text = "\n".join(" ".join(map(str, b)) for b in labels)
        (root / "labels" / "train" / f"train_{n:04d}.txt").write_text(text + "\n", encoding="utf-8")
        drawn[f"train_{n:04d}.jpg"] = said
    project = hub.post("/api/projects", json={"name": "모든 기준"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    database = Database(settings.database_url)
    with database.session() as db:
        of_version = select(Item).join(ReleaseItem, ReleaseItem.item_id == Item.id).where(ReleaseItem.release_id == v1)
        shas = {i.file_name: i.sha256 for i in db.scalars(of_version)}
        model = ModelVersion(project_id=project["id"], name="m", version=1, blob="0" * 64, trainer="yolo", task="detect")
        db.add(model)
        db.flush()
        op = ModelJob(model_id=model.id, kind="eval", release_id=v1, params={"split": "train"})
        db.add(op)
        db.flush()
        images = [
            {"image": shas[name], "labels": [b for b, _ in said], "scores": [s for _, s in said]}
            for name, said in drawn.items()
        ]
        assert checks.ingest(db, op, json.dumps({"images": images}).encode()) == 40
        db.commit()
        rows = db.scalars(select(ItemPrediction).where(ItemPrediction.op_id == op.id)).all()
        ids = [row.item_id for row in rows]
        truths, sizes = checks._truths(db, v1, ids), checks._sizes(db, ids)
        seen = set()
        for _ in range(150):
            asked = {
                "conf": chance.randint(25, 99) / 100, "reclass_conf": chance.randint(25, 99) / 100,
                "class_iou": chance.randint(50, 99) / 100, "box_iou": chance.randint(10, 95) / 100,
                "box_conf": chance.randint(50, 99) / 100, "box_inside": chance.random() < 0.5,
            }  # fmt: skip
            counting = checks.rule(**asked)
            assert all(counting[k] == v for k, v in asked.items() if k != "box_inside")
            each = {
                r.item_id: checks.judge(r.labels, r.scores, truths[r.item_id], counting, None, None, sizes[r.item_id])
                for r in rows
            }
            for kind in ("extra", "reclass", "shifted"):
                listed = set(db.scalars(checks.found_on(v1, op.id, checks.over(kind, counting))))
                assert listed == {i for i, found in each.items() if found[kind]}, (kind, asked)
                seen.add((kind, bool(listed)))
            inside = set(db.scalars(checks.found_on(v1, op.id, checks.only_inside({**counting, "box_inside": 1.0}))))
            wide = checks.rule(**{**asked, "box_inside": True})
            for r in rows:
                found = checks.judge(r.labels, r.scores, truths[r.item_id], wide, None, None, sizes[r.item_id])["pairs"]
                assert (r.item_id in inside) == bool(found and all(within for *_, within in found)), asked
        assert {("reclass", True), ("shifted", True), ("shifted", False)} <= seen
    database.engine.dispose()
