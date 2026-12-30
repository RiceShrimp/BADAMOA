"""What an installed labeler's run found, as a basis of 검수: held against the labels there now, whoever changed them;
into the work in progress and back out; the runs of before."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from test_modules import KEEP, NAME, boxes_of, call, ended, install, start, until
from test_training import INIT, _logs, _rpc, _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.hub import findings, module_put
from badamoa.hub.db import Database
from badamoa.hub.findings import Answer, Labels, judge

CHECKING = {"mode": "check", "map": {**KEEP["map"], "dog": ["car"]}}
CAR, BUS = [0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]


# ---- one image ---------------------------------------------------------------------------------------------


def labels(number, *of, source="human:kim", parent=None, hidden=()):
    return Labels(number, [n for n, _ in of], [list(b) for _, b in of], [list(h) for h in hidden], source, parent)


def answer(row, found=(), names=("car", "bus"), **more):
    return Answer(row, list(found), list(names), source="model:labeler 1.0.0", **more)


def kinds(found):
    return [(f["key"], f["check"], f["at"], f["s"]) for f in found]


def test_a_label_the_run_proposes_is_missing_then_fresh_then_nothing():
    read = labels(10, ("car", CAR), source="import:a")
    said = answer({"labels": [[0, *CAR], [1, *BUS]], "by": ["original", "model"], "scores": [None, 0.7]})
    # not put in: there is no label for it; how sure the model was says how much it counts
    assert judge(said, read, read) == (
        [{"key": "l1", "check": "extra", "s": 0.7, "kind": "missing", "at": None, "box": BUS, "name": "bus", "p": 0.7}],
        False,
    )
    # put in: a label nobody has looked at, the less sure the model the more to doubt
    ours = labels(20, ("car", CAR), ("bus", BUS), source="model:labeler 1.0.0", parent=10)
    said.put = 20
    found, mine = judge(said, read, ours)
    assert mine and kinds(found) == [("l1", "fresh", 1, 0.3)]
    # a person saved the image: looked at, whatever they changed in it
    assert judge(said, read, labels(21, ("car", CAR), ("bus", BUS), parent=20)) == ([], True)
    assert judge(said, read, labels(21, ("car", CAR), parent=20)) == ([], True)
    # tidied by itself: nobody looked at it
    tidied = labels(21, ("bus", BUS), source="tidy:abc", parent=20)
    assert kinds(judge(said, read, tidied)[0]) == [("l1", "fresh", 0, 0.3)]
    # drawn by somebody without the run: settled too; of another class at that place is an answer as well
    said.put = None
    assert judge(said, read, labels(11, ("car", CAR), ("bus", BUS)))[0] == []
    assert judge(said, read, labels(11, ("car", CAR), ("car", BUS)))[0] == []
    # said to be nothing
    said.said = {"l1"}
    assert judge(said, read, read) == ([], False)


@pytest.mark.parametrize(
    ("found", "check", "settled"),
    [
        ({"kind": "ghost", "to": None}, "missed", []),
        ({"kind": "class", "to": 1}, "reclass", [("bus", CAR)]),
        ({"kind": "shift", "to": None, "box": [0.35, 0.3, 0.2, 0.2]}, "shifted", [("car", [0.35, 0.3, 0.2, 0.2])]),
        ({"kind": "size", "to": None}, "boxes", [("car", [0.3, 0.3, 0.3, 0.3])]),
    ],
)
def test_what_is_wrong_with_a_label_is_settled_by_the_labels(found, check, settled):
    read = labels(10, ("car", CAR))
    said = answer(
        {"labels": [[0, *CAR]], "by": ["original"], "scores": [None]},
        [{"score": 0.6, "box": CAR, "label": 0, **found}],
    )
    assert kinds(judge(said, read, read)[0]) == [("f0", check, 0, 0.6)]
    # another label of the image changed: it stands, and names the label by its number now
    assert kinds(judge(said, read, labels(12, ("bus", BUS), ("car", CAR)))[0]) == [("f0", check, 1, 0.6)]
    assert judge(said, read, labels(12, *settled))[0] == []
    assert judge(said, read, labels(12))[0] == []  # deleted


def test_a_double_and_a_size_the_rule_checks_find_themselves_are_not_counted_twice():
    near, same = [0.32, 0.3, 0.2, 0.2], [0.301, 0.3, 0.2, 0.2]
    row = {"labels": [[0, *CAR], [0, *near]], "by": ["original"] * 2, "scores": [None] * 2}
    double = [{"kind": "double", "score": 0.7, "box": near, "label": 1, "to": None}]
    pair = labels(10, ("car", CAR), ("car", near))
    assert kinds(judge(answer(row, double), pair, pair)[0]) == [("f0", "boxes", 1, 0.7)]
    assert judge(answer(row, double), pair, labels(11, ("car", near)))[0] == []  # one of the two is gone
    row["labels"][1] = [0, *same]
    double[0]["box"] = same
    pair = labels(10, ("car", CAR), ("car", same))
    assert judge(answer(row, double), pair, pair)[0] == []  # 같은 물체에 박스 둘 has it
    dot = [0.5, 0.5, 0.002, 0.002]
    tiny = answer({"labels": [[0, *dot]], "by": ["original"]}, [{"kind": "size", "score": 0.9, "box": dot, "label": 0}])
    one = labels(10, ("car", dot))
    assert judge(tiny, one, one, (640, 480))[0] == [] and len(judge(tiny, one, one, (4000, 4000))[0]) == 1


def test_boxes_it_was_not_sure_of_and_labels_it_could_not_name():
    read = labels(10, ("wagon", CAR), source="import:a")
    row = {"labels": [], "unsure": [[0, *CAR, 0.0], [1, *BUS, 0.4]], "among": [[0, 1], None], "was": ["wagon", None]}
    said = answer(row)
    first, second = judge(said, read, read)[0]
    assert first["check"] == second["check"] == "unsure" and (first["s"], second["s"]) == (1.0, 0.4)
    assert (first["at"], first["was"], first["among"]) == (0, "wagon", ["car", "bus"]) and second["at"] is None
    # put in with their places hidden: still open, until a person looked
    said.put = 20
    ours = labels(20, ("wagon", CAR), source=said.source, parent=10, hidden=[BUS])
    assert [f["key"] for f in judge(said, read, ours)[0]] == ["u0", "u1"]
    named = labels(21, ("car", CAR), source="tidy:x", parent=20)
    assert [f["key"] for f in judge(said, read, named)[0]] == ["u1"]
    assert judge(said, read, labels(22, ("wagon", CAR), parent=20))[0] == []


def test_what_a_person_decided_in_the_run_itself_counts():
    read = labels(10, ("car", CAR), ("car", BUS), source="import:a")
    row = {
        "labels": [[0, *CAR], [0, *BUS], [1, 0.5, 0.1, 0.1, 0.1]], "by": ["original", "original", "model"],
        "scores": [None, None, 0.9], "unsure": [[0, 0.1, 0.9, 0.1, 0.1, 0.4]],
    }  # fmt: skip
    # one label given another class, one taken away, the run's own refused, one drawn: not put in yet
    drawn = [0.1, 0.1, 0.1, 0.1]
    said = answer(row, decision={"labels": [[1, *CAR], [1, *drawn]], "hide": [], "open": []})
    found = judge(said, read, read)[0]
    assert [(f["key"], f["check"], f["at"]) for f in found] == [
        ("d0", "reclass", 0), ("d1", "extra", None), ("g1", "missed", 1),
    ]  # fmt: skip
    assert found[0]["to"] == "bus" and all(f["s"] == 1.0 for f in found)
    # put in as decided: nothing left, for a person has been through it
    said.put = 20
    assert judge(said, read, labels(20, ("bus", CAR), ("bus", drawn), source="human:kim", parent=10)) == ([], True)


# ---- a run in a dataset --------------------------------------------------------------------------------------


def run_of(hub, release, act="", compare=KEEP, **more):  # noqa: F811
    run_id = start(hub, release["id"], act=act, compare=compare, **more)
    run = ended(hub, run_id)
    assert run["state"] == "done", run["error"]
    return run_id


def stands(hub, run_id):  # noqa: F811
    return hub.get(f"/api/autolabel/runs/{run_id}").json()["stands"]


def put(hub, run_id):  # noqa: F811
    answered = hub.post(f"/api/autolabel/runs/{run_id}/put")
    assert answered.status_code == 200, answered.text
    return until(lambda: stands(hub, run_id), lambda s: s["in_draft"] or (s["putting"] or {}).get("error"))


def checks_of(hub, release_id, run_id, **more):  # noqa: F811
    found = hub.get(f"/api/releases/{release_id}/qa", params={"basis": run_id, **more})
    assert found.status_code == 200, found.text
    return found.json()


def cards(hub, release_id, run_id, **more):  # noqa: F811
    run = checks_of(hub, release_id, run_id, **more)["run"]
    assert run["judging"] is None
    return {k: v["images"] for k, v in run["checks"].items() if v["images"]}


def items(hub, release_id, **params):  # noqa: F811
    found = hub.get(f"/api/releases/{release_id}/items", params={"limit": 100, **params})
    assert found.status_code == 200, found.text
    return found.json()


def labels_there(hub, release_id, item_id):  # noqa: F811
    detail = hub.get(f"/api/releases/{release_id}/items/{item_id}").json()
    return next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])["boxes"]


def save(hub, release_id, item_id, boxes):  # noqa: F811
    done = hub.put(f"/api/releases/{release_id}/items/{item_id}/labels", json={"boxes": boxes})
    assert done.status_code == 200, done.text


def test_put_in_looked_at_in_the_review_and_taken_back(hub, release):  # noqa: F811
    install(hub)
    until(lambda: call(hub, "module.describe", server=hub.node_id), lambda d: d["state"] != "running")
    run_id = run_of(hub, release)
    before = boxes_of(hub, release["id"])
    now = stands(hub, run_id)
    assert now["in_draft"] is None and not now["only_checked"] and now["blocked"] == "" and now["missing_classes"] == []
    assert now["review"] == release["id"]
    shown = hub.get(f"/api/autolabel/runs/{run_id}/samples").json()
    assert len(shown["most"]) == 5 and shown["doubt"] and shown["most"][0]["thumb"]
    ids = [i["id"] for part in shown.values() for i in part]
    assert len(ids) == len(set(ids))
    counts = [len(i["row"]["labels"]) for i in shown["most"]]
    assert counts == sorted(counts, reverse=True)

    # ---- on the version, before it is in: what it proposes is missing there
    (offered,) = checks_of(hub, release["id"], run_id)["runs"]
    assert offered["id"] == run_id and offered["models"] == ["Boxes"] and offered["images"] == 8
    assert not offered["in_draft"] and offered["created_at"]
    assert cards(hub, release["id"], run_id) == {"extra": 8, "unsure": 4}

    # ---- in: new labels nobody has looked at
    now = put(hub, run_id)
    draft = now["review"]
    assert draft != release["id"] and now["in_draft"]["images"] == 8 and now["in_draft"]["by"] == "admin"
    assert cards(hub, draft, run_id) == {"fresh": 8, "unsure": 4}
    assert checks_of(hub, draft, run_id)["draft"] == {"edited": 8, "left": 8}
    fresh = items(hub, draft, suspect=run_id, mistake="fresh")
    assert fresh["total"] == 8 and fresh["items"][0]["qa"]["scores" if "scores" in fresh["items"][0]["qa"] else "boxes"]
    one = fresh["items"][0]["id"]
    found = hub.get(f"/api/releases/{draft}/items/{one}/findings", params={"run": run_id}).json()
    (new,) = [f for f in found["findings"] if f["check"] == "fresh"]
    assert found["looked"] and new["p"] == 0.9 and new["s"] == pytest.approx(0.1) and new["cls"] is not None
    # how doubtful: at 0.5 and more none of these
    assert "fresh" not in cards(hub, draft, run_id, least="fresh:0.5")
    assert checks_of(hub, draft, run_id)["run"]["checks"]["fresh"]["levels"] == [[0.8, 0], [0.5, 0], [0.0, 8]]
    assert items(hub, draft, suspect=run_id, mistake="fresh", least="fresh:0.5")["total"] == 0

    # ---- somebody goes through one image, elsewhere: looked at
    *rest, (cls, x, y, w, h) = labels_there(hub, draft, one)
    save(hub, draft, one, [*rest, [cls, x, y, w * 0.8, h]])
    assert cards(hub, draft, run_id)["fresh"] == 7 and checks_of(hub, draft, run_id)["draft"]["left"] == 7
    # another: 문제 없음 for the image, and a word on one finding of a third
    two, three = (i["id"] for i in fresh["items"][1:3])
    assert hub.put(f"/api/releases/{draft}/items/{two}/let-be", json={"check": "fresh"}).status_code == 200
    first = hub.get(f"/api/releases/{draft}/items/{three}/findings", params={"run": run_id}).json()["findings"]
    keys = [f["key"] for f in first]
    settle = f"/api/releases/{draft}/items/{three}/findings/settle"
    assert hub.post(settle, json={"run": run_id, "keys": keys}).json()["findings"] == []
    after = checks_of(hub, draft, run_id)["run"]["checks"]["fresh"]
    assert (after["images"], after["let_be"]) == (5, 1)
    assert hub.post(settle, json={"run": run_id, "keys": keys, "undo": True}).json()["findings"] == first
    assert cards(hub, draft, run_id)["fresh"] == 6

    # ---- back out: all but the one a person changed, which is told
    done = hub.post(f"/api/autolabel/runs/{run_id}/undo").json()
    assert (done["images"], done["kept"], done["edited"]) == (7, 1, 1)
    again = boxes_of(hub, done["release"])
    changed = [n for n in before if again[n][2] != before[n][2] or again[n][1] != before[n][1]]
    assert len(changed) == 1
    now = stands(hub, run_id)
    assert now["in_draft"] is None and hub.post(f"/api/autolabel/runs/{run_id}/undo").status_code == 409
    assert hub.get(f"/api/autolabel/runs/{run_id}").json()["applied"] == 0
    # and in once more: the changed image stays as the person left it
    now = put(hub, run_id)
    assert now["in_draft"]["images"] == 7 and now["in_draft"]["skipped"] == 1


def test_classes_the_dataset_lacks_come_with_it_and_go_with_it(hub, release):  # noqa: F811
    install(hub)
    labels_ = [{"name": "wheel", "words": ["wheel"], "from": {"boxes": ["person"]}}]
    run_id = run_of(hub, release, compare=None, labels=labels_)
    now = stands(hub, run_id)
    assert now["missing_classes"] == ["wheel"] and now["blocked"] == ""  # said before it happens
    now = put(hub, run_id)
    assert now["in_draft"]["added_classes"] == ["wheel"] and now["in_draft"]["images"] == 8
    classes = lambda r: [c["name"] for c in hub.get(f"/api/releases/{r}").json()["label_space"]["classes"]]  # noqa: E731
    assert "wheel" in classes(now["review"]) and "wheel" not in classes(release["id"])
    done = hub.post(f"/api/autolabel/runs/{run_id}/undo").json()
    assert done["classes"] == ["wheel"] and done["edited"] == 0 and "wheel" not in classes(done["release"])


def test_a_run_that_only_checked_changes_no_label(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release, act="finds", compare=CHECKING)
    now = stands(hub, run_id)
    assert now["only_checked"] and now["blocked"] == "" and now["review"] == release["id"]
    refused = hub.post(f"/api/autolabel/runs/{run_id}/put")
    assert refused.status_code == 409 and "점검만" in refused.json()["detail"]
    found = cards(hub, release["id"], run_id)
    assert set(found) == {"missed", "reclass", "shifted", "boxes", "extra"} and sum(found.values()) == 8
    # several cards at once, with a rule check, and only this run's images
    several = items(hub, release["id"], suspect=run_id, picks="model:missed,model:boxes,rule:unlabelled", only_run=True)
    assert several["total"] >= found["missed"] + found["boxes"]
    assert hub.get(
        f"/api/releases/{release['id']}/items", params={"picks": "model:fresh", "suspect": "nope"}
    ).status_code == 404  # fmt: skip
    # a labeling set of one card, and a list to download
    body = {"release_id": release["id"], "name": "다시 볼 것", "filter": {"suspect": run_id, "mistake": "missed"}}
    made = hub.post("/api/label-sets", json=body)
    assert made.status_code == 200, made.text
    assert made.json()["items"] == found["missed"]
    asked = {"suspect": run_id, "mistake": "missed", "only_run": True, "format": "csv"}
    listed = hub.get(f"/api/releases/{release['id']}/items/list", params=asked)
    assert listed.status_code == 200 and len(listed.text.strip().splitlines()) == found["missed"] + 1
    # the wrong class put right in another screen: settled there and then
    (item, *_) = items(hub, release["id"], suspect=run_id, mistake="reclass")["items"]
    (f,) = hub.get(f"/api/releases/{release['id']}/items/{item['id']}/findings", params={"run": run_id}).json()["findings"]
    boxes = labels_there(hub, release["id"], item["id"])
    boxes[f["at"]][0] = f["to_cls"]  # (the first label the run read is of another class now)
    save(hub, release["id"], item["id"], boxes)
    draft = stands(hub, run_id)["review"]
    assert cards(hub, draft, run_id).get("reclass", 0) == found["reclass"] - 1
    # the version it ran on is as it was: there it still stands
    assert cards(hub, release["id"], run_id) == found


def test_thrown_away_and_taken_back(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    drop = f"/api/autolabel/runs/{run_id}/drop"
    assert hub.post(drop, json={}).json()["dropped_at"]
    assert hub.get(f"/api/autolabel/runs/{run_id}").json()["dropped"]
    assert checks_of(hub, release["id"], "")["runs"] == []
    assert hub.post(f"/api/autolabel/runs/{run_id}/put").status_code == 409
    assert hub.post(drop, json={"back": True}).json()["dropped_at"] is None
    put(hub, run_id)
    refused = hub.post(drop, json={})
    assert refused.status_code == 409 and "먼저 되돌린" in refused.json()["detail"]
    assert {"module.drop", "module.take_back"} <= {a["action"] for a in hub.get("/api/activity").json()}


def test_a_record_deleted_for_good(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    put(hub, run_id)
    checks_of(hub, stands(hub, run_id)["review"], run_id)
    refused = hub.delete(f"/api/autolabel/runs/{run_id}")
    assert refused.status_code == 409 and "작업 중" in refused.json()["detail"]
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").status_code == 200
    other = run_of(hub, release)
    assert hub.delete(f"/api/autolabel/runs/{run_id}").json() == {"ok": True}
    assert hub.get(f"/api/autolabel/runs/{run_id}").status_code == 404
    assert hub.delete(f"/api/autolabel/runs/{run_id}").status_code == 404
    left = Database(f"sqlite:///{hub.hub_home / 'hub.db'}")
    with left.session() as db:
        for table in ("module_run_items", "run_findings", "run_looks", "run_verdicts"):
            assert db.execute(text(f"SELECT count(*) FROM {table} WHERE run_id = :r"), {"r": run_id}).scalar() == 0
        assert db.execute(text("SELECT count(*) FROM module_run_items WHERE run_id = :r"), {"r": other}).scalar() > 0
    listed = hub.get("/api/autolabel/runs", params={"engines": True, "project_id": release["project_id"]}).json()
    assert [r["id"] for r in listed] == [other]
    said = hub.get("/api/activity/feed?limit=5").json()
    assert any("오토라벨 기록을 지웠습니다" in str(a) for a in said)


def test_with_the_labeler_off_after_a_version_and_on_an_older_one(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    assert hub.patch(f"/api/modules/{NAME}", json={"enabled": False}).status_code == 200
    draft = put(hub, run_id)["review"]  # it needs no labeler to go in, to be looked at or to come back out
    assert cards(hub, draft, run_id) == {"fresh": 8, "unsure": 4}
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").json()["images"] == 8
    draft = put(hub, run_id)["review"]
    done = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"})
    assert done.status_code == 200, done.text
    version = done.json()["release_id"]
    refused = hub.post(f"/api/autolabel/runs/{run_id}/undo")
    assert refused.status_code == 409 and "버전으로 확정" in refused.json()["detail"]
    now = stands(hub, run_id)
    assert now["versions"] == [{"release": version, "version": "v2", "images": 8}] and now["review"] == version
    # both versions can be looked at by it, each by its own labels; not one of another dataset
    assert cards(hub, version, run_id) == {"fresh": 8, "unsure": 4}
    assert cards(hub, release["id"], run_id) == {"extra": 8, "unsure": 4}
    assert hub.get(f"/api/releases/{version}/qa", params={"basis": "nope"}).status_code == 404


def test_what_was_decided_in_the_run_before_goes_in_and_counts(hub, release):  # noqa: F811
    """As it was done in the run's own large view: some images decided, the others not, nothing put in."""
    install(hub)
    run_id = run_of(hub, release, act="finds", compare=CHECKING)
    rows = call(hub, "runs.images", id=run_id, filter="findings:ghost")["items"]
    row = rows[0]
    kept = [box for n, box in enumerate(row["row"]["labels"]) if n != row["findings"][0]["label"]]
    call(hub, "runs.decide", id=run_id, image=row["id"], decision={"labels": kept, "hide": []})
    now = stands(hub, run_id)
    assert now["decided"] == 1 and now["only_checked"]
    found = hub.get(f"/api/releases/{release['id']}/items/{row['id']}/findings", params={"run": run_id}).json()["findings"]
    assert [(f["check"], f["s"]) for f in found] == [("missed", 1.0)]  # it waits, as sure as a person is
    now = put(hub, run_id)
    assert now["in_draft"]["images"] == 1  # that image and no other
    found = hub.get(f"/api/releases/{now['review']}/items/{row['id']}/findings", params={"run": run_id}).json()["findings"]
    assert found == []


def test_many_images_are_judged_beside_while_the_counts_grow(hub, release, settings, monkeypatch):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    monkeypatch.setattr(findings, "AT_ONCE", 2)
    monkeypatch.setattr(findings, "CHUNK", 3)
    with Database(settings.database_url).session() as db:
        findings.forget(db, [run_id])
    first = checks_of(hub, release["id"], run_id)["run"]
    assert first["judging"] is None or first["judging"]["total"] == 8
    done = until(lambda: checks_of(hub, release["id"], run_id)["run"], lambda r: r["judging"] is None, 20)
    assert done["images"] == 8 and done["checks"]["extra"]["images"] == 8


def test_putting_goes_on_where_it_was_broken_off(hub, release, monkeypatch):  # noqa: F811
    from badamoa.hub import modules  # noqa: PLC0415

    install(hub)
    run_id = run_of(hub, release)
    monkeypatch.setattr(modules, "BATCH", 3)
    whole, calls = modules._draft_batch, []

    def breaks(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("the disk is full")
        return whole(*args, **kwargs)

    monkeypatch.setattr(modules, "_draft_batch", breaks)
    now = put(hub, run_id)
    assert now["in_draft"] is None and "이어서" in now["putting"]["error"]
    # half in: it can go on, or come back out; not be thrown away as if it were not there
    assert now["partial"] == 3 and hub.post(f"/api/autolabel/runs/{run_id}/drop", json={}).status_code == 409
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").json()["images"] == 3
    assert stands(hub, run_id)["partial"] == 0
    calls.clear()
    assert put(hub, run_id)["partial"] == 3
    now = put(hub, run_id)
    assert now["in_draft"]["images"] == 5 and now["putting"] is None and now["partial"] == 0
    # all it put in comes back out, the part before the break too
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").json()["images"] == 8
    assert module_put._putting.get(run_id) is None


def test_one_save_is_undone_as_if_it_had_not_been(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    draft = put(hub, run_id)["review"]
    item = items(hub, draft, suspect=run_id, mistake="fresh")["items"][0]["id"]
    before = hub.get(f"/api/releases/{draft}/items/{item}").json()["revision_id"]
    *rest, (cls, x, y, w, h) = labels_there(hub, draft, item)
    save(hub, draft, item, [*rest, [cls, x, y, w * 0.8, h]])
    after = hub.get(f"/api/releases/{draft}/items/{item}").json()["revision_id"]
    assert cards(hub, draft, run_id)["fresh"] == 7
    back = f"/api/releases/{draft}/items/{item}/undo"
    assert hub.post(back, json={"now": before, "to": before}).status_code == 409  # not what it has now
    assert hub.post(back, json={"now": after, "to": 10**9}).status_code == 404
    done = hub.post(back, json={"now": after, "to": before})
    assert done.status_code == 200 and done.json()["edited"] == 8
    assert cards(hub, draft, run_id)["fresh"] == 8  # nobody has looked at it, as before


def test_a_dataset_that_moves_or_goes(hub, release):  # noqa: F811
    """Its images are shared with another dataset: the project it moves to gets copies, with other numbers."""
    install(hub)
    path = str(hub.node_home.parent / "ds")
    body = {"node_id": hub.node_id, "path": path, "dataset": "twin", "version": "v1"}
    job = _wait(hub, hub.post(f"/api/projects/{release['project_id']}/imports", json=body).json()["id"])
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    run_id = run_of(hub, release)
    draft = put(hub, run_id)["review"]
    one = items(hub, draft, suspect=run_id, mistake="fresh")["items"][0]
    where = f"/api/releases/{draft}/items/{one['id']}/findings"
    keys = [f["key"] for f in hub.get(where, params={"run": run_id}).json()["findings"]]
    assert hub.post(f"{where}/settle", json={"run": run_id, "keys": keys}).is_success
    before = cards(hub, draft, run_id)
    assert before["fresh"] == 7

    dataset = hub.get(f"/api/releases/{release['id']}").json()["dataset"]["id"]
    target = hub.post("/api/projects", json={"name": "다른 곳"}).json()["id"]
    moved = hub.post(f"/api/datasets/{dataset}/move", json={"project_id": target})
    assert moved.status_code == 200 and moved.json()["copied"] == 8, moved.text
    assert stands(hub, run_id)["in_draft"] and cards(hub, draft, run_id) == before  # also what was said of one image
    assert one["id"] not in {i["id"] for i in items(hub, draft)["items"]}
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").json()["images"] == 8

    # ---- thrown away with its versions: the run's page says so, and nothing can be put in
    assert hub.delete(f"/api/datasets/{dataset}").status_code == 200
    now = stands(hub, run_id)
    assert now["review"] is None and now["blocked"]
    assert hub.post(f"/api/autolabel/runs/{run_id}/put").status_code in (404, 409)
    assert hub.get(f"/api/autolabel/runs/{run_id}/detail").json()["state"] == "done"
    assert hub.get(f"/api/autolabel/runs/{run_id}/images", params={"limit": 3}).json()["total"] == 8


def test_an_agent_does_the_same(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def tool(name, fails=False, **arguments):
        res = _rpc(hub, "tools/call", {"name": name, "arguments": arguments}, token).json()["result"]
        assert bool(res.get("isError")) == fails, res
        return res["content"][0]["text"] if fails else res["structuredContent"]

    assert tool("use_autolabel_run", run_id=run_id)["in_draft"] is None
    done = tool("use_autolabel_run", run_id=run_id, action="put")
    assert done["images"] == 8 and done["added_classes"] == []
    draft = done["release"]
    seen = tool("get_label_checks", release_id=draft, basis=run_id, least="unsure:0.5")
    assert [r["id"] for r in seen["runs"]] == [run_id] and seen["draft"] == {"edited": 8, "left": 8}
    assert (seen["run"]["checks"]["fresh"]["images"], seen["run"]["checks"]["unsure"]["images"]) == (8, 0)
    page = tool("list_release_items", release_id=draft, suspect=run_id, mistake="fresh", only_run=True)
    assert page["total"] == 8
    where = {"release_id": draft, "item_id": page["items"][0]["id"], "run_id": run_id}
    found = tool("get_release_item_findings", **where)["findings"]
    left = tool("settle_release_item_findings", **where, keys=[found[0]["key"]])["findings"]
    assert left == found[1:]
    assert tool("use_autolabel_run", run_id=run_id, action="undo")["images"] == 8
    assert tool("use_autolabel_run", run_id=run_id, action="drop")["dropped_at"]
    assert "버린 결과" in tool("use_autolabel_run", fails=True, run_id=run_id, action="put")
    assert "action은" in tool("use_autolabel_run", fails=True, run_id=run_id, action="burn")


def test_a_run_on_an_older_version_goes_into_the_newest_labels(hub, release):  # noqa: F811
    install(hub)
    run_id = run_of(hub, release)
    assert not stands(hub, run_id)["newer"]
    changed = items(hub, release["id"])["items"][0]["id"]
    save(hub, release["id"], changed, [[0, 0.2, 0.2, 0.1, 0.1]])
    draft = hub.get(f"/api/releases/{release['id']}").json()["draft"]["id"]
    assert hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).status_code == 200
    now = stands(hub, run_id)
    assert now["newer"] and now["blocked"] == "" and now["review"] == draft
    # what it found is held against the newest labels; the image labelled anew keeps them
    assert cards(hub, draft, run_id)["extra"] == 8
    # a module's own page keeps to the version it ran on, as its contract says
    assert "최신 버전" in call(hub, "runs.apply", ok=False, id=run_id, **{"as": "draft"})
    done = put(hub, run_id)
    assert (done["in_draft"]["images"], done["in_draft"]["skipped"]) == (7, 1)
    assert cards(hub, done["review"], run_id) == {"fresh": 7, "extra": 1, "unsure": 4}
    assert labels_there(hub, done["review"], changed) == [[0, 0.2, 0.2, 0.1, 0.1]]
    assert hub.post(f"/api/autolabel/runs/{run_id}/undo").json()["images"] == 7
