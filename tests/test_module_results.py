"""What a module's result may not do without a word: take labels away that were there, name one nobody could name, or
say something BADAMOA quietly drops (docs/MODULES.md)."""

from __future__ import annotations

import re

import pytest
from test_modules import KEEP, LABELS, NAME, boxes_of, call, ended, install, start, until
from test_training import _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.hub import modules as hub_modules

SEVERAL = {"mode": "check", "map": {"car": ["car"], "person": ["person"], "dog": ["car", "person"]}}


def _dogs(found) -> int:
    return sum(1 for v in found.values() for b in v[2] if b[0] == "dog")


def _hidden(hub, release_id: str) -> dict[str, list]:  # noqa: F811
    items = hub.get(f"/api/releases/{release_id}/items", params={"limit": 100}).json()["items"]
    return {i["file_name"]: i.get("hidden") or [] for i in items}


@pytest.fixture
def unnamed(hub, release):  # noqa: F811
    """A run that only checks, where a dog may be one of two labels and the module cannot say which."""
    install(hub)
    run_id = start(hub, release["id"], act="unnamed", compare=SEVERAL)
    run = ended(hub, run_id)
    assert run["state"] == "done", run["error"]
    return run


def test_a_label_nobody_could_name_stays_what_it_was(hub, release, unnamed):  # noqa: F811
    before = boxes_of(hub, release["id"])
    dogs = _dogs(before)
    assert dogs > 0
    # ---- told before anything is put in, and passed on to the module's screen
    assert unnamed["unnamed"] == dogs and unnamed["blocked"] == {"draft": "", "version": ""}
    items = call(hub, "runs.images", id=unnamed["id"], limit=100)["items"]
    row = next(i["row"] for i in items if any(i["row"].get("was") or []))
    n = row["was"].index("dog")
    assert row["among"][n] == [0, 1] and len(row["was"]) == len(row["among"]) == len(row["unsure"])

    # ---- the work in progress: a dog as before, at the very same place, and not hidden
    done = call(hub, "runs.apply", id=unnamed["id"], **{"as": "draft"})
    after = boxes_of(hub, done["release"])
    assert done["unnamed"] == dogs == _dogs(after)
    count = lambda found: sum(len(v[2]) for v in found.values())  # noqa: E731
    assert count(after) == count(before)
    for name, (_, _, boxes, _) in before.items():
        assert sorted(map(tuple, after[name][2])) == sorted(map(tuple, boxes)), name
        assert after[name][1] == before[name][1], name  # and it is still whoever's it was

    # ---- a version of the run's labels has no dogs: their places are hidden
    done = call(hub, "runs.apply", id=unnamed["id"], **{"as": "version", "name": "v2"})
    found, hidden = boxes_of(hub, done["release"]), _hidden(hub, done["release"])
    assert done["unnamed"] == dogs and _dogs(found) == 0
    for name, (_, _, boxes, _) in before.items():
        for dog in (b for b in boxes if b[0] == "dog"):
            assert any(p[1:] == pytest.approx(dog[1:], abs=1e-5) for p in hidden[name]), name
    assert count(found) + dogs == count(before)


def test_a_person_names_some_and_leaves_others_open(hub, release, unnamed):  # noqa: F811
    items = call(hub, "runs.images", id=unnamed["id"], limit=100)["items"]
    item = max(items, key=lambda i: sum(1 for w in i["row"].get("was") or [] if w))
    row = item["row"]
    dogs = [n for n, w in enumerate(row["was"]) if w]
    place = lambda n: row["unsure"][n][1:5]  # noqa: E731
    for wrong in ([99], [-1], ["0"], [row["was"].index(None)] if None in row["was"] else [True], 3):
        bad = {"labels": [], "hide": [], "open": wrong}
        assert "open은" in call(hub, "runs.decide", ok=False, id=unnamed["id"], image=item["id"], decision=bad)
    # everything else as it is, the unnamed ones still open: listed among the hidden places, and in ``open``
    left = {"labels": row["labels"], "hide": [place(n) for n in dogs], "open": dogs}
    call(hub, "runs.decide", id=unnamed["id"], image=item["id"], decision=left)
    assert call(hub, "runs.get", id=unnamed["id"])["unnamed"] == unnamed["unnamed"]
    kept = call(hub, "runs.images", id=unnamed["id"], filter="decided")["items"]
    assert [i["decision"] for i in kept] == [left]  # as the screen sent it
    done = call(hub, "runs.apply", id=unnamed["id"], **{"as": "draft"})
    name = item["name"]
    assert sum(1 for b in boxes_of(hub, done["release"])[name][2] if b[0] == "dog") == len(dogs)
    assert _hidden(hub, done["release"])[name] == []
    # one of them named by hand: a car now, nothing hidden there
    first, *rest = dogs
    named = {"labels": [*row["labels"], [0, *place(first)]], "hide": [place(n) for n in rest], "open": rest}
    call(hub, "runs.decide", id=unnamed["id"], image=item["id"], decision=named)
    assert call(hub, "runs.get", id=unnamed["id"])["unnamed"] == unnamed["unnamed"] - 1
    done = call(hub, "runs.apply", id=unnamed["id"], **{"as": "draft"})  # into the same work in progress once more
    boxes = boxes_of(hub, done["release"])[name][2]
    assert ["car", *place(first)] in [[b[0], *b[1:]] for b in boxes]
    assert sum(1 for b in boxes if b[0] == "dog") == len(rest)


def test_labels_that_went_without_a_word_are_not_put_in(hub, release):  # noqa: F811
    install(hub)
    everything = {"mode": "check", "map": {"car": ["car"], "person": ["person"], "dog": "hide"}}
    run_id = start(hub, release["id"], act="forgets", compare=everything)
    run = ended(hub, run_id)
    assert run["state"] == "done"
    assert "원래 있던 라벨" in run["blocked"]["draft"] and run["blocked"]["draft"] == run["blocked"]["version"]
    versions = len(hub.get(f"/api/releases/{release['id']}").json()["siblings"])
    for how in ({"as": "draft"}, {"as": "version", "name": "v2"}):
        why = call(hub, "runs.apply", ok=False, id=run_id, **how)
        assert re.search(r"라벨 \d+개가 모듈의 결과에 없고", why) and ".jpg" in why
    after = hub.get(f"/api/releases/{release['id']}").json()
    assert after["draft"] is None and len(after["siblings"]) == versions  # nothing was written
    # an image a person decides about is theirs: with all of them decided it goes in
    before = boxes_of(hub, release["id"])
    numbers = {"car": 0, "person": 1}
    for item in call(hub, "runs.images", id=run_id, limit=100)["items"]:
        labels = [[numbers[b[0]], *b[1:]] for b in before[item["name"]][2] if b[0] in numbers]
        call(hub, "runs.decide", id=run_id, image=item["id"], decision={"labels": labels, "hide": []})
    assert call(hub, "runs.get", id=run_id)["blocked"] == {"draft": "", "version": ""}
    assert call(hub, "runs.apply", id=run_id, **{"as": "draft"})["skipped"] == 0


def test_what_the_contract_does_not_name_is_said_once(hub, release, unnamed):  # noqa: F811
    log = _logs(hub, unnamed["job"])
    assert log.count("규격에 없어 보관하지 않은 것") == 1 and "mood" in log and "findings.colour" not in log
    run_id = start(hub, release["id"], act="unnamed", compare={**SEVERAL, "mode": "add"})
    run = ended(hub, run_id)
    assert "규격에 없어 보관하지 않은 것: findings.colour, mood" in _logs(hub, run["job"])
    items = call(hub, "runs.images", id=run_id, filter="findings", limit=100)["items"]
    assert {f.get("word") for i in items for f in i["findings"]} == {"cart"}
    assert not any("mood" in i["row"] or "colour" in f for i in items for f in i["findings"])
    for act, why in {"bad-was": "was와 unsure의 개수", "bad-among": "among에는"}.items():
        failed = ended(hub, start(hub, release["id"], act=act))
        assert failed["state"] == "failed" and why in failed["error"], failed["error"]


def test_the_work_in_progress_takes_its_run_again_after_a_version(hub, release):  # noqa: F811
    install(hub)
    run_id = start(hub, release["id"], compare=KEEP)
    ended(hub, run_id)
    draft = call(hub, "runs.apply", id=run_id, **{"as": "draft"})["release"]
    call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2"})
    assert call(hub, "runs.get", id=run_id)["blocked"]["draft"] == ""
    item = call(hub, "runs.images", id=run_id)["items"][0]
    decision = {"labels": [[0, 0.3, 0.3, 0.1, 0.1]], "hide": []}
    call(hub, "runs.decide", id=run_id, image=item["id"], decision=decision)
    again = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert again["release"] == draft and again["images"] == 1
    # names the dataset does not have are said before anyone presses
    other = start(hub, draft, labels=[*LABELS, {"name": "tram"}])
    assert "tram" in ended(hub, other)["blocked"]["draft"]
    # and so is that the newest version is another one, without that work in progress
    assert hub.post(f"/api/releases/{draft}/discard").status_code == 200
    why = call(hub, "runs.get", id=run_id)["blocked"]
    assert "v2" in why["draft"] and why["version"] == ""
    assert call(hub, "runs.apply", ok=False, id=run_id, **{"as": "draft"}) == why["draft"]


def test_classes_the_dataset_lacks_are_added_and_the_result_goes_in(hub, release):  # noqa: F811
    install(hub)
    labels = [{"name": "tram"}, *LABELS, {"name": "cart"}]
    run_id = start(hub, release["id"], labels=labels)
    blocked = ended(hub, run_id)["blocked"]
    assert blocked["missing"] == {"release": release["id"], "classes": ["tram", "cart"]} and blocked["version"] == ""
    assert "클래스를 더하거나" in call(hub, "runs.apply", ok=False, id=run_id, **{"as": "draft"})
    added = hub.post(f"/api/releases/{release['id']}/classes", json={"names": ["tram"]}).json()["release_id"]
    blocked = call(hub, "runs.get", id=run_id)["blocked"]
    assert blocked["missing"] == {"release": added, "classes": ["cart"]}  # the rest go into the same work in progress
    assert hub.post(f"/api/releases/{added}/classes", json={"names": ["cart"]}).status_code == 200
    assert call(hub, "runs.get", id=run_id)["blocked"] == {"draft": "", "version": ""}
    before = boxes_of(hub, release["id"])
    done = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert done["release"] == added and done["images"] == 8 and done["skipped"] == 0
    found = boxes_of(hub, added)
    assert all(["tram", 0.5, 0.5, 0.25, 0.25] in v[2] for v in found.values())
    assert _dogs(found) == _dogs(before) > 0  # a class the run did not look at stays


def test_a_long_version_name_is_refused_not_cut(hub, release):  # noqa: F811
    install(hub)
    run_id = start(hub, release["id"])
    ended(hub, run_id)
    why = call(hub, "runs.apply", ok=False, id=run_id, **{"as": "version", "name": "가" * 65})
    assert "64자까지" in why and "65자" in why
    assert call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "가" * 64})["version"] == "가" * 64


def test_downloads_are_told_apart_and_jobs_say_what_they_are(hub, release):  # noqa: F811
    install(hub)
    run_id = start(hub, release["id"], act="download")
    told = lambda r: (r["progress"] or {}).get("total") or r["state"] == "failed"  # noqa: E731
    seen = until(lambda: call(hub, "runs.get", id=run_id), told)
    assert seen["progress"] == {"stage": "detect", "model": "boxes", "done": 70, "total": 3277, "download": True}
    assert hub.get(f"/api/jobs/{seen['job']}").json()["title"] == "가짜 라벨러 · 시험 download"
    assert ended(hub, run_id)["state"] == "done"


def test_a_label_over_the_edge_keeps_its_numbers(hub, release, monkeypatch):  # noqa: F811
    """Imported labels may reach over the edge by a hair; put back unchanged they are the same to the last digit."""
    from badamoa.hub import drafts

    (dataset,) = [d for d in call_datasets(hub, release)]
    item = hub.get(f"/api/releases/{release['id']}/items", params={"limit": 1}).json()["items"][0]
    with monkeypatch.context() as patch:  # as an import keeps it
        patch.setattr(drafts, "clean_boxes", lambda boxes, *a, **k: [[int(b[0]), *b[1:5]] for b in boxes])
        body = {"boxes": [[1, 0.9004, 0.5, 0.2, 0.2]]}
        draft = hub.put(f"/api/releases/{release['id']}/items/{item['id']}/labels", json=body).json()["release_id"]
    version = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]
    run_id = start(hub, version, compare={"mode": "check", "map": {"car": ["car"], "person": ["person"], "dog": "hide"}})
    assert ended(hub, run_id)["state"] == "done"
    done = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v3"})
    assert boxes_of(hub, done["release"])[item["file_name"]][2] == [["car", 0.9004, 0.5, 0.2, 0.2]]
    assert dataset["name"] == "street"


def call_datasets(hub, release):  # noqa: F811
    install(hub)
    return call(hub, "datasets.list", project=release["project_id"])


def test_images_labelled_for_some_classes_are_told_of(hub, release):  # noqa: F811
    view = lambda rid: hub.get(f"/api/releases/{rid}").json()["stats"]  # noqa: E731
    assert view(release["id"])["partial"] == 0
    install(hub)
    run_id = start(hub, release["id"], act="partly")
    ended(hub, run_id)
    version = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2"})["release"]
    partial = view(version)["partial"]
    assert partial == 8  # car was looked for, person was not
    body = {"release_id": version, "template": "dummy", "node_ids": [hub.node_id]}
    notes = hub.post("/api/runs/check", json=body).json()["notes"]
    assert any(f"일부 클래스만 라벨한 이미지 {partial}장은 학습에서 뺍니다" in n for n in notes), notes
    # a training of car alone takes them all
    notes = hub.post("/api/runs/check", json={**body, "classes": [0]}).json()["notes"]
    assert not any("일부 클래스만" in n for n in notes)
    run, job = _train(hub, {"id": version}, classes=[0])
    assert job["status"] == "succeeded"
    assert hub.get(f"/api/runs/{run['id']}").json()["export"]["excluded"]["partial"] == 0


def test_an_images_own_word_on_unsure_boxes_comes_first():
    from badamoa.hub.module_models import ModuleRun, ModuleRunItem

    places = {}
    for run_says in (True, False):
        for own in (None, True, False):
            row = {"unsure": [[0, 0.1, 0.1, 0.1, 0.1, 0.4], [1, 0.5, 0.5, 0.1, 0.1, 0]], "was": [None, "dog"]}
            row |= {} if own is None else {"paint_unsure": own}
            run = ModuleRun(request={"labels": LABELS}, paint_unsure=run_says)
            member = ModuleRunItem(row=row, decision=None)
            hub_modules._note(run, member)
            assert member.unnamed == 1
            places[run_says, own] = [b[0] for b in hub_modules._to_hide(run, member, {"car": 0, "person": 1})]
            assert (member.hides or (member.open and run_says)) == (0 in places[run_says, own])
    # the dog nobody could name is hidden whatever is said, where there are no dogs; the loose box as asked
    assert places == {
        (True, None): [0, 1], (True, True): [0, 1], (True, False): [1],
        (False, None): [1], (False, True): [0, 1], (False, False): [1],
    }  # fmt: skip


def test_a_persons_labels_stay_theirs_once_tidied(hub, release):  # noqa: F811
    install(hub)
    items = sorted(hub.get(f"/api/releases/{release['id']}/items").json()["items"], key=lambda i: i["id"])
    path = f"/api/releases/{release['id']}/items/{items[0]['id']}/labels"
    draft = hub.put(path, json={"boxes": [[0, 0.3, 0.3, 0.2, 0.2], [0, 0.301, 0.3, 0.2, 0.2]]}).json()["release_id"]
    assert hub.post(f"/api/releases/{draft}/tidy", json={}).json()["boxes"] == 1  # one object boxed twice
    run_id = start(hub, draft, compare=None)
    ended(hub, run_id)
    done = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert done["skipped"] == 1  # as when nothing had been tidied
    kept = {i["id"]: i for i in hub.get(f"/api/releases/{draft}/items").json()["items"]}[items[0]["id"]]
    assert kept["box_count"] == 1 and kept["boxes"][0][:2] == [0, 0.3]


def test_only_what_a_person_decided_counts_as_their_review(hub, release):  # noqa: F811
    install(hub)
    items = sorted(hub.get(f"/api/releases/{release['id']}/items").json()["items"], key=lambda i: i["id"])
    path = f"/api/releases/{release['id']}/items/{items[0]['id']}/labels"
    draft = hub.put(path, json={"boxes": [[0, 0.3, 0.3, 0.2, 0.2]]}).json()["release_id"]
    run_id = start(hub, draft, compare=None)
    ended(hub, run_id)
    decision = {"labels": [[0, 0.4, 0.4, 0.2, 0.2]], "hide": []}
    call(hub, "runs.decide", id=run_id, image=str(items[1]["id"]), decision=decision)
    done = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert done["images"] == 7 and done["skipped"] == 1  # the one fixed by hand stays

    module = {"name": f"{NAME} 1.0.0", "images": 6}
    changes = hub.get(f"/api/releases/{draft}/changes").json()
    assert changes["editors"] == [{"name": "admin", "images": 2}] and changes["modules"] == [module]
    info = hub.get(f"/api/releases/{release['id']}").json()["draft"]
    assert (info["edited"], info["editors"], info["modules"]) == (8, ["admin"], [module["name"]])
    assert hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).status_code == 200
    record = hub.get(f"/api/releases/{draft}/review").json()
    assert (record["fixed"], record["modules"], record["people"]) == (2, [module], ["admin"])

    # nobody decided about any: no person is named
    run_id = start(hub, draft, act="empty", labels=[{"name": "car"}, {"name": "person"}, {"name": "dog"}])
    ended(hub, run_id)
    applied = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    preview = hub.get(f"/api/releases/{applied['release']}/review").json()
    assert preview["people"] == [] and preview["fixed"] == 0
    assert preview["modules"] == [{**module, "images": applied["images"]}] and applied["images"] > 0


def test_unknown_fields_are_found():
    row = {"id": "1", "labels": [], "mood": 1, "findings": [{"id": "1", "kind": "new", "x": 1}]}
    assert hub_modules._unknown(row) == {"mood", "findings.x"}
