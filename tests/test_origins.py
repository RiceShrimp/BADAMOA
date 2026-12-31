"""원본에서 라벨 가져오기: a dataset put together from others takes in what is fixed there, and keeps its own."""

from __future__ import annotations

import pytest
from sample_data import make_yolo
from test_catalog import _import, hub  # noqa: F401  (the fixture)
from test_e2e import INIT, _rpc
from test_mixes import FIXED, _again, _boxes, _members, mixed, world  # noqa: F401  (the fixtures)

from badamoa.hub.catalog_models import Dataset, LabelRevision, MixFix, Release

OTHER = [[0, 0.7, 0.7, 0.2, 0.2]]


@pytest.fixture
def whole(client, admin, mixed):  # noqa: F811
    """The mix as a dataset brought in whole: the same images and labels, and no rule that says from where."""
    w = mixed
    members = [(i, m.split) for i, m in _members(w, w["mix1"]).items()]
    dataset, release = w["version"]("whole", "v1", members)
    return w | {"whole": dataset, "w1": release}


def _look(client, admin, release_id):
    got = client.get(f"/api/releases/{release_id}/origins", headers=admin)
    assert got.status_code == 200, got.text
    return got.json()


def _take(client, admin, release_id, ok=True, **body):
    got = client.post(f"/api/releases/{release_id}/origins/take", json=body, headers=admin)
    assert (got.status_code == 200) is ok, got.text
    return got.json()


def _name(client, admin, dataset, origins, ok=True):
    got = client.put(f"/api/datasets/{dataset}/origins", json={"origins": origins}, headers=admin)
    assert (got.status_code == 200) is ok, got.text
    return got.json()


def test_labels_changed_in_the_originals_come_in_and_its_own_stay(client, admin, whole):
    w = whole
    here = _members(w, w["w1"])
    ours = [i for i in w["ids"] if i in here]
    changed, emptied, both, own = ours[:4]
    assert _look(client, admin, w["w1"]) == {"rule": False, "origins": [], "images": 0}
    assert _take(client, admin, w["w1"], ok=False)["detail"].startswith("원본으로 정한 데이터셋이 없습니다")

    # which they are is said once: those it shares images with are offered, all of them likely
    offered = client.get(f"/api/datasets/{w['whole']}/origins", headers=admin).json()
    likely = {o["name"] for o in offered["offered"] if o["likely"]}
    assert offered["origins"] == [] and {"street", "lot"} <= likely
    _name(client, admin, w["whole"], [w["street"], w["lot"]])
    assert "서로 원본이 될 수 없습니다" in _name(client, admin, w["street"], [w["whole"]], ok=False)["detail"]
    assert "자기 자신" in _name(client, admin, w["whole"], [w["whole"]], ok=False)["detail"]
    seen = _look(client, admin, w["w1"])
    assert [o["name"] for o in seen["origins"]] == ["street", "lot"]
    assert (seen["images"], seen["overlap"], seen["own"], seen["blocked"]) == (0, 0, 0, "")

    # fixed here: its own, and nobody else's
    for item in (both, own):
        draft = w["fix"](w["w1"], item)["release_id"]
    w2 = w["confirm"](draft, "v2")
    assert _look(client, admin, w2)["own"] == 2
    assert w["db"].query(Release).filter_by(status="draft").count() == 0

    # fixed in the original: told of once it is a version there
    for item, boxes in ((changed, OTHER), (emptied, []), (both, OTHER)):
        draft = w["fix"](w["s1"], item, boxes)["release_id"]
    seen = _look(client, admin, w2)
    assert seen["images"] == 0 and seen["waiting"] == [{"name": "street", "draft": draft, "images": 3}]
    s2 = w["confirm"](draft, "v2")
    seen = _look(client, admin, w2)
    assert (seen["images"], seen["overlap"], seen["own"], seen["waiting"]) == (2, 1, 2, [])
    street = seen["origins"][0]
    assert (street["version"], street["changed"], street["overlap"], street["own"]) == ("v2", 2, 1, 1)
    assert len(seen["overlap_examples"]) == 1

    # taken in: into the work in progress; what was fixed here is left alone, and not told of again
    done = _take(client, admin, w2)
    assert (done["images"], done["kept"]) == (2, 1)
    now = {i: _boxes(w, done["draft"], i) for i in (changed, emptied, both, own)}
    assert now == {changed: OTHER, emptied: [], both: FIXED, own: FIXED}
    assert _boxes(w, w2, changed) != OTHER  # the version is what it was
    seen = _look(client, admin, w2)
    assert (seen["images"], seen["overlap"], seen["own"]) == (0, 0, 2)
    assert _take(client, admin, w2) == {"images": 0, "kept": 0, "draft": None}
    w3 = w["confirm"](done["draft"], "v3")
    assert _look(client, admin, w3)["images"] == 0

    # the original changes once more: what came from there follows it, the image both changed is asked about again
    for item in (changed, both):
        draft = w["fix"](s2, item, [])["release_id"]
    w["confirm"](draft, "v3")
    seen = _look(client, admin, w3)
    assert (seen["images"], seen["overlap"]) == (1, 1)
    done = _take(client, admin, w3, overlaps="sources")
    assert (done["images"], done["kept"]) == (2, 0)
    assert _boxes(w, done["draft"], both) == _boxes(w, done["draft"], changed) == []
    assert _boxes(w, done["draft"], own) == FIXED
    assert _take(client, admin, w3, ok=False, overlaps="?")["detail"].startswith("overlaps는")


def test_the_same_labels_written_again_are_no_change(client, admin, whole):
    w = whole
    one = next(i for i in w["ids"] if i in _members(w, w["w1"]))
    _name(client, admin, w["whole"], [w["street"]])
    old = w["db"].get(LabelRevision, _members(w, w["w1"])[one].revision_id)
    boxes = [[b[0], *(v + 0.00004 for v in b[1:])] for b in old.boxes]
    w["confirm"](w["fix"](w["s1"], one, boxes)["release_id"], "v2")
    seen = _look(client, admin, w["w1"])
    assert (seen["images"], seen["overlap"], seen["own"]) == (0, 0, 0)


def test_its_own_labels_go_into_the_originals_only_on_purpose(client, admin, whole):
    w = whole
    one, two, three = [i for i in w["ids"] if i in _members(w, w["w1"])][:3]
    _name(client, admin, w["whole"], [w["street"], w["lot"]])
    for item in (one, two, three):
        draft = w["fix"](w["w1"], item)["release_id"]
    busy = w["fix"](w["s1"], three, OTHER)["release_id"]  # someone is on it there

    def give(**body):
        got = client.post(f"/api/releases/{draft}/origins/give", json=body, headers=admin)
        assert got.status_code == 200, got.text
        return got.json()

    told = give(dry_run=True)
    assert (told["images"], told["left_out"]) == (2, 1) and _boxes(w, busy, one) != FIXED
    done = give(items=[one])
    assert done["images"] == 1 and done["put_into"][0]["name"] == "street" and done["put_into"][0]["draft"] == busy
    assert _boxes(w, busy, one) == FIXED and _boxes(w, busy, two) != FIXED and _boxes(w, busy, three) == OTHER


def test_a_dataset_with_a_rule_follows_the_datasets_of_the_rule(client, admin, mixed):  # noqa: F811
    w = mixed
    one, two = w["ids"][3], w["ids"][4]
    assert "규칙" in _name(client, admin, w["db"].get(Release, w["mix1"]).dataset_id, [w["lot"]], ok=False)["detail"]
    v2 = w["confirm"](w["fix"](w["mix1"], two)["release_id"], "v2")
    s2 = w["confirm"](w["fix"](w["s1"], one, OTHER)["release_id"], "v2")
    seen = _look(client, admin, v2)
    assert seen["rule"] and (seen["images"], seen["own"]) == (1, 1)
    v3 = w["confirm"](_take(client, admin, v2)["draft"], "v3")
    # taken from the original is no fix of its own: the rule applied again follows the original on
    w["db"].expire_all()
    assert [f.item_id for f in w["db"].query(MixFix).filter_by(release_id=v3)] == [two]
    w["confirm"](w["fix"](s2, one, [])["release_id"], "v3")
    made = _again(client, admin, v3)
    assert _boxes(w, made["release_id"], one) == [] and _boxes(w, made["release_id"], two) == FIXED
    assert w["db"].query(Release).filter_by(status="draft").count() == 0  # nothing went into the originals


def test_a_deleted_or_moved_original_is_left_out(client, admin, whole):
    w = whole
    _name(client, admin, w["whole"], [w["street"], w["lot"]])
    dataset = w["db"].get(Dataset, w["whole"])
    dataset.origins = [w["street"], "gone"]
    w["db"].commit()
    assert [o["name"] for o in _look(client, admin, w["w1"])["origins"]] == ["street"]
    _name(client, admin, w["whole"], [])
    assert _look(client, admin, w["w1"])["origins"] == []


def test_an_agent_looks_before_it_takes(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "원본"}).json()["id"]
    root = make_yolo(tmp_path / "ds")
    first, copy = (_import(hub, project, root, "v1", dataset=name) for name in ("first", "copy"))
    ids = {d["name"]: d["id"] for d in hub.get(f"/api/projects/{project}/datasets").json()}
    item = hub.get(f"/api/releases/{first}/items").json()["items"][0]["id"]
    draft = hub.put(f"/api/releases/{first}/items/{item}/labels", json={"boxes": OTHER}).json()["release_id"]
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(**arguments):
        body = {"name": "take_origin_labels", "arguments": {"release_id": copy, **arguments}}
        res = _rpc(hub, "tools/call", body, token).json()["result"]
        assert not res.get("isError"), res
        return res["structuredContent"]

    seen = call(origins_of=[ids["first"]])
    assert seen["images"] == 1 and seen["origins"][0]["name"] == "first"
    assert all(r["status"] == "ready" for d in hub.get(f"/api/projects/{project}/datasets").json() for r in d["releases"])
    done = call(dry_run=False)
    assert done["images"] == 1
    labels = hub.get(f"/api/releases/{done['draft']}/items/{item}").json()
    now = next(r for r in labels["revisions"] if r["id"] == labels["revision_id"])
    assert [b[1:] for b in now["boxes"]] == [OTHER[0][1:]]
