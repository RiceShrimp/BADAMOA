"""학습 데이터 고르기: a version picked from several datasets by a rule, which stays with it and is
applied again to new labels."""

from __future__ import annotations

import hashlib
from collections import Counter

import pytest

from badamoa.hub import catalog, mixes, services
from badamoa.hub.catalog_models import (
    Dataset,
    Item,
    LabelRevision,
    LabelSpace,
    Project,
    Release,
    ReleaseItem,
    StorageLocation,
)
from badamoa.hub.models import Node, User


def _row(n, camera="", state="labelled"):
    return (n, hashlib.sha256(str(n).encode()).hexdigest(), camera, n, state, 1, "loc")


# ---- picking -----------------------------------------------------------------------------------------------------


def test_picked_evenly_over_cameras_and_the_same_every_time():
    rows = [_row(n, "a" if n < 900 else "b" if n < 990 else "c") for n in range(1000)]
    got = mixes.pick(rows, 0, images=100)
    assert Counter(r[2] for r in got) == {"a": 45, "b": 45, "c": 10}  # all of the small one, the rest shared
    assert mixes.pick(rows[::-1], 0, images=100) == got and mixes.pick(rows, 1, images=100) != got
    # most of them stay when images come: a rule applied again is not another draw
    more = mixes.pick([*rows, *(_row(n, "a") for n in range(1000, 1100))], 0, images=100)
    assert len({r[0] for r in got} & {r[0] for r in more}) >= 90
    assert Counter(r[2] for r in mixes.pick(rows, 0, per_camera=20)) == {"a": 20, "b": 20, "c": 10}
    assert len(mixes.pick([_row(n) for n in range(50)], 0, per_camera=5)) == 50  # no camera known: not one camera


def test_a_share_of_background_at_most():
    rows = [_row(n, "a", "background" if n % 2 else "labelled") for n in range(200)]
    assert Counter(r[4] for r in mixes.pick(rows, 0, background=0.2)) == {"labelled": 100, "background": 25}
    assert {r[4] for r in mixes.pick(rows, 0, background=0)} == {"labelled"}
    assert len(mixes.pick(rows, 0, background=0.9)) == 200


@pytest.mark.parametrize("images", [None, 60, 30, 7])
@pytest.mark.parametrize("per_camera", [None, 40])
def test_the_background_limit_holds_with_the_others(images, per_camera):
    """150 cameras with one empty image each, and one camera with all the labelled ones: picked evenly over cameras,
    the empty ones used to come back once the number was cut."""
    rows = [_row(n, f"e{n}", "background") for n in range(150)] + [_row(n, "busy") for n in range(150, 300)]
    got = mixes.pick(rows, 0, images, per_camera, 0.1)
    empty = sum(r[4] == "background" for r in got)
    assert empty <= 0.1 * len(got) and len(got) == min(images or 999, 166 if per_camera is None else 44)
    assert empty == int(0.1 * len(got))  # and no fewer than it lets


@pytest.mark.parametrize(
    ("recipe", "why"),
    [
        ({}, "하나 이상"), ({"sources": [{}]}, "dataset"),
        ({"sources": [{"dataset": "x", "filter": {"nope": 1}}]}, "모르는"),
        ({"sources": [{"dataset": "x", "takes": {"x": "train"}}]}, "takes"),
        ({"sources": [{"dataset": "x", "limits": {"train": {"images": -1}}}]}, "1 이상"),
        ({"sources": [{"dataset": "x", "background": 2}]}, "0에서 1"),
        ({"sources": [{"dataset": "x"}, {"dataset": "x"}]}, "두 번"), ({"seed": "a", "sources": [{"dataset": "x"}]}, "시드"),
    ],
)  # fmt: skip
def test_a_rule_that_cannot_be(recipe, why):
    with pytest.raises(services.ServiceError, match=why):
        mixes.clean(recipe)


# ---- versions ----------------------------------------------------------------------------------------------------


@pytest.fixture
def world(client, admin):
    """Two datasets of a project, ``street`` (3 cameras) and ``lot``, which share the images 1 and 2."""
    with client.app.state.hub.db.session() as db:
        user = db.query(User).first()
        node = Node(name="n", token_hash="x", roles=["storage", "compute"], agent_version="0.126.0", metrics={}, info={})
        project = Project(name="p", created_by=user.id)
        db.add_all([node, project])
        db.flush()
        space = LabelSpace(project_id=project.id, name="s", classes=[{"id": 0, "name": "car"}])
        place = StorageLocation(node_id=node.id, root="/data")
        db.add_all([space, place])
        db.flush()

        def image(n, camera):
            item = Item(
                project_id=project.id, sha256=hashlib.sha256(str(n).encode()).hexdigest(), file_name=f"{n}.jpg",
                rel_path=f"{n}.jpg", width=64, height=48, bytes=9, camera=camera, site="", location_id=place.id,
            )  # fmt: skip
            db.add(item)
            db.flush()
            db.add(_revision(item.id, 1, space.id, 1))
            db.flush()
            return item.id

        def version(name, version, members, space_id=space.id):
            dataset = db.query(Dataset).filter_by(name=name).first()
            dataset = dataset or Dataset(project_id=project.id, name=name, task="detect")
            db.add(dataset)
            db.flush()
            made = Release(dataset_id=dataset.id, version=version, label_space_id=space_id, created_by=user.id)
            db.add(made)
            db.flush()
            for item_id, split in members:
                last = db.query(LabelRevision).filter_by(item_id=item_id).order_by(LabelRevision.rev.desc()).first()
                db.add(ReleaseItem(
                    release_id=made.id, item_id=item_id, split=split, revision_id=last.id, state=last.state,
                    box_count=last.box_count,
                ))  # fmt: skip
            db.flush()
            made.stats, made.status = catalog.compute_stats(db, made), "ready"
            db.commit()
            return dataset.id, made.id

        ids = [image(n, f"cam-{n % 3}") for n in range(60)]
        more = [image(n, "gate") for n in range(100, 130)]
        members = [(i, "train" if n < 40 else "val" if n < 50 else "test") for n, i in enumerate(ids)]
        street, s1 = version("street", "v1", members)
        lot, l1 = version("lot", "v1", [(i, "train") for i in more] + [(ids[0], "train"), (ids[45], "train")])
        yield {
            "db": db, "project": project.id, "space": space.id, "street": street, "lot": lot, "s1": s1, "l1": l1,
            "ids": ids, "more": more, "version": version, "members": members,
        }  # fmt: skip


def _revision(item_id, rev, space_id, count):
    boxes = [[0, 0.5, 0.5, 0.1, 0.1 * (k + 1)] for k in range(count)]
    state = "labelled" if count else "background"
    return LabelRevision(
        item_id=item_id, rev=rev, label_space_id=space_id, source="import:x", state=state, box_count=count,
        boxes=boxes, labelled_class_ids=[0], digest=catalog._digest(space_id, state, boxes),
    )  # fmt: skip


def _mix(client, admin, world, sources, ok=True, **more):
    body = {"recipe": {"sources": sources}, **more}
    resp = client.post(f"/api/projects/{world['project']}/mixes", json=body, headers=admin)
    assert (resp.status_code == 200) is ok, resp.text
    return resp.json()


def _members(world, release_id):
    world["db"].expire_all()
    return {m.item_id: m for m in world["db"].query(ReleaseItem).filter_by(release_id=release_id)}


def test_a_rule_makes_a_version_and_is_applied_again_to_new_labels(client, admin, world):
    limits = {"train": {"per_camera": 5}, "val": {"images": 6}}
    sources = [{"dataset": world["street"], "limits": limits}, {"dataset": world["lot"], "limits": {"train": {"images": 8}}}]
    seen = _mix(client, admin, world, sources, dataset="mix", dry_run=True)
    street, lot = seen["sources"]
    assert seen["background"] == {"images": 0, "of": 23} and street["background"] == 0
    assert street["taken"] == {"train": 15, "val": 6} and street["left"] == {"split_test": 10, "limit": 29}
    assert lot["taken"] == {"train": 8} and lot["left"]["held_back"] == 1  # one is val in street: never trained on
    assert seen["splits"] == {"train": 23, "val": 6} and "release_id" not in seen and not seen["notes"]

    made = _mix(client, admin, world, sources, dataset="mix", version="v1")
    first = _members(world, made["release_id"])
    assert len(first) == made["items"] == 29 and world["ids"][45] not in {i for i, m in first.items() if m.split == "train"}
    shown = client.get(f"/api/releases/{made['release_id']}", headers=admin).json()
    recipe = shown["recipe"]
    assert [s["name"] for s in recipe["sources"]] == ["street", "lot"] and "street v1 21장" in shown["note"]
    assert recipe["sources"][0]["rule"]["limits"] == limits and not recipe["sources"][0]["newer"]

    # street's labels are fixed in a new version of it: the rule brings them, and picks the same images
    db = world["db"]
    fixed = [i for i in first if i in world["ids"][:40]][:3]
    for i in fixed:
        db.add(_revision(i, 2, world["space"], 2))
    db.commit()
    world["version"]("street", "v2", world["members"])
    shown = client.get(f"/api/releases/{made['release_id']}", headers=admin).json()
    assert shown["recipe"]["sources"][0]["newer"]["version"] == "v2"
    path = f"/api/releases/{made['release_id']}/again"
    seen = client.post(path, json={"dry_run": True}, headers=admin).json()
    assert seen["against"] == {"release": made["release_id"], "version": "v1", "added": 0, "removed": 0, "relabelled": 3}
    after = client.post(path, json={}, headers=admin).json()
    assert after["version"] == "v2" and after["dataset"] == "mix"
    second = _members(world, after["release_id"])
    changed = {i for i in first if first[i].revision_id != second[i].revision_id}
    assert second.keys() == first.keys() and changed == set(fixed)
    recipe = client.get(f"/api/releases/{after['release_id']}", headers=admin).json()["recipe"]
    assert recipe["against"]["relabelled"] == 3 and recipe["sources"][0]["version"] == "v2"
    assert client.post(f"/api/releases/{world['s1']}/again", json={}, headers=admin).status_code == 400  # no rule


def test_a_pinned_version_cameras_and_splits_of_ones_own(client, admin, world):
    world["version"]("street", "v2", world["members"][:5])
    pinned = {"dataset": world["street"], "release": world["s1"], "filter": {"camera": ["cam-0", "cam-2"]}}
    seen = _mix(client, admin, world, [{**pinned, "takes": {"test": "val", "train": "train"}}], dry_run=True)
    assert seen["sources"][0]["version"] == "v1" and seen["sources"][0]["cameras"] == 2
    assert seen["splits"]["train"] == 27 and seen["splits"]["val"] == 7
    pinned = {"dataset": world["street"], "release": world["s1"]}
    seen = _mix(client, admin, world, [{**pinned, "takes": {"test": "train"}}], dry_run=True)
    assert seen["splits"] == {"train": 10}  # asked for by name: so be it


def test_what_is_worth_knowing_and_what_is_refused(client, admin, world):
    seen = _mix(client, admin, world, [{"dataset": world["lot"]}], dry_run=True)
    assert any("street의 val에도" in note for note in seen["notes"])
    seen = _mix(client, admin, world, [{"dataset": world["street"], "takes": {"test": "test"}}], dry_run=True)
    assert any("train에 들어가는" in note for note in seen["notes"])
    said = _mix(client, admin, world, [{"dataset": world["lot"]}], ok=False, dataset="lot", version="v9")
    assert "이미지를 고르는" in said["detail"]
    assert "이름" in _mix(client, admin, world, [{"dataset": world["lot"]}], ok=False, version="v1")["detail"]
    nothing = {"dataset": world["lot"], "filter": {"camera": "nowhere"}}
    assert "이미지가 없어" in _mix(client, admin, world, [nothing], ok=False, dataset="m", version="v1")["detail"]

    db = world["db"]
    other = LabelSpace(project_id=world["project"], name="t", classes=[{"id": 0, "name": "bus"}])
    db.add(other)
    db.commit()
    odd, _ = world["version"]("odd", "v1", [(world["more"][0], "train")], other.id)
    said = _mix(client, admin, world, [{"dataset": world["lot"]}, {"dataset": odd}], ok=False, dry_run=True)
    assert "클래스 목록이 다른" in said["detail"] and "bus" in said["detail"]


def test_a_pipeline_picks_again_only_when_something_changed(client, admin, world):
    from badamoa.hub import pipelines

    made = _mix(client, admin, world, [{"dataset": world["street"]}], dataset="mix", version="v1")
    db = world["db"]
    mix = db.query(Dataset).filter_by(name="mix").one()
    steps = [{"kind": "mix", "config": {"version": "again-{n}"}}]
    body = {"project_id": world["project"], "dataset_id": mix.id, "name": "again", "steps": steps}
    assert client.post("/api/pipelines", json={**body, "dataset_id": world["street"]}, headers=admin).status_code == 400
    pipeline = client.post("/api/pipelines", json=body, headers=admin)
    assert pipeline.status_code == 200, pipeline.text

    def run():
        started = client.post(f"/api/pipelines/{pipeline.json()['id']}/run", json={}, headers=admin)
        assert started.status_code == 200, started.text
        for _ in range(3):
            pipelines.advance_all(client.app.state.hub.db)
        return client.get(f"/api/pipeline-runs/{started.json()['id']}", headers=admin).json()

    done = run()
    assert done["status"] == "succeeded" and "바뀐 것이 없어" in done["steps"][0]["message"], done
    assert db.query(Release).filter_by(dataset_id=mix.id).count() == 1
    db.add(_revision(world["ids"][0], 2, world["space"], 2))
    db.commit()
    world["version"]("street", "v2", world["members"])
    done = run()
    assert done["status"] == "succeeded" and "라벨 바뀜 1" in done["steps"][0]["message"], done
    made_now = client.get(f"/api/releases/{done['steps'][0]['made_release']['id']}", headers=admin).json()
    assert made_now["recipe"]["against"]["version"] == "v1" and made_now["id"] != made["release_id"]


def test_an_agent_picks_and_picks_again(client, admin, world):
    user, db = db_user(world), world["db"]
    recipe = {"sources": [{"dataset": world["street"], "limits": {"train": {"images": 10}}}]}
    first = mixes.make(db, user, world["project"], recipe, dataset="mix", version="v1", via="mcp")
    assert first["splits"] == {"train": 10, "val": 10}
    assert mixes.again(db, user, first["release_id"], via="mcp")["against"]["added"] == 0


def db_user(world):
    return world["db"].query(User).first()


def test_a_camera_in_two_datasets_is_one_camera(client, admin, world):
    """An image both datasets have says the camera is the same: its limit holds for the two together."""
    ids = world["ids"]
    world["version"]("street", "v2", [(i, "train") for i in ids[:30]])
    again, _ = world["version"]("again", "v1", [(i, "train") for i in ids[15:60]])
    limits = {"train": {"per_camera": 5}}
    sources = [{"dataset": world["street"], "limits": limits}, {"dataset": again, "limits": limits}]
    seen = _mix(client, admin, world, sources, dry_run=True)
    assert seen["splits"] == {"train": 15}  # 3 cameras
    # one with a camera of the same name and no image in common may be another camera
    other, _ = world["version"]("other", "v1", [(i, "train") for i in ids[30:60]])
    seen = _mix(client, admin, world, [sources[0], {"dataset": other, "limits": limits}], dry_run=True)
    assert seen["splits"] == {"train": 30}


# ---- labels fixed in the mix itself --------------------------------------------------------------------------------


@pytest.fixture
def mixed(client, admin, world):
    """``mix`` v1 of street and lot, and a function that fixes images in it and makes that its next version."""
    sources = [{"dataset": world["street"]}, {"dataset": world["lot"]}]
    world["mix1"] = _mix(client, admin, world, sources, dataset="mix", version="v1")["release_id"]

    def fix(release_id, item_id, boxes=((0, 0.3, 0.3, 0.2, 0.2),)):
        got = client.put(f"/api/releases/{release_id}/items/{item_id}/labels", json={"boxes": boxes}, headers=admin)
        assert got.status_code == 200, got.text
        return got.json()

    def confirm(draft, version):
        got = client.post(f"/api/releases/{draft}/confirm", json={"version": version}, headers=admin)
        assert got.status_code == 200, got.text
        return got.json()["release_id"]

    world |= {"fix": fix, "confirm": confirm}
    return world


def _again(client, admin, release_id, ok=True, **body):
    got = client.post(f"/api/releases/{release_id}/again", json=body, headers=admin)
    assert (got.status_code == 200) is ok, got.text
    return got.json()


def _boxes(world, release_id, item_id):
    member = _members(world, release_id).get(item_id)
    return world["db"].get(LabelRevision, member.revision_id).boxes if member else None


FIXED = [[0, 0.3, 0.3, 0.2, 0.2]]


def test_labels_fixed_in_a_mix_go_into_the_next_and_into_their_datasets(client, admin, mixed):
    w, one, two, gate = mixed, mixed["ids"][3], mixed["ids"][4], mixed["more"][2]
    for item in (one, two, gate):
        draft = w["fix"](w["mix1"], item)["release_id"]
    seen = _again(client, admin, w["mix1"], dry_run=True)
    assert "edits" not in seen and any("확정하지 않은 고친 이미지 3장" in n for n in seen["notes"])
    v2 = w["confirm"](draft, "v2")
    recipe = client.get(f"/api/releases/{v2}", headers=admin).json()["recipe"]
    assert recipe["from"] == {"release": w["mix1"], "version": "v1", "gone": False} and recipe["fixed"] == 3

    # by itself they stay this dataset's own: in its next version, and in no other dataset
    seen = _again(client, admin, w["mix1"], dry_run=True)["edits"]
    assert (seen["images"], seen["going"], seen["datasets"]) == (3, 0, []) and "넣지 않습니다" in seen["words"][0]
    # looking at the version the rule made: what was fixed since comes along all the same
    both = {"edits": "sources"}  # asked for: into the datasets they belong to as well
    seen = _again(client, admin, w["mix1"], dry_run=True, **both)
    edits = seen["edits"]
    assert (edits["images"], edits["put"], edits["going"], edits["overlap"]) == (3, 3, 3, 0)
    assert edits["datasets"] == [{"name": "street", "images": 2}, {"name": "lot", "images": 1}]
    assert "street 2장 · lot 1장" in edits["words"][0] and seen["against"]["relabelled"] == 0
    assert w["db"].query(Release).filter_by(status="draft").count() == 0  # only told so far
    made = _again(client, admin, w["mix1"], **both)
    assert made["version"] == "v3" and {d["name"] for d in made["edits"]["put_into"]} == {"street", "lot"}
    assert all(_boxes(w, made["release_id"], i) == FIXED for i in (one, two, gate))
    drafts = {d["name"]: d["draft"] for d in made["edits"]["put_into"]}
    assert _boxes(w, drafts["street"], one) == FIXED and _boxes(w, drafts["lot"], gate) == FIXED
    info = client.get(f"/api/releases/{drafts['street']}", headers=admin).json()["draft"]
    assert info["edited"] == 2 and info["editors"] == ["admin"]
    assert _boxes(w, w["s1"], one) != FIXED  # the version itself is what it was

    # not confirmed there yet: still remembered, and not put in twice
    seen = _again(client, admin, made["release_id"], dry_run=True, **both)["edits"]
    assert (seen["images"], seen["waiting"], seen["going"]) == (3, 3, 0)
    assert "이미 원래 데이터셋의 작업 중에" in seen["words"][0]
    client.post(f"/api/releases/{drafts['lot']}/discard", headers=admin)
    w["confirm"](drafts["street"], "v2")
    after = _again(client, admin, made["release_id"], **both)
    assert after["edits"]["images"] <= 1  # street has its own by now
    assert after["against"]["relabelled"] == 0 and all(_boxes(w, after["release_id"], i) == FIXED for i in (one, two, gate))


def test_fixes_in_a_mix_are_told_of_when_another_is_made(client, admin, mixed):
    """Only the versions of the same dataset take them along: under another name, the datasets' labels go in."""
    w, one, two = mixed, mixed["ids"][3], mixed["ids"][4]
    for item in (one, two):
        draft = w["fix"](w["mix1"], item)["release_id"]
    v2 = w["confirm"](draft, "v2")
    sources = [{"dataset": w["street"]}, {"dataset": w["lot"]}]
    told = lambda name: [  # noqa: E731
        n for n in _mix(client, admin, w, sources, dataset=name, dry_run=True)["notes"] if "고치기 전의 라벨" in n
    ]
    (note,) = told("other")
    assert "mix의 v2에서 고친 라벨 2장" in note and told("mix") == []  # there they come along
    # put into the dataset they belong to: from its next version on
    client.post(f"/api/releases/{v2}/put-back", json={}, headers=admin).raise_for_status()
    assert "2장" in told("other")[0]
    draft = w["db"].query(Release).filter_by(status="draft", dataset_id=w["street"]).one()
    w["confirm"](draft.id, "v2")
    assert told("other") == []


def test_an_image_changed_in_both_places_is_told_of_and_neither_is_lost(client, admin, mixed):
    w, one, two = mixed, mixed["ids"][3], mixed["ids"][4]
    theirs = [[0, 0.7, 0.7, 0.1, 0.1]]
    for item in (one, two):
        draft = w["fix"](w["mix1"], item)["release_id"]
    w["confirm"](draft, "v2")
    s2 = w["confirm"](w["fix"](w["s1"], one, theirs)["release_id"], "v2")
    seen = _again(client, admin, w["mix1"], dry_run=True, edits="sources")["edits"]
    assert (seen["overlap"], seen["put"], seen["overlap_examples"]) == (1, 1, ["3.jpg"])
    assert "겹칩니다" in seen["words"][1] and "그대로 둡니다" in seen["words"][1]
    made = _again(client, admin, w["mix1"], edits="sources")  # nobody said which: the fix here, and theirs there
    assert _boxes(w, made["release_id"], one) == FIXED
    (put,) = made["edits"]["put_into"]
    assert put["images"] == 1 and _boxes(w, put["draft"], one) == theirs and _boxes(w, put["draft"], two) == FIXED
    assert _again(client, admin, w["mix1"], dry_run=True)["edits"]["overlap"] == 1  # told of until someone says

    kept = _again(client, admin, w["mix1"], overlaps="sources")
    assert _boxes(w, kept["release_id"], one) == theirs and _boxes(w, kept["release_id"], two) == FIXED
    assert _again(client, admin, w["mix1"], dry_run=True)["edits"]["overlap"] == 0
    assert _boxes(w, s2, one) == theirs


def test_other_ways_to_settle_fixed_labels(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    draft = w["fix"](w["mix1"], one)["release_id"]
    v2 = w["confirm"](draft, "v2")
    kept = _again(client, admin, v2, edits="keep")
    assert _boxes(w, kept["release_id"], one) == FIXED and kept["edits"]["put_into"] == []
    assert w["db"].query(Release).filter_by(status="draft").count() == 0

    # only into the dataset, making no version
    put = client.post(f"/api/releases/{kept['release_id']}/put-back", json={}, headers=admin).json()
    assert put["going"] == 1 and _boxes(w, put["put_into"][0]["draft"], one) == FIXED
    assert client.post(f"/api/releases/{w['s1']}/put-back", json={}, headers=admin).status_code == 400

    # theirs put right with the one here
    w["fix"](w["s1"], one, [[0, 0.7, 0.7, 0.1, 0.1]])
    put = client.post(f"/api/releases/{kept['release_id']}/put-back", json={"overlaps": "put"}, headers=admin).json()
    assert put["overlap"] == put["going"] == 1 and _boxes(w, put["put_into"][0]["draft"], one) == FIXED

    gone = _again(client, admin, v2, edits="drop")
    assert _boxes(w, gone["release_id"], one) == _boxes(w, w["s1"], one)
    assert "남습니다" in gone["edits"]["words"][0] and "edits" not in _again(client, admin, v2, dry_run=True)
    assert _again(client, admin, v2, ok=False, edits="nope")["detail"].startswith("edits는")


def test_a_rule_that_names_a_version_keeps_the_fixes_its_dataset_has_since(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    pinned = [{"dataset": w["street"], "release": w["s1"]}]
    v1 = _mix(client, admin, w, pinned, dataset="pinned", version="v1")["release_id"]
    v2 = w["confirm"](w["fix"](v1, one)["release_id"], "v2")
    made = _again(client, admin, v2, edits="sources")
    w["confirm"](made["edits"]["put_into"][0]["draft"], "v2")  # street has it in a version the rule does not take
    after = _again(client, admin, v2, edits="sources")
    assert (after["edits"]["kept"], after["edits"]["going"]) == (1, 0) and _boxes(w, after["release_id"], one) == FIXED


def test_a_fixed_image_the_rule_leaves_out_is_remembered(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]  # cam-0
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    some = [{"dataset": w["street"], "filter": {"camera": "cam-1"}}, {"dataset": w["lot"]}]
    made = _mix(client, admin, w, some, dataset="mix", version="v3", edits="keep")
    assert made["edits"]["left_out"] == 1 and one not in _members(w, made["release_id"])
    back = _again(client, admin, v2, edits="keep")
    assert _boxes(w, back["release_id"], one) == FIXED


def test_labels_of_classes_the_datasets_have_not_are_not_dropped_quietly(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    added = client.post(f"/api/releases/{w['mix1']}/classes", json={"names": ["bus"]}, headers=admin).json()
    w["fix"](added["release_id"], one, [[1, 0.3, 0.3, 0.2, 0.2]])
    v2 = w["confirm"](added["release_id"], "v2")
    assert _again(client, admin, v2, dry_run=True)["edits"]["cannot"] == 1
    assert "클래스 목록이 원래 데이터셋과 달라" in _again(client, admin, v2, ok=False)["detail"]
    # once the datasets have the class as well, it goes in
    for name in ("s1", "l1"):
        draft = client.post(f"/api/releases/{w[name]}/classes", json={"names": ["bus"]}, headers=admin).json()
        w["confirm"](draft["release_id"], "v2")
    seen = _again(client, admin, v2, dry_run=True)["edits"]
    assert seen["cannot"] == 0 and seen["put"] == 1
    made = _again(client, admin, v2)
    assert _boxes(w, made["release_id"], one)[0][0] == 1


def test_a_version_made_of_a_fixed_one_keeps_the_rule_and_the_fixes(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    body = {"sources": [v2], "version": "v3", "filter": {"split": "train"}}
    v3 = client.post("/api/releases", json=body, headers=admin).json()["release_id"]
    recipe = client.get(f"/api/releases/{v3}", headers=admin).json()["recipe"]
    assert recipe["from"]["version"] == "v1" and recipe["fixed"] == 1
    assert _again(client, admin, v3, dry_run=True)["edits"]["put"] == 1
    other = client.post("/api/releases", json={**body, "dataset": "apart"}, headers=admin).json()["release_id"]
    assert client.get(f"/api/releases/{other}", headers=admin).json()["recipe"] is None
    # fixed back to what it was: nothing to bring along
    was = _boxes(w, w["s1"], one)
    v4 = w["confirm"](w["fix"](v3, one, was)["release_id"], "v4")
    assert client.get(f"/api/releases/{v4}", headers=admin).json()["recipe"]["fixed"] == 0


def test_a_pipeline_loses_no_label_fixed_in_the_mix(client, admin, mixed):
    from badamoa.hub import pipelines

    w, one = mixed, mixed["ids"][3]
    db = w["db"]
    mix = db.query(Dataset).filter_by(name="mix").one()
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    body = {"project_id": w["project"], "dataset_id": mix.id, "name": "again", "steps": [{"kind": "mix", "config": {}}]}
    pipeline = client.post("/api/pipelines", json=body, headers=admin).json()

    def run():
        started = client.post(f"/api/pipelines/{pipeline['id']}/run", json={}, headers=admin).json()
        for _ in range(3):
            pipelines.advance_all(client.app.state.hub.db)
        return client.get(f"/api/pipeline-runs/{started['id']}", headers=admin).json()["steps"][0]

    step = run()  # the datasets are as they were: no version, and the fix stays this one's own
    assert step["made_release"]["id"] == v2 and "바뀐 것이 없어" in step["message"]
    assert db.query(Release).filter_by(status="draft").count() == 0
    w["confirm"](w["fix"](w["s1"], w["ids"][7])["release_id"], "v2")
    step = run()
    assert "라벨 바뀜 1" in step["message"] and _boxes(w, step["made_release"]["id"], one) == FIXED


# ---- other ways a version comes, or comes back


def _new(client, admin, **body):
    got = client.post("/api/releases", json=body, headers=admin)
    assert got.status_code == 200, got.text
    return got.json()["release_id"]


def test_versions_put_together_do_not_cut_the_fixes_off(client, admin, mixed):
    w, one, two = mixed, mixed["ids"][3], mixed["ids"][4]
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    # made from the version before the fix: the fix is remembered, and so is one made in it
    v3 = _new(client, admin, sources=[w["mix1"]], version="v3")
    v4 = w["confirm"](w["fix"](v3, two)["release_id"], "v4")
    assert _again(client, admin, v4, dry_run=True)["edits"]["put"] == 2

    # a copy in a dataset of its own, fixed there and brought back in
    three = w["ids"][5]
    copy = _new(client, admin, sources=[v2], version="v1", dataset="apart")
    copy = w["confirm"](w["fix"](copy, three)["release_id"], "v2")
    _new(client, admin, sources=[copy, w["mix1"]], version="v5", dataset="mix")
    made = _again(client, admin, w["mix1"])
    assert all(_boxes(w, made["release_id"], i) == FIXED for i in (one, two, three))

    # classes renamed are no fixes (and do not come along: said); the ones there were do
    renamed = _new(client, admin, sources=[made["release_id"]], version="v7", classes={"0": "auto"})
    seen = _again(client, admin, renamed, dry_run=True)
    assert seen["edits"]["images"] == 3 and not seen["edits"]["cannot"] and any("클래스 이름" in n for n in seen["notes"])
    made = _again(client, admin, renamed)
    assert all(_boxes(w, made["release_id"], i) == FIXED for i in (one, two, three))


def test_a_fixed_version_in_the_trash_is_told_of_and_comes_back_with_its_fixes(client, admin, mixed):
    w, one, two = mixed, mixed["ids"][3], mixed["ids"][4]
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    assert client.delete(f"/api/releases/{v2}", headers=admin).status_code == 200
    seen = _again(client, admin, w["mix1"], dry_run=True)
    assert "edits" not in seen and any("휴지통에 있는 v2에서 고친 라벨 1장" in n for n in seen["notes"])
    made = _again(client, admin, w["mix1"])
    assert _boxes(w, made["release_id"], one) != FIXED
    v4 = w["confirm"](w["fix"](made["release_id"], two)["release_id"], "v4")
    assert client.post(f"/api/releases/{v2}/restore", headers=admin).status_code == 200
    seen = _again(client, admin, v4, dry_run=True)  # v4 was made without it, and is newer
    assert seen["edits"]["images"] == 2 and seen["against"]["relabelled"] == 1 and not seen["notes"]

    # what was left out on purpose does not come back by a trip to the trash
    dropped = _again(client, admin, v4, edits="drop")["release_id"]
    client.delete(f"/api/releases/{v4}", headers=admin)
    client.post(f"/api/releases/{v4}/restore", headers=admin)
    assert "edits" not in _again(client, admin, dropped, dry_run=True)


def test_putting_fixes_back_on_purpose_and_throwing_work_away(client, admin, mixed):
    w, one, two = mixed, mixed["ids"][3], mixed["ids"][4]
    w["fix"](w["mix1"], one)
    draft = w["fix"](w["mix1"], two)["release_id"]
    client.post(f"/api/releases/{draft}/items/{one}/revert", headers=admin)
    v2 = w["confirm"](draft, "v2")
    assert _again(client, admin, v2, dry_run=True)["edits"]["images"] == 1
    draft = w["fix"](v2, one)["release_id"]
    client.post(f"/api/releases/{draft}/discard", headers=admin)
    made = _again(client, admin, v2)
    assert _boxes(w, made["release_id"], two) == FIXED and _boxes(w, made["release_id"], one) == _boxes(w, w["s1"], one)


def test_a_mix_moved_away_and_back_still_knows_its_fixes(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    mix = w["db"].query(Dataset).filter_by(name="mix").one().id
    away = client.post("/api/projects", json={"name": "away"}, headers=admin).json()["id"]
    for project in (away, w["project"]):
        moved = client.post(f"/api/datasets/{mix}/move", json={"project_id": project}, headers=admin)
        assert moved.status_code == 200, moved.text
        w["db"].expire_all()
        if project == away:  # its datasets are not there: refused, nothing lost
            assert "이 프로젝트에 없습니다" in _again(client, admin, v2, ok=False)["detail"]
            assert client.get(f"/api/releases/{v2}", headers=admin).json()["recipe"]["fixed"] == 1
    made = _again(client, admin, v2)
    assert made["edits"]["images"] == 1 and _boxes(w, made["release_id"], one) == FIXED


def test_the_rule_in_a_dataset_of_another_name_brings_the_fixes(client, admin, mixed):
    w, one = mixed, mixed["ids"][3]
    v2 = w["confirm"](w["fix"](w["mix1"], one)["release_id"], "v2")
    sources = [{"dataset": w["street"]}, {"dataset": w["lot"]}]
    made = _mix(client, admin, w, sources, dataset="other", version="v1", based_on=v2, edits="keep")
    assert made["edits"]["images"] == 1 and _boxes(w, made["release_id"], one) == FIXED
    assert _again(client, admin, made["release_id"], dry_run=True)["edits"]["put"] == 1
    # one with a rule and fixes of its own keeps those: said
    seen = _mix(client, admin, w, sources, dataset="other", dry_run=True, based_on=v2)
    assert any("mix에서 고친 라벨 1장은" in note for note in seen["notes"])
