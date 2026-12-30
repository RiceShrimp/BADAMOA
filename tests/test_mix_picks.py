"""학습 데이터 고르기: how much of each dataset and in which way — a share or a number, at random or evenly over groups,
by a seed — and that rules of before there was a choice still pick what they did."""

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

SPLITS = ("train", "train", "train", "train", "train", "train", "val", "test", "", "train")


@pytest.fixture
def many(client, admin):
    """Three datasets which share some images: ``big`` (300 images of 7 cameras, one with half of them, and of none
    known; 2 sites, 4 folders, 3 label sources), ``small`` (60, 20 of them in ``big`` too) and ``flat`` (40, nothing
    known of them). A third of all have nothing in them, a few of ``small`` nobody has looked at."""
    with client.app.state.hub.db.session() as db:
        user = db.query(User).first()
        node = Node(name="n", token_hash="x", roles=["storage", "compute"], agent_version="0.126.0", metrics={}, info={})
        project = Project(name="p", created_by=user.id)
        db.add_all([node, project])
        db.flush()
        space = LabelSpace(project_id=project.id, name="s", classes=[{"id": 0, "name": "cat"}])
        place = StorageLocation(node_id=node.id, root="/data")
        db.add_all([space, place])
        db.flush()

        def images(numbers, camera=lambda n: "", site=lambda n: "", folder=lambda n: "", origin=lambda n: "", blank=()):
            out = []
            for n in numbers:
                sha = hashlib.sha256(str(n).encode()).hexdigest()
                item = Item(
                    project_id=project.id, sha256=sha, file_name=f"{n}.jpg", rel_path=f"{folder(n)}{n}.jpg", width=64,
                    height=48, bytes=9, camera=camera(n), site=site(n), location_id=place.id, thumb_key=sha[:20],
                )  # fmt: skip
                db.add(item)
                db.flush()
                state = "unlabelled" if n in blank else "background" if n % 3 == 0 else "labelled"
                boxes = [[0, 0.5, 0.5, 0.1, 0.1]] if state == "labelled" else []
                db.add(LabelRevision(
                    item_id=item.id, rev=1, label_space_id=space.id, source="import:x", origin=origin(n), state=state,
                    box_count=len(boxes), boxes=boxes, labelled_class_ids=[0],
                    digest=catalog._digest(space.id, state, boxes),
                ))  # fmt: skip
                db.flush()
                out.append(item.id)
            return out

        def version(name, version, ids, split=lambda k: SPLITS[k % 10]):
            dataset = db.query(Dataset).filter_by(name=name).first()
            dataset = dataset or Dataset(project_id=project.id, name=name, task="detect")
            db.add(dataset)
            db.flush()
            made = Release(dataset_id=dataset.id, version=version, label_space_id=space.id, created_by=user.id)
            db.add(made)
            db.flush()
            for k, item_id in enumerate(ids):
                last = db.query(LabelRevision).filter_by(item_id=item_id).one()
                db.add(ReleaseItem(
                    release_id=made.id, item_id=item_id, split=split(k), revision_id=last.id, state=last.state,
                    box_count=last.box_count,
                ))  # fmt: skip
            db.flush()
            made.stats, made.status = catalog.compute_stats(db, made), "ready"
            db.commit()
            return dataset.id, made.id

        def camera(n):
            return "" if n % 25 == 0 else "cam-0" if n % 2 else f"cam-{1 + n % 6}{'b' if n % 5 == 0 else ''}"

        big_ids = images(
            range(300), camera, lambda n: "" if n % 50 == 0 else f"site-{n % 2}",
            lambda n: f"part-{n % 4}/" if n % 4 else "", lambda n: ("", "one", "two", "three")[n % 4],
        )  # fmt: skip
        new_ids = images(range(1000, 1040), lambda n: "cam-0" if n % 4 else "yard", blank=range(1000, 1005))
        flat_ids = images(range(2000, 2040))
        big, b1 = version("big", "v1", big_ids)
        small, s1 = version("small", "v1", big_ids[100:120] + new_ids, lambda k: SPLITS[(k * 7) % 10])
        flat, f1 = version("flat", "v1", flat_ids)
        yield {
            "db": db, "project": project.id, "big": big, "small": small, "flat": flat, "b1": b1, "s1": s1, "f1": f1,
            "ids": big_ids, "flat_ids": flat_ids, "images": images, "version": version,
        }  # fmt: skip


def _mix(client, admin, world, sources, ok=True, seed=0, **more):
    body = {"recipe": {"seed": seed, "sources": sources}, **more}
    resp = client.post(f"/api/projects/{world['project']}/mixes", json=body, headers=admin)
    assert (resp.status_code == 200) is ok, resp.text
    return resp.json()


def _members(world, release_id):
    """Of a version: every image (with its hash, camera, …) and its split."""
    world["db"].expire_all()
    rows = world["db"].query(ReleaseItem, Item).join(Item, Item.id == ReleaseItem.item_id)
    return [(item, member.split) for member, item in rows.filter(ReleaseItem.release_id == release_id)]


def _train(world, release_id):
    return [item for item, split in _members(world, release_id) if split in ("train", "")]


# ---- rules of before ---------------------------------------------------------------------------------------------

# What version 0.129.1 picked by these rules from the datasets above (how many, and a hash of the images and splits)
BEFORE = {
    "whole": (0, {"big": {}, "small": {}, "flat": {}}),
    "images": (0, {"big": {"limits": {"train": {"images": 60}}}, "flat": {"limits": {"train": {"images": 9}}}}),
    "another seed": (7, {"big": {"limits": {"train": {"images": 60}}}, "flat": {"limits": {"train": {"images": 9}}}}),
    "per camera": (3, {"big": {"limits": {"train": {"per_camera": 6}, "val": {"images": 9, "per_camera": 4}}}, "small": {}}),
    "background": (1, {"big": {"background": 0.1}, "small": {"background": 0}}),
    "all of it": (
        5,
        {
            "small": {"limits": {"train": {"images": 20, "per_camera": 8}, "val": {"images": 3}}, "background": 0.2},
            "big": {"limits": {"train": {"images": 70, "per_camera": 12}}, "background": 0.15},
            "flat": {"limits": {"train": {"per_camera": 2, "images": 11}}, "background": 0.05},
        },
    ),
    "some cameras, other splits": (
        2,
        {
            "big": {
                "filter": {"camera": ["cam-0", "cam-3"]}, "takes": {"train": "train", "test": "val"},
                "limits": {"train": {"images": 40}, "val": {"images": 5}},
            }
        },
    ),
}  # fmt: skip
PICKED = {
    "whole": (336, "415948e8df933463"),
    "images": (103, "ed8d7fc5e4e8c71c"),
    "another seed": (103, "53cfca07ae028066"),
    "per camera": (106, "991ac63ed6a07e08"),
    "background": (230, "5c1c4151d6cf8454"),
    "all of it": (120, "b8c1f627134f80ef"),
    "some cameras, other splits": (45, "d416a0dc8471d8fb"),
}


@pytest.mark.parametrize("name", BEFORE)
def test_a_rule_of_before_picks_the_same_images(client, admin, many, name):
    seed, rule = BEFORE[name]
    sources = [{"dataset": many[dataset], **said} for dataset, said in rule.items()]
    made = _mix(client, admin, many, sources, seed=seed, dataset="mix", version="v1")
    picked = sorted(f"{item.sha256}:{split}" for item, split in _members(many, made["release_id"]))
    assert (len(picked), hashlib.sha256("\n".join(picked).encode()).hexdigest()[:16]) == PICKED[name]


# ---- how much, and in which way ----------------------------------------------------------------------------------


def test_a_share_at_random_stays_a_share(client, admin, many):
    sources = [{"dataset": many["big"], "pick": "random", "limits": {"train": {"share": 0.3}}}]
    seen = _mix(client, admin, many, sources, seed=4, dataset="mix", dry_run=True)
    said = seen["sources"][0]
    assert said["from"] == {"train": 210, "val": 30, "": 30} and sum(said["taken"].get(s, 0) for s in ("train", "")) == 72
    assert said["pick"] == "random" and "groups" not in said and "asked" not in said and "capped" not in seen
    made = _mix(client, admin, many, sources, seed=4, dataset="mix", version="v1")["release_id"]
    first = {item.sha256 for item in _train(many, made)}
    # any 72 of them: the first by the hash of the seed, whichever camera they are of
    pool = [item.sha256 for item in _train(many, many["b1"])]
    assert first == set(sorted(pool, key=lambda sha: mixes._order(4, sha))[:72])
    other = _mix(client, admin, many, sources, seed=5, dataset="other", version="v1")["release_id"]
    assert first != {item.sha256 for item in _train(many, other)}

    # the dataset grew: the same rule takes 30% of what there is now, nearly all of the first ones still among them
    more = many["images"](range(5000, 5100))
    many["version"]("big", "v2", [*many["ids"], *more], lambda k: "train" if k >= 300 else SPLITS[k % 10])
    again = client.post(f"/api/releases/{made}/again", json={}, headers=admin).json()
    second = {item.sha256 for item in _train(many, again["release_id"])}
    assert len(second) == 102 and len(first - second) < 15
    shown = client.get(f"/api/releases/{again['release_id']}", headers=admin).json()["recipe"]
    assert shown["sources"][0]["rule"]["limits"] == {"train": {"share": 0.3}} and shown["seed"] == 4


@pytest.mark.parametrize(
    ("by", "of"),
    [
        ("camera", lambda item: item.camera), ("site", lambda item: item.site),
        ("folder", lambda item: item.rel_path.rpartition("/")[0] or "."),
        ("label_source", lambda item: int(item.file_name[:-4]) % 4),
    ],
)  # fmt: skip
def test_evenly_over_the_groups_asked_for(client, admin, many, by, of):
    rule = {"dataset": many["big"], "pick": by, "limits": {"train": {"images": 40}}}
    made = _mix(client, admin, many, [rule], dataset="mix", version="v1")
    there = Counter(of(item) for item in _train(many, many["b1"]))
    got = Counter(of(item) for item in _train(many, made["release_id"]))
    assert sum(got.values()) == 40 and got.keys() == there.keys()
    full = max(got.values())
    assert all(count >= full - 1 or count == there[group] for group, count in got.items())  # the same of each, or all
    assert made["sources"][0]["pick"] == by

    limits = {"train": {"images": 200, "per_group": 3}}
    made = _mix(client, admin, many, [{**rule, "limits": limits}], dataset="few", version="v1")
    known = Counter(of(item) for item in _train(many, made["release_id"]) if of(item))
    assert max(count for group, count in known.items() if group) == 3


def test_more_than_there_is_is_told_of(client, admin, many):
    sources = [{"dataset": many["flat"], "pick": "random", "limits": {"train": {"images": 5000}}}]
    seen = _mix(client, admin, many, sources, dry_run=True)
    assert seen["sources"][0]["asked"] == {"train": 5000}
    told = "flat: train 5,000장을 적었지만 뽑을 수 있는 이미지가 32장이라 32장만 뽑습니다."
    assert seen["notes"] == seen["capped"] == [told]
    made = _mix(client, admin, many, sources, dataset="mix", version="v1")
    assert made["notes"] == seen["capped"] and len(_train(many, made["release_id"])) == 32
    # held up by another limit
    sources = [{"dataset": many["big"], "pick": "site", "limits": {"train": {"images": 100, "per_group": 20}}}]
    assert "묶음마다 최대" in _mix(client, admin, many, sources, dry_run=True)["notes"][0]
    sources[0]["limits"]["train"] = {"share": 0.5, "per_group": 20}
    told = _mix(client, admin, many, sources, dry_run=True)["notes"][0]
    assert told.startswith("big: train 50%(120장)를 적었지만 묶음마다 최대")
    # evenly over what its images do not have
    sources = [{"dataset": many["flat"], "pick": "site", "limits": {"train": {"images": 5}}}]
    seen = _mix(client, admin, many, sources, dry_run=True)
    assert seen["sources"][0]["pick"] == "random" and "사이트 정보가 없어" in seen["notes"][0]


@pytest.mark.parametrize(
    ("rule", "why"),
    [
        ({"pick": "colour"}, "pick은"), ({"limits": {"train": {"share": 30}}}, "0보다 크고"),
        ({"limits": {"train": {"share": 0}}}, "0보다 크고"), ({"limits": {"train": {"share": 0.5, "images": 5}}}, "하나만"),
        ({"limits": {"train": {"percent": 30}}}, "모르는 한도"), ({"share": 0.3}, "limits 안에"),
        ({"pick": "random", "limits": {"train": {"per_group": 5}}}, "골고루"),
        ({"pick": "site", "limits": {"train": {"per_camera": 5}}}, "per_group"),
        ({"limits": {"train": {"per_camera": 5, "per_group": 5}}}, "하나만"),
    ],
)  # fmt: skip
def test_what_cannot_be_asked_for(rule, why):
    with pytest.raises(services.ServiceError, match=why):
        mixes.clean({"sources": [{"dataset": "x", **rule}]})


@pytest.mark.parametrize("by", [None, *mixes.PICKS])
def test_what_any_source_measures_with_is_never_trained_on(client, admin, many, by):
    limits = {"train": {"share": 0.9}}
    sources = [{"dataset": many[d], "limits": limits, **({"pick": by} if by else {})} for d in ("small", "big", "flat")]
    made = _mix(client, admin, many, sources, seed=3, dataset="mix", version="v1")
    held = {item.id for r in ("b1", "s1", "f1") for item, split in _members(many, many[r]) if split in ("val", "test")}
    train = {item.id for item in _train(many, made["release_id"])}
    assert len(train) > 200 and not train & held


def test_some_of_the_picked_images_are_shown(client, admin, many):
    limits = {"train": {"images": 20}}
    sources = [{"dataset": many[d], "pick": "random", "limits": limits} for d in ("big", "flat")]
    seen = _mix(client, admin, many, sources, dataset="mix", dry_run=True)
    assert Counter(one["dataset"] for one in seen["sample"]) == {"big": 6, "flat": 6}
    assert all(one["thumb_url"].startswith("/media/thumb/") for one in seen["sample"])
    made = _mix(client, admin, many, sources, dataset="mix", version="v1")
    assert {one["id"] for one in seen["sample"]} <= {item.id for item in _train(many, made["release_id"])}
    assert "sample" not in made


# ---- what there is to pick from ----------------------------------------------------------------------------------


def test_only_groups_there_are_can_be_picked_over(client, admin, many):
    def groups(release):
        got = client.get(f"/api/releases/{release}/pick-groups", headers=admin).json()
        return got["images"], {g["by"]: g["groups"] for g in got["groups"]}

    # (of the images to train on: those of val and test do not count, nor what nobody has labelled)
    cameras = {item.camera for item in _train(many, many["b1"])} - {""}
    assert groups(many["b1"]) == (240, {"camera": len(cameras), "site": 2, "folder": 4, "label_source": 3})
    assert groups(many["f1"]) == (32, {})  # nothing known, and one folder
    own = many["images"](range(7000, 7010), camera=lambda n: f"c{n}", folder=lambda n: f"{n}/", site=lambda n: "one")
    _, alone = many["version"]("alone", "v1", own, lambda k: "train")
    assert groups(alone) == (10, {})  # every image its own camera and folder, and a single site


def test_images_taken_from_videos_are_picked_over_videos(client, admin, many):
    big = many["db"].get(Release, many["b1"])
    rule = [{"dataset": many["big"], "pick": "camera", "limits": {"train": {"images": 20}}}]
    path = f"/api/releases/{many['b1']}/pick-groups"
    assert client.get(path, headers=admin).json()["films"] is False
    assert "films" not in _mix(client, admin, many, rule, dry_run=True)["sources"][0]
    big.stats = {**big.stats, "frames": {"items": 300, "videos": len(big.stats["cameras"])}}
    many["db"].commit()
    assert client.get(path, headers=admin).json()["films"] is True
    assert _mix(client, admin, many, rule, dry_run=True)["sources"][0]["films"] is True


def test_what_a_dataset_has_to_give(client, admin, many):
    def offered():
        got = client.get(f"/api/projects/{many['project']}/pick-from", headers=admin).json()
        return {d["dataset"]: d for d in got}

    first = offered()
    assert first[many["big"]]["releases"] == [{"id": many["b1"], "splits": {"train": 210, "val": 30, "test": 30, "": 30}}]
    assert sum(first[many["small"]]["releases"][0]["splits"].values()) == 55  # five nobody has looked at
    assert not any(d["copy"] for d in first.values())
    tests, _ = many["version"]("tests", "v1", many["images"](range(8000, 8010)), lambda k: "test")
    # one put together by hand from two of them, one by a rule, and one with an image of its own
    both, _ = many["version"]("both", "v1", [*many["ids"], *many["flat_ids"]])
    mixed = _mix(client, admin, many, [{"dataset": many["big"]}], dataset="mix", version="v1")
    mix = many["db"].get(Release, mixed["release_id"]).dataset_id
    wider, _ = many["version"]("wider", "v1", [*many["ids"], *many["images"]([9000])])
    now = offered()
    assert {d for d, said in now.items() if said["copy"]} == {both, mix, many["big"]}  # (all of big is in wider)
    assert now[tests]["releases"][0]["splits"] == {"test": 10} and not now[wider]["copy"]


# ---- for one training --------------------------------------------------------------------------------------------


def test_the_same_rule_for_one_training(client, admin, many):
    def pick(*picks, **more):
        body = {"picks": list(picks), **more}
        resp = client.post(f"/api/projects/{many['project']}/training-data", json=body, headers=admin)
        assert resp.status_code == 200, resp.text
        return resp.json()

    some = {"release": many["b1"], "share": 0.25, "pick": "site"}
    rest = {"release": many["f1"], "limits": {"train": {"images": 10}, "val": {"images": 2}}, "pick": "random"}
    seen = pick(some, rest, seed=5, dry_run=True)
    assert seen["again"] is False and seen["splits"]["val"] == 32 and len(seen["sample"]) == 12
    made = pick(some, rest, seed=5)
    assert len(_train(many, made["release_id"])) == 70
    for again in (pick(rest, some, seed=5), pick(rest, some, seed=5, dry_run=True)):
        assert (again["release_id"], again["again"], again["splits"]) == (made["release_id"], True, seen["splits"])
    other = pick(some, rest, seed=6)
    assert (other["version"], other["again"]) == ("v2", False)
    assert {i.id for i in _train(many, other["release_id"])} != {i.id for i in _train(many, made["release_id"])}
    over = pick({"release": many["f1"], "images": 999}, dry_run=True)
    assert "32장만" in over["notes"][0]

    # all of them: however they are picked and whatever the seed, it is the version there is
    whole = pick({"release": many["b1"]}, {"release": many["f1"]})
    same = pick({"release": many["b1"], "pick": "random"}, {"release": many["f1"], "share": 1}, seed=9)
    assert same["release_id"] == whole["release_id"] and same["again"] is True
    assert pick({"release": many["b1"], "pick": "random", "share": 1}, seed=3)["release_id"] == many["b1"]
