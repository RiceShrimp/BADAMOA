"""Versions: dividing them into train · val · test, what changed between two of them, their story, going on from an
older one, and a failed job that says why."""

from __future__ import annotations

import time

import pytest
from sample_data import make_yolo
from test_catalog import _import, _start_import, _wait_import, hub  # noqa: F401  (the fixture)
from test_import_pause import _claim, _item, _node
from test_labeling import _login

from badamoa.hub import division
from badamoa.hub.services import ServiceError

EIGHTY = {"train": 80, "val": 10, "test": 10}


def _deal(units, ratios=EIGHTY, **known):
    out = division.deal(units, division.ratios_of(ratios), **known)
    return out, {s: sum(units[k] for k, split in out.items() if split == s) for s in division.SPLITS}


# ---- the ratio ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("images", "ratios", "comes_to"),
    [
        (120, EIGHTY, (96, 12, 12)),
        (120, {"train": 80, "val": 20}, (96, 24, 0)),
        (1000, {"train": 1, "val": 1, "test": 2}, (250, 250, 500)),
        (7, EIGHTY, (5, 1, 1)),  # too few to be exact: one at least of each
        (3, EIGHTY, (1, 1, 1)),
        (1, EIGHTY, (1, 0, 0)),
        (5, {"test": 1}, (0, 0, 5)),
    ],
)
def test_a_ratio_comes_out_as_asked(images, ratios, comes_to):
    assert tuple(_deal({f"i:{n}": 1 for n in range(images)}, ratios)[1].values()) == comes_to


def test_images_keep_their_side_when_more_come_in():
    first, _ = _deal({f"i:{n}": 1 for n in range(120)})
    more = {f"i:{n}": 1 for n in range(300)}
    second, counts = _deal(more, before=first)
    assert counts == {"train": 240, "val": 30, "test": 30} and all(second[k] == v for k, v in first.items())
    # another ratio moves as few as it must
    third, counts = _deal({k: 1 for k in first}, {"train": 70, "val": 20, "test": 10}, before=first)
    assert counts == {"train": 84, "val": 24, "test": 12} and sum(third[k] != v for k, v in first.items()) == 12
    # what is fixed stays, whatever the ratio
    assert _deal({k: 1 for k in first}, {"val": 1}, fixed=first)[0] == first


def test_groups_are_never_cut_and_every_split_gets_one():
    sizes = {f"g:{n}": size for n, size in enumerate([60, 40, 26, 18, 14, 12, 8])}
    out, counts = _deal(sizes)
    assert set(out) == set(sizes) and sum(counts.values()) == 178 and min(counts.values()) > 0
    assert all(abs(counts[s] - 178 * EIGHTY[s] / 100) <= 8 for s in counts)
    assert min(_deal({"g:a": 5000, "g:b": 10, "g:c": 10, "g:d": 10})[1].values()) == 10  # few and uneven
    two = _deal({"g:a": 100, "g:b": 100})[1]
    assert two == {"train": 100, "val": 100, "test": 0}  # a training needs a val before a test
    assert _deal({"g:a": 5})[1] == {"train": 5, "val": 0, "test": 0}
    # divided by hand before, and now by a ratio: the one group too many in train goes where it is missing
    hand = {"g:a": "train", "g:b": "train", "g:c": "train", "g:d": "val", "g:e": "test"}
    out, counts = _deal({"g:a": 80, "g:b": 62, "g:c": 12, "g:d": 8, "g:e": 16}, before=hand)
    assert counts == {"train": 142, "val": 20, "test": 16} and out == {**hand, "g:c": "val"}


def test_what_dividing_takes():
    for wrong in (
        {"ratios": {"train": -1}}, {"ratios": {"train": "x"}}, {"ratios": {"train": 0}}, {"ratios": {"train": float("nan")}},
        {"by": "weather"}, {"by": "camera", "groups": {"a": "dev"}}, {"by": "", "groups": {"a": "val"}}, {"how": 1},
    ):  # fmt: skip
        with pytest.raises(ServiceError):
            division.clean(wrong)
    assert division.clean(None) is None and division.clean({}) is None and division.clean({"by": "camera"}) is None


# ---- confirming divides -----------------------------------------------------------------------------------


def _cameras(settings, release_id, of):
    """Which camera each image of a version is from: ``of`` its file's name."""
    from sqlalchemy import select

    from badamoa.hub.catalog_models import Item, ReleaseItem
    from badamoa.hub.db import Database

    database = Database(settings.database_url)
    with database.session() as db:
        ids = select(ReleaseItem.item_id).where(ReleaseItem.release_id == release_id)
        for item in db.scalars(select(Item).where(Item.id.in_(ids))):
            item.camera = of(item.file_name)
    database.engine.dispose()


def _splits(hub, release_id):  # noqa: F811
    items = hub.get(f"/api/releases/{release_id}/items", params={"limit": 200}).json()["items"]
    return {i["file_name"]: i["split"] for i in items}


def _fix(hub, release_id, item_id, boxes):  # noqa: F811
    done = hub.put(f"/api/releases/{release_id}/items/{item_id}/labels", json={"boxes": boxes})
    assert done.status_code == 200, done.text
    return done.json()["release_id"]


def _undivided(root, count=12, seed=0):
    """Images in one folder, of no split."""
    make_yolo(root, train=count, val=0, seed=seed)
    text = (root / "data.yaml").read_text(encoding="utf-8")
    for part in ("images", "labels"):
        for path in (root / part / "train").iterdir():
            path.rename(root / part / path.name.replace("train_", "pic_"))
        (root / part / "train").rmdir()
    (root / "data.yaml").write_text(text[text.index("names:") :], encoding="utf-8")
    return root


def test_confirming_divides_by_camera_and_later_images_follow(hub, tmp_path, settings):  # noqa: F811
    root = _undivided(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "나누기"}).json()["id"]
    v1 = _import(hub, project, root, "v1")
    _cameras(settings, v1, lambda name: f"cam{int(name[4:8]) % 4}")
    first = hub.get(f"/api/releases/{v1}/items").json()["items"][0]
    draft = _fix(hub, v1, first["id"], [[0, 0.5, 0.5, 0.2, 0.2]])

    # ---- how it is now, and the groups there are to choose from
    seen = hub.post(f"/api/releases/{draft}/division", json={}).json()
    assert (seen["undivided"], seen["images"], seen["splits"]) == (12, 12, {"": 12})
    assert [k["by"] for k in seen["kinds"]] == ["camera"] and seen["group_count"] == 4
    assert seen["groups"][0] | {"labelled": 0} == {
        "name": "cam0", "images": 3, "labelled": 0, "now": {"": 3}, "to": "",
    }  # fmt: skip
    # ---- a ratio fills it, what is chosen by hand stays as chosen; looking changes nothing
    wanted = {"ratios": {"train": 50, "val": 25, "test": 25}, "by": "camera", "groups": {"cam2": "test"}}
    asked = hub.post(f"/api/releases/{draft}/division", json=wanted).json()
    assert asked["splits"] == {"train": 6, "val": 3, "test": 3} and not asked["notes"]
    where = {g["name"]: g["to"] for g in asked["groups"]}
    assert where["cam2"] == "test" and set(_splits(hub, draft).values()) == {""}
    odd = hub.post(f"/api/releases/{draft}/division", json={"ratios": EIGHTY, "by": "camera"}).json()
    assert odd["shares"] == {"train": 50.0, "val": 25.0, "test": 25.0} and "실제로는 50/25/25%" in odd["notes"][0]

    made = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2", "divide": wanted}).json()
    assert (made["divided"], made["edited"]) == (12, 1) and made["splits"] == asked["splits"]
    assert _splits(hub, made["release_id"]) == {n: where[f"cam{int(n[4:8]) % 4}"] for n in _splits(hub, v1)}
    assert set(_splits(hub, v1).values()) == {""}  # v1 is as it was

    # ---- the same folder with more in it: images there keep their side, new ones of a known camera go to its side
    # (the camera is known from a list beside the images), one of a camera never seen is asked about
    more = _undivided(tmp_path / "more", count=3, seed=9)
    for part in ("images", "labels"):
        for path in (more / part).iterdir():
            path.rename(root / part / path.name.replace("pic_00", "new_00"))
    cameras = {"new_0000": "cam2", "new_0001": "cam9"}
    (root / "image_info.csv").write_text(
        "file,camera\n" + "".join(f"images/{name}.jpg,{camera}\n" for name, camera in cameras.items()), encoding="utf-8"
    )
    v3 = _import(hub, project, root, "v3")
    now = _splits(hub, v3)
    assert {n: s for n, s in now.items() if n.startswith("pic")} == _splits(hub, made["release_id"])
    assert (now["new_0000.jpg"], now["new_0001.jpg"], now["new_0002.jpg"]) == ("test", "", "")
    left = hub.post(f"/api/releases/{v3}/division", json={"ratios": EIGHTY, "by": "camera", "keep": True}).json()
    assert left["undivided"] == 2 and left["moved"] == 0 and left["last"]["by"] == "camera"


def test_images_kept_for_measuring_are_not_trained_on_unsaid(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "잰 이미지"}).json()["id"]
    v1 = _import(hub, project, make_yolo(tmp_path / "ds"), "v1")
    body = {"sources": [v1], "version": "v2", "divide": {"by": "folder", "groups": {"images/val": "train"}}}
    seen = hub.post("/api/releases", json={**body, "dry_run": True}).json()
    assert seen["splits"] == {"train": 8} and seen["division"]["moved"] == 2
    assert (seen["division"]["held_out"]["images"], seen["division"]["held_out"]["here"]) == (2, 2)
    v2 = hub.post("/api/releases", json=body).json()["release_id"]
    # …and from a version that never measured with them, for the one that does
    again = {"sources": [v2], "version": "v3", "dry_run": True, "divide": {"ratios": {"train": 1}, "by": ""}}
    assert hub.post("/api/releases", json=again).json()["division"]["held_out"] is None  # in train there already
    aside = {"by": "folder", "groups": {"images/val": ""}}
    unsplit = hub.post("/api/releases", json={**body, "version": "x", "divide": aside})
    out = hub.post("/api/releases", json={**again, "sources": [unsplit.json()["release_id"]]}).json()["division"]["held_out"]
    assert out["images"] == 2 and out["here"] == 0 and out["where"][0]["version"] == "v1"


def test_left_undivided_on_purpose_and_dividing_alone(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "그대로"}).json()["id"]
    v1 = _import(hub, project, _undivided(tmp_path / "ds"), "v1")
    first = hub.get(f"/api/releases/{v1}/items").json()["items"][0]
    draft = _fix(hub, v1, first["id"], [])
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2", "divide": {"left": True}}).json()["release_id"]
    assert hub.post(f"/api/releases/{v2}/division", json={}).json()["last"]["left"] is True  # not asked again
    # nothing fixed, but divided: a version all the same; nothing of either: none
    draft = _fix(hub, v2, first["id"], [[0, 0.5, 0.5, 0.1, 0.1]])
    hub.post(f"/api/releases/{draft}/items/{first['id']}/revert")
    assert hub.post(f"/api/releases/{draft}/confirm", json={"version": "v3"}).status_code == 400
    made = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v3", "divide": {"ratios": EIGHTY, "by": ""}}).json()
    assert made["splits"] == {"train": 10, "val": 1, "test": 1} and made["edited"] == 0
    assert "12장의 split을 나눔" in hub.get(f"/api/releases/{made['release_id']}").json()["note"]


def test_a_pipeline_confirms_and_divides(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "파이프라인"}).json()["id"]
    v1 = _import(hub, project, _undivided(tmp_path / "ds"), "v1")
    step = {"kind": "confirm", "config": {"divide": {"ratios": EIGHTY, "by": "", "keep": True}}}

    def run(on):
        started = hub.post("/api/pipeline-runs", json={"release_id": on, "steps": [step]})
        assert started.status_code == 200, started.text
        for _ in range(100):
            now = hub.get(f"/api/pipeline-runs/{started.json()['id']}").json()
            if now["status"] != "running":
                return now["steps"][0]
            time.sleep(0.2)

    done = run(v1)  # nothing fixed: divided, as a version of its own
    assert done["message"] == "v2 만듦 · train 10 · val 1 · test 1" and "80/10/10으로 나눔" in done["summary"]
    assert run(done["made_release"]["id"])["message"] == "고친 이미지가 없어 새 버전을 만들지 않음"  # nothing left to do
    wrong = {"release_id": v1, "steps": [{"kind": "confirm", "config": {"divide": {"by": "camera"}}}]}
    assert hub.post("/api/pipeline-runs", json=wrong).status_code == 400


# ---- what changed, and the story ----------------------------------------------------------------------------


def test_the_story_of_versions_and_the_images_behind_each_number(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "이야기"}).json()["id"]
    v1 = _import(hub, project, root, "v1", note="처음")
    items = {i["file_name"]: i for i in hub.get(f"/api/releases/{v1}/items", params={"limit": 50}).json()["items"]}

    def boxes(name):
        return [b[:5] for b in items[name]["boxes"]]

    a, b, c = "train_0000.jpg", "train_0003.jpg", "train_0004.jpg"
    _fix(hub, v1, items[a]["id"], [*boxes(a), [0, 0.02, 0.02, 0.03, 0.03]])  # one more
    _fix(hub, v1, items[b]["id"], boxes(b)[1:])  # one less
    other = [[(x[0] + 1) % 3 if n == 0 else x[0], *x[1:]] for n, x in enumerate(boxes(c))]
    draft = _fix(hub, v1, items[c]["id"], other)  # one of another class
    working = hub.get(f"/api/releases/{draft}/changes").json()
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]
    made = {"sources": [v2], "version": "v3", "classes": {"1": "truck"}, "filter": {"split": "val"}, "exclude": True}
    v3 = hub.post("/api/releases", json=made).json()["release_id"]
    dataset = hub.get(f"/api/releases/{v1}").json()["dataset"]["id"]

    # ---- the list does not wait for the numbers; asked for once they are kept
    told = hub.get(f"/api/datasets/{dataset}/versions").json()["versions"]
    assert [v["version"] for v in told] == ["v3", "v2", "v1"]
    assert [[h["id"] for h in v["how"]] for v in told] == [["part", "classes"], ["labels"], ["import"]]
    assert told[2]["before"] is None and told[2]["note"] == "처음" and told[1]["by"] == "admin"
    now = hub.get(f"/api/releases/{v2}/what-changed").json()
    # the same numbers as the work in progress had
    same = ("boxes", "images_by_kind", "items", "class_changes")
    assert {k: now[k] for k in same} == {k: working[k] for k in same}
    assert now["boxes"] == {"added": 1, "removed": 1, "moved": 0, "reclassed": 1} and now["base"]["version"] == "v1"
    told = {v["version"]: v for v in hub.get(f"/api/datasets/{dataset}/versions").json()["versions"]}
    assert told["v2"]["changes"]["boxes"] == now["boxes"] and told["v2"]["changes"]["images"] == 3

    # ---- a class called something else is one class for another; the same labels in a new list are no change
    renamed = hub.get(f"/api/releases/{v3}/what-changed").json()
    assert renamed["classes"] == {"added": ["truck"], "removed": ["car"]} and renamed["items"]["out"] == 2
    assert renamed["boxes"]["added"] == renamed["boxes"]["removed"] == renamed["boxes"]["moved"] == 0
    assert [(x["from"], x["to"]) for x in renamed["class_changes"]] == [("car", "truck")]

    # ---- each number leads to its images, with the labels before
    compared = hub.get(f"/api/releases/{v2}/compare", params={"other": v1}).json()
    assert compared["changes"]["boxes"] == now["boxes"] and compared["relabelled"] == 3

    def changed(release, versus, kind=""):
        page = hub.get(f"/api/releases/{release}/items", params={"versus": versus, "changed": kind}).json()
        return {i["file_name"]: i.get("change") for i in page["items"]}

    assert set(changed(v2, v1)) == {a, b, c} and changed(v2, v1, "added")[a]["added"] == 1
    assert set(changed(v2, v1, "reclassed")) == {c} and set(changed(v2, v1, "removed")) == {b}
    assert set(changed(v2, v3, "in")) == {"val_0000.jpg", "val_0001.jpg"} and not changed(v3, v2, "in")
    assert hub.get(f"/api/releases/{v2}/items", params={"versus": v1, "changed": "what"}).status_code == 400
    seen = hub.get(f"/api/releases/{v3}/items/{items[a]['id']}", params={"versus": v1}).json()["versus"]
    assert seen["version"] == "v1" and len(seen["boxes"]) == len(boxes(a))
    assert [g["name"] for g in seen["gone_classes"]] == (["car"] if any(x[0] == 1 for x in boxes(a)) else [])


def test_versions_made_before_say_how_they_came_to_be(hub, tmp_path, settings):  # noqa: F811
    from sqlalchemy import update

    from badamoa.hub.catalog_models import Release
    from badamoa.hub.db import Database

    project = hub.post("/api/projects", json={"name": "예전"}).json()["id"]
    v1 = _import(hub, project, make_yolo(tmp_path / "ds"), "v1")
    hub.post("/api/releases", json={"sources": [v1], "version": "v2", "split": {"train": 50, "val": 50}})
    item = hub.get(f"/api/releases/{v1}/items").json()["items"][0]["id"]
    v2 = hub.get(f"/api/projects/{project}/datasets").json()[0]["releases"][0]["id"]
    draft = _fix(hub, v2, item, [])
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v3"})
    mix = {"seed": 0, "sources": [{"dataset": hub.get(f"/api/releases/{v1}").json()["dataset"]["id"]}]}
    picked = {"recipe": mix, "dataset": "골라 모음", "version": "v1"}
    hub.post(f"/api/projects/{project}/mixes", json=picked).raise_for_status()
    database = Database(settings.database_url)
    with database.session() as db:
        db.execute(update(Release).values(made={}))  # as an older Hub left them
    database.engine.dispose()
    sets = {d["name"]: d["id"] for d in hub.get(f"/api/projects/{project}/datasets").json()}
    told = hub.get(f"/api/datasets/{sets['street']}/versions").json()["versions"]
    assert [[h["id"] for h in v["how"]] for v in told] == [["labels"], ["split"], ["import"]]
    picked = hub.get(f"/api/datasets/{sets['골라 모음']}/versions").json()["versions"][0]
    assert picked["for_training"] and [h["name"] for h in picked["how"]] == ["학습용으로 모음"]
    assert not any(v["for_training"] for v in told)


# ---- 이 버전에서 다시 시작 ------------------------------------------------------------------------------------


def test_going_on_from_an_older_version_loses_nothing(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "다시"}).json()["id"]
    v1 = _import(hub, project, make_yolo(tmp_path / "ds"), "v1")
    items = [i["id"] for i in hub.get(f"/api/releases/{v1}/items", params={"limit": 50}).json()["items"]]
    draft = _fix(hub, v1, items[0], [])
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]
    draft = _fix(hub, v2, items[3], [[0, 0.5, 0.5, 0.3, 0.3]])  # under way when someone goes back
    assert hub.post(f"/api/releases/{v2}/restart", json={}).status_code == 400  # the newest already

    seen = hub.post(f"/api/releases/{v1}/restart", json={"dry_run": True}).json()
    assert (seen["version"], seen["newest"]["version"]) == ("v3", "v2") and seen["changes"]["images"] == 1
    assert seen["draft"] == {"id": draft, "edited": 1, "missing": 0, "fits": True}
    made = hub.post(f"/api/releases/{v1}/restart", json={}).json()
    v3 = made["release_id"]
    views = {r: hub.get(f"/api/releases/{r}").json() for r in (v1, v2, v3)}
    assert views[v3]["digest"] == views[v1]["digest"] and views[v3]["base"]["version"] == "v1"  # exactly what v1 is
    assert views[v2]["status"] == "ready" and views[v3]["draft"]["id"] == draft and views[v3]["draft"]["edited"] == 1
    told = hub.get(f"/api/datasets/{views[v1]['dataset']['id']}/versions").json()
    assert told["versions"][0]["how"][0]["id"] == "restart" and told["versions"][0]["from"]["version"] == "v1"

    # ---- the work in progress goes onto the new version, its fix with it
    moved = hub.post(f"/api/releases/{draft}/rebase").json()
    assert moved["kept"] == 1 and moved["base"] == "v3" and moved["dropped"] == 0
    v4 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v4"}).json()["release_id"]
    changed = hub.get(f"/api/releases/{v4}/what-changed").json()
    assert changed["images"] == 1 and changed["base"]["version"] == "v3"


# ---- why it failed ---------------------------------------------------------------------------------------------


def test_a_failed_import_says_why_and_is_forgotten_once_it_went_well(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "실패"}).json()["id"]
    job = _start_import(hub, project, tmp_path / "nothing", "v1")
    for _ in range(100):
        job = hub.get(f"/api/jobs/{job['id']}").json()
        if job["status"] == "failed":
            break
        time.sleep(0.2)
    assert job["error"] == f"폴더를 찾을 수 없습니다: {tmp_path / 'nothing'}"  # not the number its process ended with
    hub.post("/api/users", json={"username": "kim", "password": "kim-labels-pw"})
    kim = _login(hub, "kim", "kim-labels-pw")

    def told(client):
        return next(i for i in client.get("/api/imports").json() if i["job_id"] == job["id"])

    assert (told(hub)["mine"], told(kim)["mine"], told(hub)["again"]) == (True, False, False)
    _wait_import(hub, _start_import(hub, project, make_yolo(tmp_path / "nothing"), "v1"))
    assert told(hub)["again"] is True
    kim.close()


@pytest.mark.parametrize(
    ("lines", "error", "said"),
    [
        (["Traceback (most recent call last):", "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried 2 GiB",
          "실패: 학습 프로세스가 종료 코드 1로 끝났습니다."],
         "프로세스가 종료 코드 1로 끝났습니다.", "OutOfMemoryError: CUDA out of memory. Tried 2 GiB (종료 코드 1)"),
        (["epoch 3"], "프로세스가 종료 코드 -9로 끝났습니다.",
         "서버의 메모리가 모자라 운영체제가 작업을 멈춘 것 같습니다 (종료 코드 -9)"),
        (["무언가"], "프로세스가 종료 코드 3로 끝났습니다.", "프로세스가 종료 코드 3로 끝났습니다."),
        (["실패: 이미지를 찾지 못했습니다."], "노드 프로그램이 다시 켜졌습니다.", "노드 프로그램이 다시 켜졌습니다."),
    ],
)  # fmt: skip
def test_the_reason_is_taken_from_the_log(client, admin, lines, error, said):
    node_id, node = _node(client, admin)
    project = client.post("/api/projects", json={"name": "까닭"}, headers=admin).json()["id"]
    body = {"node_id": node_id, "path": "/data/x", "dataset": "x", "version": "v1"}
    client.post(f"/api/projects/{project}/imports", json=body, headers=admin)
    job = _claim(client, node)
    log = [{"ts": "2026-01-01T00:00:00Z", "stream": "stdout", "text": line} for line in lines]
    client.post(f"/api/agent/jobs/{job}/logs", json={"lines": log}, headers=node)
    client.post(f"/api/agent/jobs/{job}/complete", json={"status": "failed", "error": error}, headers=node)
    assert client.get(f"/api/jobs/{job}", headers=admin).json()["error"] == said


def test_a_folder_that_says_no_split_does_not_undo_one(client, admin):
    """A dataset divided on the Hub, imported again from its folder that names no splits."""
    node_id, node = _node(client, admin)
    project = client.post("/api/projects", json={"name": "다시 가져오기"}, headers=admin).json()["id"]

    def bring(version, items):
        body = {"node_id": node_id, "path": "/data/x", "dataset": "x", "version": version}
        client.post(f"/api/projects/{project}/imports", json=body, headers=admin)
        job = _claim(client, node)
        base = f"/api/agent/jobs/{job}/import"
        client.post(base + "/begin", json={"classes": ["a"], "total": len(items), "format": "yolo"}, headers=node)
        client.post(base + "/items", json={"items": items}, headers=node)
        done = client.post(base + "/finish", json={}, headers=node).json()
        client.post(f"/api/agent/jobs/{job}/complete", json={"status": "succeeded", "result": done}, headers=node)
        return done["release_id"]

    v1 = bring("v1", [{**_item(n), "split": ""} for n in range(1, 11)])
    body = {"sources": [v1], "version": "v2", "divide": {"ratios": EIGHTY, "by": ""}}
    v2 = client.post("/api/releases", json=body, headers=admin).json()
    assert v2["splits"] == {"train": 8, "val": 1, "test": 1}
    v3 = bring("v3", [{**_item(n), "split": "val" if n == 1 else ""} for n in range(1, 12)])

    def sides(release):
        page = client.get(f"/api/releases/{release}/items", params={"limit": 50}, headers=admin).json()["items"]
        return {i["file_name"]: i["split"] for i in page}

    assert sides(v3) == {**sides(v2["release_id"]), "1.jpg": "val", "11.jpg": ""}  # the folder's own word goes first


def test_moved_to_another_project_the_changed_images_are_still_the_right_ones(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    here = hub.post("/api/projects", json={"name": "여기"}).json()["id"]
    there = hub.post("/api/projects", json={"name": "저기"}).json()["id"]
    v1 = _import(hub, here, root, "v1")
    _wait_import(hub, _start_import(hub, here, root, "v1", dataset="same images"))  # so they are copied, not moved
    first = hub.get(f"/api/releases/{v1}/items").json()["items"][0]
    draft = _fix(hub, v1, first["id"], [[0, 0.9, 0.9, 0.05, 0.05]])
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]

    def changed():
        return [i["file_name"] for i in hub.get(f"/api/releases/{v2}/items", params={"versus": v1}).json()["items"]]

    assert changed() == [first["file_name"]]
    dataset = hub.get(f"/api/releases/{v1}").json()["dataset"]["id"]
    moved = hub.post(f"/api/datasets/{dataset}/move", json={"project_id": there})
    assert moved.status_code == 200 and moved.json()["copied"] == 8, moved.text
    assert changed() == [first["file_name"]]
