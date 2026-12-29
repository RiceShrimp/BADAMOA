"""Pictures a node took from videos (``badamoa.node.frames``): asking about a folder of videos, and when they may go.

They are registered originals, kept in the node's data folder. A version holding them is one like any other; the
place they are in (``StorageLocation``) names the video folder they came from (``source``), an image names its video
(``Item.camera``) and when in it (``Item.frame_ms``).

Nothing removes them but this: a dataset version (or project) removed from the trash for good, when the admin said its
pictures go too; an import stopped or thrown away, for what only it had taken; and an admin, on the storage screen,
for a video folder no dataset points at. Each time the node is told only which folder to go through (``data.frames``);
it asks which pictures any dataset of any project still points at and leaves those.
"""

from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from badamoa import video

from . import asks, services
from .catalog_models import (
    Batch,
    Dataset,
    Item,
    LabelRevision,
    LabelSpace,
    Project,
    Release,
    ReleaseItem,
    StorageLocation,
)
from .config import HubSettings
from .models import Job, Node, User
from .services import ServiceError

ACTIVE = ("queued", "running")
PAGE = 50_000


def too_old(node: Node) -> str:
    """Why this node cannot take pictures from videos ("" when it can)."""
    from . import training  # noqa: PLC0415  (it loads this module's dependants)

    version = training._version(node.agent_version or "")
    if version is None or version >= video.SINCE:
        return ""
    need = ".".join(str(n) for n in video.SINCE)
    return f"{node.name}의 MOA({node.agent_version})는 영상을 가져올 줄 모릅니다. 노드를 {need} 이상으로 업데이트하세요."


def _node(db: Session, node_id: str) -> Node:
    from . import catalog  # noqa: PLC0415  (each uses the other only when called)

    node = db.get(Node, node_id)
    catalog.import_node_problem(node)
    why = too_old(node)
    if why:
        raise ServiceError(409, why)
    return node


# ---- the import window -----------------------------------------------------------------------------


def survey(db: Session, settings: HubSettings, node_id: str, path: str) -> dict[str, Any]:
    """How many videos and images a folder on a node has (asked of the node, seconds at most)."""
    node = _node(db, node_id)
    if services.node_status(node, settings) == "offline":
        raise ServiceError(409, "노드가 꺼져 있어 폴더를 볼 수 없습니다.")
    node_id = node.id
    db.close()  # nothing more from the database while waiting for the node
    return asks.ask(node_id, "videos", {"path": path}, wait=30)


def look(db: Session, user: User, node_id: str, path: str, via: str = "api") -> Job:
    """A job that measures a folder's videos (how long, how big a picture gets): what an import of them would give is
    counted from its result (``expected``). The first on a server installs what reads videos."""
    node = _node(db, node_id)
    path = path.strip()
    if not path:
        raise ServiceError(400, "폴더 경로를 적으세요.")
    return services.create_job(db, user, "data.videos", {"path": path}, node.id, via=via)


def expected(found: dict[str, Any], settings: dict[str, Any]) -> dict[str, int]:
    """The most images (and bytes) an import with these settings takes from what ``look`` measured. A video that does
    not say how long it is counts as reaching the limit."""
    images = size = 0
    for length, picture in found.get("lengths") or []:
        n = video.looks(length, settings) if length else settings["max_frames"] or 1000
        images, size = images + n, size + n * picture
    measured = max(1, int(found.get("measured") or 0))
    more = max(1.0, int(found.get("videos") or 0) / measured)  # of thousands of videos only the first are measured
    return {"images": round(images * more), "bytes": round(size * more)}


# ---- what goes ----------------------------------------------------------------------------------------


def held(db: Session, *, releases: list[str] | None = None, projects: list[str] | None = None) -> dict[str, dict[str, int]]:
    """Of each version (or project), how many of its images were taken from videos, and their bytes (none: left out)."""
    if db.scalar(select(StorageLocation.id).where(StorageLocation.source != "").limit(1)) is None:
        return {}
    taken = select(StorageLocation.id).where(StorageLocation.source != "")
    if projects is not None:
        key, ids = Item.project_id, projects
        query = select(key, func.count(Item.id), func.sum(Item.bytes))
    else:
        key, ids = ReleaseItem.release_id, releases or []
        query = select(key, func.count(Item.id), func.sum(Item.bytes)).join(Item, Item.id == ReleaseItem.item_id)
    out: dict[str, dict[str, int]] = {}
    for start in range(0, len(ids), 900):  # SQLite takes up to 999 values at once
        rows = db.execute(
            query.where(key.in_(ids[start : start + 900]), Item.location_id.in_(taken)).group_by(key)
        )
        out.update({who: {"items": count, "bytes": size or 0} for who, count, size in rows})
    return out


def places_of(db: Session, *, release: Release | None = None, project: Project | None = None) -> set[str]:
    """The places (``StorageLocation``) of video pictures a version or project points at, or was filling."""
    query = select(StorageLocation.id).where(StorageLocation.source != "")
    if project is not None:
        mine = select(Item.location_id).where(Item.project_id == project.id)
        begun = select(Batch.location_id).where(Batch.project_id == project.id)
    else:
        mine = (
            select(Item.location_id)
            .join(ReleaseItem, ReleaseItem.item_id == Item.id)
            .where(ReleaseItem.release_id == release.id)
        )
        begun = select(Batch.location_id).where(Batch.id == release.batch_id)
    return set(db.scalars(query.where(StorageLocation.id.in_(mine) | StorageLocation.id.in_(begun))))


def _filling(db: Session, location: StorageLocation) -> bool:
    """An import of that video folder is waiting, running or paused: what it took may not be registered yet."""
    unfinished = (
        select(Release.id)
        .join(Batch, Batch.id == Release.batch_id)
        .where(Release.status == "building", Batch.location_id == location.id)
    )
    if db.scalar(unfinished.limit(1)) is not None:
        return True
    source = location.source.rstrip("/\\")
    for job in db.scalars(select(Job).where(Job.type == "data.import", Job.status.in_(ACTIVE))):
        here = location.node_id in (job.node_id, job.target_node_id)
        if here and str((job.params or {}).get("path") or "").rstrip("/\\") == source:
            return True
    return False


def let_go(db: Session, user_id: str | None, location_ids: set[str], via: str = "ui") -> int:
    """Have the nodes go through these places and remove the pictures no dataset points at. Returns how many places.
    One an import is filling (or whose server is switched off) waits: noted (``leftover``), and gone through once
    that import has ended, however it ends (``settle``)."""
    folders: dict[str, list[str]] = {}
    for location_id in sorted(location_ids):
        location = db.get(StorageLocation, location_id)
        node = db.get(Node, location.node_id) if location is not None and location.source else None
        if node is None:  # an ordinary folder, or a server that is gone: its files are its own again
            continue
        location.leftover = not node.enabled or _filling(db, location)
        if location.leftover:
            continue
        folders.setdefault(node.id, []).append(location.root)
    for node_id, roots in folders.items():
        job = Job(type="data.frames", params={"folders": roots}, target_node_id=node_id, created_by=user_id, created_via=via)
        job.requirements = {}
        db.add(job)
        db.flush()
        services.audit(db, user_id, via, "frames.remove", job.id, folders=len(roots), node=node_id)
    return sum(len(r) for r in folders.values())


def settle(db: Session) -> int:
    """Go through the places that had to wait (``let_go``) and need not any more. Called as an import ends, and now and
    then."""
    waiting = set(db.scalars(select(StorageLocation.id).where(StorageLocation.leftover)))
    return let_go(db, None, waiting, via="system") if waiting else 0


def registered(db: Session, node: Node, job_id: str, folder: str, after: str = "", limit: int = PAGE) -> dict[str, Any]:
    """The pictures of a place some dataset points at, of any project, page by page: a sweep leaves these."""
    job = db.get(Job, job_id)
    if job is None or job.node_id != node.id or job.type != "data.frames" or job.status != "running":
        raise ServiceError(404, "이 노드에서 실행 중인 정리 작업이 아닙니다.")
    if folder not in ((job.params or {}).get("folders") or []):
        raise ServiceError(400, "이 작업이 정리할 폴더가 아닙니다.")
    location = db.scalar(select(StorageLocation).where(StorageLocation.node_id == node.id, StorageLocation.root == folder))
    if location is None:
        return {"paths": [], "next": None}
    paths = list(
        db.scalars(
            select(Item.rel_path)
            .where(Item.location_id == location.id, Item.rel_path > after)
            .distinct()
            .order_by(Item.rel_path)
            .limit(limit)
        )
    )
    return {"paths": paths, "next": paths[-1] if len(paths) == limit else None}


# ---- the storage screen --------------------------------------------------------------------------------


def describe(db: Session, node_id: str, items: list[dict[str, Any]]) -> None:
    """Add to each video folder's pictures which datasets point at them (``datasets``, ``images``) and whether an
    import fills it now (``filling``), in place."""
    places = {
        loc.root: loc
        for loc in db.scalars(
            select(StorageLocation).where(StorageLocation.node_id == node_id, StorageLocation.source != "")
        )
    }
    for item in items:
        source = str(item.get("source") or "")
        item["label"] = source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or item["id"]
        location = places.get(item["id"])
        item["images"], item["datasets"], item["filling"] = 0, [], False
        if location is None:
            continue
        item["images"] = db.scalar(select(func.count(Item.id)).where(Item.location_id == location.id)) or 0
        rows = db.execute(
            select(Project.name, Dataset.name)
            .select_from(Item)
            .join(ReleaseItem, ReleaseItem.item_id == Item.id)
            .join(Release, Release.id == ReleaseItem.release_id)
            .join(Dataset, Dataset.id == Release.dataset_id)
            .join(Project, Project.id == Dataset.project_id)
            .where(Item.location_id == location.id)
            .distinct()
        )
        item["datasets"] = sorted(f"{project} / {dataset}" for project, dataset in rows)
        item["filling"] = _filling(db, location)


def clean(db: Session, user: User, node: Node, wanted: list[str], via: str = "api") -> Job:
    """An admin removes pictures no dataset points at: named one by one, never all at once."""
    services.require_admin(user)
    known = {i["id"]: dict(i) for i in (((node.storage or {}).get("kinds") or {}).get("frames") or {}).get("items") or []}
    names = list(dict.fromkeys(wanted))
    if not names:
        why = "영상에서 뽑은 이미지는 데이터셋의 원본이라 한꺼번에 비우지 않습니다"
        raise ServiceError(400, f"{why}. 지울 폴더를 하나씩 고르세요.")
    missing = [n for n in names if n not in known]
    if missing:
        raise ServiceError(400, f"이 서버가 마지막으로 알려 온 목록에 없습니다: {missing[0]}. 다시 재 본 뒤에 고르세요.")
    picked = [known[n] for n in names]
    describe(db, node.id, picked)
    for item in picked:
        if item["filling"]:
            raise ServiceError(409, f"{item['label']}: 이 영상 폴더를 가져오는 중(또는 일시정지)이라 지울 수 없습니다.")
        if item["images"]:
            what = ", ".join(item["datasets"][:3]) or "데이터셋"
            why = f"{what}의 원본 이미지 {item['images']:,}장이라 지울 수 없습니다"
            raise ServiceError(409, f"{item['label']}: {why}. 그 데이터셋을 휴지통에서 완전히 지울 때 함께 지웁니다.")
    job = services.create_job(db, user, "data.frames", {"folders": names}, node.id, via=via)
    services.audit(db, user.id, via, "frames.remove", job.id, folders=len(names), node=node.id)
    return job


# ---- a val split that keeps each video whole ----------------------------------------------------------------

_holdouts: dict[tuple[Any, ...], dict[str, Any] | None] = {}  # of finished versions, which do not change


def holdout(
    db: Session, release: Release, classes: list[int], unlabelled: str, fraction: float, data_format: str = ""
) -> dict[str, Any] | None:
    """What a training validates on when a version of video pictures has no val split: whole videos, about ``fraction``
    of the images it will train on. Taken image by image, val would hold what train has two seconds earlier and score
    far too well. Of one video only, its last stretch goes.

    ``{"by": "video" | "time", "videos": names, "from_ms": when the stretch begins, "images": how many}``; None when
    it is not needed (it has a val split, it is not of videos, nothing is held out)."""
    from . import catalog  # noqa: PLC0415  (each uses the other only when called)

    if fraction <= 0 or not catalog.from_videos(release):
        return None
    key = (release.id, release.digest, tuple(sorted(classes)), unlabelled, round(fraction, 4), data_format == "imagefolder")
    if release.digest and key in _holdouts:
        return _holdouts[key]
    found = _holdout(db, release, classes, unlabelled, fraction, data_format)
    if len(_holdouts) > 200:
        _holdouts.clear()
    _holdouts[key] = found
    return found


def _holdout(
    db: Session, release: Release, classes: list[int], unlabelled: str, fraction: float, data_format: str
) -> dict[str, Any] | None:
    space = db.get(LabelSpace, release.label_space_id)
    wanted = set(classes) or {int(c["id"]) for c in space.classes}
    videos: dict[str, list[int]] = {}  # name → when each image it gives the training is
    others = 0
    rows = db.execute(
        select(ReleaseItem.split, LabelRevision.state, LabelRevision.labelled_class_ids, Item.camera, Item.frame_ms)
        .join(Item, Item.id == ReleaseItem.item_id)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
        .where(ReleaseItem.release_id == release.id)
        .execution_options(yield_per=5000)
    )
    for split, state, looked, camera, ms in rows:
        # what the training will leave out (``exporter.select_boxes``) does not count
        whole = wanted <= set(looked or []) or (state == "background" and not looked)
        if unlabelled != "background" and (state == "unlabelled" or not whole):
            continue
        if split == "val" or (split == "test" and data_format == "imagefolder"):
            return None
        if split == "test":
            continue
        if ms is None:
            others += 1
        else:
            videos.setdefault(camera, []).append(ms)
    if not videos:
        return None
    if len(videos) == 1 and not others:
        name, times = next(iter(videos.items()))
        times.sort()
        if len(times) < 2:
            return None
        cut = times[min(len(times) - 1, max(1, round(len(times) * (1 - fraction))))]
        return {"by": "time", "videos": [name], "from_ms": cut, "images": sum(t >= cut for t in times)}
    total = sum(len(t) for t in videos.values())
    order = sorted(videos, key=lambda n: hashlib.sha256(f"camera:{n}".encode()).hexdigest())
    held: list[str] = []
    count = 0
    for name in order:  # by a hash, so the same videos are held out when others join; none much bigger than the share
        if len(videos) - len(held) <= (0 if others else 1) or count >= total * fraction:
            break
        if count + len(videos[name]) <= total * fraction * 1.5:
            held.append(name)
            count += len(videos[name])
    if not held:
        name = min(order, key=lambda n: len(videos[n]))
        held, count = [name], len(videos[name])
    return {"by": "video", "videos": held, "from_ms": 0, "images": count}


def hold_out(db: Session, page: dict[str, Any], held: dict[str, Any]) -> None:
    """Mark the images of a training's manifest page the training validates on, in place."""
    ids = [i["id"] for i in page["items"]]
    names = set(held["videos"])
    mine: set[int] = set()
    for start in range(0, len(ids), 900):
        rows = db.execute(select(Item.id, Item.camera, Item.frame_ms).where(Item.id.in_(ids[start : start + 900])))
        mine.update(i for i, camera, ms in rows if ms is not None and camera in names and ms >= held["from_ms"])
    for item in page["items"]:
        if item["id"] in mine and item["split"] in ("train", ""):
            item["split"] = "val"
    page["held"] = {k: held[k] for k in ("by", "images")} | {"videos": len(held["videos"])}


def in_words(held: dict[str, Any]) -> str:
    if held["by"] == "time":
        return (
            f"이 버전에는 val이 없고 학습에 쓸 영상이 하나뿐이라, 그 영상의 뒤쪽 {held['images']:,}장을 검증에 씁니다. "
            "같은 영상이라 점수가 실제보다 높게 나올 수 있습니다. 영상이 둘 이상이면 영상 단위로 나눕니다."
        )
    return (
        f"이 버전에는 val이 없어 영상 {len(held['videos']):,}개(이미지 {held['images']:,}장)를 통째로 떼어 검증에 씁니다. "
        "같은 영상의 화면이 train과 val에 갈리지 않습니다."
    )


def shared(db: Session, release: Release) -> int:
    """How many videos have pictures both in train and in val or test: the scores say little then."""
    from . import catalog  # noqa: PLC0415

    if not catalog.from_videos(release):
        return 0
    train = func.sum(case((ReleaseItem.split.in_(("train", "")), 1), else_=0))
    rest = func.sum(case((ReleaseItem.split.in_(("val", "test")), 1), else_=0))
    both = (
        select(Item.camera)
        .join(ReleaseItem, ReleaseItem.item_id == Item.id)
        .where(ReleaseItem.release_id == release.id, Item.frame_ms.is_not(None))
        .group_by(Item.camera)
        .having(train > 0, rest > 0)
    )
    return db.scalar(select(func.count()).select_from(both.subquery())) or 0
