"""원본에서 라벨 가져오기: a dataset put together from others follows their labels, one way.

Its originals are the datasets its rule picks from (``mixes``), or those someone named once (``Dataset.origins``: brought
in whole, put together elsewhere). A label fixed, added or removed there and made a version comes into this dataset's work
in progress when asked for. What was fixed in this dataset is its own: a training may want labels its originals should not
have, so nothing goes back by itself, and it is not overwritten; ``give`` puts it into the originals on purpose.

Which is which is read from the versions there are, nothing has to be written down as labels are fixed. The labels an image
has here were once the original's: the original has moved on (``changed``). They never were: fixed here (``own``), and if the
original has changed since as well, both have (``overlap``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, aliased

from badamoa.core import tasks as task_names

from . import catalog, checks, drafts, memo, mixes, services
from .catalog_models import Dataset, Item, LabelRevision, LabelSpace, OriginSeen, Release, ReleaseItem
from .db import insert_new
from .models import User
from .services import ServiceError

OVERLAPS = ("here", "sources")  # of an image changed on both sides: this dataset's labels stay · the original's come in
MOST = 100  # originals of one dataset
LIKELY = 0.9  # so many of a dataset's images in several others: it was put together from them
CHUNK = 5000

Labels = tuple[int, str, int]  # a label revision, its state, how many labels


def _chunks(ids: Iterable[int]) -> Iterable[list[int]]:
    rows = list(ids)
    return (rows[at : at + CHUNK] for at in range(0, len(rows), CHUNK))


# ---- which datasets they are ---------------------------------------------------------------------------------


def of(db: Session, dataset: Dataset) -> list[tuple[Dataset, Release]]:
    """The originals with the version of each whose labels count: its newest, or the one the rule names."""
    mixed = mixes.newest_mixed(db, dataset.id)
    wanted: dict[str, str] = {}
    for source in mixed.recipe["sources"] if mixed is not None else []:
        wanted.setdefault(source["dataset"], source.get("release") or "")
    if mixed is None:
        wanted = dict.fromkeys(dataset.origins or [], "")
    out = []
    for dataset_id, named in wanted.items():
        origin = db.get(Dataset, dataset_id)
        if origin is None or origin.project_id != dataset.project_id or origin.id == dataset.id:
            continue  # deleted, or moved to another project
        release = db.get(Release, named) if named else drafts.latest_ready(db, origin.id)
        if release is not None and release.status == "ready":
            out.append((origin, release))
    return out


def name(db: Session, user: User, dataset_id: str, origins: list[str], via: str = "ui") -> Dataset:
    """Say which datasets a dataset was put together from (none: it stands by itself)."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ServiceError(404, "데이터셋을 찾을 수 없습니다.")
    if mixes.newest_mixed(db, dataset.id) is not None:
        raise ServiceError(409, "규칙으로 고른 데이터셋은 규칙에 있는 데이터셋이 원본입니다. 규칙을 고쳐서 바꾸세요.")
    picked = list(dict.fromkeys(origins))
    if len(picked) > MOST:
        raise ServiceError(400, f"원본은 {MOST}개까지 정할 수 있습니다.")
    for origin_id in picked:
        origin = db.get(Dataset, origin_id)
        if origin is None or origin.project_id != dataset.project_id:
            raise ServiceError(404, "원본으로 고른 데이터셋이 이 프로젝트에 없습니다.")
        if origin.id == dataset.id:
            raise ServiceError(400, "데이터셋을 자기 자신의 원본으로 정할 수 없습니다.")
        if not task_names.same(catalog.dataset_task(origin), catalog.dataset_task(dataset)):
            raise ServiceError(400, f"태스크가 다른 데이터셋은 원본이 될 수 없습니다: {origin.name}")
        if dataset.id in _above(db, origin):
            raise ServiceError(400, f"{origin.name}의 원본이 {dataset.name}입니다. 서로 원본이 될 수 없습니다.")
    dataset.origins = picked
    services.audit(db, user.id, via, "dataset.origins", dataset.id, name=dataset.name, origins=len(picked))
    db.flush()
    return dataset


def _above(db: Session, dataset: Dataset) -> set[str]:
    """Its originals, and theirs."""
    found: set[str] = set()
    left = [dataset]
    while left:
        for origin, _ in of(db, left.pop()):
            if origin.id not in found:
                found.add(origin.id)
                left.append(origin)
    return found


def offered(db: Session, dataset: Dataset) -> list[dict[str, Any]]:
    """The datasets of the project with images of this one, to name its originals from: how many images they share, and
    ``likely`` for all of them when several together have most of its images (it looks put together from them)."""
    mine = drafts.latest_ready(db, dataset.id)
    if mine is None:
        return []
    others: dict[str, tuple[Dataset, Release]] = {}
    for other in db.scalars(select(Dataset).where(Dataset.project_id == dataset.project_id, Dataset.id != dataset.id)):
        newest = drafts.latest_ready(db, other.id)
        if newest is None or not task_names.same(catalog.dataset_task(other), catalog.dataset_task(dataset)):
            continue
        if dataset.id not in _above(db, other):
            others[newest.id] = (other, newest)
    a, b = aliased(ReleaseItem), aliased(ReleaseItem)
    shared = (
        select(b.release_id, func.count())
        .join(a, a.item_id == b.item_id)
        .where(a.release_id == mine.id, b.release_id.in_(list(others)))
        .group_by(b.release_id)
    )
    found = dict(db.execute(shared).all())
    whole = select(func.count(func.distinct(b.item_id))).join(a, a.item_id == b.item_id)
    covered = db.scalar(whole.where(a.release_id == mine.id, b.release_id.in_(list(found)))) or 0
    total = int((mine.stats or {}).get("items") or 0)
    likely = len(found) > 1 and covered >= LIKELY * total
    rows = [
        {"id": other.id, "name": other.name, "version": newest.version, "shared": found[newest.id], "likely": likely}
        for other, newest in others.values()
        if newest.id in found
    ]
    return sorted(rows, key=lambda r: (-r["shared"], r["name"]))


# ---- how the labels stand ------------------------------------------------------------------------------------


@dataclass
class _Image:
    item_id: int
    origin: int  # which original, by its place in the list
    mine: Labels
    theirs: Labels


@dataclass
class Standing:
    """The images whose labels here and in the original differ, by why."""

    release: Release  # what this dataset has now: its work in progress, else its newest version
    origins: list[tuple[Dataset, Release]]
    changed: list[_Image] = field(default_factory=list)  # the original's labels changed since they were taken
    overlap: list[_Image] = field(default_factory=list)  # and they were fixed here as well
    own: list[_Image] = field(default_factory=list)  # fixed here only
    seen: int = 0  # changed on both sides, and this dataset's kept on purpose
    cannot: int = 0  # labels of classes this dataset has not


def stand(db: Session, dataset: Dataset, only: list[int] | None = None) -> Standing | None:
    """``only``: these images. None: it has no originals, or no finished version."""
    originals, newest = of(db, dataset), drafts.latest_ready(db, dataset.id)
    if not originals or newest is None:
        return None
    here = drafts.draft_of(db, dataset.id) or newest
    out = Standing(here, originals)
    space = db.get(LabelSpace, here.label_space_id)
    different: dict[int, _Image] = {}
    for n, (_, release) in enumerate(originals):
        found = _differences(db, here.id, release.id, only)
        for ids in _chunks(found):  # an image of two originals is the first one's
            earlier = [r.id for _, r in originals[:n]]
            has = select(ReleaseItem.item_id).where(ReleaseItem.release_id.in_(earlier), ReleaseItem.item_id.in_(ids))
            for item_id in db.scalars(has) if earlier else ():
                found.pop(item_id, None)
        different |= {i: _Image(i, n, *labels) for i, labels in found.items()}
    if not different:
        return out
    before = _history(db, [dataset.id], different)  # the labels each image had here, the newest version first
    once = _history(db, [d.id for d, _ in originals], different)  # … and in the originals' versions
    ids = {image.mine[0] for image in different.values()} | {image.theirs[0] for image in different.values()}
    ids |= {r for rows in (*before.values(), *once.values()) for _, r in rows}
    digest, spaces = {}, {}
    for some in _chunks(ids):
        rows = select(LabelRevision.id, LabelRevision.digest, LabelRevision.label_space_id)
        for revision, said, its_space in db.execute(rows.where(LabelRevision.id.in_(some))):
            digest[revision], spaces[revision] = said or str(revision), its_space
    fits = {s: s == here.label_space_id or drafts._continues(space, db.get(LabelSpace, s)) for s in set(spaces.values())}
    seen = select(OriginSeen.item_id, OriginSeen.revision_id).where(OriginSeen.dataset_id == dataset.id)
    kept = {(i, digest.get(r, "")) for i, r in db.execute(seen)}
    once_there = {
        i: {digest[r]: r for d, r in once.get(i, []) if d == originals[image.origin][0].id and r in digest}
        for i, image in different.items()
    }
    # the same labels may have been written again (read from a file, a digit less): those whose words differ are compared
    unlike = [i for i, image in different.items() if digest.get(image.mine[0]) not in once_there[i]]
    here_once = {i: [different[i].mine[0], different[i].theirs[0], *(r for _, r in before.get(i, []))] for i in unlike}
    pairs = {labels[0] for image in different.values() for labels in (image.mine, image.theirs)}
    same = _Same(db, pairs | {r for i in unlike for r in (*once_there[i].values(), *here_once[i])})
    for i in unlike:
        for said, revision in once_there[i].items():
            for other in here_once[i]:
                if digest.get(other) not in (None, said) and same(other, revision):
                    digest[other] = said
    for image in different.values():
        mine, theirs = digest.get(image.mine[0]), digest.get(image.theirs[0])
        if mine is None or theirs is None or mine == theirs or same(image.mine[0], image.theirs[0]):
            continue
        theirs_once = once_there[image.item_id]
        if mine in theirs_once:
            if fits.get(spaces[image.theirs[0]]):
                out.changed.append(image)
            else:
                out.cannot += 1
            continue
        was = next((digest[r] for _, r in before.get(image.item_id, []) if digest.get(r) in theirs_once), None)
        if was is None or was == theirs:
            out.own.append(image)
        elif (image.item_id, theirs) in kept:
            out.seen += 1
        elif fits.get(spaces[image.theirs[0]]):
            out.overlap.append(image)
        else:
            out.cannot += 1
    return out


NEAR = 2e-4  # a coordinate this near is the same one, written shorter


class _Same:
    """Whether two label revisions say the same: the state, the classes, every coordinate as good as equal. What would be
    in a place to hide (a class, or nobody said) makes none: it is painted over all the same."""

    def __init__(self, db: Session, ids: Iterable[int]) -> None:
        self.said: dict[int, tuple[str, list[list[float]], list[list[float]]]] = {}
        for some in _chunks(ids):
            rows = select(LabelRevision.id, LabelRevision.state, LabelRevision.boxes, LabelRevision.hidden)
            for revision, state, boxes, hidden in db.execute(rows.where(LabelRevision.id.in_(some))):
                self.said[revision] = (state, boxes or [], [place[1:] for place in hidden or []])

    def __call__(self, one: int, other: int) -> bool:
        a, b = self.said.get(one), self.said.get(other)
        return a is not None and b is not None and a[0] == b[0] and all(map(self._alike, a[1:], b[1:]))

    @staticmethod
    def _alike(a: list[list[float]], b: list[list[float]]) -> bool:
        near = lambda p, q: len(p) == len(q) and all(abs(x - y) < NEAR for x, y in zip(p, q, strict=True))  # noqa: E731
        if len(a) != len(b):
            return False
        left = list(b)
        for box in a:
            at = next((n for n, other in enumerate(left) if near(box, other)), None)
            if at is None:
                return False
            left.pop(at)
        return True


def _differences(db: Session, here: str, there: str, only: list[int] | None) -> dict[int, tuple[Labels, Labels]]:
    a, b = aliased(ReleaseItem), aliased(ReleaseItem)
    rows = (
        select(a.item_id, a.revision_id, a.state, a.box_count, b.revision_id, b.state, b.box_count)
        .join(b, b.item_id == a.item_id)
        .where(a.release_id == here, b.release_id == there, a.revision_id != b.revision_id, b.state != "unlabelled")
    )
    if only is not None:
        rows = rows.where(a.item_id.in_(only))
    return {i: (tuple(row[:3]), tuple(row[3:])) for i, *row in db.execute(rows)}


def _history(db: Session, datasets: list[str], items: Iterable[int]) -> dict[int, list[tuple[str, int]]]:
    """image → (dataset, label revision) of every version there was, the newest first (in the trash too)."""
    out: dict[int, list[tuple[str, int]]] = {}
    for some in _chunks(items):
        rows = (
            select(ReleaseItem.item_id, Release.dataset_id, ReleaseItem.revision_id)
            .join(Release, Release.id == ReleaseItem.release_id)
            .where(Release.dataset_id.in_(datasets), Release.status == "ready", ReleaseItem.item_id.in_(some))
            .order_by(Release.created_at.desc())
        )
        for item_id, dataset_id, revision in db.execute(rows):
            out.setdefault(item_id, []).append((dataset_id, revision))
    return out


def _stamp(db: Session, dataset: Dataset) -> tuple[Any, ...] | None:
    originals, newest = of(db, dataset), drafts.latest_ready(db, dataset.id)
    if not originals or newest is None:
        return None
    here = drafts.draft_of(db, dataset.id) or newest
    seen = db.scalar(select(func.count()).select_from(OriginSeen).where(OriginSeen.dataset_id == dataset.id))
    return (here.id, checks.labels_stamp(db, here), tuple(r.id for _, r in originals), seen)


def view(db: Session, release_id: str) -> dict[str, Any]:
    """For a dataset's screens: its originals, how many images' labels changed there since, how many were fixed here, and
    what cannot be done now and why. ``rule``: the originals are a rule's, not to be named by hand."""
    dataset = db.get(Dataset, catalog.get_release(db, release_id).dataset_id)
    rule = mixes.newest_mixed(db, dataset.id) is not None
    stamp = _stamp(db, dataset)
    if stamp is None:
        return {"rule": rule, "origins": [], "images": 0}
    said = memo.kept(("origins", dataset.id), stamp, lambda: _said(db, stand(db, dataset)))
    waiting = []
    for origin, release in of(db, dataset):  # fixed there and not made a version: comes in once it is
        draft = drafts.draft_of(db, origin.id)
        if draft is None or draft.base_release_id != release.id:
            continue
        mine = select(ReleaseItem.item_id).where(ReleaseItem.release_id == stamp[0])
        edited = select(func.count()).select_from(drafts.edited_items(draft).where(ReleaseItem.item_id.in_(mine)).subquery())
        if images := db.scalar(edited) or 0:
            waiting.append({"name": origin.name, "draft": draft.id, "images": images})
    newest = drafts.latest_ready(db, dataset.id)
    return {**said, "rule": rule, "waiting": waiting, "blocked": drafts.edit_place(db, newest)[1]}


def own_here(db: Session, release: Release, item_id: int) -> dict[str, str] | None:
    """For an image open in the item view: its labels were fixed in this dataset, and the original has its own."""
    found = stand(db, db.get(Dataset, release.dataset_id), [item_id])
    return {"origin": found.origins[found.own[0].origin][0].name} if found is not None and found.own else None


def _said(db: Session, found: Standing) -> dict[str, Any]:
    by = {kind: Counter(image.origin for image in getattr(found, kind)) for kind in ("changed", "overlap", "own")}
    some = [image.item_id for image in found.overlap[:5]]
    names = dict(db.execute(select(Item.id, Item.file_name).where(Item.id.in_(some))).all())
    return {
        "origins": [
            {"id": dataset.id, "name": dataset.name, "release": release.id, "version": release.version}
            | {kind: by[kind][n] for kind in by}
            for n, (dataset, release) in enumerate(found.origins)
        ],
        "images": len(found.changed),
        "overlap": len(found.overlap),
        "overlap_examples": [names[i] for i in some if i in names],
        "own": len(found.own) + len(found.overlap) + found.seen,
        "cannot": found.cannot,
    }


# ---- taking them in, and giving them back on purpose --------------------------------------------------------------


def take(db: Session, user: User, release_id: str, overlaps: str = "here", via: str = "ui") -> dict[str, Any]:
    """The labels changed in the originals since, into this dataset's work in progress. ``overlaps``: of images fixed here
    as well — ``here``: this dataset's stay, and are not told of again until the original changes once more; ``sources``:
    the original's."""
    if overlaps not in OVERLAPS:
        raise ServiceError(400, f"overlaps는 {', '.join(OVERLAPS)} 중 하나입니다.")
    dataset = db.get(Dataset, catalog.get_release(db, release_id).dataset_id)
    found = stand(db, dataset)
    if found is None:
        raise ServiceError(400, "원본으로 정한 데이터셋이 없습니다.")
    images = [*found.changed, *(found.overlap if overlaps == "sources" else [])]
    draft = None
    if images:
        draft = drafts.take_in(db, user, dataset.id, {i.item_id: i.theirs for i in images}, via=via)
    if overlaps == "here" and found.overlap:
        rows = [{"dataset_id": dataset.id, "item_id": i.item_id, "revision_id": i.theirs[0]} for i in found.overlap]
        for start in range(0, len(rows), CHUNK):
            insert_new(db, OriginSeen, rows[start : start + CHUNK], ["dataset_id", "item_id", "revision_id"])
    place = draft.id if draft is not None else found.release.id
    services.audit(db, user.id, via, "label.from_origins", place, images=len(images), kept=len(found.overlap))
    db.flush()
    kept = len(found.overlap) if overlaps == "here" else 0
    return {"images": len(images), "kept": kept, "draft": draft.id if draft is not None else None}


def give(
    db: Session, user: User, release_id: str, items: list[int] | None = None, dry_run: bool = False, via: str = "ui"
) -> dict[str, Any]:
    """On purpose: labels fixed in this dataset, into the works in progress of its originals (``items``: of these images
    only). Left out, and said: images the original changed as well, those being fixed there now, and labels of classes it
    has not."""
    dataset = db.get(Dataset, catalog.get_release(db, release_id).dataset_id)
    found = stand(db, dataset, items)
    if found is None:
        raise ServiceError(400, "원본으로 정한 데이터셋이 없습니다.")
    out: dict[str, Any] = {"images": 0, "put_into": [], "left_out": len(found.overlap) + found.seen, "words": []}
    for n, (origin, release) in enumerate(found.origins):
        mine = {image.item_id: image.mine for image in found.own if image.origin == n}
        if not mine:
            continue
        place, why = drafts.edit_place(db, drafts.latest_ready(db, origin.id))
        if why:
            out["words"].append(f"{origin.name}: {why}")
            out["left_out"] += len(mine)
            continue
        space = db.get(LabelSpace, release.label_space_id)
        busy = drafts.edited_ids(db, place, list(mine)) if place is not None else set()
        good = {}
        for item_id, labels in mine.items():
            revision = db.get(LabelRevision, labels[0])
            fits = revision is not None and (
                revision.label_space_id == space.id or drafts._continues(space, db.get(LabelSpace, revision.label_space_id))
            )
            if fits and item_id not in busy:
                good[item_id] = labels
        out["left_out"] += len(mine) - len(good)
        if not good:
            continue
        draft = place if dry_run else drafts.take_in(db, user, origin.id, good, via=via)
        out["images"] += len(good)
        out["put_into"].append(
            {"dataset": origin.id, "name": origin.name, "images": len(good), "draft": draft.id if draft else None}
        )
    if not dry_run and out["images"]:
        services.audit(db, user.id, via, "label.to_origins", found.release.id, images=out["images"])
    db.flush()
    return out


def forget(db: Session, dataset_id: str) -> None:
    """Its images are other rows now (moved to another project)."""
    db.execute(delete(OriginSeen).where(OriginSeen.dataset_id == dataset_id))
