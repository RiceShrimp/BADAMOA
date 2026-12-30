"""Fixing labels in place: the work in progress ("작업 중") of a dataset, and making it a version.

A version is never changed. A label fixed while looking at the newest version is saved as a new
label revision and lands in the dataset's work in progress: a release in the ``draft`` state that
starts as a copy of that version's item list and whose rows for fixed images point at the new
revisions. Everything that reads a release (grid, filters, statistics, compare) reads the draft as
it is; training, export and evaluation take only ``ready`` releases. Confirming the draft makes it
an ordinary version; discarding it leaves the new revisions in each image's label history.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import and_, bindparam, delete, func, insert, literal, select, update
from sqlalchemy.orm import Session, aliased

from . import catalog, label_diff, labeling, services
from .catalog_models import Dataset, LabelRevision, LabelSpace, Release, ReleaseItem, RevisionClass
from .db import iso, utcnow
from .models import User
from .services import ServiceError

DRAFT = "작업 중"  # the draft's version name; no version may be called this
MAX_BOXES = 5000
EDGE = 1.5e-6  # over the image's edge by no more than rounding to six places does
MIN_SIDE = 0.0005  # a box thinner than this (as a share of the image) is a slip of the mouse

# HTTP status of "someone else saved this image after you opened it": the screen offers to look or overwrite.
CHANGED_MEANWHILE = 412


def latest_ready(db: Session, dataset_id: str) -> Release | None:
    return db.scalar(
        select(Release)
        .where(Release.dataset_id == dataset_id, Release.status == "ready", Release.deleted_at.is_(None))
        .order_by(Release.created_at.desc())
        .limit(1)
    )


def draft_of(db: Session, dataset_id: str) -> Release | None:
    return db.scalar(select(Release).where(Release.dataset_id == dataset_id, Release.status == "draft"))


def _changed_rows(draft: Release):
    """(draft row, base row) pairs of the images whose labels the draft changed."""
    mine, base = aliased(ReleaseItem), aliased(ReleaseItem)
    query = (
        select(mine, base)
        .join(base, and_(base.item_id == mine.item_id, base.release_id == draft.base_release_id))
        .where(mine.release_id == draft.id, mine.revision_id != base.revision_id)
    )
    return query, mine, base


def edited_count(db: Session, draft: Release) -> int:
    query, mine, _ = _changed_rows(draft)
    return db.scalar(select(func.count()).select_from(query.with_only_columns(mine.item_id).subquery())) or 0


def edited_ids(db: Session, draft: Release, item_ids: list[int] | None = None) -> set[int]:
    query, mine, _ = _changed_rows(draft)
    query = query.with_only_columns(mine.item_id)
    if item_ids is not None:
        query = query.where(mine.item_id.in_(item_ids))
    return set(db.scalars(query))


def fixing(db: Session, release: Release) -> Release | None:
    """The work in progress that changes this release's images: the release itself, or the draft based on it."""
    if release.status == "draft":
        return release
    draft = draft_of(db, release.dataset_id)
    return draft if draft is not None and draft.base_release_id == release.id else None


def edited_items(draft: Release):
    """A subquery of the item ids the work in progress changed."""
    return select(ReleaseItem.item_id).where(ReleaseItem.release_id == draft.id, edited_condition(draft))


def edited_condition(draft: Release):
    """A WHERE condition on ``ReleaseItem`` (the draft's rows): only the images the draft changed."""
    base = aliased(ReleaseItem)
    changed = (
        select(base.item_id)
        .where(
            base.release_id == draft.base_release_id,
            base.item_id == ReleaseItem.item_id,
            base.revision_id != ReleaseItem.revision_id,
        )
        .exists()
    )
    return changed


def _editors(db: Session, draft: Release) -> list[str]:
    query, mine, _ = _changed_rows(draft)
    ids = query.with_only_columns(mine.revision_id).subquery()
    users = db.scalars(
        select(User.username)
        .join(LabelRevision, LabelRevision.created_by == User.id)
        .where(LabelRevision.id.in_(select(ids.c.revision_id)))
        .distinct()
    ).all()
    return sorted(users)


def by_modules(db: Session, draft: Release) -> list[dict[str, Any]]:
    """The images whose labels a module left as they are now and nobody decided about: how many each module's."""
    query, mine, _ = _changed_rows(draft)
    ids = query.with_only_columns(mine.revision_id).subquery()
    found = db.execute(
        select(LabelRevision.source, func.count())
        .join(ids, ids.c.revision_id == LabelRevision.id)
        .where(LabelRevision.created_by.is_(None), LabelRevision.source.startswith("model:"))
        .group_by(LabelRevision.source)
        .order_by(func.count().desc(), LabelRevision.source)
    )
    return [{"name": source.partition(":")[2], "images": images} for source, images in found]


def draft_info(db: Session, dataset_id: str) -> dict[str, Any] | None:
    """The dataset's work in progress, for the version screens: what it is based on and how much it changed."""
    draft = draft_of(db, dataset_id)
    if draft is None:
        return None
    base = db.get(Release, draft.base_release_id) if draft.base_release_id else None
    latest = latest_ready(db, dataset_id)
    return {
        "id": draft.id,
        "base": {"id": base.id, "version": base.version} if base else None,
        "edited": edited_count(db, draft),
        "editors": _editors(db, draft),
        "modules": [m["name"] for m in by_modules(db, draft)],
        "added_classes": added_classes(db, draft),
        "created_at": iso(draft.created_at),
        # a newer version came in since: the draft can be moved onto it
        "behind": {"id": latest.id, "version": latest.version} if latest and base and latest.id != base.id else None,
    }


def edit_place(db: Session, release: Release) -> tuple[Release | None, str]:
    """Where a fix made while looking at ``release`` goes: the draft (None: one is made on the first save),
    or why fixing is not possible here."""
    if release.status == "draft":
        return release, ""
    if release.status != "ready" or release.deleted_at is not None:
        return None, "등록이 끝난 버전에서만 라벨을 고칠 수 있습니다."
    latest = latest_ready(db, release.dataset_id)
    if latest is not None and latest.id != release.id:
        return None, f"라벨은 최신 버전({latest.version})에서 고칩니다. 이 버전은 그대로 남습니다."
    draft = draft_of(db, release.dataset_id)
    if draft is not None and draft.base_release_id != release.id:
        base = db.get(Release, draft.base_release_id)
        name = base.version if base else "이전 버전"
        return None, f"작업 중의 바탕이 {name}입니다. 작업 중을 열어 바탕을 {release.version}(으)로 옮긴 뒤 고치세요."
    return draft, ""


def _new_draft(db: Session, user: User, base: Release) -> Release:
    from . import mixes  # noqa: PLC0415  (it loads the catalog)

    draft = Release(
        dataset_id=base.dataset_id,
        version=DRAFT,
        label_space_id=base.label_space_id,
        base_release_id=base.id,
        status="draft",
        stats={**(base.stats or {})},
        recipe=mixes.carried(base),  # made from one picked by a rule: which
        created_by=user.id,
    )
    db.add(draft)
    db.flush()
    _copy_rows(db, base.id, draft.id)
    return draft


# ---- more classes ----------------------------------------------------------------------------
# Classes are added to the work in progress, after the ones there are: every label keeps its class number, so nothing
# is rewritten and no version changes. An image says which classes it was looked at for
# (``LabelRevision.labelled_class_ids``): the new ones are not among them, so a training of all the classes leaves
# the image out until someone looks at it again and saves it, and a training of the old ones still takes it.


def _continues(more: LabelSpace | None, space: LabelSpace | None) -> bool:
    """``more`` has every class of ``space`` under the same number and name (and maybe others): labels of the one can
    be read as the other's."""
    if more is None or space is None:
        return False
    names = {int(c["id"]): c["name"] for c in more.classes}
    return all(names.get(int(c["id"])) == c["name"] for c in space.classes)


def _base_space(db: Session, draft: Release) -> LabelSpace | None:
    base = db.get(Release, draft.base_release_id) if draft.base_release_id else None
    return db.get(LabelSpace, base.label_space_id) if base is not None else None


def added_classes(db: Session, draft: Release) -> list[str]:
    """The names of the classes the work in progress has and its base version has not."""
    base = _base_space(db, draft)
    if base is None or base.id == draft.label_space_id:
        return []
    known = {c["name"] for c in base.classes}
    return [c["name"] for c in db.get(LabelSpace, draft.label_space_id).classes if c["name"] not in known]


def add_classes(db: Session, user: User, release_id: str, names: list[str], via: str = "ui") -> dict[str, Any]:
    """Add classes to the dataset's work in progress (made if there is none), looking at ``release_id``."""
    wanted = list(dict.fromkeys(n.strip() for n in names if n and n.strip()))
    if not wanted:
        raise ServiceError(400, "더할 클래스 이름을 적으세요.")
    if any(len(n) > 128 for n in wanted):
        raise ServiceError(400, "클래스 이름은 128자까지입니다.")
    release = catalog.get_release(db, release_id)
    draft, why = edit_place(db, release)
    if why:
        raise ServiceError(409, why)
    space = db.get(LabelSpace, (draft or release).label_space_id)
    known = {c["name"] for c in space.classes}
    new = [n for n in wanted if n not in known]
    if not new:
        raise ServiceError(400, f"이미 있는 클래스입니다: {', '.join(wanted)}")
    like: dict[str, Any] = {}
    if catalog.release_task(db, release) == "pose":  # every class of a keypoint dataset has the same points
        like = {k: space.classes[0][k] for k in ("keypoints", "skeleton") if space.classes and space.classes[0].get(k)}
        if not like:
            raise ServiceError(400, "이 데이터셋에는 키포인트의 점 이름이 없어 클래스를 더할 수 없습니다.")
    if draft is None:
        draft = _new_draft(db, user, release)
    first = max((int(c["id"]) for c in space.classes), default=-1) + 1
    more = [{"id": first + n, "name": name, **like} for n, name in enumerate(new)]
    _note_what_was_looked_for(db, draft, space)
    project_id = db.get(Dataset, draft.dataset_id).project_id
    now = catalog._space_for(db, project_id, [*space.classes, *more])
    draft.label_space_id = now.id
    draft.stats = {**(draft.stats or {}), "stale": True}
    services.audit(db, user.id, via, "classes.add", draft.id, classes=new)
    db.flush()
    return {"release_id": draft.id, "added": new, "classes": now.classes}


def _note_what_was_looked_for(db: Session, draft: Release, space: LabelSpace, item_id: int | None = None) -> None:
    """A background image that names no class it was looked at for (all there were, or there were none to look for:
    ``space``) says so now that there are more, or it would pass for empty of the new ones too. Where there was no
    class it is one nobody has labelled. ``item_id``: this image only."""
    query = (
        select(ReleaseItem, LabelRevision)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
        .where(ReleaseItem.release_id == draft.id, ReleaseItem.state == "background")
    )
    if item_id is not None:
        query = query.where(ReleaseItem.item_id == item_id)
    silent = [(member, old) for member, old in db.execute(query).all() if not old.labelled_class_ids]
    looked = [int(c["id"]) for c in space.classes]
    state = "background" if looked else "unlabelled"
    for start in range(0, len(silent), 900):
        page = silent[start : start + 900]
        last = dict(
            db.execute(
                select(LabelRevision.item_id, func.max(LabelRevision.rev))
                .where(LabelRevision.item_id.in_([m.item_id for m, _ in page]))
                .group_by(LabelRevision.item_id)
            ).all()
        )
        made = [
            LabelRevision(
                item_id=member.item_id,
                rev=last[member.item_id] + 1,
                label_space_id=space.id,
                source=old.source,
                origin=old.origin or "",
                state=state,
                hidden=old.hidden or [],
                hidden_count=old.hidden_count or 0,
                labelled_class_ids=looked,
                digest=catalog._digest(space.id, state, [], old.hidden),
                parent_id=old.id,
                created_by=old.created_by,
            )
            for member, old in page
        ]
        db.add_all(made)
        db.flush()
        for (member, _), revision in zip(page, made, strict=True):
            member.revision_id, member.state = revision.id, state


def _copy_rows(db: Session, source_id: str, target_id: str) -> None:
    columns = ["release_id", "item_id", "split", "revision_id", "state", "box_count"]
    rows = select(
        literal(target_id),
        ReleaseItem.item_id,
        ReleaseItem.split,
        ReleaseItem.revision_id,
        ReleaseItem.state,
        ReleaseItem.box_count,
    ).where(ReleaseItem.release_id == source_id)
    db.execute(insert(ReleaseItem).from_select(columns, rows))


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as e:
        raise ServiceError(400, "라벨 값은 숫자여야 합니다.") from e
    if number != number or number in (float("inf"), float("-inf")):
        raise ServiceError(400, "라벨 값은 숫자여야 합니다.")
    return number


def _unit(v: float) -> float:
    return round(min(1.0, max(0.0, v)), 5)


def _after_box(rest: list[float], task: str, keypoints: int) -> list[float]:
    """What follows a box: an outline (segmentation), keypoints (pose), nothing (detection), or a named
    task's own values (kept as they are)."""
    if task == "segment":
        if rest and (len(rest) < 6 or len(rest) % 2):
            raise ServiceError(400, "윤곽은 점 3개 이상의 [x1, y1, x2, y2, …]입니다.")
        return [_unit(v) for v in rest]
    if task == "pose":
        if not rest:
            return [0.0, 0.0, 0.0] * keypoints
        if len(rest) % 3 or (keypoints and len(rest) != keypoints * 3):
            raise ServiceError(400, f"키포인트는 점 {keypoints}개의 [x, y, 보임(0 · 1 · 2)]입니다.")
        out: list[float] = []
        for i in range(0, len(rest), 3):
            x, y, seen = rest[i : i + 3]
            if seen not in (0, 1, 2):
                raise ServiceError(400, "키포인트의 보임 값은 0(없음) · 1(가려짐) · 2(보임)입니다.")
            out += [_unit(x), _unit(y), float(seen)] if seen else [0.0, 0.0, 0.0]
        return out
    if task == "detect":
        return []
    return rest


def clean_boxes(boxes: list[list[Any]], space: LabelSpace, task: str, digits: int = 5) -> list[list[float]]:
    """The labels as stored: known classes, boxes inside the image, coordinates rounded to 5 places (``digits``: a
    module's to 6, as it sends them, so that what is painted ends where its boxes do)."""
    if len(boxes) > MAX_BOXES:
        raise ServiceError(400, f"한 이미지의 라벨은 {MAX_BOXES:,}개까지입니다.")
    known = {int(c["id"]) for c in space.classes}
    points = {int(c["id"]): len(c.get("keypoints") or []) for c in space.classes}  # pose: keypoints per class
    out: list[list[float]] = []
    for box in boxes:
        if not box:
            raise ServiceError(400, "빈 라벨이 있습니다.")
        cls = int(_number(box[0]))
        if cls not in known:
            raise ServiceError(400, f"클래스 목록에 없는 클래스({cls})입니다.")
        if task == "classify":
            out.append([cls])
            continue
        if len(box) < 5:
            raise ServiceError(400, "박스는 [클래스, cx, cy, w, h] 형식입니다.")
        cx, cy, w, h = (_number(v) for v in box[1:5])
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        rest = _after_box([_number(v) for v in box[5:]], task, points.get(cls, 0))
        if task == "segment" and rest:  # the box is the outline's bounds
            x1, y1, x2, y2 = min(rest[0::2]), min(rest[1::2]), max(rest[0::2]), max(rest[1::2])
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue  # nothing left inside the image
        out.append([cls, *(round(v, digits) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)), *rest])
    if task == "classify" and len(out) > 1:
        raise ServiceError(400, "분류 이미지에는 클래스 하나만 고를 수 있습니다.")
    return out


def clean_hidden(places: list[list[Any]], space: LabelSpace, task: str) -> list[list[float]]:
    """Places to hide as stored: a box each, of a known class or none (-1), inside the image."""
    if task == "classify" or not places:
        return []
    if len(places) > MAX_BOXES:
        raise ServiceError(400, f"한 이미지의 가릴 곳은 {MAX_BOXES:,}개까지입니다.")
    known = {int(c["id"]) for c in space.classes}
    out: list[list[float]] = []
    for place in places:
        if len(place) < 5:
            raise ServiceError(400, "가릴 곳은 [클래스 또는 -1, cx, cy, w, h] 형식입니다.")
        cls = int(_number(place[0]))
        if cls != -1 and cls not in known:
            raise ServiceError(400, f"가릴 곳의 클래스({cls})가 클래스 목록에 없습니다.")
        cx, cy, w, h = (_number(v) for v in place[1:5])
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(x1, y1) >= -EDGE and max(x2, y2) <= 1 + EDGE and min(w, h) >= MIN_SIDE:
            out.append([cls, *(round(v, 6) for v in (cx, cy, w, h))])  # stored before, or fits: its numbers stay
            continue
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue
        one = [cls, *(round(v, 6) for v in ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))]
        if one not in out:
            out.append(one)
    return out


@dataclass
class Fix:
    """New labels of one image (``clean_boxes``' form), where they came from and the classes looked for."""

    item_id: int
    labels: list[list[float]]
    source: str
    seen: list[int]
    by: str | None = None
    parent_id: int | None = None
    hidden: list[list[float]] = field(default_factory=list)  # places to hide (``clean_hidden``' form)
    origin: str = ""  # whose the labels were before, when the fix leaves them theirs (``tidy``)


def revise(db: Session, space: LabelSpace, fixes: list[Fix], by_source: bool = False) -> dict[int, LabelRevision]:
    """A label revision for each fix (one per image): an earlier one saying the same (``by_source``: and coming from
    the same place), else a new one.

    No labels means background only when every class was looked for; an image looked at for some of them, where
    none was found, still counts as not labelled yet, with what was looked for kept beside it."""
    every = {int(c["id"]) for c in space.classes}
    history: dict[int, list[LabelRevision]] = {}
    for r in db.scalars(select(LabelRevision).where(LabelRevision.item_id.in_([f.item_id for f in fixes]))):
        history.setdefault(r.item_id, []).append(r)
    out: dict[int, LabelRevision] = {}
    created: list[LabelRevision] = []
    for fix in fixes:  # (``every``: with no classes at all nobody can have looked for anything)
        state = "labelled" if fix.labels else "background" if every and every <= set(fix.seen) else "unlabelled"
        digest = catalog._digest(space.id, state, fix.labels, fix.hidden)
        past = history.setdefault(fix.item_id, [])
        source = fix.source[:255]
        same = next(
            (
                r
                for r in past
                if r.digest == digest
                and set(r.labelled_class_ids or []) == set(fix.seen)
                and (r.source == source or not by_source)
            ),
            None,
        )
        if same is None:
            same = LabelRevision(
                item_id=fix.item_id,
                rev=max((r.rev for r in past), default=0) + 1,
                label_space_id=space.id,
                source=source,
                origin=fix.origin[:255],
                state=state,
                box_count=len(fix.labels),
                boxes=fix.labels,
                hidden=fix.hidden,
                hidden_count=len(fix.hidden),
                labelled_class_ids=list(fix.seen),
                digest=digest,
                parent_id=fix.parent_id,
                created_by=fix.by,
            )
            db.add(same)
            created.append(same)
            past.append(same)
        out[fix.item_id] = same
    db.flush()
    for revision in created:
        counts = Counter(int(b[0]) for b in revision.boxes)
        db.add_all(RevisionClass(revision_id=revision.id, class_id=cid, count=n) for cid, n in counts.items())
    return out


def save_many(db: Session, draft: Release, fixes: list[Fix]) -> dict[int, int]:
    """Put many images' labels into the work in progress at once (a module's results, a batch at a time):
    image → its revision there now. The caller decides which images may change and notes who did it."""
    space = db.get(LabelSpace, draft.label_space_id)
    ids = [f.item_id for f in fixes]
    members = {
        m.item_id: m
        for m in db.scalars(select(ReleaseItem).where(ReleaseItem.release_id == draft.id, ReleaseItem.item_id.in_(ids)))
    }
    pinned = revise(db, space, [f for f in fixes if f.item_id in members], by_source=True)
    for item_id, revision in pinned.items():
        member = members[item_id]
        member.revision_id, member.state, member.box_count = revision.id, revision.state, revision.box_count
    if pinned:
        draft.stats = {**(draft.stats or {}), "stale": True}
    db.flush()
    return {item_id: revision.id for item_id, revision in pinned.items()}


def take_in(
    db: Session, user: User, dataset_id: str, labels: dict[int, tuple[int, str, int]], via: str = "ui"
) -> Release:
    """Put label revisions there are already (image → revision, state, how many labels) into a dataset's work in
    progress, made when there is none: those fixed in a version picked from it (``mixes``)."""
    latest = latest_ready(db, dataset_id)
    draft, why = edit_place(db, latest)
    if why:
        raise ServiceError(409, why)
    draft = draft or _new_draft(db, user, latest)
    put(db, draft, labels)
    services.audit(db, user.id, via, "label.take_in", draft.id, images=len(labels))
    db.flush()
    return draft


def put(db: Session, draft: Release, labels: dict[int, tuple[int, str, int]]) -> None:
    """Point images of the work in progress at label revisions there are already (image → revision, state, how many)."""
    db.flush()  # (what is not written yet would be forgotten below)
    table = ReleaseItem.__table__
    change = (
        update(table)
        .where(table.c.release_id == draft.id, table.c.item_id == bindparam("at"))
        .values(revision_id=bindparam("revision"), state=bindparam("its_state"), box_count=bindparam("boxes"))
    )
    rows = [{"at": i, "revision": r, "its_state": state, "boxes": n} for i, (r, state, n) in labels.items()]
    for start in range(0, len(rows), 5000):
        db.connection().execute(change, rows[start : start + 5000])
    db.expire_all()
    if added_classes(db, draft):
        _note_what_was_looked_for(db, draft, _base_space(db, draft))
    draft.stats = {**(draft.stats or {}), "stale": True}
    db.flush()


def save_labels(
    db: Session,
    user: User,
    release_id: str,
    item_id: int,
    boxes: list[list[Any]],
    *,
    parent_id: int | None = None,
    force: bool = False,
    label_set: str = "",
    source: str = "",
    seen: list[int] | None = None,
    hidden: list[list[Any]] | None = None,
    via: str = "ui",
) -> dict[str, Any]:
    """Save a person's labels of one image into the dataset's work in progress (made on the first fix).

    ``source`` and ``seen`` are for labels a model drew (오토라벨): where they came from, and the classes it
    looked for (a person looks for all of them).

    ``hidden``: the places to hide from trainings; None (whoever saves knows of none) leaves them as they are.

    ``parent_id`` is the revision the person started from: if someone else saved this image in the
    meantime the save is refused (unless ``force``) so nobody overwrites a fix without seeing it.
    No boxes means background: the person looked and there is nothing to find.
    """
    release = catalog.get_release(db, release_id)
    draft, why = edit_place(db, release)
    if why:
        raise ServiceError(409, why)
    if db.get(ReleaseItem, (release.id, item_id)) is None:
        raise ServiceError(404, "이 버전에 없는 이미지입니다.")
    if draft is None:
        draft = _new_draft(db, user, release)
    member = db.get(ReleaseItem, (draft.id, item_id))
    if member is None:
        raise ServiceError(404, "작업 중에 없는 이미지입니다.")
    if parent_id is not None and member.revision_id != parent_id and not force:
        raise ServiceError(CHANGED_MEANWHILE, "다른 사람이 이 이미지의 라벨을 먼저 고쳤습니다.")

    space = db.get(LabelSpace, draft.label_space_id)
    task = catalog.release_task(db, draft)
    if not space.classes and not hidden:
        why = "이 데이터셋에는 클래스가 없어 라벨을 달거나 배경으로 정할 수 없습니다"
        raise ServiceError(400, f"{why}. 클래스를 먼저 더하세요.")
    labels = clean_boxes(boxes, space, task)
    now = db.get(LabelRevision, member.revision_id)
    places = (now.hidden or [] if now is not None else []) if hidden is None else clean_hidden(hidden, space, task)
    # A person who saves an image has seen all of it: every class was looked for.
    looked = list(seen) if seen is not None else [int(c["id"]) for c in space.classes]
    came_from = source or f"human:{user.username}"
    fix = Fix(item_id, labels, came_from, looked, by=user.id, parent_id=member.revision_id, hidden=places)
    revision = revise(db, space, [fix])[item_id]
    member.revision_id, member.state, member.box_count = revision.id, revision.state, revision.box_count
    draft.stats = {**(draft.stats or {}), "stale": True}
    services.audit(db, user.id, via, "label.edit", draft.id, item=item_id, revision=revision.id, boxes=len(labels))
    db.flush()
    in_set = labeling.mark_labelled(db, user, label_set, item_id) if label_set else None
    return {
        **({"set": in_set} if in_set else {}),
        "release_id": draft.id,
        "revision_id": revision.id,
        "state": revision.state,
        "box_count": revision.box_count,
        "hidden_count": revision.hidden_count or 0,
        "edited": edited_count(db, draft),
    }


def _get_draft(db: Session, draft_id: str) -> Release:
    draft = catalog.get_release(db, draft_id)
    if draft.status != "draft":
        raise ServiceError(400, "작업 중이 아닙니다.")
    return draft


def revert_item(db: Session, user: User, draft_id: str, item_id: int, via: str = "ui") -> dict[str, Any]:
    """Put one image of the work in progress back to its labels in the base version."""
    draft = _get_draft(db, draft_id)
    member = db.get(ReleaseItem, (draft.id, item_id))
    base = db.get(ReleaseItem, (draft.base_release_id, item_id)) if draft.base_release_id else None
    if member is None or base is None:
        raise ServiceError(404, "되돌릴 이미지를 찾을 수 없습니다.")
    member.revision_id, member.state, member.box_count = base.revision_id, base.state, base.box_count
    if added_classes(db, draft):
        db.flush()
        _note_what_was_looked_for(db, draft, _base_space(db, draft), item_id)
    draft.stats = {**(draft.stats or {}), "stale": True}
    services.audit(db, user.id, via, "label.revert", draft.id, item=item_id)
    db.flush()
    return {"release_id": draft.id, "revision_id": member.revision_id, "edited": edited_count(db, draft)}


def discard(db: Session, user: User, draft_id: str, via: str = "ui") -> dict[str, Any]:
    """Throw the work in progress away. The fixed labels stay in each image's label history."""
    draft = _get_draft(db, draft_id)
    edited = edited_count(db, draft)
    dataset_id = draft.dataset_id
    db.execute(delete(ReleaseItem).where(ReleaseItem.release_id == draft.id))
    db.delete(draft)
    services.audit(db, user.id, via, "release.discard", draft_id, edited=edited)
    db.flush()
    latest = latest_ready(db, dataset_id)
    return {"discarded": edited, "latest_id": latest.id if latest else None}


def confirm(db: Session, user: User, draft_id: str, version: str, note: str = "", via: str = "ui") -> dict[str, Any]:
    """Make the work in progress a version: it stops changing and can be trained on."""
    draft = _get_draft(db, draft_id)
    edited, added = edited_count(db, draft), added_classes(db, draft)
    if edited == 0 and not added:
        raise ServiceError(400, "고친 이미지가 없어 새 버전을 만들 수 없습니다.")
    version = version.strip()
    if not version:
        raise ServiceError(400, "버전 이름을 적으세요.")
    if version == DRAFT:
        raise ServiceError(400, f"'{DRAFT}'은 버전 이름으로 쓸 수 없습니다.")
    taken = select(Release).where(Release.dataset_id == draft.dataset_id, Release.version == version)
    if db.scalar(taken) is not None:
        dataset = db.get(Dataset, draft.dataset_id)
        raise ServiceError(409, f"{dataset.name} {version} 버전이 이미 있습니다. 다른 이름을 쓰세요.")
    from . import mixes, review  # noqa: PLC0415  (review reads drafts)

    mixes.note_fixes(db, db.get(Release, draft.base_release_id) if draft.base_release_id else None, draft)
    draft.review = review.record(db, draft)  # 검수 kept with the version: problems before and after, who
    draft.version = version
    said = [f"클래스를 더함: {', '.join(added)}"] if added else []
    said += [f"이미지 {edited:,}장의 라벨을 고침"] if edited else []
    draft.note = note.strip() or " · ".join(said)
    draft.status = "ready"
    draft.created_at = utcnow()
    draft.created_by = user.id
    db.flush()
    draft.stats = catalog.compute_stats(db, draft)
    catalog.stamp_digest(db, draft)
    services.audit(db, user.id, via, "release.create", draft.id, version=version, edited=edited, base=draft.base_release_id)
    # images whose labeling set had not approved them yet (``labeling.unapproved``): they are in it all the same
    return {"release_id": draft.id, "version": version, "edited": edited, "unapproved": draft.review["unapproved"]}


def rebase(db: Session, user: User, draft_id: str, via: str = "ui") -> dict[str, Any]:
    """Move the work in progress onto the dataset's newest version, carrying the fixes along.

    An image whose labels the newer version changed too keeps the fix and is counted as overlapping;
    an image the newer version no longer has is left out.
    """
    draft = _get_draft(db, draft_id)
    latest = latest_ready(db, draft.dataset_id)
    if latest is None or latest.id == draft.base_release_id:
        return {"base": latest.version if latest else None, "kept": 0, "overlapping": [], "dropped": 0}
    now, theirs = db.get(LabelSpace, draft.label_space_id), db.get(LabelSpace, latest.label_space_id)
    if _continues(theirs, now):
        draft.label_space_id = theirs.id
    elif not _continues(now, theirs):  # (classes only added here: they stay)
        raise ServiceError(
            409, f"{latest.version}은(는) 클래스 목록이 달라 옮길 수 없습니다. 작업 중을 먼저 버전으로 확정하세요."
        )
    query, mine, base = _changed_rows(draft)
    fixes = {m.item_id: (m.revision_id, m.state, m.box_count, b.revision_id) for m, b in db.execute(query).all()}
    db.execute(delete(ReleaseItem).where(ReleaseItem.release_id == draft.id))
    _copy_rows(db, latest.id, draft.id)
    db.flush()
    kept, overlapping, dropped = 0, [], 0
    for item_id, (revision_id, state, box_count, was) in fixes.items():
        member = db.get(ReleaseItem, (draft.id, item_id))
        if member is None:
            dropped += 1
            continue
        if member.revision_id != was:
            overlapping.append(item_id)
        member.revision_id, member.state, member.box_count = revision_id, state, box_count
        kept += 1
    from . import mixes  # noqa: PLC0415

    draft.base_release_id, draft.recipe = latest.id, mixes.carried(latest)
    if added_classes(db, draft):
        db.flush()
        _note_what_was_looked_for(db, draft, theirs)
    draft.stats = {**(latest.stats or {}), "stale": True}
    services.audit(db, user.id, via, "release.rebase", draft.id, base=latest.id, kept=kept, dropped=dropped)
    db.flush()
    return {"base": latest.version, "kept": kept, "overlapping": overlapping, "dropped": dropped}


def fresh_stats(db: Session, release: Release) -> None:
    """A draft's statistics are worked out again when someone looks, not on every save."""
    if release.status == "draft" and (release.stats or {}).get("stale"):
        release.stats = catalog.compute_stats(db, release)


def item_edit_view(db: Session, release: Release, item_id: int) -> dict[str, Any]:
    """For the item view: may this image be fixed here, and which labels a fix starts from."""
    from . import mixes  # noqa: PLC0415

    draft, why = edit_place(db, release)
    latest = latest_ready(db, release.dataset_id)
    here = db.get(ReleaseItem, (release.id, item_id))
    space = db.get(LabelSpace, (draft or release).label_space_id)
    member = db.get(ReleaseItem, (draft.id, item_id)) if draft is not None else None
    start = member.revision_id if member else (here.revision_id if here else None)
    base = db.get(ReleaseItem, (draft.base_release_id, item_id)) if draft is not None and draft.base_release_id else None
    return {
        "allowed": not why,
        "reason": why,
        "home": mixes.home_of(db, release, item_id),  # of a version picked by a rule: the dataset the image is from
        "latest": {"id": latest.id, "version": latest.version} if latest else None,
        "draft_id": draft.id if draft is not None else None,
        "classes": space.classes if space else [],  # to label with: the work in progress may have more than this version
        "revision_id": start,  # the labels a fix starts from: the work in progress's, else this version's
        # the work in progress changed this image (its labels differ from the base version's)
        "fixed": bool(member and base and member.revision_id != base.revision_id),
        "base_revision_id": base.revision_id if base else None,  # the base version's labels, what a fix is compared with
    }


# ---- what the work in progress changed ------------------------------------------------

KINDS = ("added", "removed", "moved", "reclassed")


def _changed_labels(db: Session, draft: Release, item_ids: list[int] | None = None):
    """(item id, base revision, draft revision) of the images the work in progress changed."""
    query, mine, base = _changed_rows(draft)
    if item_ids is not None:
        query = query.where(mine.item_id.in_(item_ids))
    rows = [(m.item_id, b.revision_id, m.revision_id) for m, b in db.execute(query).all()]
    wanted = list({r for _, b, m in rows for r in (b, m)})
    revisions: dict[int, LabelRevision] = {}
    for start in range(0, len(wanted), 2000):
        chunk = wanted[start : start + 2000]
        revisions.update({r.id: r for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_(chunk)))})
    return [(item, revisions[b], revisions[m]) for item, b, m in rows if b in revisions and m in revisions]


def change_counts(db: Session, draft: Release, item_ids: list[int]) -> dict[int, dict[str, int]]:
    """For a page of images: how many labels each one got added, removed, moved and reclassed."""
    if not item_ids:
        return {}
    return {
        item: {**label_diff.counts(label_diff.diff(before.boxes or [], after.boxes or [])), **_places(before, after)}
        for item, before, after in _changed_labels(db, draft, item_ids)
    }


def _places(before: LabelRevision, after: LabelRevision) -> dict[str, int]:
    """Places to hide that came or went, when any did."""
    if not (before.hidden_count or after.hidden_count):
        return {}
    change = label_diff.places(before.hidden or [], after.hidden or [])
    both = change["added"] + change["removed"]
    return {"hidden": both} if both else {}


def items_changed(db: Session, draft: Release, kind: str) -> list[int]:
    """The images the work in progress changed in this way (added, removed, moved or reclassed labels; ``hidden``:
    places to hide)."""
    if kind == "hidden":
        return [item for item, before, after in _changed_labels(db, draft) if _places(before, after)]
    return [
        item
        for item, before, after in _changed_labels(db, draft)
        if label_diff.diff(before.boxes or [], after.boxes or [])[kind]
    ]


def changes(db: Session, draft: Release) -> dict[str, Any]:
    """What the work in progress changed against its base version, as a commit's summary would."""
    space = db.get(LabelSpace, draft.label_space_id)
    names = {int(c["id"]): c["name"] for c in (space.classes if space else [])}
    boxes: Counter = Counter()
    images: Counter = Counter()
    reclassed: Counter = Counter()
    states: Counter = Counter()
    editors: Counter = Counter()
    hiding = {"added": 0, "removed": 0, "images": 0}
    rows = _changed_labels(db, draft)
    for _, before, after in rows:
        if _places(before, after):
            change = label_diff.places(before.hidden or [], after.hidden or [])
            hiding = {"images": hiding["images"] + 1, **{k: hiding[k] + change[k] for k in ("added", "removed")}}
        found = label_diff.diff(before.boxes or [], after.boxes or [])
        for kind in KINDS:
            boxes[kind] += len(found[kind])
            images[kind] += 1 if found[kind] else 0
        for i, j in found["reclassed"]:
            old, new = int(before.boxes[i][0]), int(after.boxes[j][0])
            reclassed[(names.get(old, str(old)), names.get(new, str(new)))] += 1
        if before.state != after.state:
            states[(before.state, after.state)] += 1
        if after.created_by:
            editors[after.created_by] += 1
    people = dict(db.execute(select(User.id, User.username).where(User.id.in_(list(editors)))).all()) if editors else {}
    base = db.get(Release, draft.base_release_id) if draft.base_release_id else None
    return {
        "release_id": draft.id,
        "base": {"id": base.id, "version": base.version} if base else None,
        "images": len(rows),
        "boxes": {kind: boxes[kind] for kind in KINDS},
        "images_by_kind": {kind: images[kind] for kind in KINDS},
        "hidden": hiding,  # places to hide that came and went, and on how many images
        "class_changes": [{"from": a, "to": b, "count": n} for (a, b), n in reclassed.most_common(20)],
        "states": [{"from": a, "to": b, "count": n} for (a, b), n in states.most_common()],
        "editors": [{"name": people.get(uid, "?"), "images": n} for uid, n in editors.most_common()],
        "modules": by_modules(db, draft),  # what modules labelled and no person decided about
    }
