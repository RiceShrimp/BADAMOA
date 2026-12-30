"""검수's 한 번에 정리: objects boxed twice (the check ``duplicate``) put right in every image found, at once.

Of the boxes of one class that lie on each other one is kept and the others are deleted; nothing else of the image
changes. Like any fix it lands in the dataset's work in progress, on the labels as they are there. Each run is the
``source`` of the revisions it makes (``tidy:<who>:<when>``), whose parents are the labels from before, so a run is
found again and put back as a whole for as long as the work in progress is not a version yet."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from . import catalog, drafts, qa, services
from .catalog_models import Item, LabelRevision, Release, ReleaseItem
from .config import HubSettings
from .db import utcnow, write_lock
from .models import User
from .services import ServiceError

KEEP = ("large", "small")  # which of the boxes on one object stays
CHUNK = 500  # images written before others get their turn
SAMPLES = 12  # shown before it is done, those that overlap least first
PREFIX = "tidy:"


def spare(
    labels: list[list[float]], limit: float, keep: str = "large", classes: set[int] | None = None
) -> list[tuple[int, int, float]]:
    """The labels to delete: (its index, the one kept on the same object, how much they overlap). Every one of them
    overlaps the one kept by ``limit`` or more, and no two of those kept overlap that much."""
    near: dict[int, dict[int, float]] = {}
    boxes = [(i, b) for i, b in enumerate(labels) if len(b) >= 5]
    for i, j, overlap in qa._overlapping(boxes, limit - 1e-4):  # (the check goes by the rounded value)
        cls = int(labels[i][0])
        if overlap >= limit and cls == int(labels[j][0]) and (not classes or cls in classes):
            near.setdefault(i, {})[j] = overlap
            near.setdefault(j, {})[i] = overlap
    sign = 1 if keep == "small" else -1
    # one with an outline or keypoints says more than a bare box
    order = sorted(near, key=lambda i: (len(labels[i]) <= 5, sign * labels[i][3] * labels[i][4], i))
    out: dict[int, tuple[int, float]] = {}
    for i in order:
        if i not in out:
            out.update({j: (i, overlap) for j, overlap in near[i].items() if j not in out})
    return sorted((gone, stays, overlap) for gone, (stays, overlap) in out.items())


def _found(db: Session, settings: HubSettings, release: Release, filters: dict[str, Any]) -> list[int]:
    """The images 검수 lists for the check under these conditions (without those judged right)."""
    run = filters.get("suspect") or "" if filters.get("only_run") else ""  # 이번 오토라벨만: the list is of its images
    only = {**filters, "check": "duplicate", "picks": [], "suspect": run, "mistake": "", "let_be": False}
    query = catalog.list_items(db, settings, release.id, **only, page=False)["query"]
    return list(db.scalars(query.with_only_columns(ReleaseItem.item_id, maintain_column_froms=True)))


def _to_do(
    db: Session, where: Release, ids: list[int], limit: float, keep: str, classes: set[int]
) -> Iterator[tuple[int, int, list[list[float]], list[tuple[int, int, float]]]]:
    """(image, its label revision, the labels, what to delete) of the images that have something to delete."""
    for start in range(0, len(ids), CHUNK):
        rows = db.execute(
            select(ReleaseItem.item_id, LabelRevision.id, LabelRevision.boxes)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == where.id, ReleaseItem.item_id.in_(ids[start : start + CHUNK]))
        ).all()
        for item_id, revision_id, labels in rows:
            if gone := spare(labels or [], limit, keep, classes):
                yield item_id, revision_id, labels, gone


def _asked(filters: dict[str, Any], keep: str) -> tuple[float, set[int]]:
    if keep not in KEEP:
        raise ServiceError(400, "keep은 large(큰 박스를 남김)나 small(작은 박스를 남김)이어야 합니다.")
    return (filters.get("at") or qa.DEFAULTS)["duplicate"], {int(c) for c in filters.get("classes") or []}


def preview(
    db: Session, settings: HubSettings, release_id: str, filters: dict[str, Any], keep: str = "large"
) -> dict[str, Any]:
    """What a run would do: how many boxes of how many images, and the images to look at first: those whose boxes
    overlap least, where two objects may have been taken for one. ``solved``: images the check found in this version
    that have nothing left to delete in the work in progress."""
    release = catalog.get_release(db, release_id)
    limit, classes = _asked(filters, keep)
    draft, why = drafts.edit_place(db, release)
    ids = _found(db, settings, release, filters)
    images, boxes, looks = 0, 0, []
    for item_id, _, labels, gone in _to_do(db, draft or release, ids, limit, keep, classes):
        images, boxes = images + 1, boxes + len(gone)
        looks.append((min(overlap for *_, overlap in gone), item_id, labels, gone))
        if len(looks) > 50 * SAMPLES:
            looks = sorted(looks, key=lambda x: x[:2])[:SAMPLES]
    looks = sorted(looks, key=lambda x: x[:2])[:SAMPLES]
    items = {i.id: i for i in db.scalars(select(Item).where(Item.id.in_([item_id for _, item_id, *_ in looks])))}
    samples = []
    for overlap, item_id, labels, gone in looks:
        item = items[item_id]
        samples.append(
            {
                "id": item.id,
                "file_name": item.file_name,
                "width": item.width,
                "height": item.height,
                "thumb_url": catalog.media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
                "image_url": catalog.media_url(settings, "item", str(item.id)) if item.location_id else None,
                "overlap": overlap,
                "pairs": [{"gone": labels[a][:5], "kept": labels[b][:5], "overlap": v} for a, b, v in gone],
            }
        )
    return {
        "limit": limit,
        "keep": keep,
        "images": images,
        "boxes": boxes,
        "solved": len(ids) - images,
        "samples": samples,
        "why": why,  # why nothing can be fixed here ("": it can)
    }


def run(
    db: Session,
    settings: HubSettings,
    user: User,
    release_id: str,
    filters: dict[str, Any],
    keep: str = "large",
    skip: list[int] | None = None,
    via: str = "ui",
) -> dict[str, Any]:
    """Delete them, in the images 검수 lists under these conditions but those in ``skip``. The labels are read again as
    each part is written, so what someone fixed meanwhile is not undone. Commits as it goes."""
    release = catalog.get_release(db, release_id)
    limit, classes = _asked(filters, keep)
    draft, why = drafts.edit_place(db, release)
    if why:
        raise ServiceError(409, why)
    leave = set(skip or [])
    ids = [i for i in _found(db, settings, release, filters) if i not in leave]
    ids = [item_id for item_id, *_ in _to_do(db, draft or release, ids, limit, keep, classes)]
    if not ids:
        raise ServiceError(409, "정리할 겹친 박스가 없습니다.")
    db.commit()  # (the check's results, if they were worked out just now)
    db.expire_all()
    write_lock(db)
    draft, why = drafts.edit_place(db, catalog.get_release(db, release_id))
    if why:
        raise ServiceError(409, why)
    draft = draft or drafts._new_draft(db, user, release)
    draft_id, name = draft.id, f"{PREFIX}{user.username}:{utcnow():%Y%m%dT%H%M%S%f}"
    images = boxes = 0
    for start in range(0, len(ids), CHUNK):
        write_lock(db)
        draft = db.get(Release, draft_id, populate_existing=True)
        if draft is None or draft.status != "draft":
            raise ServiceError(409, "정리하는 동안 작업 중이 버전으로 확정되거나 버려졌습니다.")
        todo = list(_to_do(db, draft, ids[start : start + CHUNK], limit, keep, classes))
        before = {r.id: r for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_([r for _, r, *_ in todo])))}
        fixes = []
        for item_id, revision_id, labels, gone in todo:
            old, drop = before[revision_id], {i for i, *_ in gone}
            fixes.append(
                drafts.Fix(
                    item_id,
                    [b for i, b in enumerate(labels) if i not in drop],
                    name,
                    list(old.labelled_class_ids or []),
                    by=user.id,
                    parent_id=old.id,
                    hidden=old.hidden or [],
                    # the labels left are whose they were
                    origin=old.origin or (old.source if old.source.startswith(("human:", "model:")) else ""),
                )
            )
            images, boxes = images + 1, boxes + len(drop)
        if fixes:
            drafts.save_many(db, draft, fixes)
        db.commit()
    services.audit(db, user.id, via, "label.tidy", draft_id, run=name, images=images, boxes=boxes, limit=limit, keep=keep)
    db.commit()
    edited = drafts.edited_count(db, db.get(Release, draft_id))
    return {"release_id": draft_id, "run": name, "images": images, "boxes": boxes, "edited": edited}


def runs(db: Session, release_id: str) -> list[dict[str, Any]]:
    """The runs whose labels the work in progress still has, the newest first."""
    draft = drafts.fixing(db, catalog.get_release(db, release_id))
    if draft is None:
        return []
    now, before = aliased(LabelRevision), aliased(LabelRevision)
    rows = db.execute(
        select(now.source, func.count(), func.sum(before.box_count - now.box_count))
        .select_from(ReleaseItem)
        .join(now, now.id == ReleaseItem.revision_id)
        .join(before, before.id == now.parent_id)
        .where(ReleaseItem.release_id == draft.id, now.source.startswith(PREFIX))
        .group_by(now.source)
    ).all()
    out = []
    for source, images, boxes in sorted(rows, key=lambda row: row[0].rpartition(":")[2], reverse=True):
        who, _, when = source[len(PREFIX) :].rpartition(":")
        at = f"{when[:4]}-{when[4:6]}-{when[6:8]}T{when[9:11]}:{when[11:13]}:{when[13:15]}Z"
        out.append({"run": source, "by": who, "at": at, "images": images, "boxes": int(boxes or 0), "release_id": draft.id})
    return out


def undo(db: Session, user: User, release_id: str, name: str, via: str = "ui") -> dict[str, Any]:
    """Put a run's images back to the labels they had. One fixed since keeps that fix (and the boxes it deleted)."""
    write_lock(db)
    draft = drafts.fixing(db, catalog.get_release(db, release_id))
    if draft is None:
        raise ServiceError(409, "작업 중이 없습니다. 이미 버전으로 확정했거나 버린 것은 여기서 되돌릴 수 없습니다.")
    now, before = aliased(LabelRevision), aliased(LabelRevision)
    rows = db.execute(
        select(ReleaseItem.item_id, before.id, before.state, before.box_count)
        .join(now, now.id == ReleaseItem.revision_id)
        .join(before, before.id == now.parent_id)
        .where(ReleaseItem.release_id == draft.id, now.source == name, now.source.startswith(PREFIX))
    ).all()
    if not rows:
        raise ServiceError(404, "되돌릴 것이 없습니다.")
    drafts.put(db, draft, {item_id: (revision, state, count) for item_id, revision, state, count in rows})
    services.audit(db, user.id, via, "label.tidy_undo", draft.id, run=name, images=len(rows))
    db.flush()
    return {"release_id": draft.id, "images": len(rows), "edited": drafts.edited_count(db, draft)}
