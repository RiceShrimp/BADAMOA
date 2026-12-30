"""검수's fixes for everything a check found, at once: what one kind of finding needs is always the same thing to do.

- ``Duplicate`` (한 번에 정리): objects boxed twice (the check ``duplicate``). Of the boxes of one class that lie on each
  other one is kept, the others are deleted.
- ``Refit`` (한 번에 바꾸기): labels whose box fits less than the one several models draw alike (the check ``fit``). The
  label takes that box and keeps its class.

Everything else is one mechanism: the images are those 검수 lists as filtered; a look first (``preview``) shows the least
certain ones; nothing else of an image changes; and like any fix it lands in the dataset's work in progress, on the labels
as they are there. Each run is the ``source`` of the revisions it makes (``tidy:<who>:<when>``, ``tidy:<who>:fit-<when>``),
whose parents are the labels from before, so a run is found again and put back as a whole for as long as the work in
progress is not a version yet. A further kind is one more ``Kind``."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from . import catalog, drafts, fit, qa, services
from .catalog_models import Item, LabelRevision, Release, ReleaseItem
from .config import HubSettings
from .db import utcnow, write_lock
from .models import AuditLog, User
from .services import ServiceError

KEEP = ("large", "small")  # which of the boxes on one object stays
CHUNK = 500  # images written before others get their turn
SAMPLES = 12  # shown before it is done, the least certain first
PREFIX = "tidy:"

Labels = list[list[float]]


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


# ---- the kinds ------------------------------------------------------------------------------------------------


class Kind:
    """What is put right, and how. ``mark``: in the name of its runs, before the time."""

    mark = ""
    nothing = "정리할 것이 없습니다."

    def __init__(self, db: Session, release: Release, filters: dict[str, Any]) -> None:
        self.db, self.release, self.filters = db, release, filters
        self.classes = {int(c) for c in filters.get("classes") or []}

    def lists(self) -> dict[str, Any]:
        """The list's conditions that show what it goes through."""
        raise NotImplementedError

    def changes(self, members: dict[int, int], labels: dict[int, Labels]) -> dict[int, list[Any]]:
        """Of images as they are labelled now (image → revision, revision → labels): what there is to change."""
        raise NotImplementedError

    def apply(self, labels: Labels, changes: list[Any]) -> Labels:
        raise NotImplementedError

    def doubt(self, changes: list[Any]) -> float:
        """The most doubtful are looked at first."""
        raise NotImplementedError

    def sample(self, labels: Labels, changes: list[Any]) -> dict[str, Any]:
        raise NotImplementedError

    def told(self) -> dict[str, Any]:
        """What it goes by, for the screen and the record."""
        raise NotImplementedError

    def left_alone(self, draft: Release) -> set[int]:
        """Images found in a version that are not touched, for what someone did to them in the work in progress."""
        return set()


class Duplicate(Kind):
    nothing = "정리할 겹친 박스가 없습니다."

    def __init__(self, db: Session, release: Release, filters: dict[str, Any], keep: str = "large") -> None:
        super().__init__(db, release, filters)
        if keep not in KEEP:
            raise ServiceError(400, "keep은 large(큰 박스를 남김)나 small(작은 박스를 남김)이어야 합니다.")
        self.keep, self.limit = keep, (filters.get("at") or qa.DEFAULTS)["duplicate"]

    def lists(self) -> dict[str, Any]:
        run = self.filters.get("suspect") or "" if self.filters.get("only_run") else ""  # 이번 오토라벨만: of its images
        return {"check": "duplicate", "suspect": run, "mistake": ""}

    def changes(self, members: dict[int, int], labels: dict[int, Labels]) -> dict[int, list[Any]]:
        return {i: spare(labels[r], self.limit, self.keep, self.classes) for i, r in members.items()}

    def apply(self, labels: Labels, changes: list[Any]) -> Labels:
        drop = {i for i, *_ in changes}
        return [b for i, b in enumerate(labels) if i not in drop]

    def doubt(self, changes: list[Any]) -> float:  # those that overlap least: two objects may have been taken for one
        return -min(overlap for *_, overlap in changes)

    def sample(self, labels: Labels, changes: list[Any]) -> dict[str, Any]:
        return {
            "overlap": -self.doubt(changes),
            "pairs": [{"gone": labels[a][:5], "kept": labels[b][:5], "overlap": v} for a, b, v in changes],
        }

    def told(self) -> dict[str, Any]:
        return {"limit": self.limit, "keep": self.keep}


class Refit(Kind):
    mark = "fit-"
    nothing = "바꿀 라벨이 없습니다."

    def __init__(
        self, db: Session, release: Release, filters: dict[str, Any], level: str = "3", apart: bool = False
    ) -> None:
        super().__init__(db, release, filters)
        if level not in ("3", "32", "2"):
            raise ServiceError(400, "level은 3(확실), 32(확실과 유력), 2(유력)입니다. 참고는 한 번에 바꾸지 않습니다.")
        if not (op_id := str(filters.get("suspect") or "")):
            raise ServiceError(400, "기준 평가(suspect)를 고르세요.")
        self.counting = {**(filters.get("counting") or {}), "fit_levels": level, "fit_apart": apart}
        self.asked = fit.ask(db, release, op_id, self.counting)
        if len(self.asked.opinions) < 2:
            raise ServiceError(
                409, "모델 하나만 보고는 한 번에 바꾸지 않습니다. 다른 모델의 평가나 오토라벨이 더 있어야 합니다."
            )
        self.level, self.apart = level, apart

    def lists(self) -> dict[str, Any]:
        return {"check": "", "suspect": self.asked.op.id, "mistake": fit.CHECK, "counting": self.counting}

    def changes(self, members: dict[int, int], labels: dict[int, Labels]) -> dict[int, list[Any]]:
        return dict(fit.swaps(self.db, self.asked, members, self.classes))

    def apply(self, labels: Labels, changes: list[Any]) -> Labels:
        out = [list(b) for b in labels]
        for row in changes:
            out[row.label] = [out[row.label][0], *row.box, *out[row.label][5:]]  # (a pose keeps its keypoints)
        return out

    def doubt(self, changes: list[Any]) -> float:
        return max(fit.doubt(row, self.asked) for row in changes)

    def sample(self, labels: Labels, changes: list[Any]) -> dict[str, Any]:
        rows = sorted(changes, key=lambda row: -fit.doubt(row, self.asked))
        keys = ("level", "off", "score")
        return {
            "off": max(row.off for row in rows),
            "swaps": [
                {"label": labels[row.label][:5], "box": [row.class_id, *row.box], **{k: getattr(row, k) for k in keys}}
                for row in rows
            ],
        }

    def told(self) -> dict[str, Any]:
        return {"level": self.level, "apart": self.apart, "opinions": [o.id for o in self.asked.opinions]}

    def left_alone(self, draft: Release) -> set[int]:
        """Those a person fixed since: what they drew is their word on this box, though it is not the models'."""
        if draft.id == self.release.id:
            return set()
        there = aliased(ReleaseItem)
        rows = (
            select(ReleaseItem.item_id)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .outerjoin(there, (there.release_id == self.release.id) & (there.item_id == ReleaseItem.item_id))
            .where(ReleaseItem.release_id == draft.id, LabelRevision.source.startswith("human:"))
            .where(there.revision_id.is_distinct_from(ReleaseItem.revision_id))
        )
        return set(self.db.scalars(rows))


def _kind(db: Session, release: Release, filters: dict[str, Any], kind: str, keep: str, level: str, apart: bool) -> Kind:
    if kind == "duplicate":
        return Duplicate(db, release, filters, keep)
    if kind == "fit":
        return Refit(db, release, filters, level, apart)
    raise ServiceError(400, "kind는 duplicate(겹친 박스)나 fit(모델 박스로 바꾸기)입니다.")


def _of(run: str) -> type[Kind]:
    """The kind of a run, by its name."""
    return Refit if run.rpartition(":")[2].startswith(Refit.mark) else Duplicate


# ---- one mechanism ----------------------------------------------------------------------------------------------


def _found(db: Session, settings: HubSettings, what: Kind) -> list[int]:
    """The images 검수 lists for the check under these conditions (without those judged right)."""
    only = {**what.filters, "picks": [], "let_be": False, **what.lists()}
    query = catalog.list_items(db, settings, what.release.id, **only, page=False)["query"]
    return list(db.scalars(query.with_only_columns(ReleaseItem.item_id, maintain_column_froms=True)))


def _to_do(db: Session, what: Kind, where: Release, ids: list[int]) -> Iterator[tuple[int, int, Labels, list[Any]]]:
    """(image, its label revision, the labels, what to change) of the images that have something to change."""
    for start in range(0, len(ids), CHUNK):
        rows = db.execute(
            select(ReleaseItem.item_id, LabelRevision.id, LabelRevision.boxes)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == where.id, ReleaseItem.item_id.in_(ids[start : start + CHUNK]))
        ).all()
        labels = {revision_id: boxes or [] for _, revision_id, boxes in rows}
        found = what.changes({item_id: revision_id for item_id, revision_id, _ in rows}, labels)
        for item_id, revision_id, _ in rows:
            if changes := found.get(item_id):
                yield item_id, revision_id, labels[revision_id], changes


def preview(
    db: Session,
    settings: HubSettings,
    release_id: str,
    filters: dict[str, Any],
    keep: str = "large",
    kind: str = "duplicate",
    level: str = "3",
    apart: bool = False,
) -> dict[str, Any]:
    """What a run would do: how many boxes of how many images, and the images to look at first, the least certain ones.
    ``solved``: images the check found in this version that have nothing left to do in the work in progress;
    ``fixed``: of those, the ones left alone because a person fixed them there."""
    release = catalog.get_release(db, release_id)
    what = _kind(db, release, filters, kind, keep, level, apart)
    draft, why = drafts.edit_place(db, release)
    ids = _found(db, settings, what)
    alone = what.left_alone(draft) & set(ids) if draft is not None else set()
    images, boxes, looks = 0, 0, []
    for item_id, _, labels, changes in _to_do(db, what, draft or release, [i for i in ids if i not in alone]):
        images, boxes = images + 1, boxes + len(changes)
        looks.append((-what.doubt(changes), item_id, labels, changes))
        if len(looks) > 50 * SAMPLES:
            looks = sorted(looks, key=lambda x: x[:2])[:SAMPLES]
    looks = sorted(looks, key=lambda x: x[:2])[:SAMPLES]
    items = {i.id: i for i in db.scalars(select(Item).where(Item.id.in_([item_id for _, item_id, *_ in looks])))}
    samples = []
    for _, item_id, labels, changes in looks:
        item = items[item_id]
        samples.append(
            {
                "id": item.id,
                "file_name": item.file_name,
                "width": item.width,
                "height": item.height,
                "thumb_url": catalog.media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
                "image_url": catalog.media_url(settings, "item", str(item.id)) if item.location_id else None,
                **what.sample(labels, changes),
            }
        )
    return {
        "kind": kind,
        **what.told(),
        "images": images,
        "boxes": boxes,
        "solved": len(ids) - images,
        "fixed": len(alone),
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
    kind: str = "duplicate",
    level: str = "3",
    apart: bool = False,
) -> dict[str, Any]:
    """Do it, in the images 검수 lists under these conditions but those in ``skip``. The labels are read again as each
    part is written, so what someone fixed meanwhile is not undone. Commits as it goes."""
    release = catalog.get_release(db, release_id)
    what = _kind(db, release, filters, kind, keep, level, apart)
    draft, why = drafts.edit_place(db, release)
    if why:
        raise ServiceError(409, why)
    leave = set(skip or []) | (what.left_alone(draft) if draft is not None else set())
    ids = [i for i in _found(db, settings, what) if i not in leave]
    ids = [item_id for item_id, *_ in _to_do(db, what, draft or release, ids)]
    if not ids:
        raise ServiceError(409, what.nothing)
    db.commit()  # (the check's results, if they were worked out just now)
    db.expire_all()
    write_lock(db)
    draft, why = drafts.edit_place(db, catalog.get_release(db, release_id))
    if why:
        raise ServiceError(409, why)
    draft = draft or drafts._new_draft(db, user, release)
    draft_id, name = draft.id, f"{PREFIX}{user.username}:{what.mark}{utcnow():%Y%m%dT%H%M%S%f}"
    images = boxes = 0
    for start in range(0, len(ids), CHUNK):
        write_lock(db)
        draft = db.get(Release, draft_id, populate_existing=True)
        if draft is None or draft.status != "draft":
            raise ServiceError(409, "정리하는 동안 작업 중이 버전으로 확정되거나 버려졌습니다.")
        alone = what.left_alone(draft)
        todo = list(_to_do(db, what, draft, [i for i in ids[start : start + CHUNK] if i not in alone]))
        before = {r.id: r for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_([r for _, r, *_ in todo])))}
        fixes = []
        for item_id, revision_id, labels, changes in todo:
            old = before[revision_id]
            fixes.append(
                drafts.Fix(
                    item_id,
                    what.apply(labels, changes),
                    name,
                    list(old.labelled_class_ids or []),
                    by=user.id,
                    parent_id=old.id,
                    hidden=old.hidden or [],
                    # the labels left are whose they were
                    origin=old.origin or (old.source if old.source.startswith(("human:", "model:")) else ""),
                )
            )
            images, boxes = images + 1, boxes + len(changes)
        if fixes:
            drafts.save_many(db, draft, fixes)
        db.commit()
    did = {"run": name, "images": images, "boxes": boxes, **what.told()}
    if isinstance(what, Refit):
        services.audit(db, user.id, via, "label.refit", draft_id, **did)
    else:
        services.audit(db, user.id, via, "label.tidy", draft_id, **did)
    db.commit()
    edited = drafts.edited_count(db, db.get(Release, draft_id))
    return {"release_id": draft_id, "run": name, "images": images, "boxes": boxes, "edited": edited}


def _changed(db: Session, draft: Release, run: str, images: int) -> int:
    """How many boxes a run of ``Refit`` changed in the images that still have its labels: what it wrote down, or, once
    some were fixed again, by holding the labels against those from before."""
    noted = select(AuditLog.detail).where(AuditLog.action == "label.refit", AuditLog.target == draft.id)
    for detail in db.scalars(noted):
        if (detail or {}).get("run") == run and detail.get("images") == images:
            return int(detail.get("boxes") or 0)
    now, before = aliased(LabelRevision), aliased(LabelRevision)
    rows = (
        select(now.boxes, before.boxes)
        .select_from(ReleaseItem)
        .join(now, now.id == ReleaseItem.revision_id)
        .join(before, before.id == now.parent_id)
        .where(ReleaseItem.release_id == draft.id, now.source == run)
    )
    return sum(
        json.dumps(a) != json.dumps(b) for new, old in db.execute(rows) for a, b in zip(new or [], old or [], strict=False)
    )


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
    for source, images, boxes in rows:
        who, _, when = source[len(PREFIX) :].rpartition(":")
        refit = _of(source) is Refit
        when = when.removeprefix(Refit.mark)
        out.append(
            {
                "run": source,
                "kind": "fit" if refit else "duplicate",
                "by": who,
                "at": f"{when[:4]}-{when[4:6]}-{when[6:8]}T{when[9:11]}:{when[11:13]}:{when[13:15]}Z",
                "images": images,
                "boxes": _changed(db, draft, source, images) if refit else int(boxes or 0),
                "release_id": draft.id,
                "when": when,
            }
        )
    out.sort(key=lambda one: one.pop("when"), reverse=True)
    return out


def undo(db: Session, user: User, release_id: str, name: str, via: str = "ui") -> dict[str, Any]:
    """Put a run's images back to the labels they had. One fixed since keeps that fix (and what the run did to it)."""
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
    if _of(name) is Refit:
        services.audit(db, user.id, via, "label.refit_undo", draft.id, run=name, images=len(rows))
    else:
        services.audit(db, user.id, via, "label.tidy_undo", draft.id, run=name, images=len(rows))
    db.flush()
    return {"release_id": draft.id, "images": len(rows), "edited": drafts.edited_count(db, draft)}
