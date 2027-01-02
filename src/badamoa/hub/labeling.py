"""Labeling sets: images of a dataset handed to people to label (and review), part by part.

A set is made from a version's images, usually the filtered ones ("아직 안 함"), split into parts of a
fixed size. Each part has someone who labels it and, when the set asks for review, someone who checks
it. Labels are saved like any fix (``drafts.save_labels``): new revisions in the dataset's work in
progress, which becomes a version when confirmed. The set only tracks who does what and how far each
image got: todo → labelled → approved, or rejected (back to the labeller with a note).

The board puts each part in a column: 미배정 (nobody yet), 라벨링, 확인 (all labelled, waiting for the
reviewer), 완료 (all approved; without review, all labelled).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy import delete, exists, false, func, insert, select
from sqlalchemy.orm import Session

from . import catalog, checks, drafts, findings, fit, qa, services
from .catalog_models import (
    Dataset,
    LabelSet,
    LabelSetItem,
    LabelSetPart,
    Release,
    ReleaseItem,
)
from .db import iso, utcnow
from .models import User
from .services import ServiceError

STATES = ("todo", "labelled", "approved", "rejected")
MAX_ITEMS = 200_000
COLUMNS = ("unassigned", "labeling", "review", "done")


def get_set(db: Session, set_id: str) -> LabelSet:
    found = db.get(LabelSet, set_id)
    if found is None:
        raise ServiceError(404, "라벨링 묶음을 찾을 수 없습니다.")
    return found


def _chosen(db: Session, release: Release, wanted: dict[str, Any]) -> Any:
    """SQL: the images a set takes, in its order: chosen as the screen that asks lists them (``catalog.list_items``)
    — 검수's at the thresholds set there, without what someone judged right."""

    def number(key: str) -> float | None:
        try:
            return None if wanted.get(key) in (None, "") else float(wanted[key])
        except (TypeError, ValueError):
            raise ServiceError(400, f"{key}는 숫자여야 합니다.") from None

    suspect, mistake = str(wanted.get("suspect") or ""), str(wanted.get("mistake") or "")
    picks = [str(p) for p in wanted.get("picks") or []]
    query = catalog.list_items(
        db,
        None,
        release.id,
        split=wanted.get("split"),
        state=wanted.get("state") or "",
        class_id=catalog.class_ids(wanted.get("class_id")),
        site=wanted.get("site") or "",
        camera=wanted.get("camera") or "",
        q=str(wanted.get("q") or ""),
        label_source=wanted.get("label_source") or "",
        hidden=str(wanted.get("hidden") or ""),
        edited=bool(wanted.get("edited")),
        suspect=suspect,
        mistake=mistake,
        check=str(wanted.get("check") or ""),
        picks=picks,
        classes=catalog.class_ids(wanted.get("classes")),
        counting=checks.rule(
            **{key: number(key) for key in ("conf", "min_area", "reclass_conf", "class_iou", "missed_iou")},
            **{key: number(key) for key in ("box_iou", "box_conf")},
            box_inside=wanted.get("box_inside") not in (False, "false"),
            **{key: number(key) for key in ("fit_conf", "fit_same", "fit_off")},
            fit_levels=str(wanted.get("fit_levels") or ""),
            fit_apart=wanted.get("fit_apart") in (True, "true"),
            others=str(wanted.get("others") or ""),
        ),
        at=qa.limits(str(wanted.get("rules") or "")),
        least=findings.floors(str(wanted.get("least") or "")),
        only_run=wanted.get("only_run") in (True, "true"),
        page=False,
    ).get("query")
    if query is None:  # only what the work in progress changed, and there is none
        return select(ReleaseItem.item_id).where(false())
    by_run = bool(suspect) and findings.is_run(db, suspect)
    if suspect and not by_run and not picks and mistake not in (*checks.MISTAKES, fit.CHECK):  # those it got wrong
        query = query.where(checks.now("wrong") > 0)
    return query.with_only_columns(ReleaseItem.item_id)


def create_set(
    db: Session,
    user: User,
    *,
    release_id: str,
    name: str,
    instructions: str = "",
    match: dict[str, Any] | None = None,
    part_size: int = 50,
    review: bool = True,
    via: str = "ui",
    parts: int = 0,
    assignees: list[str] | None = None,
    reviewer: str = "",
) -> LabelSet:
    """A set of the release's images that match the version screen's filters (all of them without). ``parts``: split
    into that many parts instead (as even as can be; 1: all of it to one person), whatever the images come to.

    ``assignees``: people the parts are given to in turn (one: all of them); ``reviewer``: who checks every part.
    None: that is decided on the board.

    ``match`` also takes ``edited`` (only the images the work in progress changed) and ``suspect`` (an
    evaluation: the images it got wrong, the most mistakes first — a set to check labels that are likely wrong).
    """
    release = catalog.get_release(db, release_id)
    _, why = drafts.edit_place(db, release)
    if why:
        raise ServiceError(409, why.replace("라벨은", "라벨링 묶음은").replace("고칩니다", "만듭니다"))
    name = name.strip()
    if not name:
        raise ServiceError(400, "이름을 적으세요.")
    given = [who for who in assignees or [] if who]
    for who in [*given, *([reviewer] if reviewer else [])]:
        if db.get(User, who) is None:
            raise ServiceError(400, "그런 사용자가 없습니다.")
    if part_size < 1:
        raise ServiceError(400, "일감 하나의 이미지 수는 1장 이상입니다.")
    item_ids = list(db.scalars(_chosen(db, release, match or {}).limit(MAX_ITEMS + 1)))
    if not item_ids:
        raise ServiceError(400, "고른 조건에 맞는 이미지가 없습니다.")
    if len(item_ids) > MAX_ITEMS:
        raise ServiceError(400, f"라벨링 묶음 하나에는 이미지 {MAX_ITEMS:,}장까지 담을 수 있습니다. 조건을 좁혀 주세요.")
    if parts > 0:
        part_size = -(-len(item_ids) // parts)  # ceil: no more parts than asked for
    part_size = min(part_size, len(item_ids))  # no bound but the set's own size: all of it to one person is one part
    dataset = db.get(Dataset, release.dataset_id)
    found = LabelSet(
        project_id=dataset.project_id,
        dataset_id=dataset.id,
        release_id=release.id,
        name=name[:128],
        instructions=instructions.strip(),
        part_size=part_size,
        review=review,
        created_by=user.id,
    )
    db.add(found)
    db.flush()
    rows = [
        {"set_id": found.id, "item_id": item_id, "part": n // part_size, "position": n, "state": "todo", "note": ""}
        for n, item_id in enumerate(item_ids)
    ]
    for start in range(0, len(rows), 5000):
        db.execute(insert(LabelSetItem), rows[start : start + 5000])
    parts = (len(item_ids) + part_size - 1) // part_size
    to = [given[n % len(given)] if given else None for n in range(parts)]
    checks = (reviewer or None) if review else None
    db.execute(
        insert(LabelSetPart),
        [{"set_id": found.id, "part": n, "assignee": to[n], "reviewer": checks} for n in range(parts)],
    )
    services.audit(db, user.id, via, "label_set.create", found.id, name=found.name, items=len(item_ids), parts=parts)
    db.flush()
    return found


def _counts(db: Session, set_id: str) -> dict[int, Counter]:
    rows = db.execute(
        select(LabelSetItem.part, LabelSetItem.state, func.count())
        .where(LabelSetItem.set_id == set_id)
        .group_by(LabelSetItem.part, LabelSetItem.state)
    ).all()
    out: dict[int, Counter] = {}
    for part, state, n in rows:
        out.setdefault(part, Counter())[state] += n
    return out


def column_of(counts: Counter, review: bool, assignee: str | None) -> str:
    size = sum(counts.values())
    todo, rejected, labelled, approved = (counts[s] for s in ("todo", "rejected", "labelled", "approved"))
    if review and approved == size:
        return "done"
    if not review and todo == 0 and rejected == 0:
        return "done"
    if review and todo == 0 and rejected == 0 and labelled > 0:
        return "review"
    if assignee or labelled + approved + rejected > 0:
        return "labeling"
    return "unassigned"


def _names(db: Session, ids: set[str]) -> dict[str, str]:
    ids.discard("")
    if not ids:
        return {}
    return dict(db.execute(select(User.id, User.username).where(User.id.in_(ids))).all())


def _open_release(db: Session, found: LabelSet) -> Release | None:
    """Where the set's images are labelled: the dataset's work in progress, else its newest version."""
    return drafts.draft_of(db, found.dataset_id) or drafts.latest_ready(db, found.dataset_id)


def _first(db: Session, set_id: str, part: int, states: tuple[str, ...]) -> int | None:
    """Index (within the part) of its first image in one of ``states``."""
    position = db.scalar(
        select(func.min(LabelSetItem.position)).where(
            LabelSetItem.set_id == set_id, LabelSetItem.part == part, LabelSetItem.state.in_(states)
        )
    )
    first = db.scalar(
        select(func.min(LabelSetItem.position)).where(LabelSetItem.set_id == set_id, LabelSetItem.part == part)
    )
    return None if position is None or first is None else position - first


def set_summary(db: Session, found: LabelSet, user: User, counts: dict[int, Counter] | None = None) -> dict[str, Any]:
    counts = _counts(db, found.id) if counts is None else counts
    total = Counter()
    for c in counts.values():
        total.update(c)
    parts = db.scalars(select(LabelSetPart).where(LabelSetPart.set_id == found.id)).all()
    columns = Counter(column_of(counts.get(p.part, Counter()), found.review, p.assignee) for p in parts)
    dataset = db.get(Dataset, found.dataset_id)
    release = db.get(Release, found.release_id)
    return {
        "id": found.id,
        "name": found.name,
        "project_id": found.project_id,
        "dataset": {"id": dataset.id, "name": dataset.name} if dataset else None,
        "release": {"id": release.id, "version": release.version} if release else None,
        "review": found.review,
        "part_size": found.part_size,
        "items": sum(total.values()),
        "states": {s: total[s] for s in STATES},
        "parts": len(parts),
        "columns": {c: columns[c] for c in COLUMNS},
        "mine": sum(1 for p in parts if user.id in (p.assignee, p.reviewer)),
        "created_by": _names(db, {found.created_by or ""}).get(found.created_by or ""),
        "created_at": iso(found.created_at),
        "autolabel": _autolabel_status(db, found),
    }


def _autolabel_status(db: Session, found: LabelSet) -> dict[str, Any] | None:
    from . import autolabel

    return autolabel.status(db, found)


def _without_labels(db: Session, found: LabelSet) -> int:
    from . import autolabel

    return autolabel.unlabelled(db, found)


def live_sets() -> Any:
    """The sets of datasets that are there: one in the trash takes its sets out of sight (they come back with it)."""
    alive = exists().where(Release.dataset_id == LabelSet.dataset_id, Release.deleted_at.is_(None))
    return select(LabelSet).where(alive).order_by(LabelSet.created_at.desc())


def list_sets(db: Session, user: User, project_id: str = "") -> list[dict[str, Any]]:
    query = live_sets()
    if project_id:
        query = query.where(LabelSet.project_id == project_id)
    return [set_summary(db, s, user) for s in db.scalars(query)]


def people(db: Session) -> list[dict[str, str]]:
    """Whoever a part can be given to."""
    rows = db.execute(select(User.id, User.username).where(User.disabled_at.is_(None)).order_by(User.username))
    return [{"id": i, "name": n} for i, n in rows]


def set_view(db: Session, user: User, set_id: str) -> dict[str, Any]:
    """A set with its parts on the board and the people who can be given one."""
    found = get_set(db, set_id)
    counts = _counts(db, found.id)
    parts = db.scalars(select(LabelSetPart).where(LabelSetPart.set_id == found.id).order_by(LabelSetPart.part)).all()
    names = _names(db, {p.assignee or "" for p in parts} | {p.reviewer or "" for p in parts})
    opened = _open_release(db, found)
    out = []
    for p in parts:
        c = counts.get(p.part, Counter())
        out.append(
            {
                "part": p.part,
                "size": sum(c.values()),
                "states": {s: c[s] for s in STATES},
                "assignee": {"id": p.assignee, "name": names.get(p.assignee, "")} if p.assignee else None,
                "reviewer": {"id": p.reviewer, "name": names.get(p.reviewer, "")} if p.reviewer else None,
                "column": column_of(c, found.review, p.assignee),
                # where to open it: the first image to label (or sent back), the first to review
                "next_label": _first(db, found.id, p.part, ("todo", "rejected")),
                "next_review": _first(db, found.id, p.part, ("labelled",)) if found.review else None,
            }
        )
    return {
        **set_summary(db, found, user, counts),
        "instructions": found.instructions,
        "open_release_id": opened.id if opened else None,
        "unlabelled": _without_labels(db, found),  # what 오토라벨 can run over
        "people": people(db),
        "part_list": out,
        "me": user.id,
    }


def assign(
    db: Session, user: User, set_id: str, part: int, *, assignee: str | None = None, reviewer: str | None = None
) -> dict[str, Any]:
    """Give a part to someone to label and/or review (``""`` takes it back)."""
    found = get_set(db, set_id)
    row = db.get(LabelSetPart, (found.id, part))
    if row is None:
        raise ServiceError(404, "그런 일감이 없습니다.")
    for value in (assignee, reviewer):
        if value and db.get(User, value) is None:
            raise ServiceError(400, "그런 사용자가 없습니다.")
    if assignee is not None:
        row.assignee = assignee or None
    if reviewer is not None:
        row.reviewer = reviewer or None
    services.audit(db, user.id, "ui", "label_set.assign", found.id, part=part, assignee=row.assignee, reviewer=row.reviewer)
    db.flush()
    return {"part": part, "assignee": row.assignee, "reviewer": row.reviewer}


def _member(db: Session, set_id: str, item_id: int) -> LabelSetItem:
    row = db.get(LabelSetItem, (set_id, item_id))
    if row is None:
        raise ServiceError(404, "이 라벨링 묶음에 없는 이미지입니다.")
    return row


def mark_labelled(db: Session, user: User, set_id: str, item_id: int) -> dict[str, Any]:
    """The image is labelled (saved, or looked at and left as it is). A reviewer's approval is not undone by
    their own save; anyone else's change sends it back to review."""
    found = get_set(db, set_id)
    row = _member(db, found.id, item_id)
    if not (row.state == "approved" and row.reviewed_by == user.id):
        row.state = "labelled" if found.review else "approved"  # a note it was sent back with stays for the reviewer
    row.labelled_by, row.labelled_at = user.id, utcnow()
    db.flush()
    return {"item_id": item_id, "state": row.state}


def review_item(db: Session, user: User, set_id: str, item_id: int, approve: bool, note: str = "") -> dict[str, Any]:
    found = get_set(db, set_id)
    if not found.review:
        raise ServiceError(400, "이 라벨링 묶음에는 확인 단계가 없습니다.")
    row = _member(db, found.id, item_id)
    if row.state == "todo":
        raise ServiceError(409, "아직 라벨링하지 않은 이미지입니다.")
    if not approve and not note.strip():
        raise ServiceError(400, "돌려보내는 이유를 적어 주세요.")
    row.state = "approved" if approve else "rejected"
    row.note = "" if approve else note.strip()[:1000]
    row.reviewed_by, row.reviewed_at = user.id, utcnow()
    services.audit(db, user.id, "ui", "label_set.review", found.id, item=item_id, approve=approve)
    db.flush()
    return {"item_id": item_id, "state": row.state, "note": row.note}


def unapproved(db: Session, draft: Release) -> dict[str, Any]:
    """The images whose labels a work in progress changed and whose labeling set has them still waiting for the 확인
    step (``labelled``) or sent back (``rejected``): what a version made of it now takes in without anyone's approval.
    ``images``: how many different ones; ``sets``: of which sets."""
    rows = db.execute(
        select(LabelSet.id, LabelSet.name, LabelSetItem.state, func.count())
        .join(LabelSetItem, LabelSetItem.set_id == LabelSet.id)
        .where(*_waiting(draft))
        .group_by(LabelSet.id, LabelSet.name, LabelSetItem.state)
        .order_by(LabelSet.created_at)
    ).all()
    sets: dict[str, dict[str, Any]] = {}
    for set_id, name, state, count in rows:
        sets.setdefault(set_id, {"id": set_id, "name": name, "labelled": 0, "rejected": 0})[state] = count
    images = 0
    if sets:
        different = select(func.count(func.distinct(LabelSetItem.item_id)))
        images = db.scalar(different.join(LabelSet, LabelSet.id == LabelSetItem.set_id).where(*_waiting(draft))) or 0
    return {
        "images": images,
        "labelled": sum(s["labelled"] for s in sets.values()),
        "rejected": sum(s["rejected"] for s in sets.values()),
        "sets": list(sets.values()),
    }


def _waiting(draft: Release) -> list[Any]:
    return [
        LabelSet.dataset_id == draft.dataset_id,
        LabelSet.review,
        LabelSetItem.state.in_(("labelled", "rejected")),
        LabelSetItem.item_id.in_(drafts.edited_items(draft)),
    ]


def approvers(db: Session, draft: Release) -> set[str]:
    """Who approved images of the work in progress in a labeling set's 확인 step."""
    rows = select(func.distinct(LabelSetItem.reviewed_by)).join(LabelSet, LabelSet.id == LabelSetItem.set_id)
    return set(
        db.scalars(
            rows.where(
                LabelSet.dataset_id == draft.dataset_id,
                LabelSet.review,
                LabelSetItem.state == "approved",
                LabelSetItem.reviewed_by.is_not(None),
                LabelSetItem.item_id.in_(drafts.edited_items(draft)),
            )
        )
    )


def item_states(db: Session, set_id: str, item_ids: list[int]) -> dict[int, dict[str, Any]]:
    """For the image grid and view: each image's state in the set and the note it was sent back with."""
    if not item_ids:
        return {}
    rows = db.scalars(select(LabelSetItem).where(LabelSetItem.set_id == set_id, LabelSetItem.item_id.in_(item_ids)))
    return {r.item_id: {"state": r.state, "note": r.note, "part": r.part} for r in rows}


def remove_set(db: Session, user: User, set_id: str) -> dict[str, Any]:
    """Drop the set. The labels saved through it stay (in the work in progress or the versions made since)."""
    found = get_set(db, set_id)
    if user.role != "admin" and user.id != found.created_by:
        raise ServiceError(403, "만든 사람이나 관리자만 지울 수 있습니다.")
    db.execute(delete(LabelSetItem).where(LabelSetItem.set_id == found.id))
    db.execute(delete(LabelSetPart).where(LabelSetPart.set_id == found.id))
    db.delete(found)
    services.audit(db, user.id, "ui", "label_set.delete", set_id, name=found.name)
    db.flush()
    return {"ok": True}
