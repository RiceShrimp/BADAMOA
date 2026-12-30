"""How an imported version came in, kept with it: label states and splits, images whose folder had no label file (what
those are was decided by a rule, not by a person), and every file that could not be read.

The counts are the version's own (``stats``); what the node told is ``stats["came_in"]`` (small whatever the folder's
size); the files are a row each (``ImportNote``), a page or a CSV at a time.

``turn``: "배경이 아니라 라벨할 이미지예요". A version does not change once it is used, so this happens in the version itself
only while nothing uses it (no training, evaluation, export, copy, labeling set, pipeline, nor a version or work in
progress made from it); after that it goes into the dataset's work in progress like any other fix, and the version stays
as it is."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from sqlalchemy import String, bindparam, cast, delete, func, insert, or_, select, update
from sqlalchemy.orm import Session, aliased

from badamoa.core import import_notes

from . import catalog, drafts, services
from .catalog_models import ImportNote, LabelRevision, LabelSet, LabelSetItem, LabelSpace, Release, ReleaseItem
from .db import iso, utcnow, write_lock
from .models import Job, Node, NodeRelease, User
from .module_models import ModuleRun
from .services import ServiceError
from .train_models import PipelineRun

EXAMPLES = 5  # files of each kind kept with the version (all of them are in ``ImportNote``)
COLUMNS = ["kind", "file", "detail"]
PAGE = 500
STEP = 2000


# ---- while it comes in ----------------------------------------------------------------------


def keep(db: Session, release: Release, notes: list[list[str]]) -> None:
    rows = [
        {"release_id": release.id, "kind": n[0], "file": str(n[1])[:1024], "detail": str(n[2] if len(n) > 2 else "")[:400]}
        for n in notes
        if len(n) > 1 and n[0] in import_notes.KINDS
    ]
    if rows:
        db.execute(insert(ImportNote), rows)


def take(db: Session, node: Node, job_id: str, notes: list[list[str]]) -> dict[str, int]:
    job = catalog._import_job(db, node, job_id)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is None:
        raise ServiceError(409, "가져오기를 먼저 시작해야 합니다 (begin).")
    keep(db, release, notes)
    return {"taken": len(notes)}


def again(db: Session, release: Release, progress: dict[str, Any], told: dict[str, Any] | None) -> None:
    """A paused import goes on: its node looks through the whole folder again, and tells of it all again."""
    gone = delete(ImportNote).where(ImportNote.release_id == release.id)
    db.execute(gone if told is not None else gone.where(ImportNote.kind == "broken"))
    progress["skipped"] = 0
    if told is not None:
        progress["told"] = told


def assumed(db: Session, before: dict[int, ReleaseItem], waiting: dict[int, Any]) -> list[int]:
    """Images the version before has as background only because no label file, or none that could be read, was there:
    that is nobody's word, and is not carried on to a new version."""
    empty = {i: row for i, row in before.items() if row.state == "background"}
    out = [i for i, row in empty.items() if row.no_label]
    doubtful = [i for i, row in empty.items() if not row.no_label and waiting[i].label_file == "unread"]
    if doubtful:
        by_import = select(LabelRevision.item_id).where(
            LabelRevision.id.in_([empty[i].revision_id for i in doubtful]),
            LabelRevision.created_by.is_(None),
            or_(LabelRevision.source.startswith("import:"), LabelRevision.source.startswith("classes:")),
        )
        out += db.scalars(by_import)
    return out


def note_carried(progress: dict[str, Any], waiting: dict[int, Any], labels: dict[int, LabelRevision]) -> None:
    said = dict(progress.get("carried") or {})
    for i, revision in labels.items():
        for key, counts in (
            ("carried", True),
            ("carried_background", revision.state == "background"),
            ("carried_unread", waiting[i].label_file == "unread"),
        ):
            if counts:
                said[key] = said.get(key, 0) + 1
    progress["carried"] = said


def told(
    db: Session, release: Release, progress: dict[str, Any], stats: dict[str, Any], agent: str, video: bool
) -> dict[str, Any]:
    """What to keep of it once every image is in: counts, and the first files of each kind."""
    said = {**(progress.get("told") or {}), **(progress.get("carried") or {})}
    broken = int(progress.get("skipped") or 0)
    if broken:
        said["broken"] = broken
    twice = int(progress.get("total") or 0) - broken - stats["items"]
    if twice > 0 and not video:  # the same picture under two names is one image
        said["twice"] = twice
    if progress.get("told") is None and not video:  # a node before this: it may have met any of it
        said["not_told"] = agent
    files = 0
    examples: dict[str, list[list[str]]] = {}
    counts = select(ImportNote.kind, func.count()).where(ImportNote.release_id == release.id).group_by(ImportNote.kind)
    for kind, count in db.execute(counts).all():
        files += count
        first = select(ImportNote.file, ImportNote.detail).where(
            ImportNote.release_id == release.id, ImportNote.kind == kind
        )
        examples[kind] = [list(row) for row in db.execute(first.order_by(ImportNote.id).limit(EXAMPLES))]
    return {**said, **({"files": files, "examples": examples} if files else {})}


# ---- afterwards -------------------------------------------------------------------------------


def answer(release: Release) -> dict[str, Any]:
    """The same in every answer (the import's job, its list, the API, MCP, a pipeline's step): counts as they are now
    and what a person should know, a line each with the first files."""
    stats = release.stats or {}
    said = stats.get("came_in") or {}
    lines = import_notes.lines(said)
    examples = dict(said.get("examples") or {})
    for line in lines:
        if files := examples.pop(line["kind"], None):
            line["files"] = files
    return {
        "items": stats.get("items") or 0,
        "states": stats.get("states") or {},
        "splits": {split or "none": s["items"] for split, s in (stats.get("splits") or {}).items()},
        "no_label": stats.get("no_label") or {},  # images without a label file, by what they are now
        "lines": lines,
        "files": said.get("files") or 0,  # how many files are listed (``rows``)
        **({"turned": said["turned"]} if said.get("turned") else {}),
    }


def in_words(release: Release) -> str:
    """One line of it, for a pipeline's step."""
    said = answer(release)
    states, empty = said["states"], said["no_label"].get("background", 0)
    parts = [f"라벨 있음 {states.get('labelled', 0):,}"]
    parts.append(f"배경 {states.get('background', 0):,}" + (f"(라벨 파일 없음 {empty:,})" if empty else ""))
    parts += [f"아직 안 함 {states['unlabelled']:,}"] if states.get("unlabelled") else []
    parts += [f"알릴 것 {len(said['lines']):,}가지"] if said["lines"] else []
    return " · ".join(parts)


def _of(release: Release, kind: str) -> Any:
    query = select(ImportNote).where(ImportNote.release_id == release.id)
    return query.where(ImportNote.kind == kind) if kind else query


def listed(db: Session, release: Release, kind: str, offset: int, limit: int) -> dict[str, Any]:
    if kind and kind not in import_notes.KINDS:
        raise ServiceError(400, f"kind는 {', '.join(import_notes.KINDS)} 중 하나입니다.")
    query = _of(release, kind)
    page = db.scalars(query.order_by(ImportNote.id).offset(max(0, offset)).limit(max(1, min(limit, PAGE))))
    return {
        "total": db.scalar(select(func.count()).select_from(query.subquery())) or 0,
        "files": [{"kind": n.kind, "file": n.file, "detail": n.detail} for n in page],
    }


def rows(db: Session, release: Release, kind: str) -> Iterator[dict[str, str]]:
    for note in db.scalars(_of(release, kind).order_by(ImportNote.id).execution_options(yield_per=1000)):
        yield {"kind": import_notes.KINDS.get(note.kind, note.kind), "file": note.file, "detail": note.detail}


# ---- 라벨 파일이 없던 이미지: background or to be labelled ----------------------------------------


def users(db: Session, release: Release) -> list[str]:
    """What rests on the version as it is, e.g. ["학습 2개"]: with any of it, the version does not change."""
    rid = release.id
    count = func.count()
    asked = [
        ("모듈 실행", select(count).select_from(ModuleRun).where(ModuleRun.release_id == rid)),
        ("파이프라인 실행", select(count).select_from(PipelineRun).where(
            or_(PipelineRun.release_id == rid, cast(PipelineRun.steps, String).contains(rid)))),
        ("라벨링 묶음", select(count).select_from(LabelSet).where(LabelSet.release_id == rid)),
        ("내려받기", select(count).select_from(Job).where(
            Job.type == "data.export", cast(Job.params, String).contains(rid))),
        ("서버에 보낸 사본", select(count).select_from(NodeRelease).where(NodeRelease.release_id == rid)),
        ("이 버전에서 만든 버전", select(count).select_from(Release).where(
            Release.id != rid, Release.status != "draft",
            or_(Release.base_release_id == rid, cast(Release.recipe, String).contains(rid)))),
        ("작업 중", select(count).select_from(Release).where(Release.base_release_id == rid, Release.status == "draft")),
    ]  # fmt: skip
    found = [(what, db.scalar(query) or 0) for what, query in asked]
    out = catalog.release_users(db, rid) + [f"{what} {n}개" for what, n in found if n]
    return out + (["재료를 고르는 규칙"] if release.recipe else [])


def place(db: Session, release: Release) -> dict[str, Any]:
    """Where changing what these images are goes: "here", "draft" or "" (``why`` not)."""
    if release.status != "ready" or release.deleted_at is not None:
        return {"where": "", "why": "등록이 끝난 버전에서만 바꿀 수 있습니다.", "users": []}
    used = users(db, release)
    if not used:
        return {"where": "here", "why": "", "users": []}
    _, why = drafts.edit_place(db, release)
    return {"where": "" if why else "draft", "why": why, "users": used}


def _in_draft(db: Session, release: Release) -> int:
    """How many of them the work in progress made from this version has as images to label."""
    draft = drafts.fixing(db, release)
    if draft is None or draft.id == release.id:
        return 0
    mine = aliased(ReleaseItem)
    query = select(func.count()).select_from(ReleaseItem).join(mine, mine.item_id == ReleaseItem.item_id)
    wanted = [ReleaseItem.release_id == release.id, ReleaseItem.no_label, ReleaseItem.state == "background"]
    return db.scalar(query.where(*wanted, mine.release_id == draft.id, mine.state == "unlabelled")) or 0


def view(db: Session, release: Release) -> dict[str, Any]:
    said = answer(release)
    if said["no_label"]:
        said["place"] = place(db, release)
        if said["place"]["where"] == "draft":
            said["place"] |= {"turned": _in_draft(db, release)}
            draft = drafts.draft_of(db, release.dataset_id)
            said["place"] |= {"draft_id": draft.id} if draft is not None else {}
    return {**said, "imported": bool((release.stats or {}).get("came_in") is not None)}


def _revisions(
    db: Session, user: User, space: LabelSpace, held: list[tuple[int, int]], state: str
) -> dict[int, tuple[int, str, int]]:
    """A label record without labels in ``state`` for each image (image, its record now), its places to hide kept: one
    there is, or a new one. Some thousands at a time, so that others get to write in between; a record no version
    points at is only that image's history."""
    looked = [int(c["id"]) for c in space.classes] if state == "background" else []
    rev, out, source = LabelRevision, {}, f"human:{user.username}"[:255]
    for start in range(0, len(held), STEP):
        page = dict(held[start : start + STEP])
        write_lock(db)
        old = {r.item_id: r for r in db.execute(
            select(rev.id, rev.item_id, rev.hidden, rev.origin).where(rev.id.in_(list(page.values()))))}  # fmt: skip
        digests = {i: catalog._digest(space.id, state, [], old[i].hidden or []) for i in page if i in old}
        last: dict[int, int] = {}
        for item_id, number, digest, rid in db.execute(
            select(rev.item_id, rev.rev, rev.digest, rev.id).where(rev.item_id.in_(list(page))).order_by(rev.id.desc())
        ):
            last[item_id] = max(last.get(item_id, 0), number)
            if digest == digests.get(item_id):
                out[item_id] = (rid, state, 0)  # (the oldest that says so: whose it was stays)
        fresh = [
            {
                "item_id": i, "rev": last.get(i, 0) + 1, "label_space_id": space.id, "source": source,
                "origin": old[i].origin or "", "state": state, "box_count": 0, "boxes": [], "hidden": old[i].hidden or [],
                "hidden_count": len(old[i].hidden or []), "labelled_class_ids": looked, "digest": digest,
                "parent_id": old[i].id, "created_by": user.id,
            }
            for i, digest in digests.items() if i not in out
        ]  # fmt: skip
        if fresh:
            db.execute(insert(rev), fresh)
            made = select(rev.item_id, rev.rev, rev.id).where(rev.item_id.in_([r["item_id"] for r in fresh]))
            numbers = {(r["item_id"], r["rev"]) for r in fresh}
            out.update({i: (rid, state, 0) for i, number, rid in db.execute(made) if (i, number) in numbers})
        db.commit()
        if start + STEP < len(held):
            time.sleep(0.02)  # whoever waits for the database gets it
    return out


def turn(db: Session, user: User, release_id: str, to: str = "unlabelled", via: str = "ui") -> dict[str, Any]:
    """The images whose folder had no label file are to be labelled (``to`` "unlabelled"), or background after all.
    Returns where that went (``where``: "here" or "draft"), the version or work in progress and how many images."""
    if to not in ("unlabelled", "background"):
        raise ServiceError(400, "to는 unlabelled(라벨할 이미지) 또는 background(배경)입니다.")
    release = catalog.get_release(db, release_id)
    was = "background" if to == "unlabelled" else "unlabelled"
    where = place(db, release)
    if not where["where"]:
        raise ServiceError(409, where["why"])
    space = db.get(LabelSpace, release.label_space_id)
    if to == "background" and not space.classes:
        raise ServiceError(400, "이 데이터셋에는 클래스가 없어 배경으로 정할 수 없습니다. 클래스를 먼저 더하세요.")
    mine = select(ReleaseItem.item_id, ReleaseItem.revision_id).where(
        ReleaseItem.release_id == release.id, ReleaseItem.no_label
    )
    if where["where"] == "draft":
        return _turn_in_draft(db, user, release, space, mine, to, via)

    held = [tuple(row) for row in db.execute(mine.where(ReleaseItem.state == was))]
    if not held:
        raise ServiceError(400, "바꿀 이미지가 없습니다.")
    labels = _revisions(db, user, space, held, to)
    write_lock(db)  # from here no training or work in progress can begin on it in between
    db.refresh(release)
    if release.deleted_at is not None or users(db, release):
        raise ServiceError(409, "그 사이에 이 버전을 쓰기 시작했습니다. 다시 눌러 주세요.")
    table = ReleaseItem.__table__
    change = (
        update(table)
        .where(table.c.release_id == release.id, table.c.item_id == bindparam("at"))
        .values(revision_id=bindparam("revision"), state=to, box_count=0)
    )
    changed = [{"at": i, "revision": revision} for i, (revision, _, _) in labels.items()]
    for start in range(0, len(changed), 5000):
        db.connection().execute(change, changed[start : start + 5000])
    db.expire_all()
    stats = release.stats or {}
    said = {k: v for k, v in (stats.get("came_in") or {}).items() if k != "turned"}
    if to == "unlabelled":
        said["turned"] = {"images": len(changed), "by": user.username, "at": iso(utcnow())}
    kept = {k: stats[k] for k in ("video", "hidden_list", "info_list") if k in stats}
    release.stats = {**catalog.compute_stats(db, release), **kept, "came_in": said}
    release.digest, release.charts = "", {}
    catalog._partial.pop(release.id, None)
    catalog.stamp_digest(db, release)
    services.audit(db, user.id, via, "release.no_label", release.id, to=to, images=len(changed), where="here")
    db.flush()
    return {"where": "here", "release_id": release.id, "images": len(changed), "to": to}


def _turn_in_draft(
    db: Session, user: User, release: Release, space: LabelSpace, mine: Any, to: str, via: str
) -> dict[str, Any]:
    """In the work in progress made from the version: its images nobody changed or looked at there since."""
    draft, _ = drafts.edit_place(db, release)
    base = {i: r for i, r in db.execute(mine.where(ReleaseItem.state == "background"))}
    now: dict[int, tuple[int, str]] = {}
    if draft is not None:
        there = select(ReleaseItem.item_id, ReleaseItem.revision_id, ReleaseItem.state)
        now = {i: (r, s) for i, r, s in db.execute(there.where(ReleaseItem.release_id == draft.id)) if i in base}
    if to == "background":
        back = {i: (base[i], "background", 0) for i, (_, state) in now.items() if state == "unlabelled"}
        if not back:
            raise ServiceError(400, "바꿀 이미지가 없습니다.")
        labels = back
    else:
        looked = select(LabelSetItem.item_id).join(LabelSet, LabelSet.id == LabelSetItem.set_id)
        done = set(db.scalars(looked.where(
            LabelSet.dataset_id == release.dataset_id, LabelSetItem.state.in_(("labelled", "approved")))))  # fmt: skip
        held = [(i, r) for i, r in base.items() if i not in done and (draft is None or now.get(i, (None,))[0] == r)]
        if not held:
            raise ServiceError(400, "바꿀 이미지가 없습니다. 작업 중에서 이미 모두 정했습니다.")
        labels = _revisions(db, user, space, held, to)
        write_lock(db)
        draft, why = drafts.edit_place(db, release)
        if why:
            raise ServiceError(409, why)
        if draft is None:
            draft = drafts._new_draft(db, user, release)
        else:  # not one somebody labelled just now
            still = select(ReleaseItem.item_id).where(ReleaseItem.release_id == draft.id, ReleaseItem.state == "background")
            kept = set(db.scalars(still))
            labels = {i: row for i, row in labels.items() if i in kept}
    drafts.put(db, draft, labels)
    services.audit(db, user.id, via, "release.no_label", draft.id, to=to, images=len(labels), where="draft")
    db.flush()
    return {"where": "draft", "release_id": draft.id, "images": len(labels), "to": to}
