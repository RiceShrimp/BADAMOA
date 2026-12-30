"""What becomes of an installed labeler's run: into the work in progress (where 검수 goes on with it), back out again, or
thrown away.

- ``put``: into the dataset's work in progress, with the classes it lacks, in the background: 100,000 images take a
  while, and the screen shows how far it is.
- ``undo``: every image back to the labels it had, for as long as the work in progress is no version. One changed since
  keeps the change.
- ``drop``: the result is not used. The run stays in the records and can be taken back.
- ``delete``: the record goes for good, with all it found. Labels that came of it and are in a version stay.

None of these asks the labeler: they work when it is switched off or taken out."""

from __future__ import annotations

import logging
import threading
from typing import Any

from sqlalchemy import and_, func, select, update
from sqlalchemy import delete as sql_delete
from sqlalchemy.orm import Session

from . import catalog, drafts, findings, fit, modules, services
from .catalog_models import Dataset, Item, LabelRevision, LabelSpace, Release, ReleaseItem, RevisionClass
from .config import HubSettings
from .db import Database, iso, utcnow, write_lock
from .models import Job, User
from .module_models import ModuleRun, ModuleRunItem, RunVerdict
from .services import ServiceError

log = logging.getLogger("badamoa.hub.modules")

SAMPLES = 5  # images shown of each kind before a result goes anywhere
_putting: dict[str, dict[str, Any]] = {}  # run → how far, or how it ended
_lock = threading.Lock()


def run_of(db: Session, run_id: str) -> ModuleRun:
    run = db.get(ModuleRun, run_id)
    if run is None:
        raise ServiceError(404, "오토라벨 기록을 찾을 수 없습니다.")
    return run


def _done(db: Session, run_id: str) -> ModuleRun:
    run = run_of(db, run_id)
    job = db.get(Job, run.job_id) if run.job_id else None
    if job is None or job.status != "succeeded":
        raise ServiceError(409, "끝까지 돈 오토라벨만 쓸 수 있습니다.")
    return run


def only_checked(run: ModuleRun) -> bool:
    """점검만: it changes no label; only what a person decided in the run itself (as was done before 검수) can go in."""
    return ((run.request or {}).get("compare") or {}).get("mode") == "check"


def _decided(db: Session, run: ModuleRun) -> int:
    """The images a person decided about in the run itself."""
    mine = (ModuleRunItem.run_id == run.id, ModuleRunItem.decided_at.is_not(None))
    return db.scalar(select(func.count()).select_from(ModuleRunItem).where(*mine)) or 0


# ---- what the run's page shows ------------------------------------------------------------------------------------


def state(db: Session, run: ModuleRun) -> dict[str, Any]:
    """Where a finished run stands: put into the work in progress there is now (``in_draft``: when, by whom, how many
    images), being put there (``putting``), thrown away, or none of it; the version 검수 opens it on, the classes the
    dataset lacks (added on the way in) and why it cannot go in; ``newer``: the dataset has other labels than those it
    ran on (images labelled anew since are left alone)."""
    release = db.get(Release, run.release_id)
    draft = drafts.draft_of(db, run.dataset_id)
    entry = findings.draft_entry(run, draft.id if draft else None)
    here = draft or drafts.latest_ready(db, run.dataset_id)
    told = _putting.get(run.id)
    out: dict[str, Any] = {
        "in_draft": entry,
        # broken off half-way (the Hub was stopped): how many images hold its labels all the same
        "partial": 0 if entry or (told and not told["error"]) else _half_in(db, run, draft),
        "putting": {k: told[k] for k in ("done", "total", "error")} if told else None,
        "dropped_at": iso(run.dropped_at) if run.dropped_at else None,
        "only_checked": only_checked(run),
        "decided": _decided(db, run),
        "newer": here is not None and run.release_id not in (here.id, here.base_release_id if here is draft else None),
        "review": here.id if here is not None else None,  # where its findings are looked at
        "missing_classes": [],
        "classes": _class_count(db, here),  # 0: the run's labels become the dataset's first classes
        "blocked": "",
        "versions": _versions(db, run),
    }
    job = db.get(Job, run.job_id) if run.job_id else None
    if job is None or job.status != "succeeded":
        return out
    if release is None and here is None:
        out["blocked"] = "이 실행의 데이터셋이 지워졌습니다."
    elif entry is None and (out["decided"] or not only_checked(run)):
        why = modules._blocked(db, run, newest=True)
        out["missing_classes"] = (why.get("missing") or {}).get("classes") or []
        out["blocked"] = "" if out["missing_classes"] else why["draft"]
    return out


def _class_count(db: Session, release: Release | None) -> int:
    space = db.get(LabelSpace, release.label_space_id) if release is not None else None
    return len(space.classes) if space is not None else 0


def _half_in(db: Session, run: ModuleRun, draft: Release | None) -> int:
    if draft is None:
        return 0
    here = and_(ReleaseItem.item_id == ModuleRunItem.item_id, ReleaseItem.release_id == draft.id)
    count = select(func.count()).select_from(ModuleRunItem).join(ReleaseItem, here)
    return db.scalar(count.where(ModuleRunItem.run_id == run.id, ModuleRunItem.applied_id == ReleaseItem.revision_id)) or 0


def _versions(db: Session, run: ModuleRun) -> list[dict[str, Any]]:
    """The versions its labels are in: made of the work in progress it was put into, or straight of the run."""
    out: dict[str, dict[str, Any]] = {}
    for entry in run.applied or []:
        release = None if entry.get("undone") else db.get(Release, str(entry.get("release") or ""))
        if release is not None and release.status == "ready" and release.deleted_at is None:
            out[release.id] = {"release": release.id, "version": release.version, "images": entry.get("images") or 0}
    return list(out.values())


def samples(db: Session, settings: HubSettings, run_id: str) -> dict[str, Any]:
    """A handful of pictures that show whether the run did what was meant: those it found the most on, and those it
    was least sure of (or found the most wrong with), none twice."""
    run = run_of(db, run_id)
    mine = (ModuleRunItem.run_id == run.id, ModuleRunItem.done)
    most = db.scalars(
        select(ModuleRunItem.item_id).where(*mine, ModuleRunItem.labels > 0)
        .order_by(ModuleRunItem.labels.desc(), ModuleRunItem.item_id).limit(SAMPLES)
    ).all()  # fmt: skip
    doubt = ModuleRunItem.unsure + ModuleRunItem.found
    least = db.scalars(
        select(ModuleRunItem.item_id).where(*mine, doubt > 0, ModuleRunItem.item_id.not_in(most))
        .order_by(doubt.desc(), ModuleRunItem.item_id).limit(SAMPLES)
    ).all()  # fmt: skip
    rows = db.execute(
        select(ModuleRunItem, Item)
        .join(Item, Item.id == ModuleRunItem.item_id)
        .where(ModuleRunItem.run_id == run.id, ModuleRunItem.item_id.in_([*most, *least]))
    )
    shown = {
        item.id: {
            **modules._picture(settings, item),
            "row": {"id": str(item.id), **(member.row or {})},
            "findings": member.findings or [],
            "decision": member.decision,
        }
        for member, item in rows
    }
    return {"most": [shown[i] for i in most], "doubt": [shown[i] for i in least]}


# ---- into the work in progress -------------------------------------------------------------------------------------


def put(database: Database, user_id: str, run_id: str, via: str = "ui", wait: bool = False) -> dict[str, Any]:
    """Put a run into its dataset's work in progress. ``wait``: until it is in (an agent's call); else it goes on in the
    background and ``state`` tells how far it is."""
    with database.session() as db:
        run = _done(db, run_id)
        if run.dropped_at is not None:
            raise ServiceError(409, "버린 결과입니다. 되살린 뒤에 넣으세요.")
        checked = only_checked(run)
        if checked and not _decided(db, run):
            raise ServiceError(409, "점검만 한 오토라벨이라 넣을 라벨이 없습니다. 검수에서 찾은 것을 보세요.")
        why = modules._blocked(db, run, newest=True)
        if why["draft"] and not why.get("missing"):
            raise ServiceError(409, why["draft"])
        done = select(func.count()).select_from(ModuleRunItem).where(ModuleRunItem.run_id == run.id, ModuleRunItem.done)
        total = _decided(db, run) if checked else db.scalar(done)
    with _lock:
        going = _putting.get(run_id)
        if going is not None and not going["error"] and not going["ended"]:
            raise ServiceError(409, "이 결과를 이미 넣는 중입니다.")
        told = _putting[run_id] = {"done": 0, "total": int(total or 0), "error": "", "ended": False, "result": None}

    def work() -> None:
        try:
            told["result"] = _put(database, user_id, run_id, via, told)
            _putting.pop(run_id, None)
        except ServiceError as e:
            told["error"] = e.message
        except Exception as e:  # noqa: BLE001 - said on the run's page
            log.exception("putting a run into a dataset")
            told["error"] = f"넣지 못했습니다 ({type(e).__name__}). 다시 누르면 남은 이미지부터 이어서 넣습니다."
        finally:
            told["ended"] = True

    if wait:
        work()
        if told["error"]:
            raise ServiceError(409, told["error"])
        return told["result"]
    threading.Thread(target=work, name="module-put", daemon=True).start()
    return {"started": True, "total": told["total"]}


def _put(database: Database, user_id: str, run_id: str, via: str, told: dict[str, Any]) -> dict[str, Any]:
    added: list[str] = []
    with database.session() as db:
        user = db.get(User, user_id)
        checked = only_checked(db.get(ModuleRun, run_id))  # then only what a person decided in it
        try:
            modules._draft_plan(db, db.get(ModuleRun, run_id), newest=True)
        except modules.MissingClasses as e:
            added = drafts.add_classes(db, user, e.release_id, e.names, via=via)["added"]

    def more(n: int) -> None:
        told["done"] += n

    args = {"id": run_id, "as": "draft"}
    done = modules.apply(database, user_id, "", args, told=more, added=added, decided=checked, via=via)
    return {**done, "added_classes": added}


# ---- and back out --------------------------------------------------------------------------------------------------


def undo(db: Session, user: User, run_id: str, via: str = "ui") -> dict[str, Any]:
    """Put back every image this run changed in the work in progress to the labels it had. An image changed since stays
    as it is (``kept``)."""
    write_lock(db)
    run = run_of(db, run_id)
    draft = drafts.draft_of(db, run.dataset_id)
    entry = findings.draft_entry(run, draft.id if draft else None)
    if draft is None or (entry is None and not _half_in(db, run, draft)):
        in_version = any(a.get("as") == "draft" and not a.get("undone") for a in run.applied or [])
        raise ServiceError(
            409,
            "이미 버전으로 확정했거나 버린 작업 중에 넣은 것이라 여기서 되돌릴 수 없습니다. 이전 버전은 그대로 있습니다."
            if in_version
            else "작업 중에 넣지 않은 오토라벨입니다.",
        )
    now = db.execute(
        select(ModuleRunItem.item_id, ModuleRunItem.revision_id, ModuleRunItem.applied_id, ReleaseItem.revision_id)
        .join(ReleaseItem, and_(ReleaseItem.item_id == ModuleRunItem.item_id, ReleaseItem.release_id == draft.id))
        .where(ModuleRunItem.run_id == run.id, ModuleRunItem.applied_id.is_not(None))
    ).all()
    mine = {item_id: read for item_id, read, put_in, there in now if there == put_in}
    others = [item_id for item_id, read, put_in, there in now if there not in (put_in, read)]
    kept = len(others)
    # the labels it read were a version's: those of the version the work in progress goes by now (it may have moved on
    # to a newer one); else they were of the work in progress itself, and come back as they were
    of_version = select(ReleaseItem.revision_id).join(Release, Release.id == ReleaseItem.release_id)
    of_version = of_version.where(Release.dataset_id == run.dataset_id, Release.status == "ready")
    ids = list(mine)
    back: dict[int, tuple[int, str, int]] = {}
    for start in range(0, len(ids), 5000):
        part = ids[start : start + 5000]
        published = set(db.scalars(of_version.where(ReleaseItem.item_id.in_(part))))
        base = dict(
            db.execute(
                select(ReleaseItem.item_id, ReleaseItem.revision_id).where(
                    ReleaseItem.release_id == draft.base_release_id, ReleaseItem.item_id.in_(part)
                )
            ).all()
        )
        to = {i: base[i] if mine[i] in published and i in base else mine[i] for i in part}
        said = select(LabelRevision.id, LabelRevision.state, LabelRevision.box_count)
        there = {r: (s, n) for r, s, n in db.execute(said.where(LabelRevision.id.in_(list(to.values()))))}
        back.update({i: (r, *there[r]) for i, r in to.items() if r in there})
    drafts.put(db, draft, back)
    run = run_of(db, run_id)
    db.execute(update(ModuleRunItem).where(ModuleRunItem.run_id == run.id).values(applied_id=None))
    taken = {"at": iso(utcnow()), "by": user.username, "images": len(back), "kept": kept}
    was_here = [a.get("as") == "draft" and a.get("release") == draft.id for a in run.applied]
    run.applied = [{**a, "undone": taken} if mine_ else a for a, mine_ in zip(run.applied, was_here, strict=True)]
    db.flush()
    findings.judge_again(db, findings._of_module(run), others)
    classes = _take_classes_back(db, _draft(db, run), list((entry or {}).get("added_classes") or [])) if not kept else []
    services.audit(db, user.id, via, "module.undo", run.id, module=run.module, images=len(back), kept=kept)
    db.flush()
    draft = _draft(db, run)
    return {
        "release": draft.id, "images": len(back), "kept": kept, "classes": classes,
        "edited": drafts.edited_count(db, draft),
    }  # fmt: skip


def _draft(db: Session, run: ModuleRun) -> Release:
    draft = drafts.draft_of(db, run.dataset_id)
    assert draft is not None
    return draft


def _take_classes_back(db: Session, draft: Release, names: list[str]) -> list[str]:
    """The classes added for the run, when no label uses them and nothing came after them in the list."""
    space = db.get(LabelSpace, draft.label_space_id)
    tail = [c for c in space.classes if c["name"] in names]
    if not tail or [c["name"] for c in space.classes[-len(tail) :]] != [c["name"] for c in tail]:
        return []
    if not {c["name"] for c in tail} <= set(drafts.added_classes(db, draft)):
        return []
    ids = [int(c["id"]) for c in tail]
    used = select(ReleaseItem.item_id).join(RevisionClass, RevisionClass.revision_id == ReleaseItem.revision_id)
    if db.scalar(used.where(ReleaseItem.release_id == draft.id, RevisionClass.class_id.in_(ids)).limit(1)) is not None:
        return []
    project = db.get(Dataset, draft.dataset_id).project_id
    draft.label_space_id = catalog._space_for(db, project, space.classes[: -len(tail)]).id
    draft.stats = {**(draft.stats or {}), "stale": True}
    return [c["name"] for c in tail]


# ---- thrown away ---------------------------------------------------------------------------------------------------


def drop(db: Session, user: User, run_id: str, back: bool = False, via: str = "ui") -> dict[str, Any]:
    """버리기: the result is not used, and 검수 does not offer it. ``back``: use it after all."""
    run = _done(db, run_id)
    draft = drafts.draft_of(db, run.dataset_id)
    if not back and (findings.draft_entry(run, draft.id if draft else None) is not None or _half_in(db, run, draft)):
        raise ServiceError(409, "작업 중에 넣은 오토라벨입니다. 먼저 되돌린 뒤에 버리세요.")
    if not back and (_putting.get(run_id) or {"ended": True})["ended"] is False:
        raise ServiceError(409, "이 결과를 넣는 중입니다. 끝난 뒤에 하세요.")
    run.dropped_at = None if back else utcnow()
    services.audit(db, user.id, via, "module.take_back" if back else "module.drop", run.id, module=run.module)
    db.flush()
    return state(db, run)


# ---- gone for good ---------------------------------------------------------------------------------------------------


def delete(db: Session, user: User, run: ModuleRun, via: str = "ui") -> None:
    """기록 지우기: the run and all it found. Its starter or an admin; not while it goes on, nor while its labels are in
    the work in progress, where taking them back and looking them over need it. Labels in a version stay."""
    if user.role != "admin" and run.created_by != user.id:
        raise ServiceError(403, "실행한 사람이나 관리자만 지울 수 있습니다.")
    job = db.get(Job, run.job_id) if run.job_id else None
    if job is not None and job.status in modules.ACTIVE:
        raise ServiceError(409, "돌고 있습니다. 중단한 뒤에 지우세요.")
    if (_putting.get(run.id) or {"ended": True})["ended"] is False:
        raise ServiceError(409, "이 결과를 넣는 중입니다. 끝난 뒤에 하세요.")
    draft = drafts.draft_of(db, run.dataset_id) if db.get(Dataset, run.dataset_id) is not None else None
    if findings.draft_entry(run, draft.id if draft else None) is not None or _half_in(db, run, draft):
        raise ServiceError(409, "작업 중에 넣은 오토라벨입니다. 되돌리거나 버전으로 확정한 뒤에 지우세요.")
    write_lock(db)
    findings.forget(db, [run.id])
    fit.forget(db, [run.id])
    db.execute(sql_delete(RunVerdict).where(RunVerdict.run_id == run.id))
    db.execute(sql_delete(ModuleRunItem).where(ModuleRunItem.run_id == run.id))
    services.audit(db, user.id, via, "module.run_delete", run.id, module=run.module, name=run.name)
    db.delete(run)
    _putting.pop(run.id, None)
    db.flush()
