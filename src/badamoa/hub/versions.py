"""A dataset's versions as a story: for each one how it came to be, what changed against the one before it, who made it
and when, its note, and the trainings and models that used it. The work in progress comes first.

What changed is worked out once for two versions and kept (``version_diff``). A list never waits for that: a version
whose numbers are not kept yet says so (``changes`` null) and the screen asks for them one after another
(``changes_of``); the Hub also works through them by itself (``fill``).

``going_on``: 이 버전에서 다시 시작. A new version with exactly what the older one has — its images, labels, classes and
splits — becomes the newest. Nothing is taken back or thrown away: the versions in between stay, and so does the work in
progress, which can be moved onto the new version like onto any other that comes in meanwhile."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from . import came_in, catalog, drafts, review, services, version_diff
from .catalog_models import Dataset, LabelSpace, Release, ReleaseItem
from .db import iso
from .models import AuditLog, User
from .services import ServiceError
from .train_models import ModelVersion, Run

# How a version came to be, as the list says it
HOW = {
    "import": "가져오기",
    "video": "영상에서 가져옴",
    "labels": "라벨을 고침",
    "autolabel": "오토라벨",
    "classes": "클래스 바꿈",
    "split": "나눔",
    "join": "합침",
    "part": "일부만 담음",
    "copy": "그대로 담음",
    "pick": "학습용으로 모음",
    "restart": "예전 버전에서 다시 시작",
}
USED = 3  # trainings and models named for each version; the rest are counted


def how(db: Session, releases: list[Release]) -> None:
    """Note on versions made before it was kept how they came to be, from what is on record of each."""
    blank = [r for r in releases if r.status == "ready" and not (r.made or {}).get("how")]
    if not blank:
        return
    said: dict[str, dict[str, Any]] = {}
    logs = select(AuditLog.target, AuditLog.detail).where(
        AuditLog.action.in_(("release.create", "release.mix")), AuditLog.target.in_([r.id for r in blank])
    )
    for target, detail in db.execute(logs):
        said[target] = detail or {}
    for r in blank:
        detail = said.get(r.id, {})
        if r.recipe and not r.recipe.get("from"):
            made = ["pick"]
        elif r.batch_id:
            made = ["video" if (r.stats or {}).get("video") else "import"]
        elif r.review:
            people, modules = int(r.review.get("fixed") or 0), r.review.get("modules") or []
            made = [*(["labels"] if people or not modules else []), *(["autolabel"] if modules else [])]
        elif "sources" in detail:
            made = [
                *(["join"] if len(detail.get("sources") or []) > 1 else []),
                *(["classes"] if detail.get("classes") else []),
                *(["split"] if detail.get("resplit") else []),
            ] or ["copy"]
        elif r.note.startswith("모듈 "):
            made = ["autolabel"]
        else:
            made = ["copy"] if r.base_release_id else ["import"]
        r.made = {"how": made}
    db.flush()


def of_dataset(db: Session, dataset_id: str) -> list[Release]:
    """Its versions, the newest first."""
    query = select(Release).where(
        Release.dataset_id == dataset_id, Release.status == "ready", Release.deleted_at.is_(None)
    )
    return list(db.scalars(query.order_by(Release.created_at.desc(), Release.id)))


def _before(db: Session, release: Release, older: list[Release]) -> Release | None:
    """The version it is told against: the one it was made from when that is one of the dataset's, else the one made
    before it. None: the dataset's first."""
    base = db.get(Release, release.base_release_id) if release.base_release_id else None
    if base is not None and base.dataset_id == release.dataset_id and base.status == "ready":
        return base
    return older[0] if older else None


def _brief(changes: dict[str, Any]) -> dict[str, Any]:
    return {k: changes[k] for k in ("images", "boxes", "images_by_kind", "hidden", "items", "classes")}


def _used(db: Session, ids: list[str]) -> dict[str, dict[str, Any]]:
    """Trainings and models of each version: how many, and the newest few by name."""
    out: dict[str, dict[str, Any]] = defaultdict(lambda: {"runs": 0, "models": 0, "run_names": [], "model_names": []})
    runs = select(Run.release_id, Run.id, Run.name).where(Run.release_id.in_(ids), Run.deleted_at.is_(None))
    for release_id, run_id, name in db.execute(runs.order_by(Run.created_at.desc())):
        mine = out[release_id]
        mine["runs"] += 1
        if len(mine["run_names"]) < USED:
            mine["run_names"].append({"id": run_id, "name": name})
    models = select(ModelVersion).where(ModelVersion.release_id.in_(ids), ModelVersion.deleted_at.is_(None))
    found = sorted(db.scalars(models), key=lambda m: (not m.aliases, -m.created_at.timestamp()))  # the named ones first
    for model in found:
        mine = out[model.release_id]
        mine["models"] += 1
        if len(mine["model_names"]) < USED:
            name = f"{model.name} v{model.version}"
            mine["model_names"].append({"id": model.id, "name": name, "aliases": model.aliases or []})
    return out


def story(db: Session, dataset_id: str) -> dict[str, Any]:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ServiceError(404, "데이터셋을 찾을 수 없습니다.")
    releases = of_dataset(db, dataset_id)
    how(db, releases)
    ids = [r.id for r in releases]
    used = _used(db, ids)
    people = dict(db.execute(select(User.id, User.username).where(User.id.in_({r.created_by for r in releases}))).all())
    spaces = {s.id: s for s in db.scalars(select(LabelSpace).where(LabelSpace.id.in_({r.label_space_id for r in releases})))}
    rows = []
    for n, r in enumerate(releases):
        before = _before(db, r, releases[n + 1 :])
        changes = version_diff.kept(db, before, r) if before is not None else None
        stats, made = r.stats or {}, r.made or {}
        source = db.get(Release, (made.get("from") or [""])[0]) if "restart" in (made.get("how") or []) else None
        rows.append(
            {
                "id": r.id,
                "version": r.version,
                "created_at": iso(r.created_at),
                "by": people.get(r.created_by or "", ""),
                "note": r.note,
                "how": [{"id": h, "name": HOW.get(h, h)} for h in made.get("how") or []],
                "from": {"id": source.id, "version": source.version} if source is not None else None,
                # it only collects images of other datasets for a training: no version of labels
                "for_training": bool(r.recipe) and not r.recipe.get("from"),
                "before": {"id": before.id, "version": before.version, "gone": before.deleted_at is not None}
                if before is not None
                else None,
                "changes": _brief(changes) if changes is not None else None,  # null with a "before": ask for them
                "items": stats.get("items") or 0,
                "states": stats.get("states") or {},
                "splits": {split or "none": s["items"] for split, s in (stats.get("splits") or {}).items()},
                "classes": len(spaces[r.label_space_id].classes) if r.label_space_id in spaces else 0,
                "label_space": spaces[r.label_space_id].name if r.label_space_id in spaces else "",
                "used": used[r.id],
                "review": review.badge(db, r),
                **({"came_in": came_in.in_words(r)} if stats.get("came_in") is not None else {}),
            }
        )
    return {
        "dataset": {"id": dataset.id, "name": dataset.name},
        "project_id": dataset.project_id,
        "draft": drafts.draft_info(db, dataset_id),
        "versions": rows,
    }


def changes_of(db: Session, release: Release) -> dict[str, Any]:
    """What a version (or the work in progress) changed against the one before it."""
    if release.status == "draft":
        return drafts.changes(db, release)
    catalog.require_ready(release)
    older = [r for r in of_dataset(db, release.dataset_id) if r.created_at < release.created_at]
    before = _before(db, release, older)
    out = {"release_id": release.id, "base": {"id": before.id, "version": before.version} if before else None}
    return {**out, **(version_diff.between(db, before, release) if before else {})}


def fill(db: Session, limit: int = 1) -> int:
    """Work out what is not kept yet, the newest first (the Hub's background loop, one each round)."""
    row = aliased(version_diff.VersionDiff)
    there = select(row.after_id).where(row.after_id == Release.id).exists()
    missing = select(Release).where(
        Release.status == "ready", Release.deleted_at.is_(None), Release.digest != "", ~there,
        Release.base_release_id.is_not(None),
    )  # fmt: skip
    done = 0
    for release in db.scalars(missing.order_by(Release.created_at.desc()).limit(limit * 20)).all():
        older = [r for r in of_dataset(db, release.dataset_id) if r.created_at < release.created_at]
        before = _before(db, release, older)
        if before is None or not before.digest:
            continue
        version_diff.between(db, before, release)
        done += 1
        if done >= limit:
            break
    return done


# ---- 이 버전에서 다시 시작 ---------------------------------------------------------------------------------


def going_on(
    db: Session, user: User, release_id: str, version: str = "", note: str = "", dry_run: bool = False, via: str = "api"
) -> dict[str, Any]:
    """Go on from an older version: a new one with exactly its images, labels, classes and splits, as the newest.
    ``dry_run``: what is different from the newest one, and what of the work in progress would not fit."""
    release = catalog.get_release(db, release_id)
    catalog.require_ready(release)
    newest = drafts.latest_ready(db, release.dataset_id)
    if newest.id == release.id:
        raise ServiceError(400, "이미 최신 버전입니다. 여기서 바로 이어 가면 됩니다.")
    draft = drafts.draft_of(db, release.dataset_id)
    waiting = None
    if draft is not None:
        fixed = drafts.edited_items(draft)
        here = select(ReleaseItem.item_id).where(ReleaseItem.release_id == release.id)
        lost = select(func.count()).select_from(ReleaseItem).where(
            ReleaseItem.release_id == draft.id, ReleaseItem.item_id.in_(fixed), ReleaseItem.item_id.not_in(here)
        )  # fmt: skip
        old, new = db.get(LabelSpace, draft.label_space_id), db.get(LabelSpace, release.label_space_id)
        waiting = {
            "id": draft.id,
            "edited": drafts.edited_count(db, draft),
            "missing": db.scalar(lost) or 0,  # fixed images the older version does not have
            "fits": drafts._continues(new, old) or drafts._continues(old, new),  # it can be moved onto the new version
        }
    out = {
        "from": {"id": release.id, "version": release.version},
        "newest": {"id": newest.id, "version": newest.version},
        "version": version.strip() or catalog.next_version(db, release.dataset_id),
        "draft": waiting,
    }
    if dry_run:
        return {**out, "changes": _brief(version_diff.between(db, newest, release))}
    dataset = db.get(Dataset, release.dataset_id)
    said = note.strip() or f"{release.version}에서 다시 시작"
    made = catalog.new_release(
        db, user, sources=[release.id], version=out["version"], dataset=dataset.name, note=said, via=via, restart=True
    )
    services.audit(db, user.id, via, "release.restart", made["release_id"], version=out["version"], source=release.id)
    return {**out, "release_id": made["release_id"]}
