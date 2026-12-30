"""Modules on the Hub: installing one, running it on a server, keeping what it answered, and putting that into a
dataset (docs/MODULES.md has the contract both sides keep to).

- An admin uploads a module file; the Hub reads its declaration, keeps the file and offers it while it is switched
  on. Its code never runs here.
- ``describe`` and ``run`` are ``module.run`` jobs on a server with the 오토라벨용 role. The server asks the Hub for
  the version's images page by page (``manifest``): the labels of each image as it was read then are noted
  (``ModuleRunItem.revision_id``), so labels someone changes afterwards are never overwritten.
- What the module answers comes back in batches and is checked line by line (``take_rows``); a wrong line fails the
  run, not the Hub.
- People decide image by image (``decide``) and put the result into the work in progress or a new version
  (``apply``), a batch at a time so the database is free in between.

Everything a module's screen may ask is in ``CALLS``; nothing else reaches the Hub from it.
"""

from __future__ import annotations

import math
import posixpath
import threading
import time
import zipfile
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from badamoa.core import modules as module_format
from badamoa.core import tasks as task_names
from badamoa.core.storage import Storage

from . import asks, catalog, drafts, findings, mixes, registry, resources, services, training, transfers
from .catalog_models import Dataset, Item, LabelRevision, LabelSpace, Project, Release, ReleaseItem
from .config import HubSettings
from .db import Database, iso, utcnow, write_lock
from .models import Job, Node, User
from .module_models import Module, ModuleDescription, ModuleRun, ModuleRunItem
from .services import ServiceError

SINCE = (0, 124, 0)  # nodes from here on run modules
ACTIVE = ("queued", "running")
STATES = {"queued": "queued", "running": "running", "succeeded": "done", "failed": "failed", "canceled": "stopped"}
KINDS = ("missing", "ghost", "class", "double", "shift", "size", "new")
FILTERS = ("all", "unsure", "findings", "decided", "empty")
PAGE = 2000  # images a page of a run's manifest holds
MAX_ROWS = 2000  # result rows a server sends at once
MAX_BOXES = drafts.MAX_BOXES
MAX_LABELS = 500
MAX_LISTED = 500  # runs a list shows
MAX_VERSION = 64  # letters in a version's name
MAX_IMAGES = 200  # images a screen asks for at once
BATCH = 500  # images written in one transaction when a result is put into a dataset
BREATH_S = 0.02  # between two batches: whoever waits for the database gets it
RETRY_S = 5.0  # a failed describe is not tried again sooner


# ---- installing (an admin) -----------------------------------------------------------------------


def _manifest(row: Module) -> module_format.ModuleManifest:
    return module_format.ModuleManifest(**(row.manifest or {}))


def problem(row: Module) -> str:
    """Why this Hub cannot switch the module on, or "" when it can."""
    manifest = row.manifest or {}
    return module_format.why_not(manifest.get("contract"), str(manifest.get("kind") or "labeler"))


def get(db: Session, name: str) -> Module:
    row = db.scalar(select(Module).where(Module.name == name))
    if row is None:
        raise ServiceError(404, "설치된 모듈이 아닙니다.")
    return row


def _usable(db: Session, name: str) -> Module:
    row = get(db, name)
    if not row.enabled or problem(row):
        raise ServiceError(409, f"{row.title} 모듈이 꺼져 있습니다. 관리자가 켜야 쓸 수 있습니다.")
    return row


def _going(db: Session, name: str) -> int:
    """This module's jobs under way (runs, and asking a server what it can do)."""
    jobs = db.scalars(select(Job.params).where(Job.type == "module.run", Job.status.in_(ACTIVE)))
    return sum(1 for params in jobs if ((params or {}).get("module") or {}).get("name") == name)


def view(db: Session, settings: HubSettings, row: Module) -> dict[str, Any]:
    manifest = row.manifest or {}
    entry = str((manifest.get("screen") or {}).get("entry") or "")
    installer = db.get(User, row.installed_by) if row.installed_by else None
    why = problem(row)
    return {
        "name": row.name,
        "title": row.title,
        "version": row.version,
        "description": str(manifest.get("description") or ""),
        "license": str(manifest.get("license") or ""),
        "contract": manifest.get("contract"),
        "bytes": row.bytes,
        "enabled": row.enabled and not why,
        "problem": why,  # why it cannot be switched on
        "screen": screen_url(settings, row.blob, entry) if entry and row.enabled and not why else None,
        "going": _going(db, row.name),
        "runs": db.scalar(select(func.count(ModuleRun.id)).where(ModuleRun.module == row.name)) or 0,
        "installed_by": installer.username if installer else None,
        "installed_at": iso(row.installed_at),
    }


def listing(db: Session, settings: HubSettings, user: User) -> list[dict[str, Any]]:
    """The modules switched on; admins see the others too."""
    rows = db.scalars(select(Module).order_by(Module.title, Module.name))
    found = [view(db, settings, row) for row in rows]
    if user.role != "admin":
        return [m for m in found if m["enabled"]]
    from . import module_sources  # noqa: PLC0415  (it installs through this)

    return [{**m, "source": module_sources.source(db, settings, m["name"])} for m in found]


def install(
    db: Session, user: User, settings: HubSettings, storage: Storage, path: Path, via: str = "ui", host: str = ""
) -> Module:
    """Keep an uploaded module file: a new module (switched on when this Hub knows its contract), or a new version
    of an installed one, which stays as it is when the new one cannot be switched on. ``host``: where the file was
    fetched from (``module_sources``)."""
    services.require_admin(user)
    try:
        manifest = module_format.read(path)
    except module_format.ModuleError as e:
        raise ServiceError(400, str(e)) from e
    why = module_format.why_not(manifest.contract, manifest.kind)
    row = db.scalar(select(Module).where(Module.name == manifest.name))
    if row is not None and why and not problem(row):
        raise ServiceError(409, f"{why} 지금 쓰는 {row.title} {row.version}은(는) 그대로 두었습니다.")
    size = path.stat().st_size
    blob = storage.put_blob_file(path)
    before = {"version": row.version, "blob": row.blob} if row is not None else {}
    if row is None:
        row = Module(name=manifest.name, enabled=not why)
        db.add(row)
    elif problem(row) and not why:
        row.enabled = True  # it could not be switched on before; an admin's own 끄기 stays
    row.title, row.version, row.manifest = manifest.title, manifest.version, manifest.model_dump()
    row.blob, row.bytes = blob, size
    row.installed_by, row.installed_at = user.id, utcnow()
    told = {"version": row.version, "before": before.get("version"), "problem": why or None}
    if host:
        told["host"] = host
    services.audit(db, user.id, via, "module.fetch" if host else "module.install", row.name, **told)
    db.flush()
    _let_go(db, settings, {before["blob"]} if before and before["blob"] != blob else set())
    return row


def _let_go(db: Session, settings: HubSettings, blobs: set[str]) -> None:
    """Remove module files no module and no job uses any more (commits first)."""
    from . import purge  # noqa: PLC0415  (it imports the catalog's neighbours)

    purge.remove_unused_soon(settings, db, blobs)


def switch(db: Session, user: User, name: str, on: bool, via: str = "ui") -> Module:
    """Switch a module on or off. Off: its models and calls go; what runs already goes on to its end."""
    services.require_admin(user)
    row = get(db, name)
    why = problem(row)
    if on and why:
        raise ServiceError(409, why)
    row.enabled = on
    services.audit(db, user.id, via, "module.enable" if on else "module.disable", row.name, version=row.version)
    return row


def remove(db: Session, user: User, settings: HubSettings, name: str, via: str = "ui") -> None:
    """Take a module out. Its runs, what people decided and every label already put into a dataset stay."""
    from . import module_sources  # noqa: PLC0415  (it installs through this)

    services.require_admin(user)
    row = get(db, name)
    going = _going(db, name)
    if going:
        where = "끝나거나 작업 화면에서 멈춘 뒤에 빼세요"
        raise ServiceError(409, f"{row.title} 모듈의 작업 {going}개가 돌고 있습니다. {where}.")
    blob = row.blob
    db.execute(delete(ModuleDescription).where(ModuleDescription.module == name))
    db.delete(row)
    module_sources.forget(db, settings, name)
    services.audit(db, user.id, via, "module.remove", name, version=row.version)
    db.flush()
    _let_go(db, settings, {blob})


# ---- the screen's files --------------------------------------------------------------------------

SCREEN_DAYS = 2
MAX_SCREEN_BYTES = 64 * 1024**2
# The page runs scripts of its own and nothing else: no requests anywhere, no forms sent, no frames, and pictures
# only from this Hub. ``sandbox`` holds when someone opens the address by itself: never with the Hub's own origin,
# so its scripts cannot reach a signed-in session.
SCREEN_POLICY = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; "
    "connect-src 'none'; form-action 'none'; frame-src 'none'; object-src 'none'; worker-src 'none'; base-uri 'none'; "
    "frame-ancestors 'self'; sandbox allow-scripts allow-forms allow-downloads"
)


# what a page is made of, and nothing else of the module (its code may lie beside the page)
SCREEN_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
}


def screen_url(settings: HubSettings, blob: str, entry: str) -> str:
    """The screen's address: signed in the path, so what the page names relatively carries it along."""
    exp = (int(time.time()) // 86400 + SCREEN_DAYS) * 86400
    return f"/media/module/{blob}/{exp}-{catalog._sign(settings, 'module', blob, exp)}/{entry}"


def screen_file(db: Session, settings: HubSettings, storage: Storage, blob: str, seal: str, path: str) -> bytes:
    exp, _, sig = seal.partition("-")
    if not exp.isdigit() or not catalog.verify_media(settings, "module", blob, int(exp), sig):
        raise ServiceError(403, "링크가 만료되었거나 올바르지 않습니다. 화면을 새로 고치세요.")
    row = db.scalar(select(Module).where(Module.blob == blob))
    if row is None or not row.enabled or not storage.has_blob(blob):
        raise ServiceError(404, "꺼졌거나 뺀 모듈의 화면입니다.")
    # only the folder the page is in: the module's code is not served
    folder = posixpath.dirname(_manifest(row).screen.entry)
    clean = posixpath.normpath(path)
    outside = clean.startswith(("/", "..")) or (folder and not clean.startswith(folder + "/"))
    if outside or posixpath.splitext(clean)[1].lower() not in SCREEN_TYPES:
        raise ServiceError(404, "모듈 화면의 파일이 아닙니다.")
    with storage.open(storage.blob_key(blob)) as source, zipfile.ZipFile(source) as archive:
        try:
            info = archive.getinfo(clean)
        except KeyError as e:
            raise ServiceError(404, "모듈 화면에 없는 파일입니다.") from e
        if info.is_dir() or info.file_size > MAX_SCREEN_BYTES:
            raise ServiceError(404, "모듈 화면에 없는 파일입니다.")
        return archive.read(info)


# ---- what a call may carry -----------------------------------------------------------------------


def _text(args: dict[str, Any], key: str, limit: int = 200) -> str:
    value = args.get(key)
    if value is None:
        return ""
    if not isinstance(value, str | int) or isinstance(value, bool):
        raise ServiceError(400, f"{key}은(는) 글자여야 합니다.")
    return str(value).strip()[:limit]


def _count(args: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = args.get(key, default)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ServiceError(400, f"{key}은(는) 숫자여야 합니다.")
    return max(low, min(int(value), high))


def _strings(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ServiceError(400, f"{what}은(는) 글자의 목록이어야 합니다.")
    return [v.strip() for v in value]


def _clean_labels(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ServiceError(400, "찾을 라벨을 하나 이상 적으세요.")
    if len(value) > MAX_LABELS:
        raise ServiceError(400, f"라벨은 {MAX_LABELS}개까지입니다.")
    out, names = [], set()
    for entry in value:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            raise ServiceError(400, "라벨마다 이름이 있어야 합니다.")
        name = entry["name"].strip()[:128]
        if name in names:
            raise ServiceError(400, f"라벨 이름이 두 번 나옵니다: {name}")
        names.add(name)
        sources = entry.get("from") or {}
        if not isinstance(sources, dict):
            raise ServiceError(400, f"{name}: from은 모델마다 클래스 이름의 목록이어야 합니다.")
        out.append(
            {
                "name": name,
                "words": _strings(entry.get("words") or [], f"{name}의 words"),
                "from": {str(model): _strings(classes, f"{name}의 from") for model, classes in sources.items()},
            }
        )
    return out


def _clean_compare(value: Any, names: set[str]) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("mode") not in ("check", "add"):
        raise ServiceError(400, "기존 라벨을 쓰는 방식은 check(확인만) 또는 add(빠진 것 더하기)입니다.")
    mapping = value.get("map") or {}
    if not isinstance(mapping, dict):
        raise ServiceError(400, "기존 클래스를 라벨에 잇는 map이 올바르지 않습니다.")
    out: dict[str, Any] = {}
    for old, new in mapping.items():
        if new == "hide":
            out[str(old)] = "hide"
            continue
        wanted = _strings(new, f"map의 {old}")
        unknown = [n for n in wanted if n not in names]
        if unknown:
            raise ServiceError(400, f"map의 {old}이(가) 없는 라벨을 가리킵니다: {', '.join(unknown)}")
        if wanted:
            out[str(old)] = wanted
    return {**{k: v for k, v in value.items() if k not in ("mode", "map")}, "mode": value["mode"], "map": out}


# ---- where a module runs -------------------------------------------------------------------------


def _why_not_there(node: Node, settings: HubSettings) -> str:
    if not registry.has_role(node, registry.AUTOLABELS):
        return f"{node.name}은(는) 오토라벨용 서버가 아닙니다. 서버 설정에서 '오토라벨용'을 켜세요."
    if not asks.answers_questions(node.agent_version or "", SINCE):
        need = ".".join(str(n) for n in SINCE)
        return f"{node.name}의 MOA를 {need} 이상으로 업데이트해야 모듈을 돌릴 수 있습니다."
    return ""


def _node(db: Session, settings: HubSettings, node_id: str) -> Node:
    node = db.get(Node, node_id) if node_id else None
    if node is None:
        raise ServiceError(404 if node_id else 400, "서버를 고르세요.")
    why = _why_not_there(node, settings)
    if why:
        raise ServiceError(400, why)
    return node


def _environment(db: Session, row: Module) -> dict[str, Any]:
    env = _manifest(row).environment
    return registry.with_packages(db, {"kind": "auto", "name": f"모듈 {row.title}", **env.model_dump()})


def _job(db: Session, user: User, row: Module, node: Node, action: str, params: dict[str, Any], **placing: Any) -> Job:
    manifest = _manifest(row)
    code = {
        "name": row.name,
        "title": row.title,
        "version": row.version,
        "sha256": row.blob,
        "entrypoint": manifest.entrypoints[action],
    }
    gpus = int(placing.get("gpus") or 0)
    params = {"action": action, "module": code, "environment": _environment(db, row), "gpus": gpus, **params}
    return services.create_job(db, user, "module.run", params, node.id, via="ui", role=registry.AUTOLABELS, **placing)


# ---- calls: projects, datasets, servers ----------------------------------------------------------


def _call_projects(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> list[Any]:
    found = db.execute(select(Project.id, Project.name).where(Project.deleted_at.is_(None)).order_by(Project.name))
    return [{"id": pid, "name": name} for pid, name in found]


def _call_datasets(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> list[Any]:
    """A project's datasets a module can label: those with boxes (its answers hold nothing else), each where its
    labels go now (the work in progress, else the newest version)."""
    project = catalog.get_project(db, _text(args, "project"))
    out = []
    for dataset in db.scalars(select(Dataset).where(Dataset.project_id == project.id).order_by(Dataset.name)):
        release = drafts.draft_of(db, dataset.id) or drafts.latest_ready(db, dataset.id)
        if release is None or not task_names.same(catalog.dataset_task(dataset), "detect"):
            continue
        drafts.fresh_stats(db, release)
        stats = release.stats or {}
        states = stats.get("states") or {}
        counts = stats.get("classes") or {}
        space = db.get(LabelSpace, release.label_space_id)
        out.append(
            {
                "id": dataset.id,
                "name": dataset.name,
                "version": release.version,
                "release": release.id,
                "images": int(stats.get("items") or 0),
                "labelled": int(states.get("labelled") or 0) + int(states.get("background") or 0),
                "classes": [
                    {"name": c["name"], "boxes": int((counts.get(str(c["id"])) or {}).get("boxes") or 0)}
                    for c in (space.classes if space else [])
                ],
            }
        )
    return out


def _call_servers(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> list[Any]:
    """The servers a module may run on (오토라벨용, new enough), with their GPUs now."""
    env = _manifest(row).environment.model_dump()
    assigned = resources.assignments(db)
    out = []
    for node in db.scalars(select(Node).where(Node.enabled.is_(True)).order_by(Node.name)):
        if _why_not_there(node, settings):
            continue
        ready = not env["requirements"] or any(registry._same_env(e, env) for e in (node.info or {}).get("envs") or [])
        live = {g.get("index"): g for g in (node.metrics or {}).get("gpus") or []}
        names = {g.get("index"): g.get("name") or "" for g in (node.info or {}).get("gpus") or []}
        gpus = []
        for state in resources.gpu_states(node, settings, assigned.get(node.id)):
            index = state["index"]
            total, used = state.get("memory_total_mb"), (live.get(index) or {}).get("memory_used_mb")
            free = round((total - used) / 1024, 1) if total and isinstance(used, int | float) else None
            gpus.append({"index": index, "name": names.get(index, ""), "busy": state["state"] != "free", "free_gb": free})
        online = services.node_status(node, settings) == "online"
        out.append({"id": node.id, "name": node.name, "online": online, "installed": ready, "gpus": gpus})
    return out


# ---- describe ------------------------------------------------------------------------------------


def _call_describe(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    """What the module can do on a server. Asked once per server and module file and kept; a failure is told once,
    and the next asking tries again."""
    node = _node(db, settings, _text(args, "server"))
    write_lock(db)  # two screens asking at once start one job
    known = db.get(ModuleDescription, (row.name, node.id))
    if known is not None and known.blob == row.blob:
        job = db.get(Job, known.job_id) if known.job_id else None
        if job is not None and job.status in ACTIVE:
            return {"state": "running", "description": known.description or None, "error": ""}
        if known.description and not known.error and not args.get("again"):
            return {"state": "ready", "description": known.description, "error": ""}
        failed = job is None or job.status != "succeeded" or known.error
        soon = job is not None and job.finished_at and utcnow() - job.finished_at < timedelta(seconds=RETRY_S)
        if failed and (not known.told or soon):
            known.told = True
            why = known.error or (job.error if job is not None else "") or "멈췄습니다."
            return {"state": "failed", "description": known.description or None, "error": why}
    if known is None:
        known = ModuleDescription(module=row.name, node_id=node.id, blob=row.blob)
        db.add(known)
    elif known.blob != row.blob:
        known.description = {}
    job = _job(db, user, row, node, "describe", {}, gpus=0)
    services.audit(db, user.id, "ui", "module.prepare", node.id, module=row.name, name=node.name)
    known.blob, known.job_id, known.error, known.told = row.blob, job.id, "", False
    return {"state": "running", "description": known.description or None, "error": ""}


# ---- runs ----------------------------------------------------------------------------------------


def _run(db: Session, row: Module, args: dict[str, Any]) -> ModuleRun:
    run = db.get(ModuleRun, _text(args, "id"))
    if run is None or run.module != row.name:
        raise ServiceError(404, "실행 기록을 찾을 수 없습니다.")
    return run


def _call_start(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    release = catalog.get_release(db, _text(args, "release"))
    if release.status not in ("ready", "draft"):
        raise ServiceError(409, "아직 등록 중인 버전입니다. 끝난 뒤에 돌리세요.")
    dataset = db.get(Dataset, release.dataset_id)
    if not task_names.same(catalog.dataset_task(dataset), "detect"):
        raise ServiceError(400, "모듈은 박스(Det) 데이터셋에만 돌릴 수 있습니다.")
    labels = _clean_labels(args.get("labels"))
    compare = _clean_compare(args.get("compare"), {entry["name"] for entry in labels})
    models = _strings(args.get("models") or [], "models")
    if not models:
        raise ServiceError(400, "모델을 하나 이상 고르세요.")
    options = args.get("settings") or {}
    if not isinstance(options, dict):
        raise ServiceError(400, "settings가 올바르지 않습니다.")
    node = _node(db, settings, _text(args, "server"))
    gpus = args.get("gpus") or []
    if not isinstance(gpus, list) or any(isinstance(g, bool) or not isinstance(g, int) for g in gpus):
        raise ServiceError(400, "gpus는 GPU 번호의 목록이어야 합니다 (비우면 CPU).")
    picked = transfers.picked_gpus(node, gpus, None, one=False)
    holder = training.data_node(db, release.id)
    after = None
    if node.id != holder.id and node.id not in transfers.holders(db, release.id):  # the images come to it first
        transfers.check_route(holder, node)
        after = transfers.sync_job(db, user, release.id, node, "ui").id
    request = {
        "release": release.id,
        "server": node.id,
        "gpus": picked,
        "models": models,
        "labels": labels,
        "compare": compare,
        "settings": options,
    }
    name = _text(args, "name", 160) or f"{dataset.name} {row.title} {utcnow():%m/%d}"
    run = ModuleRun(
        module=row.name,
        version=row.version,
        project_id=dataset.project_id,
        dataset_id=dataset.id,
        release_id=release.id,
        name=name,
        request={**request, "name": name},
        created_by=user.id,
    )
    db.add(run)
    db.flush()
    asked = {k: request[k] for k in ("models", "labels", "compare", "settings")}
    params = {"run_id": run.id, "release_id": release.id, "name": name, "request": asked}
    job = _job(db, user, row, node, "run", params, gpus=len(picked), gpu_indices=picked or None, after=after)
    run.job_id = job.id
    services.audit(db, user.id, "ui", "module.run", run.id, module=row.name, version=row.version, release=release.id)
    return {"id": run.id}


def _state(run: ModuleRun, job: Job | None) -> str:
    return STATES.get(job.status, "failed") if job is not None else "failed"


def _call_runs(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> list[Any]:
    query = (
        select(ModuleRun, Job)
        .outerjoin(Job, Job.id == ModuleRun.job_id)
        .where(ModuleRun.module == row.name)
        .order_by(ModuleRun.created_at.desc())
        .limit(MAX_LISTED)
    )
    project = _text(args, "project")
    if project:
        query = query.where(ModuleRun.project_id == project)
    return [
        {
            "id": run.id,
            "name": run.name,
            "state": _state(run, job),
            "created": iso(run.created_at),
            "summary": run.summary or None,
            "project": run.project_id,
            "applied": run.applied or [],
        }
        for run, job in db.execute(query)
    ]


def _picture(settings: HubSettings, item: Item) -> dict[str, Any]:
    return {
        "id": str(item.id),
        "name": item.file_name,
        "url": catalog.media_url(settings, "item", str(item.id)) if item.location_id else None,
        "thumb": catalog.media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
        "w": item.width,
        "h": item.height,
    }


def _painted(db: Session, run: ModuleRun) -> int:
    """The run's images that go into a dataset with places to hide, as things are decided now."""
    hides = ModuleRunItem.hides | (ModuleRunItem.unnamed > 0)
    hides = hides | ModuleRunItem.open if run.paint_unsure else hides
    return db.scalar(select(func.count()).select_from(ModuleRunItem).where(ModuleRunItem.run_id == run.id, hides)) or 0


def _unnamed(db: Session, run: ModuleRun) -> int:
    """How many labels that were there nobody could name: the work in progress keeps them as they were, a version of
    the run's labels has them as places to hide."""
    return db.scalar(select(func.sum(ModuleRunItem.unnamed)).where(ModuleRunItem.run_id == run.id)) or 0


def _blocked(db: Session, run: ModuleRun, newest: bool = False) -> dict[str, Any]:
    """Why a finished run's result cannot go into the work in progress or a new version now ("": it can), and
    ``missing``: the classes to add to the dataset for it, when that is why. ``newest``: ``_place``."""
    lost, images = db.execute(
        select(func.sum(ModuleRunItem.lost), func.count()).where(
            ModuleRunItem.run_id == run.id, ModuleRunItem.lost > 0, ModuleRunItem.decided_at.is_(None)
        )
    ).one()
    if lost:
        example = select(Item.file_name).join(ModuleRunItem, ModuleRunItem.item_id == Item.id)
        example = example.where(ModuleRunItem.run_id == run.id, ModuleRunItem.lost > 0, ModuleRunItem.decided_at.is_(None))
        why = _lost_why(lost, images, list(db.scalars(example.order_by(Item.id).limit(3))))
        return {"draft": why, "version": why}
    try:
        _draft_plan(db, run, newest)
    except MissingClasses as e:
        return {"draft": e.message, "version": "", "missing": {"release": e.release_id, "classes": e.names}}
    except ServiceError as e:
        return {"draft": e.message, "version": ""}
    return {"draft": "", "version": ""}


def run_view(db: Session, settings: HubSettings, run: ModuleRun) -> dict[str, Any]:
    job = db.get(Job, run.job_id) if run.job_id else None
    state = _state(run, job)
    live = dict(run.live or {}) if state == "running" else {}
    if live:
        item = db.get(Item, int(live["image"])) if str(live.get("image") or "").isdigit() else None
        live = {**live, **({k: v for k, v in _picture(settings, item).items() if k != "id"} if item else {})}
    waiting = services.explain_wait(db, settings, job) if job is not None and state == "queued" else ""
    error = (run.error or job.error or "") if job is not None and state == "failed" else ""
    if job is None:
        error = "이 실행의 작업 기록이 없습니다."
    return {
        "id": run.id,
        "name": run.name,
        "state": state,
        "progress": (run.progress or None) if state == "running" else None,
        "live": live or None,
        "summary": run.summary or None,
        "painted": _painted(db, run),
        "partial": 0,  # for a host that cannot hide places: here every image keeps what was looked for
        "unnamed": _unnamed(db, run),
        "blocked": _blocked(db, run) if state == "done" else None,  # {"draft", "version"}: why it cannot be put in
        "error": error,
        "request": run.request,
        # beside the contract: why it waits, the module that ran, its job's log, what was put into the dataset
        "waiting": waiting,
        "module_version": run.version,
        "created": iso(run.created_at),
        "project": run.project_id,
        "job": run.job_id,
        "applied": run.applied or [],
    }


def _call_run(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    return run_view(db, settings, _run(db, row, args))


def _call_stop(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    run = _run(db, row, args)
    job = db.get(Job, run.job_id) if run.job_id else None
    if job is None or job.status not in ACTIVE:
        raise ServiceError(409, "이미 끝난 실행입니다.")
    if not job.cancel_requested:
        services.cancel_job(db, user, job.id, via="ui")
    return {}


def active(db: Session, settings: HubSettings, name: str) -> list[dict[str, Any]]:
    """The module's runs going on, and those that ended in the last half minute: what the page is told of by itself."""
    row = _usable(db, name)
    since = utcnow() - timedelta(seconds=30)
    query = (
        select(ModuleRun)
        .join(Job, Job.id == ModuleRun.job_id)
        .where(ModuleRun.module == row.name, Job.status.in_(ACTIVE) | (Job.finished_at > since))
    )
    return [run_view(db, settings, run) for run in db.scalars(query)]


# ---- on the 오토라벨 screen, beside the runs of registered models ------------------------------------


def engines(db: Session) -> list[dict[str, Any]]:
    """The labelers switched on, with the models and settings each said it has on some server: by the file installed
    now when one said so (``current``), else by an earlier one. Nothing is asked of any server here."""
    out = []
    for row in db.scalars(select(Module).where(Module.enabled.is_(True)).order_by(Module.title, Module.name)):
        if problem(row):
            continue
        asked = db.scalars(select(ModuleDescription).where(ModuleDescription.module == row.name))
        asked = list(asked)
        said = [d for d in asked if d.description]
        said.sort(key=lambda d: (d.blob != row.blob, bool(d.error), d.node_id))
        known = said[0].description if said else {}
        # where each model's file is: as the server said, and since then where a run with it went well
        ready = {d.node_id: {str(m["id"]) for m in d.description.get("models") or [] if m.get("ready")} for d in said}
        ran = select(Job.node_id, ModuleRun.request).join(Job, Job.id == ModuleRun.job_id)
        for node_id, request in db.execute(ran.where(ModuleRun.module == row.name, Job.status == "succeeded")):
            ready.setdefault(node_id, set()).update((request or {}).get("models") or [])
        env = _manifest(row).environment
        asking, failed = [], []
        for one in asked:  # a server being asked now: the first time it installs the environment, which takes minutes
            job = db.get(Job, one.job_id) if one.job_id else None
            if job is not None and job.status in ACTIVE:
                asking.append({"server": one.node_id, "job": job.id})
            elif one.blob == row.blob and (one.error or job is None or job.status != "succeeded"):
                why = one.error or (job.error if job is not None else "") or "멈췄습니다."
                failed.append({"server": one.node_id, "error": why, "job": one.job_id})
        out.append(
            {
                "name": row.name,
                "title": row.title,
                "version": row.version,
                "description": str((row.manifest or {}).get("description") or ""),
                "models": known.get("models") or [],
                "settings": known.get("settings") or [],
                "current": bool(said) and said[0].blob == row.blob,
                "servers": [d.node_id for d in said if d.blob == row.blob],  # those that said it themselves
                "ready": {node_id: sorted(ids) for node_id, ids in ready.items() if node_id},
                "asking": asking,
                "failed": failed,
                # what a server installs before its first run
                "environment": {"packages": len(env.requirements), "torch": env.torch},
            }
        )
    return out


def run_rows(
    db: Session, settings: HubSettings, project_id: str = "", only: ModuleRun | None = None
) -> list[dict[str, Any]]:
    """Runs as the 오토라벨 screen lists them (``autolabel._rows``), of every labeler, switched on or not: what is
    in the records stays to be seen."""
    query = select(ModuleRun, Job).outerjoin(Job, Job.id == ModuleRun.job_id).order_by(ModuleRun.created_at.desc())
    if only is not None:
        query = query.where(ModuleRun.id == only.id)
    elif project_id:
        query = query.where(ModuleRun.project_id == project_id)
    found = db.execute(query.limit(MAX_LISTED)).all()
    if not found:
        return []
    named = lambda table, ids: {r.id: r for r in db.scalars(select(table).where(table.id.in_(ids)))}  # noqa: E731
    projects = named(Project, {run.project_id for run, _ in found})
    datasets = named(Dataset, {run.dataset_id for run, _ in found})
    releases = named(Release, {run.release_id for run, _ in found})
    installed = {row.name: row for row in db.scalars(select(Module))}
    called: dict[tuple[str, str], str] = {}  # what a labeler calls its models
    for known in db.scalars(select(ModuleDescription)):
        for model in (known.description or {}).get("models") or []:
            called[known.module, str(model["id"])] = str(model.get("name") or model["id"])
    users, nodes, now = _usernames(db), services.node_name_map(db), utcnow()
    out = []
    for run, job in found:
        state = job.status if job is not None else "failed"
        release, row, request = releases.get(run.release_id), installed.get(run.module), run.request or {}
        took = None
        if job is not None and job.started_at and (job.finished_at or state == "running"):
            took = round(((job.finished_at or now) - job.started_at).total_seconds(), 1)
        project, dataset = projects.get(run.project_id), datasets.get(run.dataset_id)
        out.append(
            {
                "id": run.id,
                "kind": "engine",
                "name": run.name,
                "module": {
                    "name": run.module,
                    "title": row.title if row is not None else run.module,
                    "enabled": row is not None and row.enabled and not problem(row),  # else its result cannot be opened
                },
                "models": [called.get((run.module, m), m) for m in request.get("models") or []],
                "model_ids": list(request.get("models") or []),
                "labels": [entry["name"] for entry in request.get("labels") or []],
                "compare": (request.get("compare") or {}).get("mode"),
                "job_id": run.job_id,
                "status": state,
                "error": (run.error or job.error or "")[:500] if job is not None and state == "failed" else None,
                "wait_reason": services.explain_wait(db, settings, job) if job is not None and state == "queued" else None,
                "duration_s": took,
                "node_name": nodes.get(job.node_id or job.target_node_id or "") if job is not None else None,
                "gpus": len(request.get("gpus") or []),
                "gpu_indices": list(job.gpu_indices or []) if job is not None else [],
                "created_at": iso(run.created_at),
                "finished_at": iso(job.finished_at) if job is not None and job.finished_at else None,
                "started_by": users.get(run.created_by or ""),
                "via": job.created_via if job is not None else None,
                "project": {"id": project.id, "name": project.name} if project else None,
                # what a registered model's run has and this one has not
                "model": None,
                "set": None,
                "set_gone": False,
                "current": False,
                "dataset": {"id": dataset.id, "name": dataset.name} if dataset else None,
                "release": (
                    {"id": release.id, "version": release.version, "draft": release.status == "draft"} if release else None
                ),
                "result": run.summary or None,
                "paint_unsure": run.paint_unsure,
                "reached": run.progress or None,  # the last it said of its progress, also once it has ended
                "applied": sum(1 for a in run.applied or [] if not a.get("undone")),
                "dropped": run.dropped_at is not None,
            }
        )
    return out


# ---- a run's images and what people decide -------------------------------------------------------


def _filter(query: Any, wanted: str) -> Any:
    kind, _, value = wanted.partition(":")
    if kind == "findings" and value:
        if value not in KINDS:
            raise ServiceError(400, f"모르는 종류입니다: {value}")
        return query.where(ModuleRunItem.kinds.contains(f",{value},", autoescape=True))
    if kind == "label" and value.isdigit():
        return query.where(ModuleRunItem.classes.contains(f",{int(value)},", autoescape=True))
    if wanted not in FILTERS:
        raise ServiceError(400, f"모르는 거르기입니다: {wanted}")
    if wanted == "unsure":
        return query.where(ModuleRunItem.unsure > 0)
    if wanted == "findings":
        return query.where(ModuleRunItem.found > 0)
    if wanted == "decided":
        return query.where(ModuleRunItem.decided_at.is_not(None))
    if wanted == "empty":
        return query.where(ModuleRunItem.labels == 0)
    return query


def _call_images(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    return images_of(db, settings, _run(db, row, args), args)


def images_of(db: Session, settings: HubSettings, run: ModuleRun, args: dict[str, Any]) -> dict[str, Any]:
    """A page of a run's images with what it answered (``filter``: docs/MODULES.md)."""
    wanted = _text(args, "filter") or "all"
    offset = _count(args, "offset", 0, 0, 10**9)
    limit = _count(args, "limit", 50, 1, MAX_IMAGES)
    query = _filter(select(ModuleRunItem.item_id).where(ModuleRunItem.run_id == run.id, ModuleRunItem.done), wanted)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    ids = list(db.scalars(query.order_by(ModuleRunItem.item_id).offset(offset).limit(limit)))
    rows = db.execute(
        select(ModuleRunItem, Item)
        .join(Item, Item.id == ModuleRunItem.item_id)
        .where(ModuleRunItem.run_id == run.id, ModuleRunItem.item_id.in_(ids))
        .order_by(ModuleRunItem.item_id)
    )
    items = [
        {
            **_picture(settings, item),
            "row": {"id": str(item.id), **(member.row or {})},
            "findings": member.findings or [],
            "decision": member.decision,
        }
        for member, item in rows
    ]
    return {"total": total, "items": items}


def _call_decide(db: Session, settings: HubSettings, user: User, row: Module, args: dict[str, Any]) -> dict[str, Any]:
    """Keep what a person decided for one image (null: back to what the module answered)."""
    run = _run(db, row, args)
    image = _text(args, "image")
    member = db.get(ModuleRunItem, (run.id, int(image))) if image.isdigit() else None
    if member is None or not member.done:
        raise ServiceError(404, "이 실행의 결과에 없는 이미지입니다.")
    decision = args.get("decision")
    if decision is None:
        member.decision, member.decided_by, member.decided_at = None, None, None
        labels = (member.row or {}).get("labels") or []
    else:
        if not isinstance(decision, dict):
            raise ServiceError(400, "정한 것의 형식이 올바르지 않습니다.")
        count = len((run.request or {}).get("labels") or [])
        try:
            labels = _boxes(decision.get("labels") or [], 5, count, "labels")
            hide = _boxes(decision.get("hide") or [], 4, count, "hide")
            still = decision.get("open") or []  # labels it came with that still have no name: which of ``unsure``
            was = (member.row or {}).get("was") or []
            if not isinstance(still, list) or not all(_index(n, len(was)) and was[n] for n in still):
                raise BadResult("open은 이름을 못 정한 기존 라벨(was)의 unsure 순번 목록이어야 합니다")
        except BadResult as e:
            raise ServiceError(400, str(e)) from e
        member.decision = {"labels": labels, "hide": hide, **({"open": sorted(set(still))} if still else {})}
        member.decided_by, member.decided_at = user.id, utcnow()
    member.labels, member.classes = len(labels), _listed(b[0] for b in labels)
    _note(run, member)
    db.flush()
    findings.judge_again(db, findings._of_module(run), [member.item_id])
    return {}


# ---- the server's side ---------------------------------------------------------------------------


class BadResult(ValueError):
    """A line of the module's result that does not say what the contract says it does."""


def _boxes(value: Any, size: int, classes: int, what: str) -> list[list[float]]:
    """Boxes as the contract writes them: ``size`` 5 with a label's number in front, 6 with a score behind too,
    4 only the place. Numbers are finite and places lie in 0..1."""
    if not isinstance(value, list):
        raise BadResult(f"{what}이(가) 목록이 아닙니다")
    if len(value) > MAX_BOXES:
        raise BadResult(f"{what}이(가) {MAX_BOXES:,}개를 넘습니다")
    out = []
    for box in value:
        if not isinstance(box, list) or len(box) != size:
            raise BadResult(f"{what}의 박스는 숫자 {size}개여야 합니다")
        if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in box):
            raise BadResult(f"{what}에 숫자가 아닌 값이 있습니다")
        place = box if size == 4 else box[1:5]
        if any(not -1e-4 <= v <= 1.0001 for v in place):
            raise BadResult(f"{what}의 좌표가 0~1 밖입니다: {place}")
        if size > 4:
            if box[0] != int(box[0]) or not 0 <= box[0] < classes:
                raise BadResult(f"{what}에 없는 라벨 번호가 있습니다: {box[0]} (라벨은 {classes}개)")
            box = [int(box[0]), *box[1:]]
        if size == 6 and not 0 <= box[5] <= 1:
            raise BadResult(f"{what}의 점수가 0~1 밖입니다: {box[5]}")
        out.append(box)
    return out


def _index(value: Any, count: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < count


def _share(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


def _listed(values: Any) -> str:
    """``,0,3,``: what a LIKE finds whole entries in."""
    found = sorted({str(v) for v in values})
    return f",{','.join(found)}," if found else ","


# what labels.jsonl and findings.jsonl may hold (docs/MODULES.md); anything else is left out, and said so once
ROW_FIELDS = {
    "id", "error", "labels", "scores", "by", "unsure", "among", "was", "hide", "seen", "paint_unsure", "findings",
}  # fmt: skip
FINDING_FIELDS = {"id", "kind", "score", "box", "label", "to", "word"}


def _unknown(row: dict[str, Any]) -> set[str]:
    """The fields of an answer the contract does not name."""
    found = {str(k)[:64] for k in row if k not in ROW_FIELDS}
    for f in row.get("findings") or []:
        if isinstance(f, dict):
            found |= {f"findings.{str(k)[:64]}" for k in f if k not in FINDING_FIELDS}
    return found


def _beside(row: dict[str, Any], key: str, count: int, fits: Callable[[Any], bool], what: str) -> list[Any]:
    """A list as long as ``unsure``, each entry null or as it should be (left out: all null)."""
    value = row.get(key)
    if value is None:
        return [None] * count
    if not isinstance(value, list) or len(value) != count:
        raise BadResult(f"{key}와 unsure의 개수가 다릅니다")
    if not all(v is None or fits(v) for v in value):
        raise BadResult(f"{key}에는 {what}이(가) 있어야 합니다")
    return value


def _clean_row(row: Any, classes: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One image's answer and its findings, checked; fields the contract does not name are left out."""
    if not isinstance(row, dict):
        raise BadResult("한 줄이 이미지 하나의 결과가 아닙니다")
    if row.get("error"):
        return {"error": str(row["error"])[:500]}, []
    labels = _boxes(row.get("labels") if "labels" in row else None, 5, classes, "labels")
    scores = row.get("scores") or [None] * len(labels)
    by = row.get("by") or ["model"] * len(labels)
    if not isinstance(scores, list) or not isinstance(by, list) or len(scores) != len(labels) or len(by) != len(labels):
        raise BadResult("labels, scores, by의 개수가 다릅니다")
    for score in scores:
        if score is not None and not _share(score):
            raise BadResult(f"scores의 값이 0~1 밖입니다: {score}")
    seen = row.get("seen") or []
    if not isinstance(seen, list) or not all(_index(n, classes) for n in seen):
        raise BadResult(f"seen에 없는 라벨 번호가 있습니다: {seen} (라벨은 {classes}개)")
    unsure = _boxes(row.get("unsure") or [], 6, classes, "unsure")
    numbers = lambda v: isinstance(v, list) and len(v) > 0 and all(_index(n, classes) for n in v)  # noqa: E731
    among = _beside(row, "among", len(unsure), numbers, "라벨 번호의 목록 또는 null")
    was = _beside(row, "was", len(unsure), lambda v: isinstance(v, str) and v != "", "기존 클래스의 이름 또는 null")
    clean = {
        "labels": labels,
        "scores": scores,
        "by": ["original" if b == "original" else "model" for b in by],
        "unsure": unsure,
        # of the unsure boxes, the labels the image came with: the numbers each may have, and the class it had
        **({"among": among} if any(among) else {}),
        **({"was": was} if any(was) else {}),
        "hide": _boxes(row.get("hide") or [], 4, classes, "hide"),
        "seen": sorted(set(seen)),
        # whether this image's unsure boxes are to be hidden or only shown, whatever the run's result says of all
        **({"paint_unsure": row["paint_unsure"]} if isinstance(row.get("paint_unsure"), bool) else {}),
    }
    findings = []
    for f in row.get("findings") or []:
        if not isinstance(f, dict):
            raise BadResult("findings의 한 줄이 올바르지 않습니다")
        if f.get("kind") not in KINDS:
            continue  # a kind this BADAMOA does not know yet
        (box,) = _boxes([f.get("box")], 4, classes, "findings")
        label, to, score = f.get("label"), f.get("to"), f.get("score")
        if label is not None and not _index(label, len(labels)):
            raise BadResult(f"findings가 없는 라벨을 가리킵니다: {label} (이 이미지의 라벨은 {len(labels)}개)")
        if to is not None and not _index(to, classes):
            raise BadResult(f"findings에 없는 라벨 번호가 있습니다: {to} (라벨은 {classes}개)")
        if not _share(score):
            raise BadResult(f"findings의 점수가 0~1 밖입니다: {score}")
        word = f.get("word")  # what is seen there when it is none of the labels
        said = {"word": word[:128]} if isinstance(word, str) and word else {}
        findings.append({"kind": f["kind"], "score": score, "box": box, "label": label, "to": to, **said})
    return clean, findings


def running_job(db: Session, node: Node, job_id: str) -> Job:
    job = db.get(Job, job_id)
    if job is None or job.node_id != node.id or job.type != "module.run" or job.status != "running":
        raise ServiceError(404, "이 서버에서 실행 중인 모듈 작업이 아닙니다.")
    return job


def running_run(db: Session, node: Node, job_id: str) -> ModuleRun:
    run = db.scalar(select(ModuleRun).where(ModuleRun.job_id == running_job(db, node, job_id).id))
    if run is None:
        raise ServiceError(404, "이 작업에 연결된 모듈 실행이 없습니다.")
    return run


def manifest(db: Session, node: Node, job_id: str, after: int = 0, limit: int = PAGE) -> dict[str, Any]:
    """A page of the run's images with their labels now, noted as what the module read."""
    run = running_run(db, node, job_id)
    release = db.get(Release, run.release_id)
    if release is None:
        raise ServiceError(404, "모듈을 돌릴 버전이 없어졌습니다.")
    limit = max(1, min(limit, PAGE))
    write_lock(db)
    page = training.release_manifest(db, node, release, after, limit)
    ids = [entry["id"] for entry in page["items"]]
    db.execute(delete(ModuleRunItem).where(ModuleRunItem.run_id == run.id, ModuleRunItem.item_id.in_(ids)))
    rows = db.execute(
        select(ReleaseItem.item_id, ReleaseItem.split, ReleaseItem.revision_id).where(
            ReleaseItem.release_id == release.id, ReleaseItem.item_id.in_(ids)
        )
    ).all()
    if rows:
        db.execute(
            insert(ModuleRunItem),
            [{"run_id": run.id, "item_id": i, "split": s, "revision_id": r} for i, s, r in rows],
        )
    return page


def report(db: Session, node: Node, job_id: str, progress: dict[str, Any] | None, live: dict[str, Any] | None) -> None:
    run = running_run(db, node, job_id)
    if progress is not None:
        numbers = {k: progress[k] for k in ("done", "total") if isinstance(progress.get(k), int | float)}
        words = {k: str(progress.get(k) or "")[:64] for k in ("stage", "model")}
        # fetching weights: done and total are MB, not images
        run.progress = {**words, **numbers, **({"download": True} if progress.get("download") is True else {})}
    if live is not None and str(live.get("image") or "").isdigit():
        classes = len((run.request or {}).get("labels") or [])
        try:
            boxes = _boxes(live.get("boxes") or [], 6, classes, "boxes")
        except BadResult:
            return  # a preview: not worth failing the run for
        run.live = {"image": str(live["image"]), "model": str(live.get("model") or "")[:64], "boxes": boxes}


def take_rows(db: Session, node: Node, job_id: str, rows: list[dict[str, Any]]) -> tuple[int, list[str]]:
    """A batch of the module's answers. Sending the same batch again changes nothing. Returns how many were kept, and
    the names of the fields that were not (the contract does not know them), for the job's log."""
    run = running_run(db, node, job_id)
    if len(rows) > MAX_ROWS:
        raise ServiceError(400, f"한 번에 {MAX_ROWS:,}줄까지 보낼 수 있습니다.")
    classes = len((run.request or {}).get("labels") or [])
    ready, unknown = [], set()
    for row in rows:
        image = str(row.get("id") or "") if isinstance(row, dict) else ""
        try:
            clean, said = _clean_row(row, classes)
        except BadResult as e:
            raise ServiceError(400, f"모듈의 결과가 규격과 다릅니다 (이미지 {image or '?'}): {e}.") from e
        ready.append((image, clean, said))
        unknown |= _unknown(row)
    ids = [int(image) for image, _, _ in ready if image.isdigit()]
    write_lock(db)
    query = select(ModuleRunItem).where(ModuleRunItem.run_id == run.id, ModuleRunItem.item_id.in_(ids))
    members = {str(m.item_id): m for m in db.scalars(query)}
    for image, clean, said in ready:
        member = members.get(image)
        if member is None:
            raise ServiceError(400, f"모듈의 결과가 규격과 다릅니다: 보낸 적 없는 이미지입니다 (id {image[:64] or '없음'}).")
        labels = clean.get("labels") or []
        member.row, member.findings, member.done = clean, said, True
        member.labels, member.unsure, member.found = len(labels), len(clean.get("unsure") or []), len(said)
        member.classes, member.kinds = _listed(b[0] for b in labels), _listed(f["kind"] for f in said)
        _note(run, member)
    answered = [members[image] for image, _, _ in ready]
    origins = _Origins(db, run, answered, {})
    for member in answered:
        member.lost = origins.lost(member)
    db.flush()
    findings.look(db, findings._of_module(run), {m.item_id: m.revision_id for m in answered})
    return len(ready), sorted(unknown)


def finish(db: Session, node: Node, job_id: str, body: dict[str, Any]) -> None:
    """The module ended well: its summary (a run) or what it said it can do (describe)."""
    job = running_job(db, node, job_id)
    if (job.params or {}).get("action") == "describe":
        known = db.scalar(select(ModuleDescription).where(ModuleDescription.job_id == job.id))
        if known is None:
            return  # the module was taken out or replaced meanwhile
        said = body.get("description")
        if not isinstance(said, dict) or not isinstance(said.get("models"), list):
            raise ServiceError(400, "모듈이 무엇을 할 수 있는지 알리지 않았습니다 (describe에 models가 없음).")
        if said.get("contract") != module_format.CONTRACT:
            raise ServiceError(400, module_format.why_not(said.get("contract")))
        known.description = {
            "contract": said["contract"],
            "module": said.get("module") or {},
            "models": [m for m in said["models"] if isinstance(m, dict) and m.get("id")],
            "settings": [s for s in said.get("settings") or [] if isinstance(s, dict) and s.get("key")],
        }
        known.error = ""
        return
    run = running_run(db, node, job_id)
    summary = body.get("summary") if isinstance(body.get("summary"), dict) else {}
    db.flush()
    answered = db.scalar(
        select(func.count()).select_from(ModuleRunItem).where(ModuleRunItem.run_id == run.id, ModuleRunItem.done)
    )
    everything = db.scalar(select(func.count()).select_from(ModuleRunItem).where(ModuleRunItem.run_id == run.id))
    # images the module did not answer for (gone from the server, or left out): said beside its own numbers
    run.summary = {**summary, "unanswered": int(everything or 0) - int(answered or 0)}
    run.paint_unsure = body.get("paint_unsure") is not False
    run.live = {}


def fail(db: Session, node: Node, job_id: str, message: str) -> None:
    """Why the module's work failed, in its own words: kept for the screen (the job itself fails right after)."""
    job = running_job(db, node, job_id)
    message = message.strip()[:4000]
    known = db.scalar(select(ModuleDescription).where(ModuleDescription.job_id == job.id))
    if known is not None:
        known.error = message
    run = db.scalar(select(ModuleRun).where(ModuleRun.job_id == job.id))
    if run is not None:
        run.error = message


# ---- putting a result into the dataset -----------------------------------------------------------

_applying: set[str] = set()
_applying_lock = threading.Lock()


def _nameless(member: ModuleRunItem) -> dict[int, str]:
    """The labels an image came with that still have no name: which of ``unsure`` → the class each had. A person who
    decided about the image may have left some of them open."""
    row, decided = member.row or {}, member.decision
    was = {n: str(old) for n, old in enumerate(row.get("was") or []) if old}
    return was if decided is None else {n: was[n] for n in decided.get("open") or [] if n in was}


def _own_hides(member: ModuleRunItem) -> list[list[float]]:
    """The places somebody asked to hide: as decided, else as answered. Labels still without a name are no such
    place, though a decision lists them among its own."""
    row, decided = member.row or {}, member.decision
    if decided is None:
        return row.get("hide") or []
    open_ = [row["unsure"][n][1:5] for n in _nameless(member)]
    return [b for b in decided.get("hide") or [] if not any(_near(b, o) for o in open_)]


def _note(run: ModuleRun, member: ModuleRunItem) -> None:
    """Keep beside an image's answer whether it has places to hide, unsure boxes nobody decided about, and labels
    that were there and have no name among the run's."""
    row, named = member.row or {}, {entry["name"] for entry in (run.request or {}).get("labels") or []}
    was = row.get("was") or []
    loose = sum(1 for n in range(len(row.get("unsure") or [])) if n >= len(was) or not was[n])
    loose = loose if member.decision is None else 0
    said = row.get("paint_unsure")  # its own word before the result's, which comes last
    member.hides = bool(_own_hides(member)) or (loose > 0 and said is True)
    member.open = loose > 0 and said is None
    member.unnamed = sum(1 for old in _nameless(member).values() if old not in named)


def _to_hide(run: ModuleRun, member: ModuleRunItem, classes: Any) -> list[list[float]]:
    """The places to hide a run's answer leaves on an image, ``[label's number or -1, cx, cy, w, h]``: those asked
    for, the unsure boxes nobody decided about, and the labels that were there and have no name, unless their old
    class is one of ``classes`` (the names where the result goes): these stay labels (``_kept_names``)."""
    row = member.row or {}
    unsure, was = row.get("unsure") or [], row.get("was") or []
    places = []
    if member.decision is None and row.get("paint_unsure", run.paint_unsure):
        places = [b for n, b in enumerate(unsure) if n >= len(was) or not was[n]]
    places += [unsure[n] for n, old in _nameless(member).items() if old not in classes]
    return [[int(b[0]), *b[1:5]] for b in places] + [[-1, *b[:4]] for b in _own_hides(member)]


def _kept_names(member: ModuleRunItem, classes: Any) -> list[list[Any]]:
    """The labels that were there, could not be named, and stay what they were: ``[class name, cx, cy, w, h]``."""
    unsure = (member.row or {}).get("unsure") or []
    return [[old, *unsure[n][1:5]] for n, old in _nameless(member).items() if old in classes]


def _answer(member: ModuleRunItem) -> tuple[list[list[float]], list[int]]:
    """An image's labels as decided, else as the module left them, and the labels the module looked for everywhere:
    its word even when a person decided, who looked at what it showed and not for more."""
    row, decided = member.row or {}, member.decision
    return (decided if decided is not None else row).get("labels") or [], list(row.get("seen") or [])


class _Origins:
    """Where the labels a run leaves on its images came from, the same for the work in progress and a new version:
    the person who decided; the labels the module read, where it left them as they were (under the names it was told
    to give them); else the module."""

    def __init__(
        self, db: Session, run: ModuleRun, members: list[ModuleRunItem], people: dict[str, str]
    ) -> None:
        self.run, self.people = run, people
        self.names = [entry["name"] for entry in run.request["labels"]]
        self.map = (run.request.get("compare") or {}).get("map") or {}
        wanted = [m.revision_id for m in members]
        self.read = {r.id: r for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_(wanted)))}
        spaces = db.scalars(select(LabelSpace).where(LabelSpace.id.in_({r.label_space_id for r in self.read.values()})))
        self.spaces = {s.id: {int(c["id"]): str(c["name"]) for c in s.classes} for s in spaces}

    def _as_read(self, revision: LabelRevision) -> list[list[Any]]:
        """The labels read, by the run's names: what it answers when it changes nothing. A class it neither looked
        for nor was told about is no part of its answer; one that may become several keeps its name, or none fits."""
        out = []
        for box in revision.boxes or []:
            old = self.spaces.get(revision.label_space_id, {}).get(int(box[0]), "")
            new = self.map.get(old) or ([old] if old in self.names else "hide")
            if new != "hide":
                out.append([new[0] if len(new) == 1 else old, *box[1:5]])
        return out

    def lost(self, member: ModuleRunItem) -> int:
        """How many of the labels the module was to compare its answer neither holds nor accounts for (as a label
        without a name, or a place to hide). None may go without a word: a result with any is not put in."""
        row = member.row or {}
        read = self.read.get(member.revision_id)
        if not self.run.request.get("compare") or member.decision is not None or not member.done or row.get("error"):
            return 0
        names = self.spaces.get(read.label_space_id, {}) if read is not None else {}
        due = {
            tuple(b[:5])
            for b in (read.boxes or [] if read is not None else [])
            if self.map.get(names.get(int(b[0]), ""), "hide") != "hide" and min(b[3], b[4]) > drafts.MIN_SIDE
        }
        there = sum(1 for by in row.get("by") or [] if by == "original") + sum(1 for old in row.get("was") or [] if old)
        if there >= len(due):
            return 0
        there += sum(1 for b in due if any(_near(b[1:], h) for h in row.get("hide") or []))
        return max(0, len(due) - there)

    def as_read(self, member: ModuleRunItem, current: LabelRevision) -> bool:
        """The image still has the labels the module read: that revision, or the one made of it when classes were added
        to the work in progress (``drafts._note_what_was_looked_for``: the same labels, once more)."""
        read = self.read.get(member.revision_id)
        if current.id == member.revision_id:
            return True
        again = read is not None and current.parent_id == read.id and current.source == read.source
        return again and _alike(current.boxes or [], read.boxes or []) and _alike(current.hidden or [], read.hidden or [])

    def as_given(self, member: ModuleRunItem, boxes: list[list[float]], space: LabelSpace) -> list[list[float]]:
        """The labels as stored (``drafts.clean_boxes``); one lying exactly where a label the module read did keeps
        that one's numbers, also where it reaches over the image's edge a little."""
        read = self.read.get(member.revision_id)
        given = [b[1:5] for b in read.boxes or []] if read is not None else []
        out: list[list[float]] = []
        for box in boxes:
            same = next((g for g in given if _near(box[1:5], g)), None)
            out += [[int(box[0]), *same]] if same else drafts.clean_boxes([box], space, "detect", 6)
        return out

    def of(
        self, member: ModuleRunItem, labels: list[list[float]], kept: list[list[Any]], whole: bool
    ) -> tuple[str, str | None]:
        """(source, who made it) of an image's labels, ``kept`` those that stay under their old name. ``whole``:
        every class counts as looked for."""
        if member.decision is not None:
            return f"human:{self.people.get(member.decided_by or '', '?')}", member.decided_by
        read = self.read.get(member.revision_id)
        if read is not None:
            answered = member.done and not (member.row or {}).get("error")
            same = _alike([[self.names[int(b[0])], *b[1:5]] for b in labels] + kept, self._as_read(read))
            # nobody had labelled it: finding nothing is the module's word as soon as that makes it background
            if not answered or (same and not (read.state == "unlabelled" and whole)):
                return read.source, read.created_by
        # nobody's: whoever put the result in did not look at this image (``applied`` and the audit log name them)
        return f"model:{self.run.module} {self.run.version}", None

    def hidden(self, member: ModuleRunItem, mapped: list[int], numbers: dict[str, int]) -> list[list[float]]:
        """The places to hide of an image, by the classes it goes in with (``mapped``: the run's labels' ids there,
        ``numbers``: every class's). Those it had before the run stay, except of the labels the run looked for: of
        these the answer says it anew."""
        read = self.read.get(member.revision_id)
        answered = member.decision is not None or (member.done and not (member.row or {}).get("error"))
        before = []
        for place in (read.hidden or []) if read is not None else []:
            name = self.spaces.get(read.label_space_id, {}).get(int(place[0]), "")
            if answered and (name in self.names or self.map.get(name)):
                continue
            before.append([numbers.get(name, -1), *place[1:5]])
        places = _to_hide(self.run, member, numbers)
        return before + [[mapped[int(b[0])] if b[0] >= 0 else -1, *b[1:]] for b in places]


def _near(a: Any, b: Any) -> bool:
    """The same place (``cx, cy, w, h``), but for rounding."""
    return all(abs(x - y) < 1e-4 for x, y in zip(a, b, strict=True))


def _alike(a: list[list[Any]], b: list[list[Any]]) -> bool:
    """The same boxes in any order, but for rounding."""
    if len(a) != len(b):
        return False
    if a == b:
        return True
    left = list(b)
    for box in a:
        near = (o for o in left if o[0] == box[0] and _near(o[1:5], box[1:5]))
        match = next(near, None)
        if match is None:
            return False
        left.remove(match)
    return True


def _ids(db: Session, run_id: str, after: int, answered: bool, decided: bool = False) -> list[int]:
    query = select(ModuleRunItem.item_id).where(ModuleRunItem.run_id == run_id, ModuleRunItem.item_id > after)
    if decided:
        query = query.where(ModuleRunItem.decided_at.is_not(None))
    if answered:
        query = query.where(ModuleRunItem.done)
    return list(db.scalars(query.order_by(ModuleRunItem.item_id).limit(BATCH)))


def _members(db: Session, run_id: str, ids: list[int]) -> list[ModuleRunItem]:
    query = select(ModuleRunItem).where(ModuleRunItem.run_id == run_id, ModuleRunItem.item_id.in_(ids))
    return list(db.scalars(query.order_by(ModuleRunItem.item_id)))


def _usernames(db: Session) -> dict[str, str]:
    return dict(db.execute(select(User.id, User.username)).all())


def apply(
    database: Database, user_id: str, name: str, args: dict[str, Any], *, told: Callable[[int], None] | None = None,
    added: list[str] | None = None, decided: bool = False, via: str = "ui",
) -> dict[str, Any]:  # fmt: skip
    """Put a finished run's result into its dataset: the work in progress (``draft``) or a new version. ``name``: the
    module that asks ("": the Hub's own screen, which needs none). ``told``, ``added``, ``decided`` (only the images a
    person decided about in the run): ``module_put.put``."""
    how = _text(args, "as")
    if how not in ("draft", "version"):
        raise ServiceError(400, "넣는 방법은 draft(작업 중에) 또는 version(새 버전으로)입니다.")
    with database.session() as db:
        run = _run(db, _usable(db, name), args) if name else db.get(ModuleRun, _text(args, "id"))
        job = db.get(Job, run.job_id) if run.job_id else None
        if _state(run, job) != "done":
            raise ServiceError(409, "끝까지 돈 실행만 넣을 수 있습니다.")
        run_id = run.id
    with _applying_lock:
        if run_id in _applying:
            raise ServiceError(409, "이 결과를 이미 넣는 중입니다. 끝날 때까지 기다리세요.")
        _applying.add(run_id)
    try:
        _nothing_lost(database, run_id)
        if how == "draft":
            done = _into_draft(database, user_id, run_id, told, decided, newest=not name)
        else:
            done = _into_version(database, user_id, run_id, args)
        with database.session() as db:
            write_lock(db)
            run = db.get(ModuleRun, run_id)
            by = db.get(User, user_id)
            entry = {"as": how, **done, "by": by.username if by else None, "at": iso(utcnow())}
            if added:
                entry["added_classes"] = added
            run.applied = [*(run.applied or []), entry]
            services.audit(db, user_id, via, "module.apply", run_id, module=run.module, **{"as": how}, **done)
        return done
    finally:
        with _applying_lock:
            _applying.discard(run_id)


def _lost_why(lost: int, images: int, names: list[str]) -> str:
    return (
        f"넣을 수 없습니다. 원래 있던 라벨 {lost:,}개가 모듈의 결과에 없고, 왜 빠졌는지도 적혀 있지 않습니다 "
        f"(이미지 {images:,}장, 예: {', '.join(names)}). "
        "그 이미지들을 열어 직접 정하거나, 모듈을 새 버전으로 바꿔 다시 돌리세요."
    )


def _nothing_lost(database: Database, run_id: str) -> None:
    """Before anything is written: every label the module was to compare is in its answer, or accounted for."""
    after = lost = images = 0
    names: list[str] = []
    while True:
        with database.session() as db:
            ids = _ids(db, run_id, after, answered=True)
            if not ids:
                break
            after = ids[-1]
            members = _members(db, run_id, ids)
            origins = _Origins(db, db.get(ModuleRun, run_id), members, {})
            for member in members:
                gone = origins.lost(member)
                if gone:
                    lost, images = lost + gone, images + 1
                    if len(names) < 3:
                        names.append(db.get(Item, member.item_id).file_name)
    if lost:
        raise ServiceError(409, _lost_why(lost, images, names))


def _place(db: Session, run: ModuleRun, newest: bool = False) -> Release:
    """The version a result goes into through its work in progress: the one it ran on, or what became of it. A work
    in progress this run was put into before takes it again, also when a newer version was made since.
    ``newest``: into the newest labels of the dataset, whichever version it ran on (images labelled anew since are left
    alone one by one)."""
    draft = drafts.draft_of(db, run.dataset_id)
    if newest and (there := draft or drafts.latest_ready(db, run.dataset_id)) is not None:
        return there
    if draft is not None and any(a.get("as") == "draft" and a.get("release") == draft.id for a in run.applied or []):
        return draft
    release = db.get(Release, run.release_id)
    if release is None or release.deleted_at is not None:  # a work in progress thrown away since
        release = drafts.draft_of(db, run.dataset_id) or drafts.latest_ready(db, run.dataset_id)
    if release is None:
        raise ServiceError(404, "이 실행의 데이터셋에 버전이 남아 있지 않습니다.")
    _, why = drafts.edit_place(db, release)
    if why:
        raise ServiceError(409, why)
    return release


class MissingClasses(ServiceError):
    """The run's labels have names the dataset has no class for: ``release`` is where they can be added."""

    def __init__(self, release_id: str, names: list[str]) -> None:
        self.release_id, self.names = release_id, names
        super().__init__(
            400,
            f"작업 중에 넣을 수 없습니다. 이 데이터셋의 클래스에 없는 라벨이 있습니다: {', '.join(names)}. "
            "데이터셋에 그 클래스를 더하거나, 라벨 이름을 데이터셋의 클래스에 맞춰 다시 돌리거나, 새 버전으로 만드세요.",
        )


def _draft_plan(
    db: Session, run: ModuleRun, newest: bool = False
) -> tuple[str, list[int], dict[int, set[int]], set[int]]:
    """How a run's result goes into the work in progress, or why it cannot (``ServiceError``): the version it goes
    through; the class of each of the run's labels; old classes the run was told to read as some of its labels, with
    these; the classes it did not look at."""
    release = _place(db, run, newest)
    draft, _ = drafts.edit_place(db, release)  # classes may have been added to the work in progress
    space = db.get(LabelSpace, (draft or release).label_space_id)
    by_name = {str(c["name"]): int(c["id"]) for c in space.classes}
    names = [entry["name"] for entry in run.request["labels"]]
    missing = [n for n in names if n not in by_name]
    if missing:
        raise MissingClasses((draft or release).id, missing)
    mapped = [by_name[n] for n in names]
    compared = (run.request.get("compare") or {}).get("map") or {}
    renamed = {
        by_name[old]: {by_name[n] for n in new}
        for old, new in compared.items()
        if new != "hide" and old in by_name and by_name[old] not in mapped
    }
    return release.id, mapped, renamed, {int(c["id"]) for c in space.classes} - set(mapped) - set(renamed)


def _into_draft(
    database: Database, user_id: str, run_id: str, told: Callable[[int], None] | None = None, decided: bool = False,
    newest: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Into the work in progress. Only images whose labels are still the ones the module read (or that this run put
    there) change, and labels a person fixed only when a person decided in the run too. Classes the run did not
    look at keep their labels. ``told``: how many images are done, after each batch."""
    with database.session() as db:
        release_id, mapped, renamed, kept = _draft_plan(db, db.get(ModuleRun, run_id), newest)
        people = _usernames(db)
    counts = {"images": 0, "labels": 0, "unchanged": 0, "skipped": 0, "partial": 0, "painted": 0, "unnamed": 0}
    after = 0
    while True:
        with database.session() as db:
            write_lock(db)  # what a person saves meanwhile is seen before it is compared
            ids = _ids(db, run_id, after, answered=True, decided=decided)
            if not ids:
                break
            after = ids[-1]
            release = catalog.get_release(db, release_id)
            draft, why = drafts.edit_place(db, release)
            if why:
                raise ServiceError(409, why)
            where = draft or release
            _draft_batch(db, user_id, run_id, ids, where, draft, mapped, renamed, kept, people, counts)
        if told is not None:
            told(len(ids))
        time.sleep(BREATH_S)
    with database.session() as db:
        draft = drafts.draft_of(db, db.get(ModuleRun, run_id).dataset_id)
        return {"release": draft.id if draft is not None else release_id, **counts}


def _draft_batch(
    db: Session, user_id: str, run_id: str, ids: list[int], where: Release, draft: Release | None,
    mapped: list[int], renamed: dict[int, set[int]], kept: set[int], people: dict[str, str], counts: dict[str, int],
) -> None:  # fmt: skip
    run = db.get(ModuleRun, run_id)
    space = db.get(LabelSpace, where.label_space_id)
    now = {
        item_id: revision
        for item_id, revision in db.execute(
            select(ReleaseItem.item_id, LabelRevision)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == where.id, ReleaseItem.item_id.in_(ids))
        )
    }
    fixes: list[drafts.Fix] = []
    members = _members(db, run_id, ids)
    origins = _Origins(db, run, members, people)
    every = {int(c["id"]) for c in space.classes}
    numbers = {str(c["name"]): int(c["id"]) for c in space.classes}
    for member in members:
        current = now.get(member.item_id)
        if current is None:
            counts["skipped"] += 1  # no longer in the dataset
            continue
        if (member.row or {}).get("error") and member.decision is None:
            counts["skipped"] += 1  # the module could not read it: nothing to say about its labels
            continue
        labels, seen = _answer(member)
        stay = [b for b in current.boxes or [] if int(b[0]) in kept]
        named = _kept_names(member, numbers)  # labels it came with that nobody could name stay as they were
        put = [[mapped[int(b[0])], *b[1:5]] for b in labels] + [[numbers[b[0]], *b[1:5]] for b in named]
        boxes = origins.as_given(member, put, space) + stay
        before = set(current.labelled_class_ids or [])
        hidden = drafts.clean_hidden(origins.hidden(member, mapped, numbers), space, "detect")
        looked = {mapped[n] for n in seen}
        looked |= {c for c in before if c in kept or (c in renamed and renamed[c] <= looked)}
        same = _alike(boxes, current.boxes or [])
        if same:  # what was looked for before still was
            boxes, looked = current.boxes or [], looked | before
        source, by = origins.of(member, labels, named, every <= looked)
        ours = member.applied_id is not None and current.id == member.applied_id
        whose = current.origin or "" if current.source.startswith("tidy:") else current.source
        a_persons = whose.startswith("human:") and member.decision is None
        theirs = not ours and (not origins.as_read(member, current) or a_persons)
        as_hidden = _alike(hidden, current.hidden or [])
        if same and as_hidden and looked == before and (theirs or source == current.source):
            counts["painted"] += 1 if _to_hide(run, member, numbers) else 0
            counts["unnamed"] += member.unnamed
            counts["unchanged"] += 1
            continue
        if theirs:
            counts["skipped"] += 1  # someone fixed it since, or before: theirs stays
            continue
        looked_for = sorted(looked)
        fixes.append(drafts.Fix(member.item_id, boxes, source, looked_for, by=by, parent_id=current.id, hidden=hidden))
        counts["painted"] += 1 if _to_hide(run, member, numbers) else 0
        counts["unnamed"] += member.unnamed
        counts["images"] += 1
        counts["labels"] += len(labels) + len(named)
    if not fixes:
        return
    if draft is None:  # the first change makes the work in progress
        draft = drafts._new_draft(db, db.get(User, user_id), where)
    saved = drafts.save_many(db, draft, fixes)
    for member in members:
        if member.item_id in saved:
            member.applied_id = saved[member.item_id]
    db.flush()
    findings.look(db, findings._of_module(run), saved)  # what 검수 has to say of them, while they are at hand


def _version_name(db: Session, dataset: Dataset, wanted: str) -> str:
    version = wanted.strip()
    if not version:
        raise ServiceError(400, "버전 이름을 적으세요.")
    if len(version) > MAX_VERSION:
        raise ServiceError(400, f"버전 이름은 {MAX_VERSION}자까지입니다 (지금 {len(version)}자).")
    if version == drafts.DRAFT:
        raise ServiceError(400, f"'{drafts.DRAFT}'은 버전 이름으로 쓸 수 없습니다.")
    if db.scalar(select(Release.id).where(Release.dataset_id == dataset.id, Release.version == version)):
        raise ServiceError(409, f"{dataset.name} {version} 버전이 이미 있습니다. 다른 이름을 쓰세요.")
    return version


def _into_version(database: Database, user_id: str, run_id: str, args: dict[str, Any]) -> dict[str, Any]:
    """A new version of the dataset whose classes are the run's labels: every image the run read, with its answer
    (one it could not read is there as not labelled yet). Older versions and the work in progress stay as they are."""
    with database.session() as db:
        write_lock(db)
        run = db.get(ModuleRun, run_id)
        dataset = db.get(Dataset, run.dataset_id)
        if dataset is None:
            raise ServiceError(404, "이 실행의 데이터셋이 없어졌습니다.")
        version = _version_name(db, dataset, _text(args, "name", 1000))
        names = [entry["name"] for entry in run.request["labels"]]
        space = catalog._space_for(db, dataset.project_id, [{"id": i, "name": n} for i, n in enumerate(names)])
        ran_on = db.get(Release, run.release_id)
        base = ran_on.base_release_id if ran_on is not None and ran_on.status == "draft" else ran_on and ran_on.id
        release = Release(
            dataset_id=dataset.id,
            version=version,
            label_space_id=space.id,
            base_release_id=base,
            note=f"모듈 {run.module} {run.version}의 실행 '{run.name}'으로 만듦",
            status="building",
            made={"how": ["autolabel"]},
            stats={"module_run": run.id},  # half-made: removed when the Hub starts again
            created_by=user_id,
        )
        db.add(release)
        db.flush()
        release_id = release.id
        people = _usernames(db)
    counts = {"images": 0, "labels": 0, "skipped": 0, "partial": 0, "painted": 0, "unnamed": 0}
    try:
        after = 0
        while True:
            with database.session() as db:
                write_lock(db)
                ids = _ids(db, run_id, after, answered=False)
                if not ids:
                    break
                after = ids[-1]
                _version_batch(db, user_id, run_id, ids, release_id, people, counts)
            time.sleep(BREATH_S)
        if not counts["images"]:
            raise ServiceError(400, "이 실행에는 버전으로 만들 이미지가 없습니다.")
        with database.session() as db:  # only reads: whoever writes does not wait for the counting
            release = db.get(Release, release_id)
            stats = catalog.compute_stats(db, release)
            digest = catalog.release_digest(db, release)
        with database.session() as db:
            write_lock(db)
            release = db.get(Release, release_id)
            mixes.join_in(db, release)
            release.stats, release.digest, release.status, release.created_at = stats, digest, "ready", utcnow()
            services.audit(
                db, user_id, "ui", "release.create", release.id, name=dataset.name, version=version, items=counts["images"]
            )
    except BaseException:
        with database.session() as db:
            _drop_building(db, release_id)
        raise
    return {"release": release_id, "version": version, **counts}


def _version_batch(
    db: Session, user_id: str, run_id: str, ids: list[int], release_id: str, people: dict[str, str], counts: dict[str, int]
) -> None:
    run = db.get(ModuleRun, run_id)
    release = db.get(Release, release_id)
    space = db.get(LabelSpace, release.label_space_id)
    fixes = []
    members = _members(db, run_id, ids)
    origins = _Origins(db, run, members, people)
    numbers = {str(c["name"]): int(c["id"]) for c in space.classes}
    for member in members:
        labels, seen = _answer(member)
        if not member.done or ((member.row or {}).get("error") and member.decision is None):
            counts["skipped"] += 1
        named = _kept_names(member, numbers)
        boxes = origins.as_given(member, labels + [[numbers[b[0]], *b[1:5]] for b in named], space)
        hidden = drafts.clean_hidden(origins.hidden(member, list(range(len(space.classes))), numbers), space, "detect")
        counts["painted"] += 1 if _to_hide(run, member, numbers) else 0
        counts["unnamed"] += member.unnamed
        counts["images"] += 1
        counts["labels"] += len(boxes)
        source, by = origins.of(member, labels, named, len(seen) == len(space.classes))
        fixes.append(drafts.Fix(member.item_id, boxes, source, seen, by=by, parent_id=member.revision_id, hidden=hidden))
    revisions = drafts.revise(db, space, fixes, by_source=True)
    db.execute(
        insert(ReleaseItem),
        [
            {
                "release_id": release_id,
                "item_id": m.item_id,
                "split": m.split,
                "revision_id": revisions[m.item_id].id,
                "state": revisions[m.item_id].state,
                "box_count": revisions[m.item_id].box_count,
            }
            for m in members
        ],
    )


def _drop_building(db: Session, release_id: str) -> None:
    db.execute(delete(ReleaseItem).where(ReleaseItem.release_id == release_id))
    db.execute(delete(Release).where(Release.id == release_id, Release.status == "building"))


def drop_unfinished(db: Session) -> int:
    """At start: versions a Hub that stopped had only half made from a run."""
    half = [
        r.id for r in db.scalars(select(Release).where(Release.status == "building")) if (r.stats or {}).get("module_run")
    ]
    for release_id in half:
        _drop_building(db, release_id)
    return len(half)


# ---- what a screen may ask -----------------------------------------------------------------------

# Every call of the contract but ``hello`` (the page answers it: it knows the theme and the project on screen) and
# ``runs.apply`` (it takes its own sessions: ``apply``).
CALLS: dict[str, Callable[[Session, HubSettings, User, Module, dict[str, Any]], Any]] = {
    "projects.list": _call_projects,
    "datasets.list": _call_datasets,
    "servers.list": _call_servers,
    "module.describe": _call_describe,
    "runs.start": _call_start,
    "runs.list": _call_runs,
    "runs.get": _call_run,
    "runs.stop": _call_stop,
    "runs.images": _call_images,
    "runs.decide": _call_decide,
}


def call(database: Database, settings: HubSettings, user_id: str, name: str, what: str, args: dict[str, Any]) -> Any:
    if what == "runs.apply":
        return apply(database, user_id, name, args)
    handler = CALLS.get(what)
    if handler is None:
        raise ServiceError(404, f"모르는 호출입니다: {what[:64]}")
    with database.session() as db:
        user = db.get(User, user_id)
        if user is None:
            raise ServiceError(401, "로그인이 필요합니다.")
        return handler(db, settings, user, _usable(db, name), args)
