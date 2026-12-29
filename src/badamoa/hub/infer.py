"""추론: put images or videos in, pick models, see what they find.

A model is kept on (``InferSession``: one ``model.serve`` job on a server) so that the next input is answered at
once. Its job is queued, given a GPU and explained like any other; what is different is when it ends:

    nobody used it for ``idle_s``       it is told to stop, and the GPU is free
    another job waits for its GPU       it stops as soon as it has nothing left to answer, not after ``idle_s``
    someone turned it off, or the Hub, the server or the agent died (``badamoa.node.serving``)

A look (``InferLook``) is some inputs with one to three models; each pair is a task a session takes. Sessions are
shared: two people looking with the same model on the same server use one. Inputs are not: an upload and what was
found in it are its owner's alone. Images of a dataset are read where they lie, on the server that has them.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from badamoa.core import films
from badamoa.core import tasks as task_names
from badamoa.core.pictures import MAX_PIXELS, eight_bits
from badamoa.core.protocol import TERMINAL_STATUSES
from badamoa.video import SUFFIXES as VIDEO_SUFFIXES

from . import asks, catalog, modelops, originals, registry, resources, services, training
from .catalog_models import Dataset, Item, LabelRevision, LabelSpace, Project, Release, ReleaseItem, StorageLocation
from .config import HubSettings
from .db import iso, utcnow, write_lock
from .infer_models import InferLook, InferSession, InferTask, InferUpload
from .models import HubSetting, Job, Node, User
from .services import ServiceError
from .train_models import ModelVersion, Run

log = logging.getLogger("badamoa.hub")

SINCE = (0, 125, 0)  # nodes from here on keep a model on
POLICY_KEY = "infer.policy"
# keep_days: uploads and what was looked at go after this long · idle_s: an unused model stays on this long ·
# image_mb, video_gb: the largest file taken
POLICY: dict[str, float] = {"keep_days": 7, "idle_s": 300, "image_mb": 100, "video_gb": 4}
LIMITS = {"keep_days": (1, 90), "idle_s": (5, 3600), "image_mb": (1, 2000), "video_gb": (0.1, 100)}
KEEP_FREE = 5 * 1024**3  # an upload leaves this much of the Hub's disk
MAX_MODELS = 3  # side by side
MAX_INPUTS = 200  # in one look
MAX_PER_NODE = 3  # models on at once on a server; one more turns the longest unused off
RECENT = 20
CONF = 0.05  # asked for once: the screen picks from what comes back
SLOT_WAIT_S = 15  # a job that could start but did not for this long waits for a job slot: an unused model gives its own
ACTIVE = ("queued", "running")
LIVE = ("waiting", "loading", "ready")
TAKEN_OUT = "목록에서 뺐습니다."  # why an answer stopped: not by "멈추기", so putting it back asks for it again
IMAGE_FORMATS = {
    "JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "WEBP": ".webp", "TIFF": ".tif", "GIF": ".gif", "MPO": ".jpg",
}  # fmt: skip
SHOWN_BY_BROWSERS = {".jpg", ".png", ".bmp", ".webp", ".gif"}
VIEW_SIDE = 4096  # a larger picture is shown scaled down to this
_room = threading.Lock()
_coming: dict[str, int] = {}  # uploads on their way: how much room each was promised


# ---- settings, room ------------------------------------------------------------------------------------


def policy(db: Session) -> dict[str, float]:
    row = db.get(HubSetting, POLICY_KEY)
    return {**POLICY, **((row.value if row else None) or {})}


def set_policy(db: Session, user: User, **values: float | None) -> dict[str, float]:
    services.require_admin(user)
    new = policy(db)
    for key, value in values.items():
        if key not in POLICY or value is None:
            continue
        low, high = LIMITS[key]
        if not low <= value <= high:
            raise ServiceError(400, f"{key}는 {low}에서 {high} 사이여야 합니다.")
        new[key] = value
    row = db.get(HubSetting, POLICY_KEY)
    if row is None:
        db.add(HubSetting(key=POLICY_KEY, value=new))
    else:
        row.value = new
    services.audit(db, user.id, "ui", "infer.policy", "", **new)
    return new


def folder(settings: HubSettings, *parts: str) -> Path:
    path = settings.home / "infer" / Path(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def upload_path(settings: HubSettings, row: InferUpload) -> Path:
    return folder(settings, "uploads") / f"{row.id}{row.suffix}"


def view_path(settings: HubSettings, row: InferUpload) -> Path:
    """What the screen shows when a browser cannot show the file itself, or would show something else."""
    return folder(settings, "views") / f"{row.id}.png"


def frames_path(settings: HubSettings, task_id: int) -> Path:
    return folder(settings, "results", str(task_id))


def limits(db: Session, settings: HubSettings, user: User) -> dict[str, Any]:
    rule = policy(db)
    free = shutil.disk_usage(settings.home).free
    mine = db.scalar(select(func.coalesce(func.sum(InferUpload.bytes), 0)).where(InferUpload.user_id == user.id))
    with _room:
        promised = sum(_coming.values())
    return {
        "image_bytes": int(rule["image_mb"] * 1024**2),
        "video_bytes": int(rule["video_gb"] * 1024**3),
        "free_bytes": max(0, free - promised - KEEP_FREE),
        "keep_days": rule["keep_days"],
        "idle_s": rule["idle_s"],
        "max_inputs": MAX_INPUTS,
        "max_models": MAX_MODELS,
        "mine_bytes": int(mine or 0),
        "video_suffixes": list(VIDEO_SUFFIXES),
    }


def usage(db: Session, user: User) -> dict[str, Any]:
    """For an admin: how much people's uploads take, not what they are."""
    services.require_admin(user)
    rows = db.execute(
        select(User.username, func.count(InferUpload.id), func.sum(InferUpload.bytes))
        .join(InferUpload, InferUpload.user_id == User.id)
        .group_by(User.id)
        .order_by(func.sum(InferUpload.bytes).desc())
    ).all()
    people = [{"username": name, "files": files, "bytes": int(size or 0)} for name, files, size in rows]
    return {"policy": policy(db), "bytes": sum(p["bytes"] for p in people), "people": people}


# ---- uploads ---------------------------------------------------------------------------------------------


def _mb(size: float) -> str:
    return f"{size / 1024**3:.1f} GB" if size >= 1024**3 else f"{size / 1024**2:,.0f} MB"


def is_video(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_SUFFIXES


def make_room(db: Session, settings: HubSettings, user: User, ticket: str, name: str, size: int) -> int:
    """Refuse a file before it is sent: too big, or no room for it. Returns the most it may be."""
    rule = limits(db, settings, user)
    video = is_video(name)
    most = rule["video_bytes"] if video else rule["image_bytes"]
    if size > most:
        raise ServiceError(413, f"{name}: {'영상' if video else '이미지'}은 {_mb(most)}까지 올릴 수 있습니다 ({_mb(size)}).")
    if size > rule["free_bytes"]:
        raise ServiceError(507, f"{name}: Hub에 남은 공간이 모자랍니다 ({_mb(size)} 필요, {_mb(rule['free_bytes'])} 남음).")
    with _room:
        _coming[ticket] = max(size, 0)
    return min(most, rule["free_bytes"])


def room_given(ticket: str) -> None:
    with _room:
        _coming.pop(ticket, None)


def _picture_facts(path: Path) -> tuple[str, int, int, bool]:
    """An uploaded picture's suffix by what it is (not by its name), its size as seen, and whether the screen needs
    a copy to show it: a format browsers do not know, more than they should be given, or see-through parts (the
    model sees the colours behind them, and so should the person)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # checked below, in words people understand
    try:
        with Image.open(path) as image:
            suffix = IMAGE_FORMATS.get(image.format or "")
            if suffix is None:
                raise ServiceError(400, f"{image.format} 형식은 열 수 없습니다. JPG, PNG, WEBP, BMP, TIF, GIF만 됩니다.")
            width, height = image.size
            if width * height > MAX_PIXELS:
                raise ServiceError(400, f"이미지가 너무 큽니다 ({width:,}×{height:,}). {MAX_PIXELS:,}화소까지 봅니다.")
            odd = image.mode not in ("RGB", "L", "P", "1") or "transparency" in image.info
            turned = image.getexif().get(0x0112) in (5, 6, 7, 8)
            image.load()
    except ServiceError:
        raise
    except Exception as e:  # noqa: BLE001 - Pillow raises many kinds for a file that is no picture, or a broken one
        raise ServiceError(400, "이미지나 영상으로 읽을 수 없는 파일입니다. 파일이 깨지지 않았는지 확인하세요.") from e
    needs = odd or suffix not in SHOWN_BY_BROWSERS or max(width, height) > VIEW_SIDE
    return suffix, *((height, width) if turned else (width, height)), needs


def _make_view(source: Path, target: Path) -> None:
    from PIL import Image, ImageOps

    with Image.open(source) as image:
        picture = eight_bits(ImageOps.exif_transpose(image)).convert("RGB")
        picture.thumbnail((VIEW_SIDE, VIEW_SIDE))
        picture.save(target, compress_level=3)


def keep_upload(db: Session, settings: HubSettings, user: User, name: str, temp: Path) -> InferUpload:
    """A file that arrived whole: looked at, and kept for its owner."""
    name = re.sub(r"[\x00-\x1f/\\]", "_", name).strip()[-255:] or "파일"
    size = temp.stat().st_size
    if not size:
        raise ServiceError(400, f"{name}: 빈 파일입니다.")
    row = InferUpload(user_id=user.id, name=name, bytes=size)
    needs_view = False
    if is_video(name):
        if wrong := films.problem(temp):
            raise ServiceError(400, wrong)
        row.kind, row.suffix = "video", Path(name).suffix.lower()
    else:
        row.kind = "image"
        row.suffix, row.width, row.height, needs_view = _picture_facts(temp)
    db.add(row)
    db.flush()
    os.replace(temp, upload_path(settings, row))
    if needs_view:
        _make_view(upload_path(settings, row), view_path(settings, row))
    return row


def get_upload(db: Session, user_id: str, upload_id: str) -> InferUpload:
    """Its owner's only: for anyone else there is no such file."""
    row = db.get(InferUpload, upload_id)
    if row is None or row.user_id != user_id:
        raise ServiceError(404, "올린 파일을 찾을 수 없습니다. 지워졌거나 기간이 지났습니다.")
    return row


def upload_view(db: Session, settings: HubSettings, row: InferUpload) -> dict[str, Any]:
    until = row.created_at + timedelta(days=policy(db)["keep_days"])
    return {
        "id": row.id,
        "name": row.name,
        "kind": row.kind,
        "bytes": row.bytes,
        "width": row.width,
        "height": row.height,
        "url": f"/media/infer/{row.id}/{'view' if view_path(settings, row).is_file() else 'file'}",
        "file_url": f"/media/infer/{row.id}/file",
        "until": iso(until),
    }


def list_uploads(db: Session, settings: HubSettings, user: User) -> list[dict[str, Any]]:
    rows = db.scalars(select(InferUpload).where(InferUpload.user_id == user.id).order_by(InferUpload.created_at.desc()))
    return [upload_view(db, settings, row) for row in rows if upload_path(settings, row).is_file()]


def _drop_upload(db: Session, settings: HubSettings, row: InferUpload) -> None:
    """The file, its view, and what was found in it."""
    key = f"upload:{row.id}"
    for task in db.scalars(select(InferTask).where(InferTask.input_key == key)):
        shutil.rmtree(settings.home / "infer" / "results" / str(task.id), ignore_errors=True)
        db.delete(task)
    upload_path(settings, row).unlink(missing_ok=True)
    view_path(settings, row).unlink(missing_ok=True)
    db.delete(row)


def delete_upload(db: Session, settings: HubSettings, user: User, upload_id: str) -> None:
    _drop_upload(db, settings, get_upload(db, user.id, upload_id))


def sweep(db: Session, settings: HubSettings) -> int:
    """What is past its days goes: uploads with what was found in them, looks, files left without a record."""
    before = utcnow() - timedelta(days=policy(db)["keep_days"])
    gone = 0
    for row in db.scalars(select(InferUpload).where(InferUpload.created_at < before)).all():
        _drop_upload(db, settings, row)
        gone += 1
    for look in db.scalars(select(InferLook).where(InferLook.used_at < before)).all():
        _drop_look(db, settings, look)
    db.execute(delete(InferSession).where(InferSession.state == "closed", InferSession.closed_at < before))
    db.flush()
    known = set(db.scalars(select(InferUpload.id)))
    tasks = {str(i) for i in db.scalars(select(InferTask.id))}
    old = time.time() - 24 * 3600
    for place, has in (("uploads", known), ("views", known), ("results", tasks), ("incoming", set())):
        for path in folder(settings, place).iterdir():
            if path.name.split(".")[0] in has or path.stat().st_mtime > old:
                continue
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    return gone


# ---- models that can be picked ------------------------------------------------------------------------------


def mode_for(db: Session, model: ModelVersion) -> tuple[str, Any]:
    """How a model answers: ``serve`` (kept on) when a version that reads its weights has the code, else ``predict``
    (started for every input), else "" with nothing."""
    for mode in ("serve", "predict"):
        try:
            row = modelops.code_for(db, model, mode)
        except ServiceError:
            return "", None
        if row is not None:
            return mode, row
    return "", None


def list_models(db: Session) -> list[dict[str, Any]]:
    """Every model that can be looked with, newest first; the ones that cannot say why."""
    rows = db.execute(
        select(ModelVersion, Project)
        .join(Project, Project.id == ModelVersion.project_id)
        .where(ModelVersion.deleted_at.is_(None), Project.deleted_at.is_(None))
        .order_by(ModelVersion.created_at.desc())
    ).all()
    return [model_ref(db, model, project) for model, project in rows]


def model_ref(db: Session, model: ModelVersion, project: Project | None) -> dict[str, Any]:
    mode, _ = mode_for(db, model)
    trained_on = db.get(Release, model.release_id) if model.release_id else None
    return {
        "what": f"model:{model.id}",
        "id": model.id,
        "name": model.name,
        "version": model.version,
        "task": model.task or "detect",
        "arch": model.arch,
        "library": (model.template or {}).get("title") or model.trainer,
        "aliases": training._aliases(model),
        "project": {"id": project.id, "name": project.name} if project else None,
        "classes": model.classes or [],
        "dataset": trained_on.dataset_id if trained_on is not None else "",  # what it learned from
        "mode": mode,
        "why": "" if mode else "이 모델 종류에는 테스트(predict) 코드가 없습니다.",
        "text": False,
        "deleted": model.deleted_at is not None,
    }


def _ref_of(db: Session, spec: dict[str, Any]) -> dict[str, Any]:
    """A look's model as the screen shows it, also when it was deleted since."""
    what = str(spec["what"])
    if what.startswith("module:"):
        from . import infer_modules

        return infer_modules.model_ref(db, spec)
    model = db.get(ModelVersion, what.partition(":")[2])
    if model is None:
        return {"what": what, "id": "", "name": "지워진 모델", "version": 0, "task": "detect", "arch": "", "library": "",
                "aliases": [], "project": None, "classes": [], "mode": "", "why": "모델이 지워졌습니다.", "text": False,
                "deleted": True}  # fmt: skip
    return model_ref(db, model, db.get(Project, model.project_id))


# ---- where a model runs -----------------------------------------------------------------------------------------


def _since(node: Node) -> bool:
    return asks.answers_questions(node.agent_version or "", SINCE)


def _plan(db: Session, model: ModelVersion, node: Node, gpus: int) -> tuple[dict[str, Any], str]:
    """The job's parameters for a model on a server, or why it cannot run there."""
    mode, row = mode_for(db, model)
    if not mode:
        return {}, "이 모델 종류에는 테스트(predict) 코드가 없습니다."
    manifest = registry.manifest_of(row, model.task or "")
    run = db.get(Run, model.run_id) if model.run_id else None
    try:
        env = registry.environment_for_run(db, manifest, modelops.environment_choice(manifest, run), node, row)
    except ServiceError as e:
        return {}, e.message
    if not (registry.trains(node) or registry.has_role(node, registry.AUTOLABELS)):
        return {}, f"{node.name}은(는) 학습용이나 오토라벨용 서버가 아닙니다."
    if env.get("kind") == "docker":
        docker = (node.info or {}).get("docker")
        if not docker:
            return {}, f"{node.name}에는 Docker가 없습니다."
        if gpus and not docker.get("gpu"):
            return {}, f"{node.name}의 Docker는 GPU를 넘기지 못합니다. CPU로 돌리세요."
    own = modelops._template_of(db, model)
    declared = {**registry.manifest_of(own).params, **manifest.params}
    params = {
        "mode": mode,
        # a test's boxes carry no outlines or keypoints; the code that labels images gives them (not a class list)
        "labels": mode == "predict" and manifest.autolabel and not task_names.same(model.task or "detect", "classify"),
        "model_id": model.id,
        "template": {
            "id": row.id,
            "name": row.name,
            "version": row.version,
            "builtin": row.builtin,
            "sha256": row.blob or "",
            "entrypoint": manifest.entrypoints[mode],
            "task": manifest.task,
        },
        "environment": env,
        "train_params": {k: v for k, v in run.config.items() if k in declared}
        if run
        else ({"imgsz": model.imgsz} if model.imgsz else {}),
        "classes": model.classes or [],
        "weights": {"blob": model.blob, "file_name": model.file_name or "best.pt"},
    }
    return params, ""


def get_model(db: Session, what: str) -> ModelVersion:
    kind, _, model_id = what.partition(":")
    if kind != "model":
        raise ServiceError(400, "모델을 고르세요.")
    return training.get_model(db, model_id)


def places(db: Session, settings: HubSettings, what: str) -> list[dict[str, Any]]:
    """The servers a model can be kept on, and why not the others."""
    found = []
    for node in db.scalars(select(Node).where(Node.enabled.is_(True)).order_by(Node.name)):
        found.append(
            {
                "id": node.id,
                "name": node.name,
                "gpus": len((node.info or {}).get("gpus") or []),
                "why": _why_not(db, settings, what, node),
            }
        )
    return found


def _why_not(db: Session, settings: HubSettings, what: str, node: Node) -> str:
    if services.node_status(node, settings) != "online":
        return "응답 없음"
    if not _since(node):
        need = ".".join(str(n) for n in SINCE)
        return f"노드의 MOA가 {need} 이상이어야 합니다"
    if what.startswith("module:"):
        from . import infer_modules

        return infer_modules.why_not(db, settings, what, node)
    return _plan(db, get_model(db, what), node, 0)[1]


def _homes_of(db: Session, inputs: Iterable[dict[str, Any]]) -> list[str]:
    """The servers where a look's dataset images (and videos) lie, the one with the most first."""
    counts: dict[str, int] = {}
    ids = [int(i["id"]) for i in inputs if i["kind"] == "item"]
    rows = db.execute(
        select(StorageLocation.node_id, func.count(Item.id))
        .join(Item, Item.location_id == StorageLocation.id)
        .where(Item.id.in_(ids))
        .group_by(StorageLocation.node_id)
    ).all()
    for node_id, n in rows:
        counts[node_id] = counts.get(node_id, 0) + int(n)
    for spec in inputs:
        if spec["kind"] == "source" and (location := db.get(StorageLocation, spec["location"])):
            counts[location.node_id] = counts.get(location.node_id, 0) + 1000  # a video is not sent about
    return sorted(counts, key=lambda k: -counts[k])


def _choose(
    db: Session, settings: HubSettings, what: str, wanted: str, inputs: list[dict[str, Any]], device: str
) -> Node:
    """The server for a model: the one asked for, else where the images are, else where it is on already, else the
    server that trained it, else any that can (one with a GPU before one without)."""
    if wanted:
        node = db.get(Node, wanted)
        if node is None:
            raise ServiceError(404, "고른 서버를 찾을 수 없습니다. 목록을 새로 고친 뒤 다시 고르세요.")
        if why := _why_not(db, settings, what, node):
            raise ServiceError(400, f"{node.name}에서는 이 모델을 켤 수 없습니다: {why}")
        return node
    nodes = {n.id: n for n in db.scalars(select(Node).where(Node.enabled.is_(True)).order_by(Node.name))}
    order = _homes_of(db, inputs)
    order += db.scalars(
        select(InferSession.node_id).where(InferSession.what == what, InferSession.state.in_(LIVE))
    ).all()
    if what.startswith("model:"):
        trained = modelops._training_node(db, get_model(db, what))
        order += [trained.id] if trained is not None else []
    with_gpu = [n.id for n in nodes.values() if (n.info or {}).get("gpus")]
    order += [] if device == "cpu" else with_gpu
    order += list(nodes)
    whys: dict[str, str] = {}
    for node_id in dict.fromkeys(order):
        node = nodes.get(node_id)
        if node is None:
            continue
        why = _why_not(db, settings, what, node)
        if not why:
            return node
        whys[node.name] = why
    said = " / ".join(f"{name}: {why}" for name, why in whys.items()) or "켜진 서버가 없습니다."
    raise ServiceError(409, f"이 모델을 켤 수 있는 서버가 없습니다. {said}")


# ---- sessions ------------------------------------------------------------------------------------------------------


def _start_session(
    db: Session, settings: HubSettings, user: User, what: str, node: Node, device: str
) -> InferSession:
    gpus = 0 if device == "cpu" else int(bool((node.info or {}).get("gpus")))
    if what.startswith("module:"):
        from . import infer_modules

        params, why, role = infer_modules.plan(db, what, node, gpus)
    else:
        params, why = _plan(db, get_model(db, what), node, gpus)
        role = registry.TRAINS if registry.trains(node) else registry.AUTOLABELS
    if why:
        raise ServiceError(400, why)
    session = InferSession(
        what=what, node_id=node.id, device="gpu" if gpus else "cpu", mode=params["mode"], created_by=user.id
    )
    db.add(session)
    db.flush()
    job = services.create_job(
        db, user, "model.serve", {**params, "session_id": session.id}, node.id, via="ui", gpus=gpus, role=role,
        need_mb=_memory_for(db, what, node) if gpus else 0,
    )  # fmt: skip
    session.job_id = job.id
    _keep_few(db, session)
    return session


def _memory_for(db: Session, what: str, node: Node) -> int:
    """About how much GPU memory a model needs to answer: what a GPU someone else uses must have unused. Measured:
    0.6 GB for a 40 MB detector, 1.2 GB for a 160 MB one, the library's own share included; with room to spare."""
    if what.startswith("module:"):
        from . import infer_modules

        need = infer_modules.memory_for(db, what, node)
    else:
        need = 1024 + 4 * (get_model(db, what).bytes or 0) / 1024**2
    totals = [g.get("memory_total_mb") or 0 for g in (node.info or {}).get("gpus") or []]
    return int(min(need, 0.8 * max(totals, default=0) or need))


def _keep_few(db: Session, new: InferSession) -> None:
    """Memory is shared too: with more than a few models on, the longest unused goes off."""
    others = db.scalars(
        select(InferSession)
        .where(InferSession.node_id == new.node_id, InferSession.state.in_(LIVE), InferSession.id != new.id)
        .order_by(InferSession.last_used_at)
    ).all()
    extra = len(others) + 1 - MAX_PER_NODE
    for session in others:
        if extra <= 0:
            break
        if not _has_work(db, session.id):
            _close(db, session, "이 서버에 켜 둔 모델이 많아 오래 안 쓴 것부터 껐습니다.")
            extra -= 1


def _has_work(db: Session, session_id: str) -> bool:
    query = select(InferTask.id).where(InferTask.session_id == session_id, InferTask.state.in_(ACTIVE)).limit(1)
    return db.scalar(query) is not None


def _close(db: Session, session: InferSession, why: str) -> None:
    """Tell a session to stop. One waiting for its GPU is taken out of the queue; one that is on hears it at its next
    question, or, busy loading or answering, through its job being cancelled."""
    job = db.get(Job, session.job_id) if session.job_id else None
    session.why = why
    if job is None or job.status in TERMINAL_STATUSES:
        session.state, session.closed_at = "closed", utcnow()
    elif job.status == "queued":
        job.status, job.finished_at = "canceled", utcnow()
        session.state, session.closed_at = "closed", utcnow()
    else:
        if session.state != "ready" or _has_work(db, session.id):
            job.cancel_requested = True
        session.state = "closing"


def turn_off(db: Session, settings: HubSettings, user: User, session_id: str) -> None:
    """Whoever is signed in may turn a model off, unless someone else's inputs are being answered with it."""
    write_lock(db)
    session = db.get(InferSession, session_id)
    if session is None or session.state not in LIVE:
        return
    others = db.scalar(
        select(func.count(InferTask.id))
        .join(InferLook, InferLook.id == InferTask.look_id)
        .where(InferTask.session_id == session.id, InferTask.state.in_(ACTIVE), InferLook.user_id != user.id)
    )
    if others and user.role != "admin":
        raise ServiceError(409, "다른 사람이 이 모델로 보고 있습니다. 끝난 뒤에 끌 수 있습니다.")
    _close(db, session, f"{user.username}이(가) 껐습니다.")
    stopped = InferTask.session_id == session.id, InferTask.state.in_(ACTIVE)
    db.execute(update(InferTask).where(*stopped).values(state="stopped", changed=_tick(db), finished_at=utcnow()))
    services.audit(db, user.id, "ui", "infer.off", session.id, what=session.what)


def _in_the_way(db: Session, settings: HubSettings, session: InferSession, job: Job) -> bool:
    """Another job waits for what this session holds: its GPU, or its place among the server's jobs."""
    node = db.get(Node, session.node_id)
    if node is None:
        return False
    assigned = resources.assignments(db).get(node.id, {})
    mine = set(job.gpu_indices or [])
    # beside someone else's work, leaving would not free the GPU for a job that wants it whole (what runs in a
    # container is not known to be this node's own)
    if ((job.params or {}).get("environment") or {}).get("kind") != "docker":
        shared = {i for i in mine if resources.others_busy(node, settings, i)}
    else:
        shared = set()
    now = utcnow()
    for other in db.scalars(select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(50)):
        need = other.requirements or {}
        if not services._node_matches(other, node):
            continue
        if need.get("after"):
            first = db.get(Job, need["after"])
            if first is not None and first.status != "succeeded":
                continue
        if need.get("gpus"):
            room = need.get("need_mb", 0)
            free = set(resources.free_gpus(node, settings, assigned, need.get("min_vram_mb", 0), room))
            wanted = set(need.get("gpu_indices") or [])
            enough = wanted <= free if wanted else len(free) >= need["gpus"]
            if not enough and not need.get("gpu_if_free"):
                left = mine if room else mine - shared
                would = wanted <= free | left if wanted else len(free | left) >= need["gpus"]
                if left and would:
                    return True
                continue
        if (now - other.created_at).total_seconds() > SLOT_WAIT_S:
            return True  # nothing but a free slot is missing: the server runs as many jobs as it takes
    return False


def _session_over(db: Session, session: InferSession, job: Job | None) -> None:
    """Its job ended. Inputs it never got to go to a new session; the one it was on says what happened.

    The code said why it failed: that was the input it was on, or without one the model itself, which will fail for
    every other input too. It said nothing (the server or its program went off): nothing is wrong with the inputs, and
    the one it was on is asked once more as well."""
    said = _last_words(db, job) if job is not None and job.status == "failed" else ""
    lost = job is None or (job.status == "failed" and not said)
    if job is not None and job.status == "failed":
        session.why = session.why or said or job.error or "모델이 갑자기 꺼졌습니다."
    elif job is not None and isinstance(job.result, dict):
        session.why = session.why or str(job.result.get("why") or "")  # as the node put it: the Hub was away …
    session.state, session.closed_at = "closed", utcnow()
    waiting = db.scalars(
        select(InferTask).where(InferTask.session_id == session.id, InferTask.state.in_(ACTIVE)).order_by(InferTask.id)
    ).all()
    broken = bool(said) and not any(t.state == "running" for t in waiting)
    for task in waiting:
        if broken or task.tries >= 2 or (task.state == "running" and not lost):
            task.state, task.error, task.finished_at = "failed", session.why or "모델이 꺼졌습니다.", utcnow()
        else:
            task.session_id, task.state = None, "queued"  # ``_seat`` finds it another
            task.tries += lost  # not for ever, should it be the model that takes the server down
        task.changed = _tick(db)


def _last_words(db: Session, job: Job) -> str:
    """What a failed job said last: "실패: …" is written for people."""
    from .models import JobLog

    lines = db.scalars(select(JobLog.text).where(JobLog.job_id == job.id).order_by(JobLog.seq.desc()).limit(30)).all()
    return next((t.partition("실패: ")[2][:500] for t in lines if t.startswith("실패: ")), "")


def settle(db: Session, settings: HubSettings) -> None:
    """Sessions whose job ended, and inputs left without one. Called by the Hub's sweep and by whoever looks."""
    open_ones = (
        select(InferSession, Job).outerjoin(Job, Job.id == InferSession.job_id).where(InferSession.state != "closed")
    )
    homeless = select(InferTask.id).where(InferTask.session_id.is_(None), InferTask.state == "queued").limit(1)
    if not any(job is None or job.status in TERMINAL_STATUSES for _, job in db.execute(open_ones)):
        if db.scalar(homeless) is None:
            return
    write_lock(db)  # two screens looking at once give an input one new session, not two
    db.expire_all()
    live = db.execute(open_ones).all()
    for session, job in live:
        if job is None or job.status in TERMINAL_STATUSES:
            _session_over(db, session, job)
    db.flush()
    lost = db.execute(
        select(InferTask, InferLook)
        .join(InferLook, InferLook.id == InferTask.look_id)
        .where(InferTask.session_id.is_(None), InferTask.state == "queued")
        .order_by(InferTask.id)
    ).all()
    for task, look in lost:
        user = db.get(User, look.user_id)
        try:
            session = _seat(db, settings, user, look, task.what)
            task.session_id, task.changed = session.id, _tick(db)
        except ServiceError as e:
            task.state, task.error, task.finished_at, task.changed = "failed", e.message, utcnow(), _tick(db)
        db.flush()


def _seat(db: Session, settings: HubSettings, user: User, look: InferLook, what: str) -> InferSession:
    """The session that answers a look's inputs with a model: one that is on, or a new one."""
    options = look.options or {}
    device = "cpu" if options.get("device") == "cpu" else "gpu"
    node = _choose(db, settings, what, str(options.get("node") or ""), look.inputs, device)
    if not (node.info or {}).get("gpus"):
        device = "cpu"
    session = db.scalar(
        select(InferSession)
        .where(
            InferSession.what == what,
            InferSession.node_id == node.id,
            InferSession.device == device,
            InferSession.state.in_(LIVE),
        )
        .order_by(InferSession.created_at)
        .limit(1)
    )
    if session is None:
        session = _start_session(db, settings, user, what, node, device)
    session.last_used_at = utcnow()
    return session


def session_view(
    db: Session, settings: HubSettings, session: InferSession | None, user_id: str = ""
) -> dict[str, Any] | None:
    if session is None:
        return None
    job = db.get(Job, session.job_id) if session.job_id else None
    node = db.get(Node, session.node_id)
    left = None
    if session.state == "ready" and not _has_work(db, session.id):
        left = max(0, round(_idle_s(db, session) - (utcnow() - session.last_used_at).total_seconds()))
    film = _video_under_way(db, session.id) if session.state == "ready" else None
    whose = db.scalar(select(InferLook.user_id).where(InferLook.id == film.look_id)) if film is not None else ""
    return {
        "id": session.id,
        "state": session.state,
        # a video it is looking at: another video waits for its end, images do not
        "video": {"left_s": ((film.result or {}).get("video") or {}).get("left_s"), "mine": whose == user_id}
        if film is not None
        else None,
        "mode": session.mode,
        "why": session.why,
        "wait_reason": services.explain_wait(db, settings, job) if job is not None and job.status == "queued" else "",
        "left_s": left,
        "device": session.device,
        "gpus": (job.gpu_indices or []) if job is not None else [],
        "node": {"id": session.node_id, "name": node.name if node else "지워진 서버"},
        "job_id": session.job_id,
        "note": _loading_note(db, job) if session.state == "loading" or session.state == "waiting" else "",
    }


def _loading_note(db: Session, job: Job | None) -> str:
    """While an environment is installed for the first time: what the server is at, so the wait is understood."""
    from .models import JobLog

    if job is None or job.status != "running":
        return ""
    text = db.scalar(select(JobLog.text).where(JobLog.job_id == job.id).order_by(JobLog.seq.desc()).limit(1))
    return (text or "")[:160]


def _idle_s(db: Session, session: InferSession) -> float:
    """Code started anew for every input keeps nothing loaded: there is little to hold a GPU for."""
    rule = float(policy(db)["idle_s"])
    return rule if session.mode == "serve" else min(rule, 20.0)


# ---- looks ------------------------------------------------------------------------------------------------------------


def key_of(spec: dict[str, Any]) -> str:
    kind = spec["kind"]
    if kind == "source":
        return f"source:{spec['location']}:{spec['path']}"[:255]
    return f"item:{spec['release']}:{spec['id']}" if kind == "item" else f"upload:{spec['id']}"


def _tick(db: Session) -> int:
    """The next change number. Under SQLite's write lock (taken by the first write), so two never get the same."""
    db.flush()
    return int(db.scalar(select(func.coalesce(func.max(InferTask.changed), 0))) or 0) + 1


def _clean_inputs(db: Session, user: User, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for spec in inputs:
        kind = spec.get("kind")
        if kind == "upload":
            clean = {"kind": "upload", "id": get_upload(db, user.id, str(spec.get("id") or "")).id}
        elif kind == "item":
            try:
                item_id = int(spec.get("id") or 0)
            except (TypeError, ValueError):
                raise ServiceError(400, "이미지 번호가 맞지 않습니다.") from None
            release = catalog.get_release(db, str(spec.get("release") or ""))
            if db.get(ReleaseItem, (release.id, item_id)) is None:
                raise ServiceError(404, "이 버전에 없는 이미지입니다.")
            clean = {"kind": "item", "release": release.id, "id": item_id}
        elif kind == "source":
            clean = _source_of(db, str(spec.get("release") or ""), str(spec.get("path") or ""))
        else:
            raise ServiceError(400, "무엇을 볼지 고르세요: 올린 파일이나 데이터셋의 이미지.")
        out.setdefault(key_of(clean), clean)
    if not out:
        raise ServiceError(400, "볼 이미지나 영상을 고르세요.")
    if len(out) > MAX_INPUTS:
        raise ServiceError(400, f"한 번에 {MAX_INPUTS}개까지 볼 수 있습니다 (지금 {len(out):,}개).")
    return list(out.values())


def release_videos(db: Session, release_id: str) -> list[dict[str, Any]]:
    """The videos a version's images were taken from: each with where it lies and how many images came from it."""
    release = catalog.get_release(db, release_id)
    rows = db.execute(
        select(StorageLocation, Item.camera, func.count(Item.id))
        .join(Item, Item.location_id == StorageLocation.id)
        .join(ReleaseItem, ReleaseItem.item_id == Item.id)
        .where(ReleaseItem.release_id == release.id, Item.frame_ms.is_not(None), StorageLocation.source != "")
        .group_by(StorageLocation.id, Item.camera)
        .order_by(Item.camera)
    ).all()
    names = services.node_name_map(db)
    return [
        {"path": camera, "location": place.id, "node": names.get(place.node_id, ""), "images": int(count)}
        for place, camera, count in rows
    ]


def _source_of(db: Session, release_id: str, path: str) -> dict[str, Any]:
    found = next((v for v in release_videos(db, release_id) if v["path"] == path), None)
    if found is None:
        raise ServiceError(404, "이 버전의 이미지를 뽑은 영상 가운데 그런 것이 없습니다.")
    return {"kind": "source", "location": found["location"], "path": path, "release": release_id}


def _clean_models(db: Session, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in models:
        what = str(spec.get("what") or "")
        words = " ".join(str(spec.get("words") or "").split())[:500]
        if what.startswith("module:"):
            from . import infer_modules

            clean = infer_modules.clean(db, what, words)
        else:
            clean = {"what": f"model:{get_model(db, what).id}"}
        if clean not in out:
            out.append(clean)
    if not out:
        raise ServiceError(400, "모델을 고르세요.")
    if len(out) > MAX_MODELS:
        raise ServiceError(400, f"한 번에 모델 {MAX_MODELS}개까지 나란히 볼 수 있습니다.")
    return out


def get_look(db: Session, user: User, look_id: str) -> InferLook:
    look = db.get(InferLook, look_id)
    if look is None or look.user_id != user.id:
        raise ServiceError(404, "본 기록을 찾을 수 없습니다. 지워졌거나 기간이 지났습니다.")
    return look


def look_at(
    db: Session,
    settings: HubSettings,
    user: User,
    models: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
    look_id: str = "",
    again: bool = False,
) -> InferLook:
    """Look at some inputs with some models. ``look_id``: the same look with other models or inputs; what was found
    before stays and only what is missing is asked. ``again``: what failed or was stopped is asked once more."""
    write_lock(db)
    models, inputs = _clean_models(db, models), _clean_inputs(db, user, inputs)
    options = options or {}
    every = float(options.get("every") or 0)
    if not 0 <= every <= 120:
        raise ServiceError(400, "초당 장수는 0(모든 화면)에서 120 사이여야 합니다.")
    device = "cpu" if options.get("device") == "cpu" else ""
    kept = {"node": str(options.get("node") or ""), "device": device, "every": every}
    if look_id:
        look = get_look(db, user, look_id)
        look.models, look.inputs, look.options, look.used_at = models, inputs, kept, utcnow()
    else:
        look = InferLook(user_id=user.id, models=models, inputs=inputs, options=kept)
        db.add(look)
    db.flush()
    settle(db, settings)
    have = {
        (t.what, t.input_key, _asked(t.options)): t
        for t in db.scalars(select(InferTask).where(InferTask.look_id == look.id).order_by(InferTask.id))
    }
    wanted: set[tuple[str, str, str]] = set()
    for spec in models:
        session: InferSession | None = None
        for each in inputs:
            asked = {"words": spec["words"]} if spec.get("words") else {}
            if every and _video_input(db, each):
                asked["every"] = every
            wanted.add((spec["what"], key_of(each), _asked(asked)))
            task = have.get((spec["what"], key_of(each), _asked(asked)))
            back = task is not None and task.state == "stopped" and task.error == TAKEN_OUT  # wanted again
            if task is not None and not back and not (again and task.state in ("failed", "stopped")):
                if task.state != "queued" or task.session_id:
                    continue
            if session is None:
                session = _seat(db, settings, user, look, spec["what"])
            if task is None:
                task = InferTask(look_id=look.id, what=spec["what"], input_key=key_of(each), input=each, options=asked)
                db.add(task)
            task.session_id, task.state, task.error, task.tries = session.id, "queued", "", 0
            task.result, task.finished_at, task.changed = {}, None, _tick(db)
    let_go = [t for key, t in have.items() if key not in wanted and t.state in ACTIVE]
    for task in let_go:  # a model or input taken out, a video asked for otherwise: nobody waits for these
        task.state, task.error, task.finished_at, task.changed = "stopped", TAKEN_OUT, utcnow(), _tick(db)
    db.flush()
    _drop_waiting(db, {t.session_id for t in let_go if t.session_id})
    services.audit(db, user.id, "ui", "infer.look", look.id, models=len(models), inputs=len(inputs))
    return look


def _asked(options: dict[str, Any] | None) -> str:
    """How something was asked, as the screen writes it too: the words, then images a second."""
    return f"{(options or {}).get('words') or ''}|{float((options or {}).get('every') or 0):g}"


def _video_input(db: Session, spec: dict[str, Any]) -> bool:
    if spec["kind"] == "source":
        return True
    row = db.get(InferUpload, spec["id"]) if spec["kind"] == "upload" else None
    return row is not None and row.kind == "video"


def switch_device(db: Session, settings: HubSettings, user: User, look_id: str, device: str) -> InferLook:
    """ "CPU로 돌리기" while a GPU is awaited (or back): what has not been answered yet goes to the other session."""
    write_lock(db)
    look = get_look(db, user, look_id)
    look.options = {**(look.options or {}), "device": "cpu" if device == "cpu" else ""}
    waiting = db.scalars(select(InferTask).where(InferTask.look_id == look.id, InferTask.state == "queued")).all()
    left: set[str] = set()
    for task in waiting:
        if task.session_id:
            left.add(task.session_id)
        task.session_id = _seat(db, settings, user, look, task.what).id
        task.changed = _tick(db)
    db.flush()
    _drop_waiting(db, left)
    return look


def _drop_waiting(db: Session, sessions: set[str]) -> None:
    """Models still waiting for a GPU with nothing left to answer do not go on waiting."""
    for session_id in sessions:
        session = db.get(InferSession, session_id)
        if session is not None and session.state == "waiting" and not _has_work(db, session.id):
            _close(db, session, "볼 것이 없어 기다리지 않습니다.")


def stop_look(db: Session, user: User, look_id: str) -> int:
    """멈추기: what is not answered yet is not asked; a video stops at its next part, keeping what it has."""
    write_lock(db)
    look = get_look(db, user, look_id)
    tasks = db.scalars(select(InferTask).where(InferTask.look_id == look.id, InferTask.state.in_(ACTIVE))).all()
    for task in tasks:
        task.state, task.finished_at, task.changed = "stopped", utcnow(), _tick(db)
    db.flush()
    _drop_waiting(db, {t.session_id for t in tasks if t.session_id})
    return len(tasks)


def _drop_look(db: Session, settings: HubSettings, look: InferLook) -> None:
    for task_id in db.scalars(select(InferTask.id).where(InferTask.look_id == look.id)):
        shutil.rmtree(settings.home / "infer" / "results" / str(task_id), ignore_errors=True)
    db.execute(delete(InferTask).where(InferTask.look_id == look.id))
    db.delete(look)


def delete_look(db: Session, settings: HubSettings, user: User, look_id: str) -> None:
    _drop_look(db, settings, get_look(db, user, look_id))


def recent(db: Session, user: User) -> list[dict[str, Any]]:
    """What this person looked at lately, to open again."""
    looks = db.scalars(
        select(InferLook).where(InferLook.user_id == user.id).order_by(InferLook.used_at.desc()).limit(RECENT)
    ).all()
    out = []
    for look in looks:
        first = look.inputs[0] if look.inputs else None
        names = []
        for spec in look.models:
            ref = _ref_of(db, spec)
            names.append(f"{ref['name']} v{ref['version']}" if ref["version"] else ref["name"])
        out.append(
            {
                "id": look.id,
                "used_at": iso(look.used_at),
                "models": names,
                "count": len(look.inputs),
                "first": _input_name(db, first) if first else "",
            }
        )
    return out


def _input_name(db: Session, spec: dict[str, Any]) -> str:
    if spec["kind"] == "source":
        return Path(spec["path"]).name
    if spec["kind"] == "upload":
        row = db.get(InferUpload, spec["id"])
        return row.name if row else "지워진 파일"
    item = db.get(Item, spec["id"])
    return item.file_name if item else "지워진 이미지"


def input_view(db: Session, settings: HubSettings, user: User, spec: dict[str, Any]) -> dict[str, Any]:
    """An input as the screen shows it; a dataset's image with its labels (정답 함께 보기)."""
    base = {"key": key_of(spec), "spec": spec, "kind": "image", "gone": False, "truth": None, "thumb": None}
    if spec["kind"] == "upload":
        row = db.get(InferUpload, spec["id"])
        if row is None or row.user_id != user.id or not upload_path(settings, row).is_file():
            name = row.name if row is not None and row.user_id == user.id else "지워진 파일"
            return {**base, "name": name, "url": None, "width": 0, "height": 0, "gone": True}
        view = upload_view(db, settings, row)
        return {**base, **{k: view[k] for k in ("name", "kind", "url", "width", "height", "until")}}
    if spec["kind"] == "source":
        return {**base, "kind": "video", "name": Path(spec["path"]).name, "url": None, "width": 0, "height": 0}
    item = db.get(Item, spec["id"])
    member = db.get(ReleaseItem, (spec["release"], spec["id"]))
    if item is None or member is None:
        return {**base, "name": "지워진 이미지", "url": None, "width": 0, "height": 0, "gone": True}
    release = db.get(Release, spec["release"])
    dataset = db.get(Dataset, release.dataset_id) if release else None
    revision = db.get(LabelRevision, member.revision_id)
    space = db.get(LabelSpace, revision.label_space_id) if revision else None
    truth = None
    if revision is not None and (member.state != "unlabelled" or revision.hidden):
        names = [[c["id"], c["name"]] for c in (space.classes if space else [])]
        truth = {"labels": revision.boxes or [], "classes": names, "hidden": revision.hidden or []}
    return {
        **base,
        "name": item.file_name,
        "url": catalog.media_url(settings, "item", str(item.id)) if item.location_id else None,
        "thumb": catalog.media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
        "width": item.width,
        "height": item.height,
        "split": member.split,
        "state": member.state,
        "task": catalog.dataset_task(dataset),
        "truth": truth,
    }


def task_view(db: Session, settings: HubSettings, task: InferTask) -> dict[str, Any]:
    result = dict(task.result or {})
    if "drawn" in result:
        from . import infer_video

        result["drawn"] = infer_video.drawn_view(db, settings, task)
    return {
        "id": task.id,
        "what": task.what,
        "asked": _asked(task.options),
        "input": task.input_key,
        "state": task.state,
        "error": task.error,
        "ms": task.ms,
        "result": result,
        "changed": task.changed,
    }


def look_view(db: Session, settings: HubSettings, user: User, look: InferLook, after: int = 0) -> dict[str, Any]:
    """A look as its screen needs it. ``after``: only the answers that changed since (the inputs are not repeated)."""
    # counted first: an answer that comes in between is seen below while the screen still asks again
    active = db.scalar(
        select(func.count(InferTask.id)).where(InferTask.look_id == look.id, InferTask.state.in_(ACTIVE))
    )
    tasks = db.scalars(
        select(InferTask).where(InferTask.look_id == look.id, InferTask.changed > after).order_by(InferTask.id)
    ).all()
    models = []
    for spec in look.models:
        newest = db.scalar(
            select(InferTask.session_id)
            .where(InferTask.look_id == look.id, InferTask.what == spec["what"], InferTask.session_id.is_not(None))
            .order_by(InferTask.changed.desc())
            .limit(1)
        )
        session = db.get(InferSession, newest) if newest else None
        if session is not None and session.state == "closed":  # someone else may have turned it on again
            live = InferSession.what == spec["what"], InferSession.node_id == session.node_id
            session = db.scalar(select(InferSession).where(*live, InferSession.state.in_(LIVE)).limit(1)) or session
        asked = f"{spec.get('words') or ''}|"
        on = session_view(db, settings, session, look.user_id)
        models.append({**_ref_of(db, spec), "spec": spec, "asked": asked, "session": on})
    view = {
        "id": look.id,
        "options": look.options or {},
        "models": models,
        "tasks": [task_view(db, settings, t) for t in tasks],
        "changed": max([after, *(t.changed for t in tasks)]),
        "active": int(active or 0),
    }
    if not after:
        view["inputs"] = [input_view(db, settings, user, spec) for spec in look.inputs]
    return view


def pick(db: Session, release_id: str, n: int, split: str | None, state: str, class_id: Any, camera: str) -> list[int]:
    """ "아무거나 N장": that many images of a version, under its filters."""
    release = catalog.get_release(db, release_id)
    query = catalog._item_filter(release.id, split, state, class_id, "", camera, "")
    query = query.with_only_columns(Item.id).order_by(func.random()).limit(max(1, min(int(n), MAX_INPUTS)))
    return list(db.scalars(query))


def cameras(db: Session, release_id: str) -> list[dict[str, Any]]:
    """A version's images by the video (or camera) they are of."""
    release = catalog.get_release(db, release_id)
    rows = db.execute(
        select(Item.camera, func.count(Item.id), func.max(Item.frame_ms))
        .join(ReleaseItem, ReleaseItem.item_id == Item.id)
        .where(ReleaseItem.release_id == release.id, Item.camera != "")
        .group_by(Item.camera)
        .order_by(Item.camera)
        .limit(500)
    ).all()
    return [{"camera": name, "images": int(count), "video": ms is not None} for name, count, ms in rows]


# ---- what the node asks (``badamoa.node.serving``) ------------------------------------------------------------------


def _serving(db: Session, node: Node, job_id: str) -> tuple[Job, InferSession]:
    job = db.get(Job, job_id)
    session = db.scalar(select(InferSession).where(InferSession.job_id == job_id)) if job is not None else None
    if job is None or session is None or job.node_id != node.id or job.status != "running":
        raise ServiceError(404, "이 노드에서 돌고 있는 추론이 아닙니다.")
    return job, session


def report_state(db: Session, node: Node, job_id: str, state: str) -> None:
    _, session = _serving(db, node, job_id)
    if session.state in LIVE and state in ("loading", "ready"):
        session.state, session.last_used_at = state, utcnow()


def next_task(
    db: Session, settings: HubSettings, node: Node, job_id: str, look_around: bool, together: int = 1
) -> dict[str, Any] | None:
    """The session's next input, ``{"stop": why}``, or None for now. ``look_around``: also whether it is in the way.
    ``together``: how many images it takes at once (code that is started for every answer); those that wait for the
    same come along as ``more``."""
    job, session = _serving(db, node, job_id)
    if session.state == "closing" or job.cancel_requested:
        return {"stop": session.why or "껐습니다."}
    if _video_under_way(db, session.id) is not None:  # it asks between two parts of a video: images, nothing else
        if _next_queued(db, session.id, images=True) is None:
            return None
    idle = (utcnow() - session.last_used_at).total_seconds() > _idle_s(db, session)
    if _next_queued(db, session.id) is None:
        if not idle and not (look_around and _in_the_way(db, settings, session, job)):
            return None
    write_lock(db)
    db.refresh(session)
    video = _video_under_way(db, session.id) is not None
    task = _next_queued(db, session.id, images=video)
    if task is None:
        if session.state != "ready" or video:
            return None
        why = (
            f"{_span(_idle_s(db, session))} 동안 쓰지 않아 껐습니다."
            if idle
            else "기다리는 작업이 있어 GPU를 비켜 주었습니다."
            if job.gpu_indices
            else "기다리는 작업이 있어 자리를 비켜 주었습니다."
        )
        _close(db, session, why)
        return {"stop": why}
    _begin(db, task)
    session.last_used_at = utcnow()
    given = _for_node(db, settings, node, task)
    if given["kind"] == "video":
        from . import infer_video

        infer_video.fresh(settings, task.id)
        given["copy"] = infer_video.wants_copy(db, task)
        return {"task": given}
    more = []
    while len(more) < together - 1:
        beside = _next_queued(db, session.id, images=True)
        if beside is None or (beside.options or {}) != (task.options or {}):
            break
        _begin(db, beside)
        more.append(_for_node(db, settings, node, beside))
    return {"task": given, "more": more}


def _begin(db: Session, task: InferTask) -> None:
    task.state, task.started_at, task.tries, task.changed = "running", utcnow(), task.tries + 1, _tick(db)
    task.result = {}
    db.flush()


def _video_under_way(db: Session, session_id: str) -> InferTask | None:
    running = select(InferTask).where(InferTask.session_id == session_id, InferTask.state == "running")
    return next((t for t in db.scalars(running) if _video_input(db, t.input)), None)


def _next_queued(db: Session, session_id: str, images: bool = False) -> InferTask | None:
    """The input that waits longest; ``images``: that is no video."""
    query = select(InferTask).where(InferTask.session_id == session_id, InferTask.state == "queued").order_by(InferTask.id)
    if not images:
        return db.scalar(query.limit(1))
    return next((t for t in db.scalars(query.limit(1000)) if not _video_input(db, t.input)), None)


def _span(seconds: float) -> str:
    return f"{seconds / 60:g}분" if seconds >= 60 else f"{seconds:g}초"


def _for_node(db: Session, settings: HubSettings, node: Node, task: InferTask) -> dict[str, Any]:
    """An input as the node takes it: where it may lie there (checked by size), what it is, how to look."""
    spec = task.input
    out: dict[str, Any] = {"id": task.id, "kind": "image", "conf": CONF, **(task.options or {}), "paths": []}
    if spec["kind"] == "upload":
        row = db.get(InferUpload, spec["id"])
        if row is not None:
            path = upload_path(settings, row)
            out.update(kind=row.kind, name=row.name, file=path.name, bytes=row.bytes)
            out["paths"] = [str(path)] if node.is_local else []
    elif spec["kind"] == "source":
        location = db.get(StorageLocation, spec["location"])
        out.update(kind="video", name=Path(spec["path"]).name, bytes=0)
        if location is not None and location.node_id == node.id:
            out["source"] = location.source.rstrip("/\\") + "/" + spec["path"]
    else:
        item = db.get(Item, spec["id"])
        if item is not None:
            out.update(name=item.file_name, file=item.rel_path, bytes=item.bytes, sha256=item.sha256)
            found = originals.holder(db, item)
            if found is not None and found[0].id == node.id:
                out["paths"] = [found[1]]
    return out


def input_file(db: Session, settings: HubSettings, node: Node, job_id: str, task_id: int) -> Path:
    """An input the node does not have: the upload, or a dataset's image from where it lies."""
    _, session = _serving(db, node, job_id)
    task = db.get(InferTask, task_id)
    if task is None or task.session_id != session.id:
        raise ServiceError(404, "그런 입력이 없습니다.")
    spec = task.input
    if spec["kind"] == "upload":
        row = db.get(InferUpload, spec["id"])
        path = upload_path(settings, row) if row is not None else None
        if path is None or not path.is_file():
            raise ServiceError(404, "올린 파일이 지워졌습니다.")
        return path
    if spec["kind"] == "source":
        raise ServiceError(404, "원본 영상은 그 영상이 있는 서버에서만 볼 수 있습니다.")
    item = db.get(Item, spec["id"])
    if item is None:
        raise ServiceError(404, "이미지가 지워졌습니다.")
    return catalog.item_file(db, item) or originals.fetch(db, settings, item)


def answer(db: Session, node: Node, job_id: str, body: dict[str, Any]) -> None:
    """What the model found in one input. An answer to something stopped or taken away meanwhile is let go."""
    _, session = _serving(db, node, job_id)
    write_lock(db)
    task = db.get(InferTask, int(body.get("id") or 0))
    session.last_used_at = utcnow()
    if task is None or task.session_id != session.id or task.state != "running":
        return
    error = str(body.get("error") or "")[:1000]
    task.state, task.error = ("failed", error) if error else ("done", "")
    if "video" not in (task.result or {}):  # a video's answers came before this, sample by sample
        task.result = _clean_result(body.get("result") or {}) if not error else {}
    task.ms, task.finished_at, task.changed = float(body.get("ms") or 0), utcnow(), _tick(db)


def _clean_result(result: dict[str, Any]) -> dict[str, Any]:
    """An answer as the screens read it: numbers only, the surest first, as many scores as labels."""
    if "top" in result:
        rows = [[int(c), round(float(p), 4)] for c, p in (result.get("top") or [])[:5]]
        return {"top": rows}
    rows = []
    for label, score in zip(result.get("labels") or [], result.get("scores") or [], strict=False):
        if len(label) >= 5:
            shape = [round(float(v), 5) for v in label[1:]]
            rows.append(([int(label[0]), *shape], round(float(score), 4) if score is not None else None))
    rows.sort(key=lambda r: -(r[1] if r[1] is not None else 2))
    return {"labels": [r[0] for r in rows], "scores": [r[1] for r in rows]}
