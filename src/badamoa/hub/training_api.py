"""Training endpoints: runs and models for users, the training protocol for nodes, weights download."""

from __future__ import annotations

import mimetypes
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from badamoa.core.protocol import TrainFinish, TrainReport

from . import catalog, lineage, model_upload, modelops, node_data, presets, services, start_from, sweeps, training, transfers
from .deps import Hub, admin_user, bearer_token, current_node, current_user, db_session, get_hub
from .models import Node, User

router = APIRouter(prefix="/api")
agent_router = APIRouter(prefix="/api/agent/jobs/{job_id}/train")
media_router = APIRouter(prefix="/media")

MAX_WEIGHTS_BYTES = 8 * 1024**3
MAX_FILE_BYTES = MAX_WEIGHTS_BYTES  # the last weights of a run are one of its files
_CHUNK = 1024 * 1024


# ---- runs ----------------------------------------------------------------------------


class NewRun(BaseModel):
    release_id: str
    template: str = ""  # id or name; empty = the project's default
    environment: str = ""  # id or name; empty = the template's default
    params: dict[str, Any] = Field(default_factory=dict)  # the template's own settings
    name: str = ""
    model_name: str = ""
    classes: list[int] = Field(default_factory=list)
    unlabelled: str = "exclude"
    val_fraction: float = 0.2
    gpus: int | None = None
    gpu_indices: list[int] = Field(default_factory=list)  # these GPUs of the one server it trains on
    min_vram_mb: int = 0
    base_model_id: str = ""  # continue from this registered model's weights
    tags: list[str] = Field(default_factory=list)
    note: str = ""
    nodes: list[str] = Field(default_factory=list)  # servers it may train on; empty = where the images are
    data_after: str = ""  # keep | delete: the copy a server received for it, once the run succeeded
    embed: bool = False  # the server it trains on also makes the version's image vectors (이미지 탐색)
    preset: str = ""  # the preset the settings come from (id or name); ``params`` go over it
    source_run_id: str = ""  # the run it does again, as it was or with something changed (``GET /runs/{id}/again``)


class RunUpdate(BaseModel):
    name: str | None = None
    note: str | None = None
    tags: list[str] | None = None


@router.get("/projects/{project_id}/runs")
def list_runs(
    project_id: str,
    tag: str = "",
    q: str = "",
    sweep: str = "",
    limit: int = 200,
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> list[dict[str, Any]]:
    """The project's runs, newest first; ``tag`` keeps one tag, ``q`` searches names, notes and tags."""
    return training.list_runs(db, hub.settings, project_id, limit=limit, tag=tag, q=q, sweep=sweep)


# ---- sweeps (hyperparameter search) -----------------------------------------------------


class NewSweep(BaseModel):
    release_id: str
    space: dict[str, Any]  # {"lr0": {"values": [0.01, 0.001]}, "momentum": {"min": 0.8, "max": 0.98}}
    template: str = ""
    environment: str = ""
    params: dict[str, Any] = Field(default_factory=dict)  # the settings every run shares
    method: str = "grid"  # grid | random | bayes
    metric: str = ""  # empty: the task's main metric
    goal: str = ""  # maximize | minimize; empty: minimize for a loss, else maximize
    max_runs: int = 10  # random: how many draws
    parallel: int = 1
    name: str = ""
    classes: list[int] = Field(default_factory=list)
    unlabelled: str = "exclude"
    val_fraction: float = 0.2
    gpus: int | None = None
    gpu_indices: list[int] = Field(default_factory=list)  # these GPUs of the one server it trains on
    min_vram_mb: int = 0
    base_model_id: str = ""
    tags: list[str] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)  # servers its runs may train on
    data_after: str = ""  # keep | delete: the copies its servers received, once the whole search is over


@router.get("/releases/{release_id}/nodes")
def release_nodes(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """The servers a run on this version could train on, and which already have its images."""
    catalog.get_release(db, release_id)
    return transfers.node_choices(db, hub.settings, release_id)


# ---- copies of versions on the servers that received them ---------------------------------------


@router.get("/release-ref")
def find_release(ref: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """A version by id, by the start of its fingerprint, or as ``dataset@version``."""
    release = catalog.find_release(db, ref)
    return {"id": release.id, "version": release.version, "digest": release.digest}


@router.get("/releases/{release_id}/copies")
def release_copies(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Where a version's images are: the server they were registered on and the copies others received."""
    return node_data.release_copies(db, hub.settings, catalog.get_release(db, release_id, allow_deleted=True))


@router.delete("/releases/{release_id}/copies/{node_id}")
def remove_copy(
    release_id: str,
    node_id: str,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Remove the copy a server received (images its other copies share stay). Refused while a job there uses it."""
    node_data.remove_copy(db, user, release_id, node_id, via="ui")
    db.commit()
    return node_data.release_copies(db, hub.settings, catalog.get_release(db, release_id, allow_deleted=True))


@router.get("/nodes/{node_id}/copies")
def node_copies(
    node_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """The versions a server keeps copies of, and its last check."""
    return node_data.node_copies(db, hub.settings, services.get_node(db, node_id))


class CopyCheck(BaseModel):
    clean: bool = False  # also remove what no kept copy needs


@router.post("/nodes/{node_id}/copies/check")
def check_copies(
    node_id: str,
    body: CopyCheck,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Have a server compare what it received with the Hub's records."""
    job = node_data.check_node(db, user, node_id, clean=body.clean, via="ui")
    db.commit()
    return {"job_id": job.id, **node_data.node_copies(db, hub.settings, services.get_node(db, node_id))}


# ---- presets: a model kind's settings kept under a name ------------------------------------


class NewPreset(BaseModel):
    template: str
    task: str = ""
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


class PresetUpdate(BaseModel):
    name: str | None = None
    params: dict[str, Any] | None = None  # the settings in place of those it has
    note: str | None = None


@router.get("/training-presets")
def list_presets(
    template: str, task: str = "", _: User = Depends(current_user), db: Session = Depends(db_session)
) -> list[dict[str, Any]]:
    return presets.listed(db, template, task)


@router.post("/training-presets")
def new_preset(body: NewPreset, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    made = presets.create(db, user, body.template, body.task, body.name, body.params, body.note)
    db.commit()
    return presets.view(db, made)


@router.patch("/training-presets/{preset_id}")
def change_preset(
    preset_id: str, body: PresetUpdate, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    preset = presets.update(db, user, preset_id, name=body.name, note=body.note, params=body.params)
    db.commit()
    return presets.view(db, preset)


@router.delete("/training-presets/{preset_id}")
def remove_preset(
    preset_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, bool]:
    presets.remove(db, user, preset_id)
    db.commit()
    return {"ok": True}


@router.post("/sweeps")
def start_sweep(
    body: NewSweep, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    with sweeps.lock:
        sweep = sweeps.start_sweep(db, user, via="ui", **body.model_dump())
        db.commit()
    return sweeps.sweep_view(db, hub.settings, sweep)


@router.get("/projects/{project_id}/sweeps")
def list_sweeps(
    project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    return sweeps.list_sweeps(db, hub.settings, project_id)


@router.get("/sweeps/{sweep_id}")
def get_sweep(
    sweep_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    return sweeps.sweep_view(db, hub.settings, sweeps.get_sweep(db, sweep_id), detail=True)


@router.post("/sweeps/{sweep_id}/stop")
def stop_sweep(
    sweep_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    with sweeps.lock:
        sweep = sweeps.stop_sweep(db, user, sweep_id, via="ui")
        db.commit()
    return sweeps.sweep_view(db, hub.settings, sweep, detail=True)


@router.get("/projects/{project_id}/tags")
def project_tags(project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    return training.project_tags(db, project_id)


@router.post("/runs")
def start_run(
    body: NewRun, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    run = training.start_run(db, user, via="ui", **body.model_dump())
    db.commit()
    return training.run_view(db, hub.settings, run)


class RunCheck(BaseModel):
    release_id: str
    template: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    classes: list[int] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)
    val_fraction: float = 0.2
    space: dict[str, Any] = Field(default_factory=dict)  # a search: the settings it would try
    environment: str = ""
    gpus: int | None = None


@router.post("/runs/check")
def check_run(body: RunCheck, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """What starting this run would run into, without starting it: ``problems`` stop it, ``notes`` do not."""
    return training.check_run(db, **body.model_dump(), user=user)


@router.get("/runs/{run_id}")
def get_run(
    run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    return training.run_view(db, hub.settings, training.get_run(db, run_id), detail=True)


@router.patch("/runs/{run_id}")
def update_run(
    run_id: str,
    body: RunUpdate,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    run = training.update_run(db, user, run_id, **body.model_dump(), via="ui")
    db.commit()
    return training.run_view(db, hub.settings, run)


@router.get("/runs/{run_id}/again")
def run_again_form(run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """A run's data, settings and what followed it, as 새 학습 opens with them to do it again (nothing starts), and what
    of them is not there any more."""
    return start_from.of_run(db, training.get_run(db, run_id))


@router.get("/projects/{project_id}/training-start")
def training_start(project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """The data a new training of the project begins with: what it trained on last, else its newest version that has
    something to train on."""
    return start_from.of_project(db, project_id)


@router.get("/runs/{run_id}/lineage")
def run_lineage(run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    return lineage.for_run(db, training.get_run(db, run_id))


@router.get("/models/{model_id}/lineage")
def model_lineage(model_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    return lineage.for_model(db, training.get_model(db, model_id))


@router.get("/runs/{run_id}/system")
def run_system(run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    return training.system(db, training.get_run(db, run_id))


@router.post("/runs/{run_id}/rerun")
def rerun(
    run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    run = training.rerun(db, user, run_id, via="ui")
    db.commit()
    return training.run_view(db, hub.settings, run)


@router.post("/runs/{run_id}/resume")
def resume(
    run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    run = training.resume(db, user, run_id, via="ui")
    db.commit()
    return training.run_view(db, hub.settings, run)


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    training.delete_run(db, user, run_id)
    db.commit()
    return {"ok": True}


@router.post("/runs/{run_id}/restore")
def restore_run(
    run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    done = training.restore_run(db, user, run_id, catalog.storage_for(str(hub.settings.storage_dir)))
    db.commit()
    return done


# ---- models --------------------------------------------------------------------------


class AliasRequest(BaseModel):
    alias: str = ""


class ModelUpdate(BaseModel):
    note: str | None = None
    tags: list[str] | None = None
    name: str | None = None  # the model's name: every version of it
    version: int | None = None  # this version's number


@router.get("/projects/{project_id}/models")
def list_models(
    project_id: str,
    tag: str = "",
    q: str = "",
    name: str = "",
    alias: str = "",
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> list[dict[str, Any]]:
    """Model versions; ``name`` and ``alias`` together find the version an alias points at."""
    return training.list_models(db, hub.settings, project_id, tag=tag, q=q, name=name, alias=alias)


@router.post("/projects/{project_id}/models/upload")
async def upload_model(project_id: str, request: Request, hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """A model trained elsewhere (multipart): ``weights`` the Ultralytics YOLO ``.pt``, ``data`` the YOLO data yaml with
    its class names; optional ``name`` (the file's), ``task`` (the checkpoint's), ``kind`` (the model kind that runs it,
    id or name; GET /api/model-upload/kinds), ``note``, ``imgsz``. The class counts of the two must agree, else nothing
    is kept."""
    token = bearer_token(request)
    if int(request.headers.get("content-length") or 0) > MAX_WEIGHTS_BYTES + 2 * model_upload.MAX_YAML_BYTES:
        raise HTTPException(status_code=413, detail="가중치 파일이 너무 큽니다.")

    def who() -> None:
        with hub.db.session() as db:
            if services.authenticate(db, token) is None:
                raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
            catalog.get_project(db, project_id)

    await anyio.to_thread.run_sync(who)  # before reading a body that may be gigabytes
    async with request.form(max_files=2, max_fields=10) as form:
        weights, data = form.get("weights"), form.get("data")
        if not hasattr(weights, "file") or not getattr(weights, "filename", ""):
            raise HTTPException(status_code=400, detail="가중치 파일(.pt)을 올리세요.")
        if not hasattr(data, "file") or not getattr(data, "filename", ""):
            raise HTTPException(
                status_code=400, detail="클래스 정보 yaml을 같이 올리세요 (YOLO 데이터셋의 data.yaml과 같은 names: 형식)."
            )
        if not str(weights.filename).lower().endswith((".pt", ".pth")):
            raise HTTPException(status_code=400, detail="가중치는 Ultralytics YOLO의 .pt 파일이어야 합니다.")
        fields = {k: str(form.get(k) or "").strip() for k in ("name", "task", "note", "imgsz", "kind")}
        yaml_bytes = await data.read(model_upload.MAX_YAML_BYTES + 1)
        file_name, yaml_name = str(weights.filename), str(data.filename)

        def work() -> dict[str, Any]:
            if len(yaml_bytes) > model_upload.MAX_YAML_BYTES:
                raise services.ServiceError(400, "yaml 파일이 너무 큽니다.")
            try:
                text = yaml_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as e:
                raise services.ServiceError(400, "yaml을 UTF-8로 읽을 수 없습니다.") from e
            classes = model_upload.read_yaml(text)
            pt = model_upload.read_checkpoint(weights.file)
            task = model_upload.check(pt, classes, fields["task"])
            try:
                imgsz = int(fields["imgsz"] or 0)
            except ValueError as e:
                raise services.ServiceError(400, "이미지 크기는 숫자로 적으세요.") from e
            incoming = hub.settings.storage_dir / "incoming"
            incoming.mkdir(parents=True, exist_ok=True)
            handle, temp = tempfile.mkstemp(dir=incoming, suffix=".part")
            try:
                weights.file.seek(0)
                with os.fdopen(handle, "wb") as out:
                    shutil.copyfileobj(weights.file, out, _CHUNK)
                storage = catalog.storage_for(str(hub.settings.storage_dir))
                with hub.db.session() as db:
                    user = services.authenticate(db, token)
                    if user is None:
                        raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
                    model = model_upload.register(
                        db, user, storage, project_id, Path(temp), pt, classes, task,
                        kind=fields["kind"], name=fields["name"], file_name=file_name, yaml_name=yaml_name,
                        note=fields["note"], imgsz=imgsz, via="ui",
                    )
                    db.commit()
                    view = training.model_view(db, hub.settings, model, detail=True)
                    view["actions"] = modelops.actions(db, model)
                    return view
            finally:
                Path(temp).unlink(missing_ok=True)

        return await anyio.to_thread.run_sync(work)


@router.get("/model-upload/kinds")
def model_upload_kinds(_: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    """The model kinds that can run uploaded weights (the built-in Ultralytics YOLO first, then forks such as DCL)."""
    return model_upload.kinds(db)


@router.get("/model-upload/sample")
def model_upload_sample(kind: str = "example") -> Response:
    """A class yaml to start from (no sign-in: it is a template, linked for download)."""
    file_name, text = model_upload.sample_yaml(kind)
    return Response(
        text.encode("utf-8"),
        media_type="application/x-yaml; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(file_name)}"},
    )


@router.get("/model-aliases")
def model_aliases(_: User = Depends(current_user)) -> list[str]:
    return list(training.SUGGESTED_ALIASES)


@router.get("/models/{model_id}")
def get_model(
    model_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    model = training.get_model(db, model_id)
    view = training.model_view(db, hub.settings, model, detail=True)
    view["actions"] = modelops.actions(db, model)  # what this model's template can do: eval, export, predict
    return view


@router.post("/models/{model_id}/alias")
def set_alias(
    model_id: str,
    body: AliasRequest,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    model = training.set_alias(db, user, model_id, body.alias, via="ui")
    db.commit()
    return training.model_view(db, hub.settings, model, detail=True)


@router.delete("/models/{model_id}/alias/{alias}")
def remove_alias(
    model_id: str,
    alias: str,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    model = training.set_alias(db, user, model_id, alias, via="ui", remove=True)
    db.commit()
    return training.model_view(db, hub.settings, model, detail=True)


@router.patch("/models/{model_id}")
def update_model(
    model_id: str,
    body: ModelUpdate,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    if body.name is not None or body.version is not None:
        training.rename_model(db, user, model_id, name=body.name, version=body.version, via="ui")
    if body.note is not None or body.tags is not None:
        training.update_model(db, user, model_id, note=body.note, tags=body.tags, via="ui")
    db.commit()
    return training.model_view(db, hub.settings, training.get_model(db, model_id), detail=True)


@router.delete("/models/{model_id}")
def delete_model(model_id: str, user: User = Depends(admin_user), db: Session = Depends(db_session)) -> dict:
    training.delete_model(db, user, model_id)
    db.commit()
    return {"ok": True}


@router.post("/models/{model_id}/restore")
def restore_model(
    model_id: str, user: User = Depends(admin_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    done = training.restore_model(db, user, model_id, catalog.storage_for(str(hub.settings.storage_dir)))
    db.commit()
    return done


# ---- node protocol -------------------------------------------------------------------


@agent_router.get("/manifest")
def manifest(
    job_id: str,
    after: int = 0,
    limit: int = 2000,
    paints: int = 0,  # the node paints the places to hide
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
) -> dict[str, Any]:
    return training.manifest(db, node, job_id, after, limit, bool(paints))


@agent_router.get("/template")
def template_bundle(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> Response:
    """The code of the run's template, as the zip it was registered with."""
    blob = training.template_bundle(db, node, job_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(blob):
        raise HTTPException(status_code=404, detail="템플릿 묶음이 저장소에 없습니다.")
    return Response(storage.get_blob(blob), media_type="application/zip")


@agent_router.get("/checkpoint")
def checkpoint(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> Response:
    """The checkpoint of the interrupted run this job continues."""
    blob = training.checkpoint_to_resume(db, node, job_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(blob):
        raise HTTPException(status_code=404, detail="체크포인트가 저장소에 없습니다.")
    return Response(storage.get_blob(blob), media_type="application/octet-stream")


@agent_router.get("/init-weights")
def init_weights(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> Response:
    """The weights of the registered model this run continues from."""
    blob = training.init_weights(db, node, job_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(blob):
        raise HTTPException(status_code=404, detail="가중치 파일이 저장소에 없습니다.")
    return Response(storage.get_blob(blob), media_type="application/octet-stream")


@agent_router.post("/report")
def report(
    job_id: str, body: TrainReport, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, Any]:
    result = training.report(db, node, job_id, body)
    db.commit()
    return result


@agent_router.put("/artifact")
async def artifact(
    job_id: str,
    request: Request,
    name: str = "best.pt",
    kind: str = "weights",
    epoch: int = 0,
    key: str = "",
    step: int | None = None,
    caption: str = "",
    media: str = "",
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Receive a file as a raw request body, streamed to disk, and store it by content hash.

    ``kind=weights`` (the model, registered when the run finishes), ``kind=file`` (something the
    code recorded with the run: a plot, sample predictions) or ``kind=checkpoint`` (the state of
    an unfinished run after ``epoch``, replacing the previous one).
    """
    limit = MAX_FILE_BYTES if kind == "file" else MAX_WEIGHTS_BYTES
    token = bearer_token(request)

    def check() -> None:
        with hub.db.session() as db:
            node = services.authenticate_node(db, token)
            if node is None:
                raise HTTPException(status_code=401, detail="서버 인증 실패")
            training._running(db, node, job_id, keeping=kind != "weights")

    await anyio.to_thread.run_sync(check)
    incoming = hub.settings.storage_dir / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=incoming, suffix=".part")
    size = 0
    try:
        with os.fdopen(handle, "wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail="파일이 너무 큽니다.")
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        storage = catalog.storage_for(str(hub.settings.storage_dir))
        blob = await anyio.to_thread.run_sync(storage.put_blob_file, temp)
    finally:
        Path(temp).unlink(missing_ok=True)
    if kind == "file":

        def record() -> dict[str, Any]:
            with hub.db.session() as db:
                node = services.authenticate_node(db, token)
                return training.add_file(db, node, job_id, name, blob, size, key, step, caption, media)

        return await anyio.to_thread.run_sync(record)
    if kind == "checkpoint":

        def keep() -> dict[str, Any]:
            with hub.db.session() as db:
                node = services.authenticate_node(db, token)
                return training.set_checkpoint(db, node, job_id, name, blob, size, epoch, storage)

        return await anyio.to_thread.run_sync(keep)
    return {"blob": blob, "bytes": size, "file_name": Path(name).name}


@agent_router.post("/finish")
def finish(
    job_id: str,
    body: TrainFinish,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    result = training.finish(db, node, job_id, body, catalog.storage_for(str(hub.settings.storage_dir)))
    db.commit()
    return result


# ---- files a run recorded (signed URL, like images) -------------------------------------


@media_router.get("/file/{file_id}")
def run_file(file_id: str, exp: int, sig: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)) -> Response:
    if not catalog.verify_media(hub.settings, "file", file_id, exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    row = training.get_file(db, file_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(row.blob):
        raise HTTPException(status_code=404, detail="파일이 저장소에 없습니다.")
    return blob_response(storage, row.blob, row.name, row.kind in ("image", "table-image"))


def blob_response(storage, blob: str, name: str, image: bool) -> StreamingResponse:
    """A stored file as a response: streamed (weights are large), shown in place only when it is an image."""
    kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
    # Only images are shown in place; anything else is offered as a download, whatever it contains.
    inline = image and kind.startswith("image/") and kind != "image/svg+xml"

    def stream():
        with storage.open(storage.blob_key(blob)) as source:
            while chunk := source.read(_CHUNK):
                yield chunk

    headers = {
        "Content-Disposition": f"{'inline' if inline else 'attachment'}; filename*=UTF-8''{quote(Path(name).name)}",
        "Content-Length": str(storage.blob_size(blob)),
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=3600",
    }
    return StreamingResponse(stream(), media_type=kind if inline else "application/octet-stream", headers=headers)


@media_router.get("/run-metrics/{run_id}")
def run_metrics(run_id: str, exp: int, sig: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)) -> Response:
    """The run's metrics at every step as CSV (with a BOM, so spreadsheet programs read Korean names right)."""
    if not catalog.verify_media(hub.settings, "run-metrics", run_id, exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    run = training.get_run(db, run_id)
    file_name = quote(f"{run.name or run.id}-metrics.csv")
    return Response(
        training.metrics_csv(db, run).encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=\"metrics.csv\"; filename*=UTF-8''{file_name}"},
    )


@media_router.get("/run-files/{run_id}")
def run_files(
    run_id: str, exp: int, sig: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)
) -> FileResponse:
    """Everything a run recorded, as one zip with the folders the files were written in."""
    if not catalog.verify_media(hub.settings, "run-files", run_id, exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    run = training.get_run(db, run_id)
    rows = training.files_of(db, run_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    incoming = hub.settings.storage_dir / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=incoming, suffix=".zip")
    with os.fdopen(handle, "wb") as out, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as bundle:
        for row in rows:
            if not storage.has_blob(row.blob):
                continue
            with storage.open(storage.blob_key(row.blob)) as source, bundle.open(row.name, "w", force_zip64=True) as target:
                while chunk := source.read(_CHUNK):
                    target.write(chunk)
    file_name = quote(f"{run.name or run.id}.zip")
    return FileResponse(
        temp,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=\"run.zip\"; filename*=UTF-8''{file_name}"},
        background=BackgroundTask(lambda: Path(temp).unlink(missing_ok=True)),
    )


# ---- weights download (signed URL, like images) ---------------------------------------


@media_router.get("/model/{model_id}")
def download_model(
    model_id: str, exp: int, sig: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)
) -> StreamingResponse:
    if not catalog.verify_media(hub.settings, "model", model_id, exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    model = training.get_model(db, model_id)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(model.blob):
        raise HTTPException(status_code=404, detail="가중치 파일이 저장소에 없습니다.")
    suffix = Path(model.file_name).suffix or ".pt"

    def stream():
        with storage.open(storage.blob_key(model.blob)) as source:
            while chunk := source.read(_CHUNK):
                yield chunk

    # Model names may be Korean; headers are latin-1, so the real name goes in the RFC 5987 form.
    file_name = quote(f"{model.name}-v{model.version}{suffix}")
    return StreamingResponse(
        stream(),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename=\"model{suffix}\"; filename*=UTF-8''{file_name}",
            "Content-Length": str(storage.blob_size(model.blob)),
        },
    )
