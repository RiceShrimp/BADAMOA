"""추론 endpoints: uploads, looks and the models kept on for people; the next input and its answer for nodes."""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import catalog, infer, infer_video, services
from .config import HubSettings
from .db import utcnow
from .deps import Hub, bearer_token, current_node, current_user, db_session, get_hub
from .infer_models import InferUpload
from .models import ApiToken, Node, User

router = APIRouter(prefix="/api/infer")
agent_router = APIRouter(prefix="/api/agent/jobs/{job_id}/serve")
draw_router = APIRouter(prefix="/api/agent/jobs/{job_id}/draw")
media_router = APIRouter(prefix="/media/infer")

TICKET = "badamoa_infer"
TICKET_S = 12 * 3600
POLL_S = 0.15  # how often a waiting model's question is looked at again
LOOK_AROUND_S = 2.0  # how often it is asked whether another job needs its place


# ---- settings, models, places ----------------------------------------------------------------------------


@router.get("/limits")
def limits(user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)) -> dict:
    """The largest file taken, the room left, how long uploads are kept."""
    return infer.limits(db, hub.settings, user)


@router.get("/usage")
def usage(user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """An admin's: how much uploads take, by person (not what they are)."""
    return infer.usage(db, user)


class Policy(BaseModel):
    keep_days: float | None = None
    idle_s: float | None = None
    image_mb: float | None = None
    video_gb: float | None = None


@router.put("/policy")
def set_policy(body: Policy, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    done = infer.set_policy(db, user, **body.model_dump())
    db.commit()
    return done


@router.get("/models")
def models(user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)) -> list:
    """Every model that can be looked with, and an 오토라벨 module's when one is on."""
    from . import infer_modules

    found = infer.list_models(db) + infer_modules.list_models(db, hub.settings, user)
    db.commit()
    return found


@router.get("/places")
def places(
    what: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    return infer.places(db, hub.settings, what)


# ---- uploads ------------------------------------------------------------------------------------------------


@router.post("/uploads")
async def upload(request: Request, name: str = "", hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """An image or video, the body being the file itself: written to disk as it comes, never held in memory."""
    token = bearer_token(request)
    ticket = uuid.uuid4().hex
    try:
        size = int(request.headers.get("content-length") or 0)
    except ValueError:
        size = 0

    def before() -> int:
        with hub.db.session() as db:
            user = services.authenticate(db, token)
            if user is None:
                raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
            return infer.make_room(db, hub.settings, user, ticket, name, size)

    most = await anyio.to_thread.run_sync(before)
    handle, temp = tempfile.mkstemp(dir=infer.folder(hub.settings, "incoming"), suffix=".part")
    try:
        got = 0
        with os.fdopen(handle, "wb") as out:
            async for chunk in request.stream():
                got += len(chunk)
                if got > most:
                    raise HTTPException(status_code=413, detail=f"{name}: 파일이 너무 크거나 남은 공간이 모자랍니다.")
                await anyio.to_thread.run_sync(out.write, chunk)
        if size and got != size:
            raise HTTPException(status_code=400, detail=f"{name}: 올리다가 끊겼습니다. 다시 올리세요.")

        def keep() -> dict[str, Any]:
            with hub.db.session() as db:
                user = services.authenticate(db, token)
                if user is None:
                    raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
                row = infer.keep_upload(db, hub.settings, user, name, Path(temp))
                return infer.upload_view(db, hub.settings, row)

        return await anyio.to_thread.run_sync(keep)
    finally:
        infer.room_given(ticket)
        Path(temp).unlink(missing_ok=True)


@router.get("/uploads")
def uploads(user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)) -> list:
    """What this person uploaded and is still kept."""
    return infer.list_uploads(db, hub.settings, user)


@router.delete("/uploads/{upload_id}")
def delete_upload(
    upload_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, bool]:
    infer.delete_upload(db, hub.settings, user, upload_id)
    db.commit()
    return {"ok": True}


# ---- who may see an upload's file: <img> and <video> send no token, a cookie of this Hub's own they do ---------


def _seal(settings: HubSettings, token_id: str, until: int) -> str:
    return catalog._sign(settings, "infer-ticket", token_id, until)


@router.post("/ticket")
def ticket(
    request: Request, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> Response:
    """Lets this browser show its user's own uploads. An address copied to someone else opens nothing."""
    from sqlalchemy import select

    row = db.scalar(select(ApiToken).where(ApiToken.token_hash == services.hash_token(bearer_token(request))))
    until = int(time.time()) + TICKET_S
    reply = JSONResponse({"ok": True, "until": until})
    reply.set_cookie(
        TICKET, f"{row.id}.{until}.{_seal(hub.settings, row.id, until)}", max_age=TICKET_S, path="/media/infer",
        httponly=True, samesite="strict", secure=request.url.scheme == "https",
    )  # fmt: skip
    return reply


@router.delete("/ticket")
def end_ticket() -> Response:
    reply = JSONResponse({"ok": True})
    reply.delete_cookie(TICKET, path="/media/infer")
    return reply


def viewer(request: Request, db: Session = Depends(db_session), hub: Hub = Depends(get_hub)) -> User:
    """The person of the browser's ticket, while the sign-in it was made with still holds."""
    token_id, _, rest = request.cookies.get(TICKET, "").partition(".")
    until, _, seal = rest.partition(".")
    if token_id and until.isdigit() and int(until) > time.time():
        import hmac

        row = db.get(ApiToken, token_id) if hmac.compare_digest(_seal(hub.settings, token_id, int(until)), seal) else None
        if row is not None and not (row.expires_at and row.expires_at < utcnow()) and row.user.disabled_at is None:
            return row.user
    raise HTTPException(status_code=403, detail="이 파일을 올린 사람만 볼 수 있습니다. 추론 화면에서 여세요.")


_PRIVATE = {
    "Cache-Control": "private, no-cache", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox",
}  # fmt: skip


@router.get("/tasks/{task_id}/drawn")
def drawn_state(
    task_id: int, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any] | None:
    """How far the drawn video is."""
    return infer_video.drawn_view(db, hub.settings, infer_video.mine(db, user, task_id))


@media_router.get("/drawn/{task_id}")
def drawn_file(
    task_id: int, user: User = Depends(viewer), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> FileResponse:
    task = infer_video.mine(db, user, task_id)
    now = infer_video.drawn_view(db, hub.settings, task)
    if now is None or now["state"] != "ready":
        raise HTTPException(status_code=404, detail="그린 영상이 없습니다.")
    path = infer.frames_path(hub.settings, task.id) / f"drawn.{now['format']}"
    name = infer_video.file_name(db, task, now["format"])
    return FileResponse(path, filename=name, headers=_PRIVATE)


@media_router.get("/{upload_id}/{what}")
def upload_file(
    upload_id: str, what: str, user: User = Depends(viewer), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> FileResponse:
    row: InferUpload = infer.get_upload(db, user.id, upload_id)
    path = infer.view_path(hub.settings, row) if what == "view" else infer.upload_path(hub.settings, row)
    if what not in ("view", "file") or not path.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(path, headers=_PRIVATE)


# ---- looks -------------------------------------------------------------------------------------------------------


class Look(BaseModel):
    models: list[dict[str, Any]] = Field(default_factory=list)  # [{"what": "model:<id>", "words"}]
    # [{"kind": "upload", "id"} | {"kind": "item", "release", "id"} | {"kind": "source", "release", "path"}]
    inputs: list[dict[str, Any]] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)  # node, device ("" | "cpu"), every (images a second)
    again: bool = False  # what failed or was stopped, once more


def _shown(db: Session, hub: Hub, user: User, look_id: str, after: int = 0) -> dict[str, Any]:
    look = infer.get_look(db, user, look_id)
    return infer.look_view(db, hub.settings, user, look, after)


@router.post("/looks")
def start_look(
    body: Look, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    look = infer.look_at(db, hub.settings, user, body.models, body.inputs, body.options)
    db.commit()
    return _shown(db, hub, user, look.id)


@router.put("/looks/{look_id}")
def change_look(
    look_id: str,
    body: Look,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """The same look with other models or inputs: only what was not answered before is asked."""
    infer.look_at(db, hub.settings, user, body.models, body.inputs, body.options, look_id, body.again)
    db.commit()
    return _shown(db, hub, user, look_id)


@router.get("/looks")
def recent(user: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    return infer.recent(db, user)


@router.get("/looks/{look_id}")
def one_look(
    look_id: str,
    after: int = 0,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """``after``: the ``changed`` of the last reply; only answers that changed since come back, without the inputs."""
    infer.settle(db, hub.settings)
    db.commit()
    return _shown(db, hub, user, look_id, after)


@router.delete("/looks/{look_id}")
def delete_look(
    look_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, bool]:
    infer.delete_look(db, hub.settings, user, look_id)
    db.commit()
    return {"ok": True}


@router.post("/looks/{look_id}/stop")
def stop_look(look_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, int]:
    stopped = infer.stop_look(db, user, look_id)
    db.commit()
    return {"stopped": stopped}


class Device(BaseModel):
    device: str = "cpu"


@router.post("/looks/{look_id}/device")
def switch_device(
    look_id: str,
    body: Device,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Not to wait for a GPU: what is not answered yet goes to the CPU."""
    infer.switch_device(db, hub.settings, user, look_id, body.device)
    db.commit()
    return _shown(db, hub, user, look_id)


@router.post("/sessions/{session_id}/off")
def turn_off(
    session_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, bool]:
    infer.turn_off(db, hub.settings, user, session_id)
    db.commit()
    return {"ok": True}


# ---- a video's answers ------------------------------------------------------------------------------------------------


@router.get("/tasks/{task_id}/rows/{number}")
def video_rows(
    task_id: int,
    number: int,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> list[Any]:
    """100 samples' answers from sample ``number`` × 100 on, as far as there are: [number, time, labels, scores]."""
    return infer_video.rows_file(hub.settings, infer_video.mine(db, user, task_id), number)


@router.get("/tasks/{task_id}/bars")
def video_bars(
    task_id: int, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """How many of each class at which confidence, over the length of the video."""
    return infer_video.bars(hub.settings, infer_video.mine(db, user, task_id))


@router.get("/tasks/{task_id}/parts/{number}")
def video_part(
    task_id: int,
    number: int,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> Response:
    """Two seconds of the copy to play; ``X-Samples``: which sample each of its pictures shows ("0x1 1x2 …")."""
    path, samples = infer_video.part(hub.settings, infer_video.mine(db, user, task_id), number)
    headers = {"X-Samples": samples, "Cache-Control": "private, no-store"}
    if path is None:
        return Response(status_code=204, headers=headers)
    return FileResponse(path, media_type="video/webm", headers=headers)


@router.get("/tasks/{task_id}/found")
def video_found(
    task_id: int,
    format: str = "json",  # noqa: A002 - the word people know
    conf: float = 0.25,
    off: str = "[]",  # class names left out, as a JSON list
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> StreamingResponse:
    """What was found at every moment, at the confidence and classes given: JSON or CSV."""
    import json

    task = infer_video.mine(db, user, task_id)
    try:
        hidden = [str(v) for v in json.loads(off)]
    except (ValueError, TypeError):
        hidden = []
    kind = "csv" if format == "csv" else "json"
    lines = infer_video.download(db, hub.settings, task, kind, conf, hidden)
    name = quote(infer_video.file_name(db, task, kind))
    return StreamingResponse(
        lines,
        media_type="text/csv; charset=utf-8" if kind == "csv" else "application/json",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"},
    )


class Drawn(BaseModel):
    conf: float = 0.25
    off: list[str] = Field(default_factory=list)
    tag: str = "both"
    fill: bool = True
    colours: list[list[int]] = Field(default_factory=list)  # each class's red, green, blue as on the screen
    format: str = "webm"  # webm (browsers) | mp4 (MPEG-4, other programs)


@router.post("/tasks/{task_id}/drawn")
def draw_video(
    task_id: int,
    body: Drawn,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, bool]:
    """Make the video with what the screen shows drawn on it (``drawn`` of the task says when it is ready)."""
    infer_video.draw(db, hub.settings, user, infer_video.mine(db, user, task_id), body.model_dump())
    db.commit()
    return {"ok": True}


# ---- a version's images to pick from -------------------------------------------------------------------------------


class Pick(BaseModel):
    release_id: str
    n: int = 20
    split: str | None = None
    state: str = ""
    class_id: list[int] | None = None
    camera: str = ""


@router.post("/pick")
def pick(body: Pick, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """Any ``n`` images of a version, under its filters."""
    ids = infer.pick(db, body.release_id, body.n, body.split, body.state, body.class_id, body.camera)
    return {"ids": ids}


@router.get("/releases/{release_id}/videos")
def release_videos(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """The cameras (or videos) its images are of, and the videos themselves where they still can be read."""
    return {"cameras": infer.cameras(db, release_id), "videos": infer.release_videos(db, release_id)}


# ---- nodes ---------------------------------------------------------------------------------------------------------


class State(BaseModel):
    state: str


@agent_router.post("/state")
def report_state(
    job_id: str, body: State, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    infer.report_state(db, node, job_id, body.state)
    db.commit()
    return {"ok": True}


class Wait(BaseModel):
    wait_seconds: float = Field(default=20.0, ge=0, le=60)
    together: int = Field(default=1, ge=1, le=64)  # images it takes at once


@agent_router.post("/next")
async def next_input(job_id: str, body: Wait, request: Request, hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """Long-poll: the next input for the model kept on, or that it should stop."""
    token = bearer_token(request)
    deadline = time.monotonic() + body.wait_seconds
    looked = 0.0

    def once(look_around: bool) -> dict[str, Any] | None:
        with hub.db.session() as db:
            node = services.authenticate_node(db, token)
            if node is None:
                raise HTTPException(status_code=401, detail="서버 인증 실패")
            return infer.next_task(db, hub.settings, node, job_id, look_around, body.together)

    while True:
        around = time.monotonic() - looked > LOOK_AROUND_S
        looked = time.monotonic() if around else looked
        found = await anyio.to_thread.run_sync(once, around)
        if found is not None:
            return found
        if time.monotonic() >= deadline or await request.is_disconnected():
            return {}
        await anyio.sleep(POLL_S)


@agent_router.post("/answer")
def answer(
    job_id: str, body: dict[str, Any], node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    infer.answer(db, node, job_id, body)
    db.commit()
    return {"ok": True}


@agent_router.post("/frames")
def frames(
    job_id: str,
    body: dict[str, Any],
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    reply = infer_video.take_frames(db, hub.settings, node, job_id, body)
    db.commit()
    return reply


@agent_router.put("/part/{task_id}")
async def part(
    job_id: str,
    task_id: int,
    number: int,
    request: Request,
    samples: str = "",
    hub: Hub = Depends(get_hub),
) -> dict[str, bool]:
    token, content = bearer_token(request), await request.body()

    def keep() -> None:
        with hub.db.session() as db:
            node = services.authenticate_node(db, token)
            if node is None:
                raise HTTPException(status_code=401, detail="서버 인증 실패")
            infer_video.take_part(db, hub.settings, node, job_id, task_id, number, samples, content)

    await anyio.to_thread.run_sync(keep)
    return {"ok": True}


@agent_router.get("/input/{task_id}")
def input_file(
    job_id: str,
    task_id: int,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> FileResponse:
    path = infer.input_file(db, hub.settings, node, job_id, task_id)
    return FileResponse(path, media_type="application/octet-stream", filename=quote(path.name))


@agent_router.get("/bundle")
def bundle(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> Response:
    """A module's file, as the module's own jobs fetch it."""
    return blob(job_id, "module", node, db, hub)


@agent_router.get("/blob/{what}")
def blob(
    job_id: str,
    what: str,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> Response:
    """The model's weights, or its template's code, as the session's job names them."""
    from .training_api import blob_response

    job, _ = infer._serving(db, node, job_id)
    params = job.params or {}
    key = {
        "weights": (params.get("weights") or {}).get("blob"),
        "template": (params.get("template") or {}).get("sha256"),
        "module": (params.get("module") or {}).get("sha256"),
    }.get(what)
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not key or not storage.has_blob(key):
        raise HTTPException(status_code=404, detail="파일이 저장소에 없습니다.")
    return blob_response(storage, key, what, False)


# ---- nodes: the video with the boxes drawn (``model.draw``) ----------------------------------------------------------


@draw_router.get("/rows")
def draw_rows(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> StreamingResponse:
    import json

    _, task = infer_video._drawing(db, node, job_id)
    lines = (json.dumps(row, separators=(",", ":")) + "\n" for row in infer_video.every_row(hub.settings, task))
    return StreamingResponse(lines, media_type="application/x-ndjson")


@draw_router.get("/input/{task_id}")
def draw_input(
    job_id: str,
    task_id: int,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> FileResponse:
    _, task = infer_video._drawing(db, node, job_id)
    row = db.get(InferUpload, task.input.get("id")) if task.input.get("kind") == "upload" else None
    path = infer.upload_path(hub.settings, row) if row is not None else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="올린 영상이 지워졌습니다.")
    return FileResponse(path, media_type="application/octet-stream")


class Done(BaseModel):
    done: float


@draw_router.post("/progress")
def draw_progress(
    job_id: str, body: Done, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    infer_video.draw_progress(db, node, job_id, body.done)
    db.commit()
    return {"ok": True}


@draw_router.put("/file")
async def draw_file(job_id: str, request: Request, hub: Hub = Depends(get_hub)) -> dict[str, bool]:
    token = bearer_token(request)
    handle, temp = tempfile.mkstemp(dir=infer.folder(hub.settings, "incoming"), suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out:
            async for chunk in request.stream():
                await anyio.to_thread.run_sync(out.write, chunk)

        def keep() -> None:
            with hub.db.session() as db:
                node = services.authenticate_node(db, token)
                if node is None:
                    raise HTTPException(status_code=401, detail="서버 인증 실패")
                infer_video.draw_finish(db, hub.settings, node, job_id, Path(temp))

        await anyio.to_thread.run_sync(keep)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {"ok": True}
