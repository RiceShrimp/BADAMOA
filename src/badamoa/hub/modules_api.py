"""Endpoints for modules: admins install and switch them, their screens ask through one door, nodes run them."""

from __future__ import annotations

import os
import posixpath
import shutil
import tempfile
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy.orm import Session

from badamoa.core import modules as module_format

from . import catalog, hub_storage, module_sources, modules, services
from .deps import Hub, admin_user, bearer_token, current_node, current_user, db_session, get_hub
from .models import Node, User
from .training_api import blob_response

router = APIRouter(prefix="/api/modules")
agent_router = APIRouter(prefix="/api/agent/jobs/{job_id}/module")
media_router = APIRouter(prefix="/media/module")


def _storage(hub: Hub):
    return catalog.storage_for(str(hub.settings.storage_dir))


# ---- admins ----------------------------------------------------------------------------


@router.get("")
def listing(
    user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    """The modules switched on (admins: every installed one, with why one cannot be)."""
    return modules.listing(db, hub.settings, user)


@router.post("")
async def install(request: Request, hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """Install a module or a new version of it (admins). The request body is the ``.moamod`` file, written to disk
    as it arrives: it may be hundreds of MB."""
    token = bearer_token(request)
    expected = int(request.headers.get("content-length") or 0)

    def check() -> None:  # before reading a body that may be gigabytes
        with hub.db.session() as db:
            user = services.authenticate(db, token)
            if user is None:
                raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
            services.require_admin(user)
        if expected > module_format.MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="모듈 파일이 너무 큽니다.")
        room = shutil.disk_usage(hub.settings.storage_dir).free - hub_storage.keep_free(hub.settings)
        if 2 * expected > room:  # as it arrives, then in the storage
            raise HTTPException(status_code=507, detail="Hub의 디스크에 모듈을 둘 자리가 모자랍니다.")

    await anyio.to_thread.run_sync(check)
    incoming = hub.settings.storage_dir / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=incoming, suffix=".part")
    size = 0
    try:
        with os.fdopen(handle, "wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > module_format.MAX_FILE_BYTES:
                    raise HTTPException(status_code=413, detail="모듈 파일이 너무 큽니다.")
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")

        def work() -> dict[str, Any]:
            with hub.db.session() as db:
                user = services.authenticate(db, token)
                if user is None:
                    raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
                row = modules.install(db, user, hub.settings, _storage(hub), Path(temp))
                return modules.view(db, hub.settings, row)

        return await anyio.to_thread.run_sync(work)
    finally:
        Path(temp).unlink(missing_ok=True)


class Address(BaseModel):
    url: str = ""  # https, of the module file ("" with ``name``: the address kept for that module)
    key: SecretStr = SecretStr("")  # for a place not open to everyone, sent as Bearer to that place only
    keep: bool = False  # keep both for the module's next version
    inner: str = ""  # the host of this machine or the inner network that is meant
    name: str = ""  # a new version of this module


@router.post("/_address")
def fetch(body: Address, user: User = Depends(admin_user), hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """Install a module, or its new version, from an address (admins). It goes on in the background: ask for the id."""
    return module_sources.fetch(
        hub.db, hub.settings, user.id, url=body.url, key=body.key.get_secret_value(), keep=body.keep, inner=body.inner,
        name=body.name,
    )  # fmt: skip


@router.get("/_address/{fetch_id}")
def fetching(fetch_id: str, _: User = Depends(admin_user), hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """How far an install by address is: ``state`` running, done (with ``module``) or failed (with ``error``)."""
    return module_sources.progress(hub.settings, fetch_id)


@router.delete("/_address/{fetch_id}")
def stop_fetching(fetch_id: str, _: User = Depends(admin_user), hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    module_sources.stop(hub.settings, fetch_id)
    return {"ok": True}


@router.delete("/{name}/address")
def forget_address(
    name: str, user: User = Depends(admin_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Forget the address and the key kept for a module."""
    row = modules.get(db, name)
    services.audit(db, user.id, "ui", "module.forget", row.name)
    module_sources.forget(db, hub.settings, name)
    db.commit()
    return {"ok": True}


class Switch(BaseModel):
    enabled: bool


@router.patch("/{name}")
def switch(
    name: str, body: Switch, user: User = Depends(admin_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    row = modules.switch(db, user, name, body.enabled)
    db.commit()
    return modules.view(db, hub.settings, row)


@router.delete("/{name}")
def remove(
    name: str, user: User = Depends(admin_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Take a module out: its runs and every label already in a dataset stay."""
    modules.remove(db, user, hub.settings, name)
    db.commit()
    return {"ok": True}


# ---- a module's screen (through the page around it) --------------------------------------


@router.get("/{name}/active")
def active(
    name: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    """Its runs going on or just ended: the page tells the module's screen when one changes."""
    return modules.active(db, hub.settings, name)


@router.post("/{name}/call/{what}")
def call(
    name: str, what: str, args: dict[str, Any] | None = None, user: User = Depends(current_user), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """One call of the module contract (docs/MODULES.md): ``{"result": …}``."""
    return {"result": modules.call(hub.db, hub.settings, user.id, name, what, args or {})}


@media_router.get("/{blob}/{seal}/{path:path}")
def screen(blob: str, seal: str, path: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)) -> Response:
    """A file of the module's screen. It runs in a frame of its own origin, cut off from the network."""
    data = modules.screen_file(db, hub.settings, _storage(hub), blob, seal, path)
    return Response(
        data,
        headers={
            "Content-Type": modules.SCREEN_TYPES[posixpath.splitext(posixpath.normpath(path))[1].lower()],
            "Content-Security-Policy": modules.SCREEN_POLICY,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Access-Control-Allow-Origin": "*",  # module scripts and fonts: the frame has no origin of its own
            "Cache-Control": "private, max-age=3600",
        },
    )


# ---- nodes -----------------------------------------------------------------------------


@agent_router.get("/bundle")
def bundle(
    job_id: str, node: Node = Depends(current_node), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> StreamingResponse:
    """The module file this job runs (the one it was started with, also when a newer one came since)."""
    job = modules.running_job(db, node, job_id)
    blob = str(((job.params or {}).get("module") or {}).get("sha256") or "")
    storage = _storage(hub)
    if not blob or not storage.has_blob(blob):
        raise HTTPException(status_code=404, detail="모듈 파일이 저장소에 없습니다.")
    return blob_response(storage, blob, "module.moamod", False)


@agent_router.get("/manifest")
def manifest(
    job_id: str,
    after: int = 0,
    limit: int = modules.PAGE,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
) -> dict[str, Any]:
    page = modules.manifest(db, node, job_id, after, limit)
    db.commit()
    return page


class Report(BaseModel):
    progress: dict[str, Any] | None = None
    live: dict[str, Any] | None = None


@agent_router.post("/report")
def report(
    job_id: str, body: Report, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    modules.report(db, node, job_id, body.progress, body.live)
    db.commit()
    return {"ok": True}


class Rows(BaseModel):
    rows: list[Any] = Field(default_factory=list)


@agent_router.post("/rows")
def rows(job_id: str, body: Rows, node: Node = Depends(current_node), db: Session = Depends(db_session)) -> dict[str, Any]:
    """A batch of labels.jsonl, each line with its image's findings."""
    taken, ignored = modules.take_rows(db, node, job_id, body.rows)
    db.commit()
    return {"rows": taken, "ignored": ignored}


@agent_router.post("/finish")
def finish(
    job_id: str, body: dict[str, Any], node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    modules.finish(db, node, job_id, body)
    db.commit()
    return {"ok": True}


class Failure(BaseModel):
    message: str = ""


@agent_router.post("/fail")
def fail(
    job_id: str, body: Failure, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    modules.fail(db, node, job_id, body.message)
    db.commit()
    return {"ok": True}
