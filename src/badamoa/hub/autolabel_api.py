"""The 오토라벨 screen: runs across projects, what they can run over, and starting one (see ``autolabel``)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import autolabel, module_put, modules
from .deps import Hub, current_user, db_session, get_hub
from .models import User
from .services import ServiceError

router = APIRouter(prefix="/api/autolabel")


@router.get("/board")
def board(_: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """The runs going on now, then each project's runs, sets waiting and models that can label."""
    return autolabel.board(db, hub.settings)


@router.get("/runs")
def runs(
    project_id: str = "",
    set_id: str = "",
    engines: bool = False,
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> list[dict[str, Any]]:
    """Every run (of a project, of a labeling set), newest first; ``engines``: installed labelers' runs among them."""
    return autolabel.runs(db, hub.settings, project_id, set_id, engines)


@router.get("/engines")
def engines(_: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    """The labelers switched on, with the models and settings they said they have. Only what is known already: asking
    this never starts anything on a server."""
    return modules.engines(db)


@router.get("/runs/{op_id}")
def run(
    op_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    return autolabel.run_view(db, hub.settings, op_id)


@router.get("/runs/{run_id}/samples")
def samples(
    run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """An installed labeler's run: a few pictures it found the most on (``most``) and was least sure of (``doubt``)."""
    return module_put.samples(db, hub.settings, run_id)


@router.get("/runs/{run_id}/detail")
def detail(
    run_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """An installed labeler's run as its page shows it (the module contract's ``runs.get``), also while it is off."""
    return modules.run_view(db, hub.settings, module_put.run_of(db, run_id))


@router.get("/runs/{run_id}/images")
def images(
    run_id: str,
    offset: int = 0,
    limit: int = 50,
    filter: str = "all",  # noqa: A002  (the query's name)
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Its images with what it answered (the contract's ``runs.images``), also while the labeler is off."""
    asked = {"offset": offset, "limit": limit, "filter": filter}
    return modules.images_of(db, hub.settings, module_put.run_of(db, run_id), asked)


@router.post("/runs/{run_id}/put")
def put(run_id: str, user: User = Depends(current_user), hub: Hub = Depends(get_hub)) -> dict[str, Any]:
    """Put its result into the dataset's work in progress, with the classes that has not (``stands.missing_classes`` of
    the run). It goes on in the background: the run's ``stands`` says how far it is and when it is in."""
    return module_put.put(hub.db, user.id, run_id)


@router.post("/runs/{run_id}/undo")
def undo(run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """Every image it changed in the work in progress back to the labels it had; one changed since stays (``kept``)."""
    result = module_put.undo(db, user, run_id)
    db.commit()
    return result


class Drop(BaseModel):
    back: bool = False


@router.post("/runs/{run_id}/drop")
def drop(run_id: str, body: Drop, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """버리기: its result is not used (``back``: after all). The run stays in the list."""
    result = module_put.drop(db, user, run_id, body.back)
    db.commit()
    return result


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, bool]:
    """기록 지우기: the run and all it found or predicted, for good. Labels in a version stay."""
    autolabel.delete_run(db, user, run_id)
    db.commit()
    return {"ok": True}


@router.get("/targets")
def targets(project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """A project's labeling sets and its datasets' images (by split and label state) to run over."""
    return autolabel.targets(db, project_id)


@router.get("/models")
def models(
    set_id: str = "",
    release_id: str = "",
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """The models that can label a set's (or a dataset version's) images, and the servers it can run on."""
    if not set_id and not release_id:
        raise ServiceError(400, "라벨링 묶음이나 데이터셋 버전을 고르세요.")
    return autolabel.offer(db, hub.settings, set_id, release_id)


class Start(BaseModel):
    model_id: str
    # what it runs over: a labeling set's images not labelled yet, or a dataset version's (made into a set first)
    set_id: str = ""
    release_id: str = ""
    split: str = ""  # with release_id: one split's images ("" all)
    name: str = ""  # with release_id: the new set's name
    part_size: int = 50
    review: bool = True
    keep: float = autolabel.KEEP  # predictions below are dropped
    accept: float | None = None  # images whose predictions all reach it are saved and sent on at once
    gpus: int | None = None  # 0: on the CPU (by default a GPU when the server has one)
    node_id: str = ""  # where it runs ("" the server holding the images); another one receives the images first
    gpu_indices: list[int] | None = None  # that GPU of the server (one)
    data_after: str = ""  # keep | delete: the copy the server received, once it is over


@router.post("")
def start(body: Start, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """Start one: over a set, or over a dataset's images nobody labelled yet (a set of them is made first)."""
    if body.set_id:
        op = autolabel.start(
            db, user, body.set_id, body.model_id, keep=body.keep, accept=body.accept, gpus=body.gpus, node_id=body.node_id,
            gpu_indices=body.gpu_indices, data_after=body.data_after,
        )  # fmt: skip
        set_id = body.set_id
    elif body.release_id:
        found, op = autolabel.start_on_images(
            db,
            user,
            body.release_id,
            body.model_id,
            name=body.name,
            split=body.split,
            part_size=body.part_size,
            review=body.review,
            keep=body.keep,
            accept=body.accept,
            gpus=body.gpus,
            node_id=body.node_id,
            gpu_indices=body.gpu_indices,
            data_after=body.data_after,
        )
        set_id = found.id
    else:
        raise ServiceError(400, "라벨링 묶음이나 데이터셋 버전을 고르세요.")
    db.commit()
    return {"id": op.id, "job_id": op.job_id, "set_id": set_id}
