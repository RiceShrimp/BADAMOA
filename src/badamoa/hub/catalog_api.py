"""Dataset catalog endpoints: user API, node import protocol, signed media URLs."""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from badamoa.core.protocol import ImportBegin, ImportChunk, ImportFinish, ImportNotes, ImportProgress, ImportSame

from . import (
    came_in,
    catalog,
    checks,
    dataset_move,
    division,
    drafts,
    findings,
    fit,
    frames,
    image_infos,
    item_lists,
    mixes,
    originals,
    origins,
    overview,
    purge,
    qa,
    review,
    services,
    stars,
    tidy,
    versions,
)
from . import trash as trash_box
from .catalog_models import Dataset, Item
from .deps import Hub, admin_user, current_node, current_user, db_session, get_hub
from .models import Node, User

router = APIRouter(prefix="/api")
agent_router = APIRouter(prefix="/api/agent/jobs/{job_id}/import")
media_router = APIRouter(prefix="/media")


# ---- projects & tree -------------------------------------------------------------


class NewProject(BaseModel):
    name: str
    task: str = ""  # ignored since 0.34.0: each dataset has its own task, chosen when importing
    folder: str = ""
    description: str = ""


@router.get("/projects")
def list_projects(_: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    return catalog.list_projects(db)


@router.post("/projects")
def create_project(body: NewProject, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    project = catalog.create_project(db, user, body.name, body.folder, body.description)
    db.commit()
    return next(p for p in catalog.list_projects(db) if p["id"] == project.id)


class ProjectPatch(BaseModel):
    name: str | None = None
    folder: str | None = None  # "" takes it out of its folder
    description: str | None = None


@router.patch("/projects/{project_id}")
def update_project(
    project_id: str, body: ProjectPatch, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    catalog.update_project(db, user, project_id, **body.model_dump(exclude_unset=True))
    db.commit()
    return next(p for p in catalog.list_projects(db) if p["id"] == project_id)


class DatasetPatch(BaseModel):
    name: str


@router.patch("/datasets/{dataset_id}")
def rename_dataset(
    dataset_id: str, body: DatasetPatch, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Rename a dataset: every version of it goes by the new name (the project's maker or an admin)."""
    dataset = catalog.rename_dataset(db, user, dataset_id, body.name)
    db.commit()
    return {"id": dataset.id, "name": dataset.name}


class DatasetMove(BaseModel):
    project_id: str
    name: str = ""  # what it is called there, when that project has a dataset of its name already


@router.get("/datasets/{dataset_id}/move")
def dataset_move_plan(
    dataset_id: str, project_id: str = "", _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """What moving a dataset to another project takes along and leaves, and what holds it now."""
    return dataset_move.plan(db, dataset_id, project_id)


@router.post("/datasets/{dataset_id}/move")
def move_dataset(
    dataset_id: str, body: DatasetMove, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Move a dataset, every version of it and its labeling sets, to another project (the maker of both or an
    admin); training runs and models stay where they were made."""
    moved = dataset_move.move(db, user, dataset_id, body.project_id, body.name)
    db.commit()
    return moved


class ReleasePatch(BaseModel):
    version: str


@router.patch("/releases/{release_id}")
def rename_release(
    release_id: str, body: ReleasePatch, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Rename a version within its dataset (not a work in progress, which is named when it is made a version)."""
    release = catalog.rename_release(db, user, release_id, body.version)
    db.commit()
    return {"id": release.id, "version": release.version}


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """To the trash, with its datasets, runs and models; the person who made it or an admin."""
    catalog.set_project_deleted(db, user, project_id, True)
    db.commit()
    return {"ok": True}


@router.post("/projects/{project_id}/restore")
def restore_project(project_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    catalog.set_project_deleted(db, user, project_id, False)
    db.commit()
    return {"ok": True}


@router.get("/trash/count")
def trash_count(_: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, int]:
    return trash_box.count(db)


@router.get("/trash")
def trash(
    _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """What was deleted (projects, dataset versions, runs, models, templates), to bring back."""
    return trash_box.listing(db, catalog.storage_for(str(hub.settings.storage_dir)))


class EmptyTrash(BaseModel):
    projects: list[str] | None = None  # all left out: everything in the trash
    releases: list[str] | None = None
    runs: list[str] | None = None
    models: list[str] | None = None
    templates: list[str] | None = None  # the id of any version of each
    frames: bool = False  # the pictures taken from videos only these held go from their servers too


@router.post("/trash/empty")
def empty_trash(
    body: EmptyTrash, user: User = Depends(admin_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Remove what is in the trash for good, and the stored files only it used. Cannot be undone."""
    result = purge.empty_trash(db, hub.settings, user, **body.model_dump())
    db.commit()
    return result


class NewFolder(BaseModel):
    name: str
    projects: list[str] = []  # moved into it; none: an empty folder


class FolderRename(BaseModel):
    name: str
    new_name: str


@router.get("/folders")
def list_folders(_: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    """Every folder, empty ones included, with how many projects are in it."""
    return catalog.list_folders(db)


@router.post("/folders")
def create_folder(body: NewFolder, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    result = catalog.create_folder(db, user, body.name, body.projects)
    db.commit()
    return result


@router.patch("/folders")
def rename_folder(body: FolderRename, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    result = catalog.rename_folder(db, user, body.name, body.new_name)
    db.commit()
    return result


@router.delete("/folders")
def delete_folder(name: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """The folder goes; its projects stay, outside any folder. (The name is a query parameter: any text works.)"""
    result = catalog.delete_folder(db, user, name)
    db.commit()
    return result


@router.get("/project-cards")
def project_cards(
    user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    """Every project as a card: collage, task, counts, the best model."""
    return overview.project_cards(db, hub.settings, user)


@router.get("/home")
def home(
    user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Totals, the projects touched last and the latest runs, for the home screen."""
    return overview.home(db, hub.settings, user)


@router.get("/projects/{project_id}/overview")
def project_page(
    project_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """A project with its datasets as cards and its best models."""
    return overview.project_page(db, hub.settings, project_id, user)


@router.get("/projects/{project_id}/datasets")
def project_tree(
    project_id: str, trash: bool = False, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> list[dict[str, Any]]:
    """A project's datasets with their versions, by name, those this person starred first."""
    return stars.first(user, catalog.tree(db, project_id, include_deleted=trash), lambda d: d["id"])


# ---- import ------------------------------------------------------------------------


@router.get("/imports")
def imports(user: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    """Dataset imports under way and those that ended in the last half hour, with how far they got."""
    return catalog.imports(db, user.id)


@router.post("/imports/{job_id}/pause")
def pause_import(job_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """Stop an import and keep what it registered, to go on with later (only the files not in it yet are read)."""
    result = catalog.pause_import(db, user, job_id, via="ui")
    db.commit()
    return result


@router.post("/imports/{job_id}/resume")
def resume_import(job_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """Go on with a paused import, on the same server and into the same version."""
    job = catalog.resume_import(db, user, job_id, via="ui")
    db.commit()
    return {"job_id": job.id}


@router.post("/imports/{job_id}/discard")
def discard_import(
    job_id: str, user: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> dict[str, Any]:
    """Throw a paused import away with what only it registered."""
    result = catalog.discard_import(db, user, hub.settings, job_id, via="ui")
    db.commit()
    return result


class ImportRequest(BaseModel):
    node_id: str
    path: str
    dataset: str
    version: str
    format: str = "auto"
    label_space: str = ""
    note: str = ""
    base_release_id: str = ""
    task: str = ""  # Det · Seg · Kpt · Cls, a named task, or "" to read it from the folder
    # An image without a label file: "background", "unlabelled" (to label), or "auto" (unlabelled when no file has labels)
    unlabelled: str = "auto"
    classes: list[str] = []  # class names for a folder that names none (images to label)
    full_read: bool = False  # read every file, even those the project holds unchanged
    skip_info: bool = False  # leave the folder's image_info.csv (cameras, sites …) alone, say one that cannot be read
    # format "video" (a folder of videos): every (seconds between pictures, 2), skip_same (leave out one nearly the
    # same as the last, true), max_frames (at most from one video, 200; 0: no limit), start, end (seconds or "1:30")
    video: dict[str, Any] | None = None


@router.post("/projects/{project_id}/imports")
def start_import(
    project_id: str,
    body: ImportRequest,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    job = catalog.start_import(
        db,
        user,
        project_id=project_id,
        node_id=body.node_id,
        path=body.path,
        dataset=body.dataset,
        version=body.version,
        fmt=body.format,
        unlabelled=body.unlabelled,
        classes=body.classes,
        full_read=body.full_read,
        skip_info=body.skip_info,
        video=body.video,
        label_space=body.label_space,
        note=body.note,
        base_release_id=body.base_release_id,
        task=body.task,
        via="ui",
    )
    db.commit()
    return services.job_view(db, hub.settings, job)


@router.get("/nodes/{node_id}/videos")
def survey_videos(
    node_id: str,
    path: str,
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """How many videos and images a folder on a node has, below it too (``partial``: it took too long to count all)."""
    return frames.survey(db, hub.settings, node_id, path)


@router.get("/projects/{project_id}/label-spaces")
def label_spaces(project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict]:
    """The project's class lists, the newest first: picked from for images nobody has labelled yet."""
    return catalog.label_spaces(db, project_id)


class LookAtVideos(BaseModel):
    path: str


@router.post("/nodes/{node_id}/videos")
def look_at_videos(
    node_id: str,
    body: LookAtVideos,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """A job that measures a folder's videos: its result says how many there are, how long (``lengths``: seconds and
    bytes of a picture, each), which cannot be read and the room left where their pictures go."""
    job = frames.look(db, user, node_id, body.path, via="ui")
    db.commit()
    return services.job_view(db, hub.settings, job)


@agent_router.post("/progress")
def import_progress(
    job_id: str, body: ImportProgress, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, bool]:
    catalog.import_progress(db, node, job_id, body)
    db.commit()
    return {"ok": True}


@agent_router.post("/begin")
def import_begin(
    job_id: str,
    body: ImportBegin,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    result = catalog.import_begin(db, node, job_id, body, hub.settings)
    db.commit()
    return result


@agent_router.post("/notes")
def import_notes(
    job_id: str, body: ImportNotes, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, int]:
    """Files the import tells of (labels that cannot be read …), a page at a time, once it has begun."""
    result = came_in.take(db, node, job_id, body.rows)
    db.commit()
    return result


@agent_router.get("/known")
def import_known(
    job_id: str, after: str = "", limit: int = 50_000, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The files the version of a resumed import holds already (a page in path order): the node skips them."""
    return catalog.import_known(db, node, job_id, after, limit)


@agent_router.post("/same")
def import_same(
    job_id: str, body: ImportSame, node: Node = Depends(current_node), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Which of these files the project holds unchanged (path, size, modification time): the node does not read them."""
    return catalog.import_same(db, node, job_id, body.files)


@agent_router.post("/items")
def import_items(
    job_id: str,
    body: ImportChunk,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    result = catalog.import_items(db, node, job_id, body, storage, hub.settings)
    db.commit()
    return result


@agent_router.post("/finish")
def import_finish(
    job_id: str,
    body: ImportFinish | None = None,
    node: Node = Depends(current_node),
    db: Session = Depends(db_session),
) -> dict[str, Any]:
    result = catalog.import_finish(db, node, job_id, body.video if body else None)
    db.commit()
    return result


# ---- releases ----------------------------------------------------------------------


@router.get("/releases/{release_id}")
def get_release(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    return catalog.release_view(db, release_id)


def item_filters(
    split: str | None = None,
    state: str = "",
    class_id: list[str] = Query(default=[]),  # one or several: class_id=3,5 or class_id=3&class_id=5
    site: list[str] = Query(default=[]),  # one or several: site=a&site=b
    camera: list[str] = Query(default=[]),
    q: str = "",
    label_source: list[str] = Query(default=[]),  # where imported labels came from, as their list says
    edited: bool = False,
    suspect: str = "",
    label_set: str = "",
    part: int | None = None,
    check: str = "",
    mistake: str = "",
    changed: str = "",
    let_be: bool = False,
    classes: str = "",  # 검수: class ids, comma separated (the findings of these classes)
    conf: float | None = None,  # 검수: a model check's thresholds (FiftyOne's when left out)
    min_area: float | None = None,
    reclass_conf: float | None = None,
    missed_iou: float | None = None,
    box_iou: float | None = None,  # 박스가 어긋난 라벨: a label and a prediction of one object overlapping less
    box_inside: bool = True,  # ... also where one box lies nearly inside the other (the whole against its visible part)
    box_conf: float | None = None,  # ... the model at least this sure of its box (``checks.BOX_CONFS``)
    class_iou: float | None = None,  # another class: the boxes overlap at least this much (``checks.CLASS_IOUS``)
    fit_conf: float | None = None,  # 모델 박스가 더 맞는 라벨: how sure one model must be (``checks.FIT_RULE``)
    fit_same: float | None = None,  # ... how near the sides opinions draw must be
    fit_off: float | None = None,  # ... how far a label's side must be from them
    fit_levels: str = "",  # ... 3 확실, 2 유력, 1 참고, e.g. 32
    fit_apart: bool = False,  # ... also what is set apart
    others: str = "",  # ... whose opinions beside the evaluation's: ids, none, or by itself
    rules: str = "",  # 검수: the box checks' thresholds, e.g. duplicate:0.9,tiny:5 (the defaults when left out)
    picks: str = "",  # 검수: several checks at once, e.g. rule:duplicate,model:extra (with suspect for a model's)
    ids: str = "",  # only these images, in this order (comma separated): 이미지 탐색's results
    versus: str = "",  # another version's id: only the images that differ from it (changed: how; also in, out, split)
    hidden: str = "",  # yes: only images with places to hide · no: only those without
    least: str = "",  # with an 오토라벨 run as suspect: how doubtful, by check, e.g. extra:0.5,unsure:0.8 (all else)
    only_run: bool = False,  # ... only the images it put labels into or has something to say of
) -> dict[str, Any]:
    """The conditions a version's list of images is asked with: the version screen's filters and 검수's checks."""
    return {
        "split": split,
        "state": state,
        "class_id": catalog.class_ids(class_id),
        "site": [s for s in site if s],
        "camera": [c for c in camera if c],
        "q": q,
        "label_source": [s for s in label_source if s],
        "edited": edited,
        "suspect": suspect,
        "label_set": label_set,
        "part": part,
        "check": check,
        "mistake": mistake,
        "changed": changed,
        "versus": versus,
        "let_be": let_be,
        "classes": [int(c) for c in classes.split(",") if c.strip().lstrip("-").isdigit()],
        "counting": checks.rule(
            conf, min_area, reclass_conf, missed_iou, box_iou, box_inside,
            fit_conf, fit_same, fit_off, fit_levels, fit_apart, others, box_conf, class_iou,
        ),
        "at": qa.limits(rules),
        "picks": [p for p in picks.split(",") if p.strip()],
        "ids": [int(i) for i in ids.split(",") if i.strip().isdigit()],
        "hidden": hidden,
        "least": findings.floors(least),
        "only_run": only_run,
    }


@router.get("/releases/{release_id}/items")
def list_items(
    release_id: str,
    offset: int = 0,
    limit: int = 60,
    pred: str = "",
    filters: dict[str, Any] = Depends(item_filters),
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    return catalog.list_items(db, hub.settings, release_id, **filters, offset=offset, limit=limit, pred=pred)


@router.get("/releases/{release_id}/came-in")
def how_it_came_in(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Of an imported version: label states and splits, the images without a label file and where changing what they
    are goes (``place``: "here" while nothing uses the version, else "draft"), and what could not be read (``lines``,
    with the first files of each kind)."""
    return came_in.view(db, catalog.get_release(db, release_id))


@router.get("/releases/{release_id}/import-notes")
def files_told_of(
    release_id: str,
    kind: str = "",
    offset: int = 0,
    limit: int = 100,
    format: str = "json",  # noqa: A002  (the query's name)
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
) -> Any:
    """The files the import tells of (``kind``: one kind only), a page; ``format=csv``: all of them as a file."""
    release = catalog.get_release(db, release_id)
    if format != "csv":
        return came_in.listed(db, release, kind, offset, limit)
    dataset = db.get(Dataset, release.dataset_id)
    path, count = item_lists.write(came_in.rows(db, release, kind), "csv", came_in.COLUMNS)
    return FileResponse(
        path,
        media_type="text/csv; charset=utf-8",
        filename=item_lists.file_name(dataset.name if dataset else "", release.version, "가져오기-알림", fmt="csv"),
        headers={"X-Files": str(count)},
        background=BackgroundTask(os.unlink, path),
    )


class NoLabel(BaseModel):
    to: str = "unlabelled"  # or "background"


@router.post("/releases/{release_id}/no-label")
def images_without_label_file(
    release_id: str, body: NoLabel, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The images whose folder had no label file are images to label (``unlabelled``) after all, or background. In this
    version while nothing uses it yet; else in the dataset's work in progress, and the version stays as it is."""
    result = came_in.turn(db, user, release_id, body.to)
    db.commit()
    return result


@router.get("/releases/{release_id}/items/list")
def item_list_file(
    release_id: str,
    format: str = "csv",  # noqa: A002  (the query's name)
    filters: dict[str, Any] = Depends(item_filters),
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> FileResponse:
    """Every image the version screen or 검수 lists under these conditions, as a file: csv (a row per image) or txt
    (the paths on their server). The header ``X-Images`` says how many."""
    fmt = item_lists.check_format(format)
    release = catalog.get_release(db, release_id)
    dataset = db.get(Dataset, release.dataset_id)
    path, count = item_lists.write(item_lists.release_rows(db, hub.settings, release_id, filters), fmt, item_lists.COLUMNS)
    return FileResponse(
        path,
        media_type="text/csv; charset=utf-8" if fmt == "csv" else "text/plain; charset=utf-8",
        filename=item_lists.file_name(dataset.name if dataset else "", release.version, fmt=fmt),
        headers={"X-Images": str(count)},
        background=BackgroundTask(os.unlink, path),
    )


@router.get("/releases/{release_id}/items/{item_id}")
def get_item(
    release_id: str,
    item_id: int,
    versus: str = "",
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """An image with its labels; ``versus``: and those another version has for it, in this one's classes."""
    return catalog.item_detail(db, hub.settings, release_id, item_id, versus)


@router.get("/datasets/{dataset_id}/versions")
def version_story(
    dataset_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The dataset's versions, the newest first: how each came to be, what changed against the one before (null until it
    is worked out: ask ``/releases/{id}/changes``), who and when, the note, the trainings and models that used it."""
    result = versions.story(db, dataset_id)
    db.commit()
    return result


class Divide(BaseModel):
    # {"train": 80, "val": 10, "test": 10}: dealt out by these shares, by whole numbers of images
    ratios: dict[str, float] | None = None
    # what goes to one split as a whole: "camera" (the video, of images from videos), "site", "folder" or "" (image by
    # image). Left out: by video for images from videos, else image by image
    by: str | None = None
    groups: dict[str, str] = {}  # chosen by hand: {group name: train | val | test | ""}
    keep: bool = False  # images that have a split stay in it: only the rest is dealt out


@router.post("/releases/{release_id}/division")
def look_at_division(
    release_id: str, body: Divide, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """What dividing a version or the work in progress this way comes to; nothing is changed. With nothing asked, how
    it is divided now and the groups there are (``kinds``, ``groups``)."""
    release = catalog.get_release(db, release_id)
    return division.of_release(db, release, body.model_dump(exclude_unset=True)).view


class Restart(BaseModel):
    version: str = ""  # the next number when left out
    note: str = ""
    dry_run: bool = False


@router.post("/releases/{release_id}/restart")
def go_on_from(
    release_id: str, body: Restart, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """이 버전에서 다시 시작: a new, newest version with exactly what this older one has. Every other version and the work
    in progress stay. ``dry_run``: how it differs from the newest one, and whether the work in progress would fit."""
    result = versions.going_on(db, user, release_id, body.version, body.note, body.dry_run, via="ui")
    if not body.dry_run:
        db.commit()
    return result


@router.get("/releases/{release_id}/compare")
def compare(
    release_id: str, other: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    return catalog.compare(db, release_id, other)


class NewRelease(BaseModel):
    sources: list[str]
    version: str = ""
    dataset: str = ""  # empty: the first source's dataset (a new version of it)
    note: str = ""
    filter: dict[str, Any] | None = None  # the version screen's filters: split, state, class_id (1 or more), site, camera, q
    exclude: bool = False  # all items but those matching the filter
    split: dict[str, float] | None = None  # deal out again, e.g. {"train": 80, "val": 10, "test": 10}
    # "site" or "camera": one group (of images taken from videos, a video), one split; "": image by image.
    # Left out: "camera" for images taken from videos, else image by image
    group_by: str | None = None
    # the same said in full (``Divide``): a ratio, groups chosen by hand, or both; with dry_run {} lists the groups
    divide: dict[str, Any] | None = None
    classes: dict[str, str] | None = None  # {old class id: new name}: same name merges, "" drops
    dry_run: bool = False


@router.post("/releases")
def new_release(body: NewRelease, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """A release made from the items of existing ones, or with ``dry_run`` how many items it would hold per split."""
    result = catalog.new_release(
        db,
        user,
        sources=body.sources,
        version=body.version,
        dataset=body.dataset,
        note=body.note,
        match=body.filter,
        exclude=body.exclude,
        split=body.split,
        group_by=body.group_by,
        divide=body.divide,
        classes=body.classes,
        dry_run=body.dry_run,
        via="ui",
    )
    if not body.dry_run:
        db.commit()
    return result


class NewMix(BaseModel):
    # {"seed": 0, "sources": [{"dataset": id, "release": "" (its newest version) or a version's id,
    #   "filter": the version screen's filters, "takes": {its split: the split it goes to} ({"train": "train",
    #   "val": "val", "": ""} when left out: test images stay behind),
    #   "limits": {"train": {"images": at most, or "share": of those there are (0..1), "per_group": at most of one group
    #   ("per_camera": of one camera)}, "val": …},
    #   "pick": "random", or evenly over the groups "camera", "site", "folder" or "label_source" (left out: over
    #   cameras, as rules were before there was a choice),
    #   "background": at most this share of train with nothing in them (0..1)}]}
    recipe: dict[str, Any]
    dataset: str = ""  # the dataset the version goes into (made when there is none)
    version: str = ""
    note: str = ""
    # labels fixed in the versions of ``dataset`` itself: "sources" (in the new version, and put into the datasets they
    # belong to), "keep" (in the new version only) or "drop"; ``overlaps``, of images changed there as well: "here"
    # (the fix, in the new version only), "sources" (that dataset's) or "put" (the fix, in both)
    edits: str = "keep"
    overlaps: str = "here"
    based_on: str = ""  # the version whose rule this was, when it goes into a dataset of another name
    dry_run: bool = False


@router.post("/projects/{project_id}/mixes")
def new_mix(
    project_id: str,
    body: NewMix,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """학습 데이터 고르기: a version picked from several datasets by a rule, which is kept with it. With ``dry_run`` how
    many images it would take of each, some of them to look at (``sample``) and what to know of them (``notes``: also
    where there were fewer images than asked for)."""
    result = mixes.make(
        db, user, project_id, body.recipe, dataset=body.dataset, version=body.version, note=body.note,
        edits=body.edits, overlaps=body.overlaps, based_on=body.based_on, dry_run=body.dry_run, via="ui",
        settings=hub.settings,
    )  # fmt: skip
    if not body.dry_run:
        db.commit()
    return result


@router.get("/projects/{project_id}/pick-from")
def pick_from(
    project_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> list[dict[str, Any]]:
    """The datasets there are to pick from: how many images each finished version has by split, and whether all of the
    newest one's are in the others (``copy``)."""
    return mixes.offered(db, project_id)


@router.get("/releases/{release_id}/pick-groups")
def pick_groups(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """What a version's images can be picked evenly over (cameras, sites, folders, label sources), those with more
    than one group and more images than groups, with how many groups there are."""
    return mixes.groups(db, release_id)


class Together(BaseModel):
    # [{"release": a version's id, "images": at most this many of its train or "share": of it (0..1; neither: all),
    #   and what else a rule says of a dataset (``NewMix``): "pick", "per_group", "limits", "background", "filter", "takes"}]
    picks: list[dict[str, Any]]
    seed: int = 0  # the same picks and the same seed are the same version; another seed picks other images
    dry_run: bool = False


@router.post("/projects/{project_id}/training-data")
def training_data(
    project_id: str,
    body: Together,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Several versions to train on at once, as the one version a training takes (``release_id``): made by a rule, or
    the one there is when the same were picked before. With ``dry_run`` what it would be."""
    result = mixes.together(
        db, user, project_id, body.picks, seed=body.seed, dry_run=body.dry_run, settings=hub.settings
    )
    if not body.dry_run:
        db.commit()
    return result


class MixAgain(BaseModel):
    version: str = ""
    note: str = ""
    edits: str = "keep"  # as in ``NewMix``
    overlaps: str = "here"
    dry_run: bool = False


@router.post("/releases/{release_id}/again")
def mix_again(
    release_id: str, body: MixAgain, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The rule this version was made by, on the versions its datasets have now: their labels fixed since come in."""
    result = mixes.again(
        db, user, release_id, version=body.version, note=body.note, edits=body.edits, overlaps=body.overlaps,
        dry_run=body.dry_run, via="ui",
    )  # fmt: skip
    if not body.dry_run:
        db.commit()
    return result


class PutBack(BaseModel):
    overlaps: str = "here"
    dry_run: bool = False


@router.post("/releases/{release_id}/put-back")
def put_back(
    release_id: str, body: PutBack, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Labels fixed in the versions of a dataset picked by a rule, into the works in progress of the datasets they
    belong to; no version is made."""
    result = mixes.put_back(db, user, release_id, overlaps=body.overlaps, dry_run=body.dry_run, via="ui")
    if not body.dry_run:
        db.commit()
    return result


@router.get("/releases/{release_id}/origins")
def release_origins(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The datasets this one was put together from, and how many images' labels changed there since."""
    return origins.view(db, release_id)


@router.get("/datasets/{dataset_id}/origins")
def offered_origins(
    dataset_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """To name a dataset's originals: the ones named, and the datasets it shares images with."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise services.ServiceError(404, "데이터셋을 찾을 수 없습니다.")
    return {"origins": list(dataset.origins or []), "offered": origins.offered(db, dataset)}


class Origins(BaseModel):
    origins: list[str] = Field(max_length=origins.MOST)


@router.put("/datasets/{dataset_id}/origins")
def name_origins(
    dataset_id: str, body: Origins, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Say which datasets it was put together from (none: it stands by itself)."""
    dataset = origins.name(db, user, dataset_id, body.origins)
    db.commit()
    return {"origins": list(dataset.origins or [])}


class TakeOrigins(BaseModel):
    overlaps: str = "here"  # of images fixed here as well: here | sources


@router.post("/releases/{release_id}/origins/take")
def take_origins(
    release_id: str, body: TakeOrigins, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The labels changed in the originals since, into this dataset's work in progress."""
    result = origins.take(db, user, release_id, body.overlaps)
    db.commit()
    return result


class GiveOrigins(BaseModel):
    items: list[int] | None = Field(default=None, max_length=5000)
    dry_run: bool = False


@router.post("/releases/{release_id}/origins/give")
def give_origins(
    release_id: str, body: GiveOrigins, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """On purpose: labels fixed in this dataset (or of these images), into the works in progress of its originals."""
    result = origins.give(db, user, release_id, body.items, body.dry_run)
    if not body.dry_run:
        db.commit()
    return result


@router.get("/releases/{release_id}/cameras")
def release_cameras(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> list[dict[str, Any]]:
    """The version's cameras and how many images each has (name "": those of no known camera)."""
    return image_infos.cameras(db, catalog.get_release(db, release_id).id)


@router.post("/releases/{release_id}/info")
async def put_info(
    release_id: str,
    request: Request,
    dry_run: bool = False,
    user: User = Depends(current_user),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Cameras, sites, when images were taken and where their labels came from, from a list sent as the body
    (``image_info.csv`` or ``.json``; a version's downloaded list of images with columns added does). ``dry_run``:
    what it would change and what does not fit, without changing anything."""
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > image_infos.MAX_BYTES:
            raise services.ServiceError(413, "목록이 너무 큽니다 (256 MB까지).")

    def put() -> dict[str, Any]:
        with hub.db.session() as db:
            return image_infos.put_on(db, db.get(User, user.id), release_id, bytes(data), dry_run, via="ui")

    return await run_in_threadpool(put)


@router.get("/releases/{release_id}/charts")
def release_charts(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """Split and label states, classes, image sizes, where the boxes sit and how big they are."""
    return overview.release_charts(db, release_id)


@router.get("/releases/{release_id}/models")
def release_models(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list[dict[str, Any]]:
    """The runs that trained on this release and the models they made."""
    return overview.release_models(db, hub.settings, release_id)


class ClassColor(BaseModel):
    color: str = ""  # #rrggbb; empty: back to the automatic colour


class NewClasses(BaseModel):
    names: list[str]


@router.post("/releases/{release_id}/classes")
def add_classes(
    release_id: str, body: NewClasses, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Add classes to the dataset's work in progress (``release_id``: it, or the newest version). Images labelled
    before were not looked at for them, and say so."""
    result = drafts.add_classes(db, user, release_id, body.names)
    db.commit()
    return result


@router.put("/releases/{release_id}/classes/{class_id}")
def class_color(
    release_id: str, class_id: int, body: ClassColor, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    result = overview.set_class_color(db, release_id, class_id, body.color)
    db.commit()
    return result


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str, user: User = Depends(admin_user), db: Session = Depends(db_session)) -> dict:
    """Every version of the dataset to the trash."""
    versions = catalog.delete_dataset(db, user, dataset_id)
    db.commit()
    return {"ok": True, "versions": versions}


# ---- likely wrong labels: what evaluated models predicted ---------------------------------


class LetBe(BaseModel):
    check: str  # a rule check's id, or extra / missed (what a model's evaluation found)
    note: str = ""
    revision_id: int | None = None  # the labels looked at, when they are the work in progress's: kept for them too


@router.put("/releases/{release_id}/items/{item_id}/let-be")
def let_be(
    release_id: str, item_id: int, body: LetBe, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """What the check flagged on this image is right ("문제 없음"): kept for these labels, into later versions."""
    release = catalog.get_release(db, release_id)
    result = qa.let_be(db, user, release, item_id, body.check, body.note, revision_id=body.revision_id)
    db.commit()
    return result


@router.delete("/releases/{release_id}/items/{item_id}/let-be")
def take_back(
    release_id: str,
    item_id: int,
    check: str,
    revision_id: int | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
) -> dict[str, Any]:
    """Count it again."""
    release = catalog.get_release(db, release_id)
    result = qa.let_be(db, user, release, item_id, check, undo=True, revision_id=revision_id)
    db.commit()
    return result


class Tidy(BaseModel):
    kind: str = "duplicate"  # what is put right: duplicate | fit | checks (what the list's checks found)
    keep: str = "large"  # duplicate: which of the boxes on one object stays: large | small
    level: str = "3"  # fit: 3 (확실), 32 (유력 as well)
    apart: bool = False  # fit: also what the check sets apart
    only: list[str] | None = None  # checks: of those the list is of, these ("model:extra" …)
    by_hand: bool = False  # checks: also images a person fixed
    hide: bool = True  # checks: a label with nothing there becomes a place to hide (False: it is only deleted)
    skip: list[int] = Field(default_factory=list)  # images to leave as they are


@router.get("/releases/{release_id}/tidy")
def preview_tidy(
    release_id: str,
    kind: str = "duplicate",
    keep: str = "large",
    level: str = "3",
    apart: bool = False,
    only: str = "",
    by_hand: bool = False,
    hide: bool = True,
    filters: dict[str, Any] = Depends(item_filters),
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """검수's 한 번에 정리, before it is done: of the boxes on one object (the check ``duplicate`` at the threshold and
    filters of the list) all but one deleted: how many, and the images to look at first. ``kind=fit``: 한 번에 바꾸기,
    the labels ``suspect`` and the other opinions draw another box for take that box. ``kind=checks``: 한 번에 고치기, what
    the list's checks found, each in its way (``only``: these of them, with commas)."""
    of = {"kind": kind, "level": level, "apart": apart, "only": only.split(",") if only else None}
    return tidy.preview(db, hub.settings, release_id, filters, keep, by_hand=by_hand, hide=hide, **of)


@router.post("/releases/{release_id}/tidy")
def run_tidy(
    release_id: str,
    body: Tidy,
    filters: dict[str, Any] = Depends(item_filters),
    user: User = Depends(current_user),
    db: Session = Depends(db_session),
    hub: Hub = Depends(get_hub),
) -> dict[str, Any]:
    """Do it, into the dataset's work in progress."""
    of = {"kind": body.kind, "level": body.level, "apart": body.apart, "only": body.only}
    of |= {"by_hand": body.by_hand, "hide": body.hide}
    return tidy.run(db, hub.settings, user, release_id, filters, body.keep, body.skip, **of)


@router.get("/releases/{release_id}/tidied")
def tidied(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> list[dict[str, Any]]:
    """What was put right at once in the work in progress, each run to be put back as a whole."""
    return tidy.runs(db, release_id)


class TidyUndo(BaseModel):
    run: str


@router.post("/releases/{release_id}/tidied/undo")
def undo_tidy(
    release_id: str, body: TidyUndo, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    result = tidy.undo(db, user, release_id, body.run)
    db.commit()
    return result


@router.get("/releases/{release_id}/review")
def release_review(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict[str, Any]:
    """A version's 검수 record (kept when it was confirmed); a work in progress's, as it would be kept now."""
    result = review.view(db, catalog.get_release(db, release_id))
    db.commit()  # checks that ran are kept until the labels change
    return result


@router.get("/releases/{release_id}/changes")
def draft_changes(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """What the dataset's work in progress changed against its base: labels added, removed, moved, reclassed."""
    draft = drafts.fixing(db, catalog.get_release(db, release_id))
    if draft is None:
        raise services.ServiceError(404, "고친 것이 없습니다(작업 중이 없음).")
    return drafts.changes(db, draft)


@router.get("/releases/{release_id}/what-changed")
def version_changes(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """What this version changed against the one before it (the work in progress: against its base)."""
    return versions.changes_of(db, catalog.get_release(db, release_id))


@router.get("/releases/{release_id}/qa")
def label_checks(
    release_id: str,
    conf: float | None = None,
    min_area: float | None = None,
    reclass_conf: float | None = None,
    missed_iou: float | None = None,
    box_iou: float | None = None,
    box_inside: bool = True,
    box_conf: float | None = None,
    class_iou: float | None = None,
    rules: str = "",
    basis: str = "",
    least: str = "",
    only_run: bool = False,
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
) -> dict:
    """검수: how many images each label check flags (``items?check=<id>``; the box checks at the thresholds in
    ``rules``, e.g. ``duplicate:0.9,tiny:5``), and the model's view per evaluation, counted FiftyOne's way at these
    thresholds (FiftyOne's own when left out); each with the counts at the levels around its threshold. Each evaluation
    also says how often its model is right by threshold and which one suits it (``precision``: ``checks.recommend``).
    ``basis``: an 오토라벨 run of ``runs`` instead: what it found is in ``run`` (at ``least``, e.g. ``extra:0.5``), its
    images ``items?suspect=<run>&mistake=<check>``; ``only_run``: the rule checks on its images only."""
    counting = checks.rule(
        conf, min_area, reclass_conf, missed_iou, box_iou, box_inside, box_conf=box_conf, class_iou=class_iou
    )
    release = catalog.get_release(db, release_id)
    result = qa.summary(db, release, counting, qa.limits(rules), basis, findings.floors(least), only_run)
    db.commit()
    return result


@router.get("/releases/{release_id}/qa/fit")
def box_fit(
    release_id: str,
    suspect: str,
    filters: dict[str, Any] = Depends(item_filters),
    _: User = Depends(current_user),
    db: Session = Depends(db_session),
) -> dict:
    """검수's 모델 박스가 더 맞는 라벨 by the evaluation ``suspect`` and the other opinions on its images: how many images
    and labels at each level (``sure``) and threshold, and whose opinions they are. ``judging``: still being looked at."""
    result = fit.summary(db, catalog.get_release(db, release_id), suspect, filters["counting"])
    db.commit()
    return result


@router.get("/releases/{release_id}/qa/progress")
def label_check_progress(release_id: str, _: User = Depends(current_user)) -> dict:
    """How far the label checks of a version got while they run (검수 shows it while it waits for them)."""
    return qa.progress(release_id)


@router.get("/releases/{release_id}/qa/history")
def label_check_history(
    release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session), hub: Hub = Depends(get_hub)
) -> list:
    """검수's record of the model checks on this dataset's versions: each with how it went, where, the images it
    had sent first and why it failed, kept after it ends (the log: ``/jobs/{job_id}/logs``)."""
    return checks.history(db, hub.settings, catalog.get_release(db, release_id))


@router.get("/releases/{release_id}/checks")
def release_checks(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> list:
    """Evaluations that can sort this release's images by likely wrong labels (``items?suspect=<id>``)."""
    return checks.release_checks(db, catalog.get_release(db, release_id))


@router.get("/releases/{release_id}/prediction-runs")
def release_prediction_runs(release_id: str, _: User = Depends(current_user), db: Session = Depends(db_session)) -> list:
    """Model runs (evaluations, 오토라벨) whose predictions can be laid over this version's images."""
    return checks.release_prediction_runs(db, catalog.get_release(db, release_id))


@router.get("/releases/{release_id}/items/{item_id}/prediction-runs")
def item_prediction_runs(
    release_id: str, item_id: int, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> list:
    """Every model run that predicted this image, which model and what it was, with its predictions."""
    return checks.item_prediction_runs(db, catalog.get_release(db, release_id), item_id)


@router.get("/releases/{release_id}/items/{item_id}/predictions")
def item_predictions(
    release_id: str, item_id: int, op: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """What the evaluation's model predicted for this image, in the release's label form."""
    return checks.item_predictions(db, catalog.get_release(db, release_id), item_id, op)


@router.get("/releases/{release_id}/items/{item_id}/findings")
def item_findings(
    release_id: str, item_id: int, run: str, _: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Everything an 오토라벨 run found on this image that its labels here leave open, each to be settled by itself."""
    result = findings.of_item(db, catalog.get_release(db, release_id), run, item_id)
    db.commit()
    return result


class Settled(BaseModel):
    run: str
    keys: list[str]  # which findings (their ``key``)
    undo: bool = False


@router.post("/releases/{release_id}/items/{item_id}/findings/settle")
def settle_findings(
    release_id: str, item_id: int, body: Settled, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Nothing to do about these findings of the image (or count them again): what is left open then."""
    release = catalog.get_release(db, release_id)
    result = findings.settle(db, user, release, body.run, item_id, body.keys, body.undo)
    db.commit()
    return result


class StepBack(BaseModel):
    now: int  # the revision the save made
    to: int  # the one the image had before


@router.post("/releases/{release_id}/items/{item_id}/undo")
def undo_save(
    release_id: str, item_id: int, body: StepBack, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Undo one save of an image in the work in progress: the labels it had before are back, as if never saved."""
    result = findings.step_back(db, user, release_id, item_id, body.now, body.to)
    db.commit()
    return result


# ---- fixing labels: the dataset's work in progress -----------------------------------


class Labels(BaseModel):
    boxes: list[list[float]]  # [[class, cx, cy, w, h, …], …]; [[class]] for classification; [] for background
    parent_revision_id: int | None = None  # the labels the fix started from: refused if someone saved in between
    force: bool = False  # save over a fix someone else made in between
    label_set: str = ""  # labelled as part of this labeling set: it counts as done there
    # places to hide, [[class or -1, cx, cy, w, h], …]: painted grey for trainings. Left out: they stay as they are
    hidden: list[list[float]] | None = None


@router.put("/releases/{release_id}/items/{item_id}/labels")
def save_labels(
    release_id: str, item_id: int, body: Labels, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """Fixed labels of one image, into the dataset's work in progress (made on the first fix)."""
    result = drafts.save_labels(
        db,
        user,
        release_id,
        item_id,
        body.boxes,
        parent_id=body.parent_revision_id,
        force=body.force,
        label_set=body.label_set,
        hidden=body.hidden,
    )
    db.commit()
    return result


@router.post("/releases/{release_id}/items/{item_id}/revert")
def revert_labels(
    release_id: str, item_id: int, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    result = drafts.revert_item(db, user, release_id, item_id)
    db.commit()
    return result


class Confirm(BaseModel):
    version: str
    note: str = ""
    # into train · val · test at once (``Divide``); {"left": true}: asked about it and left as it is; none: as it is
    divide: dict[str, Any] | None = None


@router.post("/releases/{release_id}/confirm")
def confirm_draft(
    release_id: str, body: Confirm, user: User = Depends(current_user), db: Session = Depends(db_session)
) -> dict[str, Any]:
    """The work in progress becomes a version."""
    result = drafts.confirm(db, user, release_id, body.version, body.note, divide=body.divide)
    db.commit()
    return result


@router.post("/releases/{release_id}/rebase")
def rebase_draft(release_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """Move the work in progress onto the dataset's newest version."""
    result = drafts.rebase(db, user, release_id)
    db.commit()
    return result


@router.post("/releases/{release_id}/discard")
def discard_draft(release_id: str, user: User = Depends(current_user), db: Session = Depends(db_session)) -> dict:
    """Throw the work in progress away (the fixed labels stay in each image's history)."""
    result = drafts.discard(db, user, release_id)
    db.commit()
    return result


@router.delete("/releases/{release_id}")
def delete_release(release_id: str, user: User = Depends(admin_user), db: Session = Depends(db_session)) -> dict:
    catalog.set_release_deleted(db, user, release_id, True)
    db.commit()
    return {"ok": True}


@router.post("/releases/{release_id}/restore")
def restore_release(release_id: str, user: User = Depends(admin_user), db: Session = Depends(db_session)) -> dict:
    catalog.set_release_deleted(db, user, release_id, False)
    db.commit()
    return {"ok": True}


# ---- media (signed, no bearer header) ------------------------------------------------

_CACHE = {"Cache-Control": "private, max-age=3600"}


@media_router.get("/thumb/{key}")
def thumb(key: str, exp: int, sig: str, hub: Hub = Depends(get_hub)) -> Response:
    if not catalog.verify_media(hub.settings, "thumb", key, exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    storage = catalog.storage_for(str(hub.settings.storage_dir))
    if not storage.has_blob(key):
        raise HTTPException(status_code=404, detail="not found")
    data = storage.get_blob(key)
    # WebP since 0.60.0, JPEG before (and until the Hub has shrunk it)
    kind = "image/webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else "image/jpeg"
    return Response(data, media_type=kind, headers=_CACHE)


@media_router.get("/item/{item_id}")
def item_image(
    item_id: int, exp: int, sig: str, hub: Hub = Depends(get_hub), db: Session = Depends(db_session)
) -> FileResponse:
    if not catalog.verify_media(hub.settings, "item", str(item_id), exp, sig):
        raise HTTPException(status_code=403, detail="링크가 만료되었거나 올바르지 않습니다.")
    item = db.get(Item, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="not found")
    path = catalog.item_file(db, item)
    if path is None:  # on another server: that node sends it (kept in the cache afterwards)
        try:
            path = originals.fetch(db, hub.settings, item)
        except services.ServiceError as e:
            raise HTTPException(status_code=e.status, detail=e.message) from e
    return FileResponse(path, headers=_CACHE)
