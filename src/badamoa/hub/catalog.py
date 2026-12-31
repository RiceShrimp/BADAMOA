"""Dataset catalog logic: projects, in-place imports, releases, item queries, comparison."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from collections import Counter
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from sqlalchemy import and_, case, exists, func, insert, literal, or_, select
from sqlalchemy.orm import Session

from badamoa import video as video_import
from badamoa.core import image_info
from badamoa.core import tasks as task_names
from badamoa.core.protocol import ImportBegin, ImportChunk, ImportItem, ImportProgress
from badamoa.core.storage import Storage

from . import (  # these import this module too: each uses the other only when called
    asks,
    came_in,
    checks,
    division,
    drafts,
    findings,
    fit,
    frames,
    hub_storage,
    image_infos,
    labeling,
    mixes,
    qa,
    review,
    services,
    version_diff,
)
from .catalog_models import (
    Batch,
    Dataset,
    ImageEmbedding,
    Item,
    ItemPrediction,
    ItemRecheck,
    LabelRevision,
    LabelSetItem,
    LabelSpace,
    Project,
    QaResult,
    Release,
    ReleaseItem,
    RevisionClass,
    StorageLocation,
)
from .config import HubSettings
from .db import insert_new, iso, utcnow, write_lock
from .models import HubSetting, Job, Node, User
from .module_models import ModuleRun
from .services import ServiceError
from .train_models import ModelJob, ModelVersion, Run, Sweep

TASKS = task_names.BUILTIN
SPLITS = ("train", "val", "test", "")
# labelled; background: looked at, nothing to find in it; unlabelled: nobody has labelled it yet (0.38.0).
# Whether an image without labels is background or not labelled yet is decided when it is imported.
STATES = ("labelled", "background", "unlabelled")
UNLABELLED_RULES = ("auto", "background", "unlabelled")
# Data that may go into a dataset of another task: outlines kept as boxes, keypoints kept as boxes.
_FITS = {("segment", "detect"), ("detect", "segment"), ("detect", "pose")}
MAX_PAGE = 200
GRID_BOXES = 30  # boxes drawn over a grid thumbnail; the item view shows all
OUTLINE_POINTS = 48  # points of an outline drawn over a thumbnail


def light_shape(box: list[float]) -> list[float]:
    """A label for drawing over a thumbnail: the box, and its outline or keypoints kept small.

    Keypoints (triples) are kept whole; a long outline (pairs) is thinned to OUTLINE_POINTS points.
    Which of the two follows the box is for the screen to tell from the project's task.
    """
    rest = box[5:]
    if len(rest) <= OUTLINE_POINTS * 2 or len(rest) % 2:
        return list(box)
    pairs = len(rest) // 2
    step = pairs / OUTLINE_POINTS
    picked = [int(i * step) for i in range(OUTLINE_POINTS)]
    return [*box[:5], *(v for i in picked for v in rest[i * 2 : i * 2 + 2])]


# ---- projects ------------------------------------------------------------------


def create_project(db: Session, user: User, name: str, folder: str = "", description: str = "") -> Project:
    """A project groups datasets that share a class system; each dataset has its own task."""
    name = name.strip()
    if not 1 <= len(name) <= 128:
        raise ServiceError(400, "프로젝트 이름은 1~128자여야 합니다.")
    _name_free(db, name)
    project = Project(name=name, task="", folder=folder.strip()[:128], description=description, created_by=user.id)
    db.add(project)
    db.flush()
    _remember_folder(db, project.folder)
    services.audit(db, user.id, "api", "project.create", project.id, name=name)
    return project


def _name_free(db: Session, name: str, other_than: str = "") -> None:
    taken = db.scalar(select(Project).where(Project.name == name, Project.id != other_than))
    if taken is not None and taken.deleted_at is not None:
        raise ServiceError(409, "휴지통에 같은 이름의 프로젝트가 있습니다. 되살리거나 다른 이름을 쓰세요.")
    if taken is not None:
        raise ServiceError(409, "같은 이름의 프로젝트가 이미 있습니다.")


# ---- folders ------------------------------------------------------------------------
#
# A folder is the name in ``Project.folder``. The names are also kept on their own (a Hub
# setting), so a folder can be made before anything is in it and stays when it empties;
# it goes only when someone removes it.

FOLDERS_KEY = "catalog.folders"


def _kept_folders(db: Session) -> list[str]:
    row = db.get(HubSetting, FOLDERS_KEY)
    return list((row.value or {}).get("names", [])) if row else []


def _set_folders(db: Session, names: set[str]) -> None:
    value = {"names": sorted(n for n in names if n)}
    row = db.get(HubSetting, FOLDERS_KEY)
    if row is None:
        db.add(HubSetting(key=FOLDERS_KEY, value=value))
    else:
        row.value = value


def _remember_folder(db: Session, name: str) -> None:
    if name and name not in _kept_folders(db):
        _set_folders(db, {*_kept_folders(db), name})


def _folder_name(name: str) -> str:
    name = name.strip()
    if not 1 <= len(name) <= 128:
        raise ServiceError(400, "폴더 이름은 1~128자여야 합니다.")
    return name


def list_folders(db: Session) -> list[dict[str, Any]]:
    """Every folder with how many projects (not in the trash) are in it, empty ones included."""
    counts = dict(
        db.execute(
            select(Project.folder, func.count(Project.id))
            .where(Project.deleted_at.is_(None), Project.folder != "")
            .group_by(Project.folder)
        ).all()
    )
    names = set(_kept_folders(db)) | set(counts)
    return [{"name": n, "projects": counts.get(n, 0)} for n in sorted(names)]


def _projects_in(db: Session, name: str) -> list[Project]:
    return list(db.scalars(select(Project).where(Project.folder == name)))


def create_folder(db: Session, user: User, name: str, projects: list[str] | None = None) -> dict[str, Any]:
    """A new folder, empty or with the chosen projects moved into it."""
    name = _folder_name(name)
    if any(f["name"] == name for f in list_folders(db)):
        raise ServiceError(409, "같은 이름의 폴더가 이미 있습니다.")
    moving = [get_project(db, pid) for pid in dict.fromkeys(projects or [])]
    for project in moving:
        _may_edit(project, user)
    _remember_folder(db, name)
    for project in moving:
        project.folder = name
    services.audit(db, user.id, "ui", "folder.create", "", name=name, projects=len(moving))
    return {"name": name, "projects": len(moving)}


def rename_folder(db: Session, user: User, name: str, new_name: str) -> dict[str, Any]:
    """Rename a folder; the projects in it move along. Needs the right to change each of them."""
    if not any(f["name"] == name for f in list_folders(db)):
        raise ServiceError(404, "폴더를 찾을 수 없습니다.")
    new_name = _folder_name(new_name)
    if new_name != name and any(f["name"] == new_name for f in list_folders(db)):
        raise ServiceError(409, "같은 이름의 폴더가 이미 있습니다.")
    inside = _projects_in(db, name)
    for project in inside:
        _may_edit(project, user)
    for project in inside:
        project.folder = new_name
    _set_folders(db, (set(_kept_folders(db)) - {name}) | {new_name})
    services.audit(db, user.id, "ui", "folder.rename", "", name=new_name, old=name)
    return {"name": new_name, "projects": sum(1 for p in inside if p.deleted_at is None)}


def delete_folder(db: Session, user: User, name: str) -> dict[str, Any]:
    """Remove a folder. Its projects are not touched beyond leaving the folder ("no folder")."""
    if not any(f["name"] == name for f in list_folders(db)):
        raise ServiceError(404, "폴더를 찾을 수 없습니다.")
    inside = _projects_in(db, name)
    for project in inside:
        _may_edit(project, user)
    for project in inside:
        project.folder = ""
    _set_folders(db, set(_kept_folders(db)) - {name})
    services.audit(db, user.id, "ui", "folder.delete", "", name=name, projects=len(inside))
    return {"name": name, "projects": sum(1 for p in inside if p.deleted_at is None)}


def _may_edit(project: Project, user: User) -> None:
    if user.role != "admin" and project.created_by != user.id:
        raise ServiceError(403, "프로젝트를 만든 사람이나 관리자만 바꿀 수 있습니다.")


def get_project(db: Session, project_id: str) -> Project:
    project = db.get(Project, project_id)
    if project is None or project.deleted_at is not None:
        raise ServiceError(404, "프로젝트를 찾을 수 없습니다.")
    return project


def dataset_task(dataset: Dataset | None) -> str:
    return (dataset.task if dataset is not None else "") or "detect"


def release_task(db: Session, release: Release | str | None) -> str:
    """The task of the dataset a release belongs to."""
    if isinstance(release, str):
        release = db.get(Release, release)
    return dataset_task(db.get(Dataset, release.dataset_id) if release is not None else None)


def project_tasks(db: Session) -> dict[str, list[str]]:
    """The tasks of each project's datasets that have a version out of the trash, oldest dataset first."""
    rows = db.execute(
        select(Dataset.project_id, Dataset.task)
        .where(Dataset.id.in_(select(Release.dataset_id).where(Release.deleted_at.is_(None))))
        .order_by(Dataset.created_at)
    ).all()
    found: dict[str, list[str]] = {}
    for project_id, task in rows:
        listed = found.setdefault(project_id, [])
        if (task or "detect") not in listed:
            listed.append(task or "detect")
    return found


def live_item() -> Any:
    """Of an image: some version that is not in the trash (or a work in progress) has it."""
    alive = select(Release.id).where(Release.deleted_at.is_(None))
    return exists().where(ReleaseItem.item_id == Item.id, ReleaseItem.release_id.in_(alive))


_live_images: dict[str, tuple[Any, int]] = {}  # per project with something in the trash: what it was counted for, how many


def project_images(db: Session) -> dict[str, int]:
    """How many images each project has, without those only versions in the trash have. Asked every few seconds: a
    project with nothing in the trash is counted by its images alone, any other again once its versions changed."""
    images = dict(db.execute(select(Item.project_id, func.count(Item.id)).group_by(Item.project_id)).all())
    binned = (
        select(Dataset.project_id)
        .join(Release, Release.dataset_id == Dataset.id)
        .where(Release.deleted_at.is_not(None))
    )
    versions = (
        select(Dataset.project_id, Release.id, Release.status, Release.base_release_id)
        .join(Dataset, Dataset.id == Release.dataset_id)
        .where(Release.deleted_at.is_(None))
        .order_by(Release.id)
    )
    alive: dict[str, list[Any]] = {project_id: [] for project_id in db.scalars(binned.distinct())}
    for project_id, *version in db.execute(versions):
        if project_id in alive:
            alive[project_id].append(tuple(version))
    for project_id, now in alive.items():
        if project_id not in images:
            continue
        key = (images[project_id], tuple(now))
        if _live_images.get(project_id, (None, 0))[0] != key:
            query = select(func.count(Item.id)).where(Item.project_id == project_id, live_item())
            _live_images[project_id] = (key, db.scalar(query) or 0)
        images[project_id] = _live_images[project_id][1]
    return images


def list_projects(db: Session) -> list[dict[str, Any]]:
    projects = db.scalars(select(Project).where(Project.deleted_at.is_(None)).order_by(Project.folder, Project.name)).all()
    tasks = project_tasks(db)
    counts = dict(
        db.execute(
            select(Dataset.project_id, func.count(Release.id))
            .join(Release, Release.dataset_id == Dataset.id)
            .where(Release.deleted_at.is_(None))
            .group_by(Dataset.project_id)
        ).all()
    )
    items = project_images(db)
    return [
        {
            "id": p.id,
            "name": p.name,
            "tasks": tasks.get(p.id, []),
            "task": (tasks.get(p.id) or [""])[0],  # the first dataset's task, for older readers
            "folder": p.folder,
            "description": p.description,
            "settings": p.settings or {},
            "created_at": iso(p.created_at),
            "releases": counts.get(p.id, 0),
            "items": items.get(p.id, 0),
        }
        for p in projects
    ]


def update_project(
    db: Session,
    user: User,
    project_id: str,
    *,
    name: str | None = None,
    folder: str | None = None,
    description: str | None = None,
) -> Project:
    """Rename a project, move it into a folder (a new folder is just a new name), or change its description."""
    project = get_project(db, project_id)
    _may_edit(project, user)
    if name is not None:
        name = name.strip()
        if not 1 <= len(name) <= 128:
            raise ServiceError(400, "프로젝트 이름은 1~128자여야 합니다.")
        _name_free(db, name, other_than=project.id)
        project.name = name
    if folder is not None:
        project.folder = folder.strip()[:128]
        _remember_folder(db, project.folder)
    if description is not None:
        project.description = description.strip()[:2000]
    services.audit(db, user.id, "api", "project.update", project.id, name=name, folder=folder)
    return project


def rename_dataset(db: Session, user: User, dataset_id: str, name: str) -> Dataset:
    """Give a dataset (every version of it) another name. Runs, models and records keep pointing at it; names
    already made from the old one (a run's, a model's) stay as they were. Importing under the old name later starts a
    new dataset."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ServiceError(404, "데이터셋을 찾을 수 없습니다.")
    _may_edit(get_project(db, dataset.project_id), user)
    name = name.strip()
    if not 1 <= len(name) <= 128:
        raise ServiceError(400, "데이터셋 이름은 1~128자여야 합니다.")
    if name == dataset.name:
        return dataset
    taken = db.scalar(
        select(Dataset.id).where(Dataset.project_id == dataset.project_id, Dataset.name == name, Dataset.id != dataset.id)
    )
    if taken:
        raise ServiceError(409, f"이 프로젝트에 {name} 데이터셋이 이미 있습니다(휴지통에 있는 것 포함). 다른 이름을 쓰세요.")
    services.audit(db, user.id, "api", "dataset.rename", dataset.id, old=dataset.name, name=name)
    dataset.name = name
    return dataset


def rename_release(db: Session, user: User, release_id: str, version: str) -> Release:
    """Give a version another name within its dataset. A work in progress has none until it is made a version."""
    release = db.get(Release, release_id)
    if release is None:
        raise ServiceError(404, "버전을 찾을 수 없습니다.")
    dataset = db.get(Dataset, release.dataset_id)
    _may_edit(get_project(db, dataset.project_id), user)
    if release.status == "draft":
        raise ServiceError(400, "작업 중에는 이름이 없습니다. 버전으로 확정할 때 이름을 정합니다.")
    version = version.strip()
    if not 1 <= len(version) <= 64:
        raise ServiceError(400, "버전 이름은 1~64자여야 합니다.")
    if version == drafts.DRAFT:
        raise ServiceError(400, f"'{version}'은 버전 이름으로 쓸 수 없습니다.")
    if version == release.version:
        return release
    taken = db.scalar(
        select(Release.id).where(
            Release.dataset_id == release.dataset_id, Release.version == version, Release.id != release.id
        )
    )
    if taken:
        raise ServiceError(409, f"{dataset.name} {version} 버전이 이미 있습니다(휴지통에 있는 것 포함). 다른 이름을 쓰세요.")
    services.audit(
        db, user.id, "api", "release.rename", release.id, dataset=dataset.name, old=release.version, version=version
    )
    release.version = version
    return release


def update_project_settings(db: Session, user: User, project_id: str, settings: dict[str, Any]) -> Project:
    """Per-project defaults an admin sets once so dialogs open already filled in."""
    services.require_admin(user)
    project = get_project(db, project_id)
    project.settings = {**(project.settings or {}), **settings}
    services.audit(db, user.id, "api", "project.settings", project.id, **settings)
    return project


ACTIVE = ("queued", "running")


def _busy(db: Session, project_id: str) -> list[str]:
    """What is still under way in a project, e.g. ["학습 2개", "가져오기 1개"]."""
    runs = db.scalar(
        select(func.count(Run.id))
        .join(Job, Job.id == Run.job_id)
        .where(Run.project_id == project_id, Job.status.in_(ACTIVE))
    )
    sweeps = db.scalar(select(func.count(Sweep.id)).where(Sweep.project_id == project_id, Sweep.status == "running"))
    imports = sum(
        1
        for params in db.scalars(select(Job.params).where(Job.type == "data.import", Job.status.in_(ACTIVE)))
        if (params or {}).get("project_id") == project_id
    )
    modules = db.scalar(
        select(func.count(ModuleRun.id))
        .join(Job, Job.id == ModuleRun.job_id)
        .where(ModuleRun.project_id == project_id, Job.status.in_(ACTIVE))
    )
    found = [("학습", runs or 0), ("탐색", sweeps or 0), ("가져오기", imports), ("모듈 실행", modules or 0)]
    return [f"{what} {n}개" for what, n in found if n]


def set_project_deleted(db: Session, user: User, project_id: str, deleted: bool) -> Project:
    """Move a project to the trash (with its datasets, runs and models) or bring it back. Nothing is erased."""
    project = db.get(Project, project_id)
    if project is None:
        raise ServiceError(404, "프로젝트를 찾을 수 없습니다.")
    _may_edit(project, user)
    if deleted and project.deleted_at is None:
        busy = _busy(db, project.id)
        if busy:
            raise ServiceError(409, f"이 프로젝트에서 {', '.join(busy)}가 진행 중입니다. 끝나거나 멈춘 뒤에 지우세요.")
        project.deleted_at = utcnow()
        hub_storage.mark_changed()
    elif not deleted:
        project.deleted_at = None
        hub_storage.mark_changed()
    services.audit(
        db, user.id, "api", "project.delete" if deleted else "project.restore", project.id, name=project.name
    )
    return project


def release_users(db: Session, release_id: str) -> list[str]:
    """What still points at a version, e.g. ["학습 2개", "모델 1개"]: such a version is not removed for good."""
    counts = [
        ("학습", select(func.count(Run.id)).where(Run.release_id == release_id)),
        ("모델", select(func.count(ModelVersion.id)).where(ModelVersion.release_id == release_id)),
        ("평가", select(func.count(ModelJob.id)).where(ModelJob.release_id == release_id)),
        ("탐색", select(func.count(Sweep.id)).where(Sweep.release_id == release_id)),
        (  # one under way: finished ones keep their record, without the images that go
            "도는 모듈",
            select(func.count(ModuleRun.id))
            .join(Job, Job.id == ModuleRun.job_id)
            .where(ModuleRun.release_id == release_id, Job.status.in_(ACTIVE)),
        ),
    ]
    found = [(what, db.scalar(query) or 0) for what, query in counts]
    return [f"{what} {n}개" for what, n in found if n]


def trash_count(db: Session) -> dict[str, int]:
    """How many projects and versions are in the trash (what ``trash`` lists), for the sidebar."""
    projects = db.scalar(select(func.count(Project.id)).where(Project.deleted_at.is_not(None))) or 0
    releases = (
        db.scalar(
            select(func.count(Release.id))
            .join(Dataset, Dataset.id == Release.dataset_id)
            .join(Project, Project.id == Dataset.project_id)
            .where(Release.deleted_at.is_not(None), Project.deleted_at.is_(None))
        )
        or 0
    )
    return {"projects": projects, "releases": releases, "total": projects + releases}


def trash(db: Session) -> dict[str, Any]:
    """Deleted projects, and deleted versions of projects that are still there."""
    projects = db.scalars(select(Project).where(Project.deleted_at.is_not(None)).order_by(Project.deleted_at.desc())).all()
    ids = [p.id for p in projects]
    releases_of = dict(
        db.execute(
            select(Dataset.project_id, func.count(Release.id))
            .join(Release, Release.dataset_id == Dataset.id)
            .where(Dataset.project_id.in_(ids), Release.deleted_at.is_(None))
            .group_by(Dataset.project_id)
        ).all()
    )
    items_of = dict(
        db.execute(
            select(Item.project_id, func.count(Item.id)).where(Item.project_id.in_(ids)).group_by(Item.project_id)
        ).all()
    )
    rows = db.execute(
        select(Release, Dataset.name, Project)
        .join(Dataset, Dataset.id == Release.dataset_id)
        .join(Project, Project.id == Dataset.project_id)
        .where(Release.deleted_at.is_not(None), Project.deleted_at.is_(None))
        .order_by(Release.deleted_at.desc())
    ).all()
    # pictures taken from videos: whoever removes these for good is asked whether they go from their server too
    taken_p, taken_r = frames.held(db, projects=ids), frames.held(db, releases=[r.id for r, _, _ in rows])
    return {
        "projects": [
            {
                "id": p.id,
                "name": p.name,
                **({"frames": taken_p[p.id]} if p.id in taken_p else {}),
                "folder": p.folder,
                "created_by": p.created_by,
                "deleted_at": iso(p.deleted_at),
                "releases": releases_of.get(p.id, 0),
                "items": items_of.get(p.id, 0),
            }
            for p in projects
        ],
        "releases": [
            {
                "id": r.id,
                "dataset": name,
                "version": r.version,
                "project": {"id": p.id, "name": p.name},
                "deleted_at": iso(r.deleted_at),
                "items": (r.stats or {}).get("items", 0),
                **({"frames": taken_r[r.id]} if r.id in taken_r else {}),
                "in_use": release_users(db, r.id),
            }
            for r, name, p in rows
        ],
    }


def tree(db: Session, project_id: str, include_deleted: bool = False) -> list[dict[str, Any]]:
    """Dataset families of a project with their releases, newest release first."""
    get_project(db, project_id)
    spaces = {s.id: s.name for s in db.scalars(select(LabelSpace).where(LabelSpace.project_id == project_id))}
    result = []
    for dataset in db.scalars(select(Dataset).where(Dataset.project_id == project_id).order_by(Dataset.name)):
        query = select(Release).where(Release.dataset_id == dataset.id).order_by(Release.created_at.desc())
        releases = [r for r in db.scalars(query) if include_deleted or r.deleted_at is None]
        if not releases:
            continue
        releases.sort(key=lambda r: r.status != "draft")  # the work in progress first: newer than every version
        result.append(
            {
                "id": dataset.id,
                "name": dataset.name,
                "task": dataset_task(dataset),
                "releases": [
                    {
                        "id": r.id,
                        "version": r.version,
                        "status": r.status,
                        "items": (r.stats or {}).get("items", 0),
                        "label_space": spaces.get(r.label_space_id, ""),
                        "created_at": iso(r.created_at),
                        "deleted_at": iso(r.deleted_at),
                        **({"mixed": True} if r.recipe else {}),  # picked from other datasets by a rule (``mixes``)
                        **({"edited": drafts.edited_count(db, r)} if r.status == "draft" else {}),
                        # 검수: a record kept when it was confirmed, the flagged images left (once checked)
                        **({"review": review.badge(db, r)} if r.status == "ready" and not r.deleted_at else {}),
                    }
                    for r in releases
                ],
            }
        )
    return result


# ---- import --------------------------------------------------------------------


def start_import(
    db: Session,
    user: User,
    *,
    project_id: str,
    node_id: str,
    path: str,
    dataset: str,
    version: str,
    fmt: str = "auto",
    label_space: str = "",
    note: str = "",
    base_release_id: str = "",
    task: str = "",
    unlabelled: str = "auto",
    classes: list[str] | None = None,
    full_read: bool = False,
    skip_info: bool = False,
    video: dict[str, Any] | None = None,
    via: str = "api",
) -> Job:
    """Import a node's folder as a dataset version. ``full_read``: read every file, even those the project holds
    unchanged (by default they are taken as registered: same path in the folder, size and modification time).
    ``task``: Det/Seg/Kpt/Cls, a named task, or "" (from the data). ``skip_info``: as if the folder had no list of
    cameras, sites … (``image_info.csv``).

    ``unlabelled``: what an image without a label file is — "background", "unlabelled" (to be labelled), or
    "auto": not labelled yet when the folder has no label files at all, else background (the YOLO custom).
    ``classes``: class names for a folder that names none (images to label); otherwise the folder's are used.
    ``fmt="video"``: a folder of videos; pictures are taken from them by the settings in ``video``
    (``badamoa.video.DEFAULTS`` for what is left out) and nobody has labelled them yet. "auto" takes a folder that
    holds videos and no images as one.
    """
    get_project(db, project_id)
    dataset, version, path = dataset.strip(), version.strip(), path.strip()
    if not dataset or not version or not path:
        raise ServiceError(400, "데이터셋 이름, 버전, 경로는 비워 둘 수 없습니다.")
    try:
        task = task_names.normalize(task)
    except ValueError as e:
        raise ServiceError(400, str(e)) from e
    if fmt not in IMPORT_FORMATS:
        raise ServiceError(400, f"형식은 {', '.join(IMPORT_FORMATS)} 중 하나여야 합니다.")
    try:
        video = video_import.clean(video) if fmt in ("auto", "video") else None
    except ValueError as e:
        raise ServiceError(400, str(e)) from e
    if unlabelled not in UNLABELLED_RULES:
        raise ServiceError(400, "unlabelled는 auto, background, unlabelled 중 하나여야 합니다.")
    if version == drafts.DRAFT:
        raise ServiceError(400, f"'{version}'은 버전 이름으로 쓸 수 없습니다.")
    import_node_problem(db.get(Node, node_id))
    if fmt == "video" and (why := frames.too_old(db.get(Node, node_id))):
        raise ServiceError(409, why)
    existing = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == dataset))
    if existing and db.scalar(select(Release).where(Release.dataset_id == existing.id, Release.version == version)):
        raise ServiceError(409, f"{dataset} {version} 버전이 이미 있습니다. 다른 이름을 쓰세요.")
    if existing and task and not task_names.same(task, dataset_task(existing)):
        raise ServiceError(
            400,
            f"데이터셋 {dataset}의 태스크는 {task_names.short(dataset_task(existing))}입니다. "
            "다른 태스크로 가져오려면 새 데이터셋 이름을 쓰세요.",
        )
    if fmt == "video" and task == "pose" and existing is None:
        raise ServiceError(
            400,
            "영상에는 키포인트의 점 이름이 없어 새 Kpt 데이터셋을 만들 수 없습니다. "
            "이미 있는 Kpt 데이터셋의 새 버전으로 가져오세요.",
        )
    params = {
        # a new version keeps its dataset's task; the node reads a named task's labels as they are
        "task": task or (existing.task if existing else ""),
        "project_id": project_id,
        "dataset": dataset,
        "version": version,
        "path": path,
        "format": fmt,
        "label_space": label_space.strip(),
        "note": note,
        "base_release_id": base_release_id,
        "unlabelled": unlabelled,
        "classes": list(dict.fromkeys(c.strip() for c in classes or [] if c.strip())),
        "full_read": bool(full_read),
        **({"skip_info": True} if skip_info else {}),
        **({"video": video} if video else {}),
    }
    return services.create_job(db, user, "data.import", params, node_id, via=via)


IMPORT_FORMATS = ("auto", "yolo", "coco", "imagefolder", "video")


def import_node_problem(node: Node | None) -> None:
    """A dataset is imported on a server that takes jobs and is a data server (서버 설정의 '데이터 서버용')."""
    from . import registry  # noqa: PLC0415  (registry loads this module's dependants)

    if node is None:
        raise ServiceError(404, "고른 서버를 찾을 수 없습니다.")
    if not node.enabled:
        raise ServiceError(400, f"{node.name}은(는) 작업을 받지 않도록 되어 있습니다.")
    if not registry.has_role(node, registry.STORES):
        hint = "데이터가 있는 서버의 설정에서 '데이터 서버용'을 켜세요"
        raise ServiceError(400, f"{node.name}은(는) 데이터 서버용 서버가 아닙니다. {hint}.")


def _import_job(db: Session, node: Node, job_id: str) -> Job:
    job = db.get(Job, job_id)
    if job is None or job.node_id != node.id or job.type != "data.import" or job.status != "running":
        raise ServiceError(404, "이 서버에서 실행 중인 가져오기 작업이 아닙니다.")
    return job


def _label_space(
    db: Session, project_id: str, classes: list[str], wanted: str, keypoints: dict[str, Any] | None = None
) -> LabelSpace:
    """Keypoint datasets give every class the points' names and the limbs that join them."""
    extra: dict[str, Any] = {}
    if keypoints:
        extra = {"keypoints": list(keypoints.get("names") or []), "skeleton": keypoints.get("skeleton") or []}
    return _space_for(db, project_id, [{"id": i, "name": name, **extra} for i, name in enumerate(classes)], wanted)


def label_spaces(db: Session, project_id: str) -> list[dict[str, Any]]:
    get_project(db, project_id)
    found = select(LabelSpace).where(LabelSpace.project_id == project_id).order_by(LabelSpace.created_at.desc())
    return [{"id": s.id, "name": s.name, "classes": [c["name"] for c in s.classes]} for s in db.scalars(found)]


def _space_for(db: Session, project_id: str, classes: list[dict[str, Any]], wanted: str = "") -> LabelSpace:
    """The project's label space with these classes (ids and names; colours do not count), or a new one."""
    def plain(entries: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(int(c["id"]), c["name"], tuple(c.get("keypoints") or ())) for c in entries]

    wanted_plain = plain(classes)
    spaces = db.scalars(select(LabelSpace).where(LabelSpace.project_id == project_id)).all()
    for space in spaces:
        if plain(space.classes) == wanted_plain and (not wanted or space.name == wanted):
            return space
    name = wanted or f"{len(classes)}cls"
    taken = {s.name for s in spaces}
    candidate, n = name, 2
    while candidate in taken:  # same name, different classes: keep both
        candidate, n = f"{name}-{n}", n + 1
    space = LabelSpace(project_id=project_id, name=candidate, classes=classes)
    db.add(space)
    db.flush()
    return space


# finding images, reading their labels, looking up which files the project holds unchanged (only when it may),
# reading and sending the images
# of a folder of videos: finding them, looking at each ("probe"), taking and registering their pictures ("video")
IMPORT_STEPS = ("find", "labels", "same", "read", "probe", "video")


def import_progress(db: Session, node: Node, job_id: str, body: ImportProgress) -> None:
    """How far finding images and reading labels got, kept on the job until the version exists (``begin``)."""
    job = _import_job(db, node, job_id)
    before = (job.result or {}).get("progress") or {}
    since = before.get("since") if before.get("step") == body.step else iso(utcnow())
    job.result = {
        "progress": {
            "step": body.step, "done": max(0, body.done), "total": max(0, body.total), "since": since,
            **({"part": max(0.0, body.part), "frames": max(0, body.frames)} if body.step == "video" else {}),
        }
    }  # fmt: skip


def import_begin(
    db: Session, node: Node, job_id: str, body: ImportBegin, settings: HubSettings | None = None
) -> dict[str, Any]:
    """The version an import fills, once the node has found the images. ``settings``: the Hub checks first that
    their thumbnails and records fit on its disk (refused with how much it needs and has, before a single read)."""
    job = _import_job(db, node, job_id)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is not None:
        return {"release_id": release.id}
    takes_notes = {"notes": True} if body.told is not None else {}  # the files told of may follow (``came_in.take``)
    if (job.params or {}).get("resume"):  # going on from a paused import: its version, as far as it got
        release = db.get(Release, job.params["resume"])
        if release is None or release.status != "building" or release.deleted_at is not None:
            raise ServiceError(409, "이어서 등록할 버전이 없습니다 (버렸거나 이미 끝났습니다).")
        release.job_id = job.id
        stats = dict(release.stats or {})
        progress = dict(stats.get("import") or {})
        progress["total"] = int(body.total or progress.get("total") or 0)
        came_in.again(db, release, progress, body.told)
        release.stats = {**stats, "import": progress}
        db.flush()
        # "resume": how many it holds; the node asks which files (``import_known``) and reads only the rest
        return {"release_id": release.id, "resume": int(progress.get("done") or 0), **takes_notes}
    room = hub_storage.check_room(db, settings, int(body.total or 0)) if settings is not None else {}
    # Imports into one project begin one at a time: two at once would both find no dataset or label space
    # with these classes and both make one.
    write_lock(db)
    p = job.params
    project = get_project(db, p["project_id"])
    dataset = db.scalar(select(Dataset).where(Dataset.project_id == project.id, Dataset.name == p["dataset"]))
    found = "classify" if body.format == "imagefolder" else "pose" if body.keypoints else "detect"
    found = "segment" if found == "detect" and body.outlines else found
    # The dataset's task when it has versions already, else the one chosen, else what the folder holds.
    task = (dataset.task if dataset is not None and dataset.task else "") or p.get("task") or found
    if body.format == "video":  # nothing is labelled yet: whatever it is to be labelled for
        found = task
    # A named task takes the labels as they are; a built-in one only data it can use.
    if task in TASKS and task != found and (task, found) not in _FITS:
        short = task_names.short
        raise ServiceError(
            400,
            f"태스크가 맞지 않습니다: 폴더는 {short(found)} 데이터, 가져오려는 태스크는 {short(task)}. "
            f"태스크를 자동이나 {short(found)}에 두고 가져오세요.",
        )
    # pictures taken from videos are where the node put them; other images are in the folder chosen
    root, source = (body.folder, p["path"]) if body.format == "video" and body.folder else (p["path"], "")
    location = db.scalar(select(StorageLocation).where(StorageLocation.node_id == node.id, StorageLocation.root == root))
    if location is None:
        location = StorageLocation(node_id=node.id, root=root, source=source)
        db.add(location)
        db.flush()
    batch = Batch(
        project_id=project.id,
        name=f"{p['dataset']} {p['version']}",
        source=body.format,
        job_id=job.id,
        location_id=location.id,
        created_by=job.created_by,
    )
    db.add(batch)
    keypoints = body.keypoints if task == "pose" else None
    classes = list(body.classes)
    space = None
    if not classes and p.get("classes"):  # a folder of images to label: the classes given when importing
        classes = list(p["classes"])
    if not body.classes and dataset is not None:  # or those of the dataset's newest version (its own label space)
        newest = db.scalar(
            select(Release)
            .where(Release.dataset_id == dataset.id, Release.status == "ready", Release.deleted_at.is_(None))
            .order_by(Release.created_at.desc())
            .limit(1)
        )
        if newest is not None:
            space = db.get(LabelSpace, newest.label_space_id)
            if space is not None and classes and classes != [c["name"] for c in space.classes]:
                space = None
    if space is None:
        space = _label_space(db, project.id, classes, p.get("label_space", ""), keypoints)
    if dataset is None:
        dataset = Dataset(project_id=project.id, name=p["dataset"], task=task)
        db.add(dataset)
        db.flush()
    elif not dataset.task:
        dataset.task = task
    base_id = p.get("base_release_id") or db.scalar(
        select(Release.id)
        .where(Release.dataset_id == dataset.id, Release.status == "ready", Release.deleted_at.is_(None))
        .order_by(Release.created_at.desc())
        .limit(1)
    )
    db.flush()
    before = db.get(Release, base_id) if base_id else None
    release = Release(
        dataset_id=dataset.id,
        division=dict(before.division or {}) if before is not None and before.dataset_id == dataset.id else {},
        made={"how": ["video" if body.format == "video" else "import"]},
        version=p["version"],
        label_space_id=space.id,
        base_release_id=base_id,
        note=p.get("note", ""),
        batch_id=batch.id,
        job_id=job.id,
        created_by=job.created_by,
        # How far the import got, for the progress shown on every screen; replaced by the stats at the end.
        stats={
            "import": {
                "total": int(body.total or 0), "done": 0, "skipped": 0,
                **({"videos": [0, int(body.videos)]} if body.format == "video" else {}),
                # the folder's list of places to hide, as the node read it, and what of it is put (``import_items``)
                **({"hidden": {**body.hidden, "put": 0, "put_images": 0}} if body.hidden is not None else {}),
                **({"info": body.info} if body.info is not None else {}),
                **({"told": body.told} if body.told is not None else {}),
            }
        },  # fmt: skip
    )
    db.add(release)
    db.flush()
    return {"release_id": release.id, **takes_notes, **room}


def _may_know(db: Session, job: Job) -> bool:
    """Whether files of this import may be known unchanged: the project holds files whose modification time is
    known, and the import was not asked to read every file."""
    if (job.params or {}).get("full_read"):
        return False
    project_id = (job.params or {}).get("project_id")
    return db.scalar(select(Item.id).where(Item.project_id == project_id, Item.mtime_ns > 0).limit(1)) is not None


def import_same(db: Session, node: Node, job_id: str, files: list[list[Any]]) -> dict[str, Any]:
    """The files of an import's folder the project holds unchanged — the same path in the folder, size and
    modification time as when an earlier import registered them (a new version copied with ``rsync -a`` or
    ``cp -p``, the same folder again): {"found": {path: [sha256, width, height]}, "may_know": …}. The node takes
    these as they are instead of reading them again; their labels it reads anew. It asks first with no files: on
    "may_know" false (a project new to this, or "모든 파일 다시 읽기") it reads every file without looking them up."""
    job = _import_job(db, node, job_id)
    if not _may_know(db, job):
        return {"found": {}, "may_know": False}
    project_id = job.params["project_id"]
    wanted: dict[str, tuple[int, int]] = {}
    for entry in files:
        try:
            if len(entry) >= 3 and int(entry[2]) > 0:
                wanted[str(entry[0])] = (int(entry[1]), int(entry[2]))
        except (TypeError, ValueError):
            continue
    found: dict[str, list[Any]] = {}
    paths = list(wanted)
    for start in range(0, len(paths), 900):  # SQLite takes up to 999 values at once
        rows = db.execute(
            select(Item.rel_path, Item.bytes, Item.mtime_ns, Item.sha256, Item.width, Item.height).where(
                Item.project_id == project_id, Item.rel_path.in_(paths[start : start + 900])
            )
        )
        for rel, size, mtime, sha, width, height in rows:
            if wanted.get(rel) == (size, mtime):
                found[rel] = [sha, width, height]
    return {"found": found, "may_know": True}


KNOWN_PAGE = 50_000


def import_known(db: Session, node: Node, job_id: str, after: str = "", limit: int = KNOWN_PAGE) -> dict[str, Any]:
    """The files of the import's folder its version holds already, a page at a time in path order: a resumed import
    reads only the rest. Images registered before from another folder are not listed (their path is another's)."""
    job = _import_job(db, node, job_id)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is None:
        return {"paths": [], "next": None}
    batch = db.get(Batch, release.batch_id)
    limit = max(1, min(limit, KNOWN_PAGE))
    paths = list(
        db.scalars(
            select(Item.rel_path)
            .join(ReleaseItem, ReleaseItem.item_id == Item.id)
            .where(ReleaseItem.release_id == release.id, Item.location_id == batch.location_id, Item.rel_path > after)
            .order_by(Item.rel_path)
            .limit(limit)
        )
    )
    return {"paths": paths, "next": paths[-1] if len(paths) == limit else None}


def _kept(job: Job) -> bool:
    """An import stopped whose version stays to go on from: paused, or a resumed one that failed (not thrown away).
    One gone on with stays kept until its new job takes the version (``import_begin``): if that job fails first,
    the version waits again."""
    params = job.params or {}
    if params.get("discarded"):
        return False
    return bool(params.get("paused")) or (bool(params.get("resume")) and job.status == "failed")


def _resuming(db: Session, job: Job) -> bool:
    """A paused import's job that goes on with it is queued or running."""
    after = db.get(Job, (job.params or {}).get("resumed_by") or "")
    return after is not None and after.status in ACTIVE


def pause_import(db: Session, user: User, job_id: str, via: str = "api") -> dict[str, Any]:
    """Stop an import and keep what it registered: its version stays (unfinished) to go on from with
    ``resume_import``, which reads only the files not in it yet. Before the version exists (finding the images,
    reading the labels) there is nothing to keep: it stops."""
    job = services.get_job(db, job_id)
    if job.type != "data.import":
        raise ServiceError(400, "데이터셋 등록이 아닙니다.")
    if job.status not in ACTIVE:
        raise ServiceError(409, "이미 끝난 등록입니다.")
    if job.cancel_requested:  # 중지 pressed already: what it read is going, or it is pausing
        raise ServiceError(409, "이미 멈추는 중입니다." if (job.params or {}).get("paused") else "이미 중지하는 중입니다.")
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is not None:
        job.params = {**(job.params or {}), "paused": True}
    services.cancel_job(db, user, job.id, via=via)
    services.audit(db, user.id, via, "import.pause", job.id, kept=release is not None)
    return {"job_id": job.id, "kept": release is not None}


def _paused_release(db: Session, job_id: str) -> tuple[Job, Release]:
    job = services.get_job(db, job_id)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if job.type != "data.import" or release is None or release.status != "building" or not _kept(job):
        raise ServiceError(409, "일시정지한 등록이 아닙니다.")
    if job.status in ACTIVE:
        raise ServiceError(409, "아직 멈추는 중입니다. 잠시 뒤에 다시 하세요.")
    if _resuming(db, job):
        raise ServiceError(409, "이미 이어서 등록하고 있습니다.")
    return job, release


def resume_import(db: Session, user: User, job_id: str, via: str = "api") -> Job:
    """Go on with a paused import: a new job on the same server, into the same version."""
    old, release = _paused_release(db, job_id)
    params = {k: v for k, v in (old.params or {}).items() if k not in ("paused", "resume", "resumed_by")}
    node_id = old.node_id or old.target_node_id
    job = services.create_job(db, user, "data.import", {**params, "resume": release.id}, node_id, via=via)
    old.params = {**(old.params or {}), "resumed_by": job.id}
    services.audit(db, user.id, via, "import.resume", job.id, release=release.id, after=old.id)
    return job


def discard_import(db: Session, user: User, settings: HubSettings, job_id: str, via: str = "api") -> dict[str, Any]:
    """Throw a paused import away: its version and what only it held go, as a stopped import's do."""
    job, _ = _paused_release(db, job_id)
    job.params = {**(job.params or {}), "discarded": True}
    db.flush()
    gone = drop_unfinished_imports(db, settings)
    services.audit(db, user.id, via, "import.discard", job.id)
    return {"job_id": job.id, "dropped": gone}


def _digest(space_id: str, state: str, boxes: list[list[float]], hidden: list[list[float]] | None = None) -> str:
    """Labels without a place to hide say what they said before there were any: their fingerprints stay."""
    said = [space_id, state, sorted(boxes), *([sorted(hidden)] if hidden else [])]
    payload = json.dumps(said, separators=(",", ":"))
    return hashlib.sha1(payload.encode()).hexdigest()


def import_items(
    db: Session, node: Node, job_id: str, chunk: ImportChunk, storage: Storage, settings: HubSettings | None = None
) -> dict[str, Any]:
    """``settings``: an import stops when the Hub's disk gets close to full."""
    job = _import_job(db, node, job_id)
    if settings is not None:
        hub_storage.check_running(settings)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is None:
        raise ServiceError(409, "가져오기를 먼저 시작해야 합니다 (begin).")
    batch = db.get(Batch, release.batch_id)
    space = db.get(LabelSpace, release.label_space_id)
    project_id = job.params["project_id"]
    # Imports before 0.50.1 could set site and camera (fixed, or read from file names by a rule).
    site, camera = job.params.get("site", ""), job.params.get("camera", "")
    class_ids = [c["id"] for c in space.classes]
    # Outlines (Seg), keypoints (Kpt) or whatever a named task's labels hold follow the box; Det keeps the box.
    whole = release_task(db, release) not in ("detect", "classify")
    incoming = {item.sha256: item for item in chunk.items}  # a file listed twice counts once

    def in_project():
        return select(Item).where(Item.project_id == project_id, Item.sha256.in_(list(incoming)))

    # Thumbnails of the images new to the project are stored before taking the database's write lock (the disk
    # can be slow); images already there keep theirs.
    known = set(db.scalars(in_project().with_only_columns(Item.sha256)))
    rows = []
    for sha, data in incoming.items():
        if sha in known:
            continue
        thumb_key, thumb_bytes, thumb_v = None, 0, 0
        if data.thumb_b64:
            try:
                thumb = base64.b64decode(data.thumb_b64)
                thumb_key, thumb_bytes = storage.put_blob(thumb), len(thumb)
                thumb_v = 1 if hub_storage.thumb_current(thumb) else 0  # a node before 0.61: shrunk here later
                thumb_v = 2 if thumb_v and data.upright else thumb_v  # a node before 0.124: looked at again later
            except (binascii.Error, ValueError):
                thumb_key = None
        rows.append(
            {
                "project_id": project_id,
                "sha256": sha,
                "file_name": data.file_name[:512],
                "width": data.width,
                "height": data.height,
                "bytes": data.bytes,
                "site": site,
                "camera": (data.camera or camera)[:1024],
                "frame_ms": data.frame_ms,
                "taken_at": None,
                "location_id": batch.location_id,
                "rel_path": data.rel_path,
                "mtime_ns": data.mtime_ns,
                "thumb_key": thumb_key,
                "thumb_bytes": thumb_bytes,
                "thumb_v": thumb_v,
                "batch_id": batch.id,
                **image_infos.columns(data.info),
            }
        )
    # Imports into one project at once (a folder and a copy of it, Det and Seg of the same images) share their
    # images: from here one chunk at a time, so an image another import registered meanwhile is used, not
    # inserted again, and its label revisions are numbered after the ones that import added.
    write_lock(db)
    insert_new(db, Item, rows, ["project_id", "sha256"])
    items = {i.sha256: i for i in db.scalars(in_project())}
    films = 0  # images of videos the list names another camera for: the video stays
    for sha, data in incoming.items():  # registered before modification times were kept: learnt at the same path
        item = items.get(sha)
        if item is not None and data.frame_ms is not None and item.frame_ms is None and not item.camera:
            item.camera, item.frame_ms = data.camera[:1024], data.frame_ms  # held before, not known to be of a video
        if item is not None:
            films += image_infos.apply(item, data.info)
        if item is None or not data.mtime_ns or item.mtime_ns:
            continue
        if (item.rel_path, item.bytes) == (data.rel_path, data.bytes):
            item.mtime_ns = data.mtime_ns

    item_ids = [i.id for i in items.values()]
    revisions: dict[int, list[LabelRevision]] = {}
    for rev in db.scalars(select(LabelRevision).where(LabelRevision.item_id.in_(item_ids)).order_by(LabelRevision.rev)):
        revisions.setdefault(rev.item_id, []).append(rev)
    members = set(
        db.scalars(
            select(ReleaseItem.item_id).where(ReleaseItem.release_id == release.id, ReleaseItem.item_id.in_(item_ids))
        )
    )

    pinned: dict[str, LabelRevision] = {}
    created: list[LabelRevision] = []
    stats = dict(release.stats or {})
    progress = dict(stats.get("import") or {})
    covers = _Covers(db, release, space, progress, items, members, chunk)
    waiting = {items[sha].id: data for sha, data in incoming.items() if data.state == "unlabelled" and not data.boxes}
    labels, splits = _carried(db, release, space, waiting, batch.name)
    if labels:
        came_in.note_carried(progress, waiting, labels)
    # the folder says no split: the one the version before has the image in, or the group it was divided by
    plain = {
        items[sha].id: (items[sha].camera or "", items[sha].site or "", items[sha].rel_path or "")
        for sha, data in incoming.items()
        if data.split not in ("train", "val", "test") and items[sha].id not in splits
    }
    splits |= division.inherited(db, _before_in_dataset(db, release), plain)
    for sha, data in incoming.items():
        item = items[sha]
        history = revisions.get(item.id, [])
        origin = str((data.info or {}).get("label_source") or "")[:255]
        if item.id in labels:  # the folder says nothing about it, the version before does: its labels go on
            pinned[sha] = labels[item.id]
            # but for the places to hide, which the folder does speak of
            if covers.listed and data.hidden and item.id not in members:
                pinned[sha] = covers.over(labels[item.id], data, history)
                if pinned[sha].id is None:
                    created.append(pinned[sha])
                    revisions[item.id] = [*history, pinned[sha]]
            continue
        # A box is [class, cx, cy, w, h]; a classification label is just [class]; a segmentation
        # label is a box followed by its outline (x1, y1, x2, y2, …), kept unless the dataset is Det.
        boxes = [
            [int(b[0]), *(b[1:] if whole else b[1:5])]
            for b in data.boxes
            if (len(b) == 1 or len(b) >= 5) and int(b[0]) in class_ids
        ]
        # No labels: background (nothing to find in it), or not labelled yet when the node says so.
        state = "labelled" if boxes else ("unlabelled" if data.state == "unlabelled" else "background")
        hidden = covers.of(item.id, data)
        digest = _digest(space.id, state, boxes, hidden)
        same = next((r for r in history if r.digest == digest), None)
        if same is None:  # labels differ from every earlier revision: add one, never overwrite
            same = LabelRevision(
                item_id=item.id,
                rev=(history[-1].rev + 1) if history else 1,
                label_space_id=space.id,
                source=f"import:{batch.name}",
                origin=origin,
                state=state,
                box_count=len(boxes),
                boxes=boxes,
                hidden=hidden,
                hidden_count=len(hidden),
                labelled_class_ids=class_ids if state != "unlabelled" else [],
                digest=digest,
                batch_id=batch.id,
            )
            db.add(same)
            created.append(same)
            revisions.setdefault(item.id, []).append(same)
        elif origin and not same.origin:
            same.origin = origin
        pinned[sha] = same
    db.flush()

    for rev in created:
        counts: dict[int, int] = {}
        for box in rev.boxes:
            counts[int(box[0])] = counts.get(int(box[0]), 0) + 1
        db.add_all(RevisionClass(revision_id=rev.id, class_id=cid, count=n) for cid, n in counts.items())
    for sha, data in incoming.items():
        item, rev = items[sha], pinned[sha]
        if item.id in members:
            continue
        split = data.split if data.split in SPLITS else ""
        split = split or splits.get(item.id, "")
        db.add(
            ReleaseItem(
                release_id=release.id,
                item_id=item.id,
                split=split,
                revision_id=rev.id,
                state=rev.state,
                box_count=rev.box_count,
                no_label=data.label_file == "none" and item.id not in labels,
            )
        )
    covers.note(progress)
    if films:
        said = progress.get("info") or {}
        progress["info"] = {**said, "films": int(said.get("films") or 0) + films}
    total = int(progress.get("total") or 0)
    done = int(progress.get("done") or 0) + len(chunk.items)
    progress["done"] = min(done, total) if total else done
    progress["skipped"] = int(progress.get("skipped") or 0) + chunk.skipped
    came_in.keep(db, release, [["broken", *row[:2]] for row in chunk.broken])
    progress["bytes"] = int(progress.get("bytes") or 0) + sum(i.bytes for i in chunk.items)
    if chunk.videos and len(chunk.videos) == 2:
        progress["videos"] = [int(n) for n in chunk.videos]
    release.stats = {**stats, "import": progress}
    return {"accepted": len(incoming)}


def _before_in_dataset(db: Session, release: Release) -> Release | None:
    """The version of the same dataset it goes on from."""
    base = db.get(Release, release.base_release_id) if release.base_release_id else None
    return base if base is not None and base.dataset_id == release.dataset_id else None


HIDDEN_LIST_SINCE = (0, 124, 0)  # nodes from here on read a folder's list of places to hide


class _Covers:
    """The places to hide of a stretch of imported images. A folder with a list of them (``hidden.json``, read by the
    node) says it all: an image not in it has none. A folder without one knows nothing of such places: those the
    version before has for the same images stay, as they do whenever labels are saved by someone who does not know of
    them. ``note`` keeps the counts for the import's words."""

    def __init__(
        self, db: Session, release: Release, space: LabelSpace, progress: dict[str, Any], items: dict[str, Item],
        members: set[int], chunk: ImportChunk,
    ) -> None:  # fmt: skip
        self.db, self.space = db, space
        self.ids = {str(c["name"]): int(c["id"]) for c in space.classes}
        self.listed = progress.get("hidden") is not None
        self.task = release_task(db, release)
        self.counts = dict.fromkeys(("put", "put_images", "twice", "unnamed", "kept", "kept_images"), 0)
        self.names: set[str] = set()
        self.members = members
        self.before: dict[int, list[list[float]]] = {}
        if self.listed:
            # the same image twice in the folder is one image: the places of the one left out are told of
            last = {item.sha256: item for item in chunk.items}
            sent = sum(len(item.hidden or []) for item in chunk.items)
            taken = sum(len(i.hidden or []) for sha, i in last.items() if items[sha].id not in members)
            self.counts["twice"] = sent - taken
        elif self.task != "classify":
            self.before = self._of_before(release, [i.id for i in items.values() if i.id not in members])

    def _of_before(self, release: Release, item_ids: list[int]) -> dict[int, list[list[float]]]:
        base = self.db.get(Release, release.base_release_id) if release.base_release_id else None
        if base is None or base.dataset_id != release.dataset_id or not hidden_images(base):
            return {}
        rows = self.db.execute(
            select(ReleaseItem.item_id, LabelRevision.hidden)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == base.id, ReleaseItem.item_id.in_(item_ids), LabelRevision.hidden_count > 0)
        ).all()
        if base.label_space_id == self.space.id:
            return {item_id: hidden for item_id, hidden in rows}
        old = self.db.get(LabelSpace, base.label_space_id)
        mapping = {int(c["id"]): self.ids.get(str(c["name"]), -1) for c in (old.classes if old else [])}
        return {i: [[mapping.get(int(p[0]), -1), *p[1:5]] for p in hidden] for i, hidden in rows}

    def _by_number(self, places: list[list[Any]]) -> list[list[float]]:
        out = []
        for name, *box in places:
            if name is not None and name not in self.ids:
                self.counts["unnamed"] += 1
                self.names.add(str(name)[:128])
            out.append([self.ids.get(name, -1) if name is not None else -1, *box[:4]])
        return drafts.clean_hidden(out, self.space, self.task)

    def of(self, item_id: int, data: ImportItem) -> list[list[float]]:
        if item_id in self.members:
            return []  # in the version already, under another name: this one is not used
        if self.listed:
            places = self._by_number(data.hidden or [])
            self.counts["put"] += len(places)
            self.counts["put_images"] += 1 if places else 0
            return places
        places = self.before.get(item_id, [])
        self.counts["kept"] += len(places)
        self.counts["kept_images"] += 1 if places else 0
        return places

    def over(self, labels: LabelRevision, data: ImportItem, history: list[LabelRevision]) -> LabelRevision:
        """The labels of the version before with the places the folder lists: a revision there is, or a new one, whose
        labels are still whoever's they were."""
        hidden = self.of(labels.item_id, data)
        digest = _digest(self.space.id, labels.state, labels.boxes or [], hidden)
        looked = set(labels.labelled_class_ids or [])
        same = next((r for r in history if r.digest == digest and set(r.labelled_class_ids or []) == looked), None)
        if same is None:
            same = LabelRevision(
                item_id=labels.item_id,
                rev=(history[-1].rev + 1) if history else 1,
                label_space_id=self.space.id,
                source=labels.source,
                origin=labels.origin or "",
                state=labels.state,
                box_count=labels.box_count,
                boxes=labels.boxes,
                hidden=hidden,
                hidden_count=len(hidden),
                labelled_class_ids=labels.labelled_class_ids,
                digest=digest,
                parent_id=labels.id,
                created_by=labels.created_by,
            )
            self.db.add(same)
        return same

    def note(self, progress: dict[str, Any]) -> None:
        said = dict(progress.get("hidden") or {})
        for key, count in self.counts.items():
            if count:
                said[key] = int(said.get(key) or 0) + count
        if self.names:
            said["unnamed_examples"] = sorted({*(said.get("unnamed_examples") or []), *self.names})[:5]
        if self.listed:
            progress["hidden"] = said
        elif said:
            progress["hidden_kept"] = {k: int((progress.get("hidden_kept") or {}).get(k) or 0) + v for k, v in said.items()}


def _hidden_told(progress: dict[str, Any]) -> dict[str, Any] | None:
    """What became of an import's places to hide, kept with the version: of the folder's list, or those carried on."""
    said = progress.get("hidden")
    if said is None:
        return progress.get("hidden_kept")
    lost = int(said.get("places") or 0) - int(said.get("put") or 0) - int(said.get("twice") or 0)
    return {**said, **({"unread": lost} if lost > 0 else {})}


def _carried(
    db: Session, release: Release, space: LabelSpace, waiting: dict[int, Any], name: str
) -> tuple[dict[int, LabelRevision], dict[int, str]]:
    """What a new version of a dataset keeps for images its folder has no labels for (``waiting``: by image id):
    the labels and split of the version before. Without this a folder of images to label (or of videos), imported
    once more with what came since, would come back with nothing labelled.

    Labels under other classes follow by the classes' names (``_relabel``); with no name in common they stay behind.
    A new picture of a video goes where that video's other pictures are."""
    base = db.get(Release, release.base_release_id) if release.base_release_id else None
    if base is None or not waiting or base.dataset_id != release.dataset_id:
        return {}, {}
    rows = {
        row.item_id: row
        for row in db.scalars(
            select(ReleaseItem).where(ReleaseItem.release_id == base.id, ReleaseItem.item_id.in_(list(waiting)))
        )
    }
    splits = {i: row.split for i, row in rows.items() if row.split}
    films = {data.camera for i, data in waiting.items() if data.frame_ms is not None and i not in rows}
    if films:
        found = db.execute(
            select(Item.camera, ReleaseItem.split)
            .join(ReleaseItem, ReleaseItem.item_id == Item.id)
            .where(ReleaseItem.release_id == base.id, Item.camera.in_(films), Item.frame_ms.is_not(None))
            .distinct()
        ).all()
        where: dict[str, set[str]] = {}
        for film, split in found:
            where.setdefault(film, set()).add(split)
        for i, data in waiting.items():
            if i not in rows and data.frame_ms is not None and len(where.get(data.camera, ())) == 1:
                splits[i] = next(iter(where[data.camera]))
    known = {i: row for i, row in rows.items() if row.state != "unlabelled"}
    for i in came_in.assumed(db, known, waiting):  # background nobody ever said it was
        del known[i]
    if not known:
        return {}, splits
    if base.label_space_id != space.id:
        old = db.get(LabelSpace, base.label_space_id)
        ids = {c["name"]: int(c["id"]) for c in space.classes}
        mapping = {int(c["id"]): ids[c["name"]] for c in (old.classes if old else []) if c["name"] in ids}
        if not mapping:
            return {}, splits
        pins = {i: made.id for i, made in _relabel(db, known, space, mapping, f"import:{name}").items()}
    else:
        pins = {i: row.revision_id for i, row in known.items()}
    revisions = {r.id: r for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_(list(pins.values()))))}
    return {i: revisions[rid] for i, rid in pins.items() if rid in revisions}, splits


# ---- imports under way (every screen shows them) -----------------------------------------

RECENT_IMPORTS_S = 30 * 60  # finished ones stay listed this long


def imports(db: Session, user_id: str = "") -> list[dict[str, Any]]:
    """Dataset imports that are queued or running, and those that ended in the last half hour. ``user_id``: whose
    screen it is (``mine``)."""
    since = utcnow() - timedelta(seconds=RECENT_IMPORTS_S)
    jobs = db.scalars(
        select(Job)
        .where(Job.type == "data.import")
        .where((Job.status.in_(ACTIVE)) | (Job.finished_at >= since))
        .order_by(Job.created_at.desc())
        .limit(20)
    ).all()
    # and the paused ones, however long ago: their versions wait to be gone on with or thrown away
    paused = db.scalars(
        select(Job)
        .join(Release, Release.job_id == Job.id)
        .where(Job.type == "data.import", Job.status.in_(("failed", "canceled")), Release.status == "building")
    ).all()
    # (one being gone on with shows as its new job)
    jobs = [*jobs, *(job for job in paused if _kept(job) and not _resuming(db, job) and job not in jobs)]
    # a waiting import has no server yet: the one it was sent to
    targets = [j.node_id or j.target_node_id for j in jobs if j.node_id or j.target_node_id]
    nodes = {n.id: n.name for n in db.scalars(select(Node).where(Node.id.in_(targets)))}
    out = []
    came = {  # versions that are there, by project, dataset and name
        (project_id, name, version)
        for project_id, name, version in db.execute(
            select(Dataset.project_id, Dataset.name, Release.version)
            .join(Release, Release.dataset_id == Dataset.id)
            .where(Release.status == "ready", Release.version.in_([(j.params or {}).get("version", "") for j in jobs]))
        )
    }
    for job in jobs:
        params = job.params or {}
        project = db.get(Project, params.get("project_id") or "")
        if project is None or project.deleted_at is not None:
            continue
        release = db.scalar(select(Release).where(Release.job_id == job.id))
        stats = (release.stats if release else None) or {}
        progress = stats.get("import") or {}
        status = {"succeeded": "done"}.get(job.status, job.status)  # queued | running | done | failed | canceled
        if release is not None and release.status == "building" and job.status not in ACTIVE and _kept(job):
            if _resuming(db, job):
                continue  # its new job, queued, is listed instead
            status = "paused"  # its version kept, to go on from
        total = int(progress.get("total") or stats.get("items") or 0)
        done = total if status == "done" else int(progress.get("done") or 0)
        # The step it is on: the first two (finding images, reading labels) come before the version exists.
        step, since = "", None
        films = None
        early = (job.result or {}).get("progress") or {}
        if progress.get("videos"):  # a folder of videos: counted in videos, with the pictures taken so far
            films = {
                "done": progress["videos"][0], "total": progress["videos"][1],
                "part": float(early.get("part") or 0) if status == "running" else 0.0,
                # registered, with those taken of the videos under way
                "frames": max(done, int(early.get("frames") or 0)) if status == "running" else done,
            }  # fmt: skip
        elif (job.result or {}).get("video"):  # ended
            said = job.result["video"]
            films = {
                "done": said.get("used") or 0, "total": said.get("found") or 0, "part": 0.0, "frames": total,
                "left_out": said.get("left_out") or 0, "skipped": (said.get("skipped") or [])[:20],
            }  # fmt: skip
        if status == "running" and release is not None and films:
            step, since = "video", iso(release.created_at)
        elif status == "running" and release is not None:
            step, since = "read", iso(release.created_at)
        elif status == "running":
            step = early.get("step") if early.get("step") in IMPORT_STEPS else "find"
            since = early.get("since") or iso(job.started_at)
            done, total = int(early.get("done") or 0), int(early.get("total") or 0)
        out.append(
            {
                "job_id": job.id,
                "status": status,
                "project": {"id": project.id, "name": project.name},
                "dataset": params.get("dataset", ""),
                "version": params.get("version", ""),
                "release_id": release.id if release else None,
                "node": nodes.get(job.node_id or job.target_node_id or "", ""),
                "done": done,
                "total": total,
                "skipped": int(progress.get("skipped") or (job.result or {}).get("skipped") or 0),
                "step": step,  # "" (waiting or ended) | find | labels | same | read | probe | video
                # a folder of videos: {done, total, part (of those under way), frames}; ended: left_out, skipped (why)
                "video": films,
                "hidden": (job.result or {}).get("hidden") if status == "done" else None,  # places to hide: put, not put
                "info": (job.result or {}).get("info") if status == "done" else None,  # cameras, sites …: put, not put
                # how the images came in (label states, splits) and what could not be read, as they are now
                "came_in": came_in.answer(release) if status == "done" and release is not None else None,
                "step_started_at": since,
                "bytes": int(progress.get("bytes") or 0),  # of the images read and sent so far
                "created_at": iso(job.created_at),
                "started_at": iso(job.started_at),
                "finished_at": iso(job.finished_at),
                "error": job.error or "",
                "mine": bool(user_id) and job.created_by == user_id,  # a failed one is told to who started it only
                # it failed, and the same version came in since
                "again": status == "failed" and tuple(params.get(k) for k in ("project_id", "dataset", "version")) in came,
                # asked to stop, its server not done yet: "stop" (what it read goes) or "pause" (it stays)
                "stopping": ("pause" if params.get("paused") else "stop")
                if job.status in ACTIVE and job.cancel_requested
                else "",
            }
        )
    return out


def drop_unfinished_imports(db: Session, settings: HubSettings) -> int:
    """Versions an import began but never finished (stopped, failed, or its server went away): removed with the
    image records only they held and those thumbnails, so the name can be used again and the dataset deleted."""
    from . import purge

    places: set[str] = set()
    stale = [
        release
        for release, job in db.execute(
            select(Release, Job)
            .join(Job, Job.id == Release.job_id)
            .where(Release.status == "building", Job.status.in_(("failed", "canceled")))
        ).all()
        if not _kept(job)  # paused: kept to go on from
    ]
    thumbs: set[str] = set()
    for release in stale:
        places |= frames.places_of(db, release=release)
        thumbs |= purge._drop_release(db, release)
    if stale:
        db.flush()
        frames.let_go(db, None, places, via="system")  # what it took from videos and no other version points at
        purge.remove_unused_soon(settings, db, thumbs)
    return len(stale)


def partial_images(db: Session, release_id: str, class_ids: list[int]) -> int:
    """A version's images labelled for only some of these classes (or background for only some): whether the others are
    there nobody knows, so a training of these classes leaves the image out (``exporter.select_boxes``)."""
    looked = db.execute(  # few different answers however many images
        select(ReleaseItem.state, LabelRevision.labelled_class_ids, func.count())
        .join(ReleaseItem, ReleaseItem.revision_id == LabelRevision.id)
        .where(ReleaseItem.release_id == release_id, ReleaseItem.state != "unlabelled")
        .group_by(ReleaseItem.state, LabelRevision.labelled_class_ids)
    )
    wanted = {int(c) for c in class_ids}
    return sum(
        count
        for state, ids, count in looked
        # (background with none noted: from before it was, looked at for all of them)
        if ids is not None and (ids or state != "background") and not wanted <= {int(i) for i in ids}
    )


_partial: dict[str, int] = {}  # of versions finished before this was among their numbers: release id -> images


def _stats_view(db: Session, release: Release, space: LabelSpace) -> dict[str, Any]:
    stats = release.stats or {}
    if "partial" in stats or release.status != "ready":
        return stats
    if release.id not in _partial:
        _partial[release.id] = partial_images(db, release.id, [c["id"] for c in space.classes])
    return {**stats, "partial": _partial[release.id]}


def compute_stats(db: Session, release: Release) -> dict[str, Any]:
    rows = db.execute(
        select(
            ReleaseItem.split,
            ReleaseItem.state,
            func.count(),
            func.sum(Item.bytes),
            func.sum(ReleaseItem.box_count),
            func.sum(case((ReleaseItem.no_label, 1), else_=0)),
        )
        .join(Item, Item.id == ReleaseItem.item_id)
        .where(ReleaseItem.release_id == release.id)
        .group_by(ReleaseItem.split, ReleaseItem.state)
    ).all()
    stats: dict[str, Any] = {"items": 0, "bytes": 0, "boxes": 0, "splits": {}, "states": {s: 0 for s in STATES}}
    silent: Counter[str] = Counter()  # images whose folder had no label file, by what they were taken for
    for split, state, count, size, boxes, no_label in rows:
        silent[state] += no_label or 0
        bucket = stats["splits"].setdefault(split, {"items": 0, "bytes": 0})
        bucket["items"] += count
        bucket["bytes"] += size or 0
        state = state if state in STATES else "background"
        stats["states"][state] = stats["states"].get(state, 0) + count
        stats["items"] += count
        stats["bytes"] += size or 0
        stats["boxes"] += boxes or 0
    class_rows = db.execute(
        select(RevisionClass.class_id, func.sum(RevisionClass.count), func.count())
        .join(ReleaseItem, ReleaseItem.revision_id == RevisionClass.revision_id)
        .where(ReleaseItem.release_id == release.id)
        .group_by(RevisionClass.class_id)
    ).all()
    stats["classes"] = {str(cid): {"boxes": boxes, "items": images} for cid, boxes, images in class_rows}
    if silent.total():
        stats["no_label"] = {state: count for state, count in silent.items() if count}
    images, places = db.execute(
        select(func.count(), func.sum(LabelRevision.hidden_count))
        .join(ReleaseItem, ReleaseItem.revision_id == LabelRevision.id)
        .where(ReleaseItem.release_id == release.id, LabelRevision.hidden_count > 0)
    ).one()
    if images:  # images with places to hide: painted grey for trainings
        stats["hidden"] = {"items": images, "places": places or 0}
    stats["partial"] = partial_images(db, release.id, [c["id"] for c in db.get(LabelSpace, release.label_space_id).classes])
    taken, films = db.execute(
        select(func.count(), func.count(func.distinct(Item.camera)))
        .join(ReleaseItem, ReleaseItem.item_id == Item.id)
        .where(ReleaseItem.release_id == release.id, Item.frame_ms.is_not(None))
    ).one()
    if taken:  # pictures taken from videos: nearly alike within one, so splits keep a video whole
        stats["frames"] = {"items": taken, "videos": films}
    return {**stats, **image_infos.of_release(db, release.id)}


def import_finish(db: Session, node: Node, job_id: str, video: dict[str, Any] | None = None) -> dict[str, Any]:
    """``video``: of a folder of videos, what was taken from each and which were left out, kept with the version."""
    hub_storage.mark_changed()  # the storage screen counts the new images
    job = _import_job(db, node, job_id)
    release = db.scalar(select(Release).where(Release.job_id == job.id))
    if release is None:
        raise ServiceError(409, "가져오기를 먼저 시작해야 합니다 (begin).")
    db.flush()
    hidden = _hidden_told((release.stats or {}).get("import") or {})
    reads = asks.answers_questions(node.agent_version or "", HIDDEN_LIST_SINCE)
    if not reads and dataset_task(db.get(Dataset, release.dataset_id)) != "classify":
        hidden = {**(hidden or {}), "not_read": node.agent_version}  # there may have been one: said, not known
    info = ((release.stats or {}).get("import") or {}).get("info")
    if not video and not asks.answers_questions(node.agent_version or "", INFO_LIST_SINCE):
        info = {"not_read": node.agent_version}  # there may have been a list
    elif info:
        info = {**info, "words": image_info.in_words(info)}
    more = {**({"video": video} if video else {}), **({"hidden_list": hidden} if hidden else {})}
    more |= {"info_list": info} if info else {}
    stats = compute_stats(db, release)
    progress = (release.stats or {}).get("import") or {}
    more |= {"came_in": came_in.told(db, release, progress, stats, node.agent_version or "?", bool(video))}
    release.stats = {**stats, **more}
    mixes.join_in(db, release)
    release.status = "ready"
    stamp_digest(db, release)
    mixes.catch_up(db, release)  # (a version made while this was coming in is the newer one)
    services.audit(
        db, job.created_by, "agent", "release.create", release.id, name=job.params["dataset"], version=release.version
    )
    said = {"release_id": release.id, "version": release.version, "items": release.stats["items"]}
    said["came_in"] = came_in.answer(release)
    return {**said, **({"hidden": hidden} if hidden else {}), **({"info": info} if info else {})}


INFO_LIST_SINCE = (0, 126, 0)  # nodes from here on read a folder's list of cameras, sites …


# ---- releases --------------------------------------------------------------------


def get_release(db: Session, release_id: str, allow_deleted: bool = False) -> Release:
    release = db.get(Release, release_id)
    if release is None or (release.deleted_at is not None and not allow_deleted):
        raise ServiceError(404, "버전을 찾을 수 없습니다.")
    return release


def require_ready(release: Release, then: str = "") -> None:
    """Training, export, evaluation and new versions take only finished versions."""
    if release.status == "draft":
        raise ServiceError(409, "작업 중은 아직 버전이 아닙니다. '버전으로 확정'한 뒤에 쓰세요.")
    if release.status != "ready":
        raise ServiceError(409, "아직 등록 중인 버전입니다." + (f" {then}" if then else ""))


# ---- a version's fingerprint, like a commit hash --------------------------------------------

SHORT_DIGEST = 12  # how much of it screens show
_DIGEST_REF = re.compile(r"^[0-9a-f]{7,64}$")


def release_digest(db: Session, release: Release) -> str:
    """SHA-256 of what a version is: its task and classes, then every image with its split and pinned labels.

    Images go in the order of their own hash, one line each (image hash, split, label state, the label
    revision's digest), so the same content gives the same fingerprint whatever its name, note or
    version name, and in whatever order it was put together.
    """
    dataset = db.get(Dataset, release.dataset_id)
    space = db.get(LabelSpace, release.label_space_id)
    h = hashlib.sha256()
    head = {"task": dataset_task(dataset), "classes": space.classes if space else []}
    h.update(json.dumps(head, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
    rows = db.execute(
        select(Item.sha256, ReleaseItem.split, ReleaseItem.state, LabelRevision.digest)
        .join(Item, Item.id == ReleaseItem.item_id)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id, isouter=True)
        .where(ReleaseItem.release_id == release.id)
        .order_by(Item.sha256)
        .execution_options(yield_per=5000)
    )
    for sha, split, state, labels in rows:
        h.update(f"\n{sha} {split or '-'} {state} {labels or '-'}".encode())
    return h.hexdigest()


def stamp_digest(db: Session, release: Release) -> str:
    """Give a finished version its fingerprint (once: a finished version does not change)."""
    if release.status == "ready" and not release.digest:
        db.flush()
        release.digest = release_digest(db, release)
    return release.digest


def fill_digests(db: Session, limit: int = 20) -> int:
    """Fingerprints for versions made before there were any (the Hub's background loop, a few at a time)."""
    missing = db.scalars(select(Release).where(Release.status == "ready", Release.digest == "").limit(limit)).all()
    for release in missing:
        stamp_digest(db, release)
    return len(missing)


def find_release(db: Session, ref: str) -> Release:
    """A version by id, by the start of its fingerprint (7 characters or more), or as ``dataset@version``."""
    ref = (ref or "").strip()
    release = db.get(Release, ref)
    if release is not None and release.deleted_at is None:
        return release
    found: list[Release] = []
    if "@" in ref:
        name, _, version = ref.rpartition("@")
        found = list(
            db.scalars(
                select(Release)
                .join(Dataset, Dataset.id == Release.dataset_id)
                .where(Dataset.name == name.strip(), Release.version == version.strip(), Release.deleted_at.is_(None))
            )
        )
        what = f"{name.strip()} {version.strip()}"
    elif _DIGEST_REF.match(ref.lower()):
        found = list(
            db.scalars(select(Release).where(Release.digest.startswith(ref.lower()), Release.deleted_at.is_(None)))
        )
        what = f"지문 {ref}"
    else:
        raise ServiceError(404, "버전을 찾을 수 없습니다. id, 지문(7자 이상) 또는 '데이터셋@버전'으로 가리키세요.")
    if not found:
        raise ServiceError(404, f"{what}에 맞는 버전이 없습니다.")
    if len(found) > 1:
        projects = {db.get(Dataset, r.dataset_id).project_id for r in found}
        why = "여러 프로젝트에 같은 이름이 있습니다" if len(projects) > 1 else "지문이 같은 버전이 여럿입니다"
        raise ServiceError(409, f"{what}에 맞는 버전이 {len(found)}개입니다({why}). id나 더 긴 지문으로 가리키세요.")
    return found[0]


def release_view(db: Session, release_id: str) -> dict[str, Any]:
    release = get_release(db, release_id)
    drafts.fresh_stats(db, release)
    dataset = db.get(Dataset, release.dataset_id)
    space = db.get(LabelSpace, release.label_space_id)
    base = db.get(Release, release.base_release_id) if release.base_release_id else None
    siblings = db.scalars(
        select(Release).where(Release.dataset_id == dataset.id, Release.deleted_at.is_(None), Release.status == "ready")
    ).all()
    # Other versions of the project with exactly this content (the same fingerprint)
    twins = (
        db.execute(
            select(Release.id, Release.version, Dataset.name)
            .join(Dataset, Dataset.id == Release.dataset_id)
            .where(
                Release.digest == release.digest,
                Release.id != release.id,
                Release.deleted_at.is_(None),
                Dataset.project_id == dataset.project_id,
            )
        ).all()
        if release.digest
        else []
    )
    return {
        "id": release.id,
        "version": release.version,
        "status": release.status,
        "note": release.note,
        "digest": release.digest,
        "same_as": [{"id": i, "version": v, "dataset": name} for i, v, name in twins],
        "created_at": iso(release.created_at),
        "project_id": dataset.project_id,
        "dataset": {"id": dataset.id, "name": dataset.name},
        "task": dataset_task(dataset),
        "label_space": {"id": space.id, "name": space.name, "classes": space.classes},
        "base": {"id": base.id, "version": base.version} if base and base.deleted_at is None else None,
        "stats": _stats_view(db, release, space),
        "recipe": mixes.view(db, release),  # made by a rule from several datasets (``mixes``): the rule, what came of it
        "siblings": [{"id": r.id, "version": r.version} for r in siblings if r.id != release.id],
        # the dataset's work in progress (fixed labels not yet a version), whichever version is open
        "draft": drafts.draft_info(db, dataset.id),
        # labels are fixed (and labeling sets made) on the newest version or the work in progress
        "fixable": not drafts.edit_place(db, release)[1],
    }


def class_ids(value: Any) -> list[int]:
    """The class filter's ids, in the order given and each once: none (None, ""), one (a number), or several (a list,
    a comma list, or a list of those: ``class_id=3,5`` or ``class_id=3&class_id=5`` in a query string)."""
    if value is None or value == "":
        return []
    values = value if isinstance(value, list | tuple | set) else [value]
    parts = [part.strip() for v in values for part in str(v).split(",")]
    try:
        return list(dict.fromkeys(int(part) for part in parts if part))
    except ValueError as e:
        raise ServiceError(400, "class_id는 숫자여야 합니다.") from e


def hidden_images(release: Release) -> int:
    """How many images of a finished version have places to hide."""
    return int(((release.stats or {}).get("hidden") or {}).get("items") or 0)


def _one_of(column: Any, wanted: Any) -> Any:
    """A condition: the column is this value, or any of several. ``-``: none known."""
    values = [str(v) for v in wanted] if isinstance(wanted, list | tuple | set) else [str(wanted)]
    values = ["" if v == image_info.NONE else v for v in dict.fromkeys(values)]
    return column == values[0] if len(values) == 1 else column.in_(values)


def _item_filter(release_id: str, split, state, class_id, site, camera, q, hidden: str = "", label_source: str = ""):
    """The version screen's filters. ``class_id``: one class or several (``class_ids``): the images holding any.
    ``site``, ``camera``, ``label_source``: one or a list, the images of any of them.
    ``hidden``: ``yes`` those with places to hide, ``no`` those without."""
    conditions = [ReleaseItem.release_id == release_id]
    if split is not None:
        conditions.append(ReleaseItem.split == split)
    if state:
        conditions.append(ReleaseItem.state == state)
    if site:
        conditions.append(_one_of(Item.site, site))
    if camera:
        conditions.append(_one_of(Item.camera, camera))
    if label_source:
        said = select(LabelRevision.id).where(_one_of(LabelRevision.origin, label_source))
        conditions.append(ReleaseItem.revision_id.in_(said))
    if q:
        conditions.append(Item.file_name.contains(q, autoescape=True))
    if hidden:
        if hidden not in ("yes", "no"):
            raise ServiceError(400, "hidden은 yes(가릴 곳 있음) 또는 no(없음)입니다.")
        holding = select(LabelRevision.id).where(LabelRevision.hidden_count > 0)
        found = ReleaseItem.revision_id.in_(holding)
        conditions.append(found if hidden == "yes" else ~found)
    query = select(ReleaseItem, Item).join(Item, Item.id == ReleaseItem.item_id)
    wanted = class_ids(class_id)
    if len(wanted) == 1:
        query = query.join(
            RevisionClass, and_(RevisionClass.revision_id == ReleaseItem.revision_id, RevisionClass.class_id == wanted[0])
        )
    elif wanted:  # any of them: each image once, however many of them it holds
        holding = select(RevisionClass.revision_id).where(RevisionClass.class_id.in_(wanted))
        conditions.append(ReleaseItem.revision_id.in_(holding))
    return query.where(*conditions)


def matching(release_id: str, wanted: dict[str, Any]):
    """``_item_filter`` with the filters as a screen sends them for a new version or a labeling set."""
    return _item_filter(
        release_id,
        wanted.get("split"),
        wanted.get("state") or "",
        class_ids(wanted.get("class_id")),  # one class or several: the images holding any
        wanted.get("site") or "",
        wanted.get("camera") or "",
        str(wanted.get("q") or "").strip(),
        str(wanted.get("hidden") or ""),
        wanted.get("label_source") or "",
    )


MAX_IDS = 500  # images named one by one (``list_items`` ids)


def list_items(
    db: Session,
    settings: HubSettings,
    release_id: str,
    *,
    split: str | None = None,
    state: str = "",
    class_id: int | list[int] | None = None,
    site: str | list[str] = "",
    camera: str | list[str] = "",
    q: str = "",
    label_source: str | list[str] = "",
    edited: bool = False,
    suspect: str = "",
    label_set: str = "",
    part: int | None = None,
    check: str = "",
    mistake: str = "",
    changed: str = "",
    let_be: bool = False,
    offset: int = 0,
    limit: int = 60,
    pred: str = "",
    classes: list[int] | None = None,
    counting: dict[str, float] | None = None,
    at: dict[str, float] | None = None,
    picks: list[str] | None = None,
    ids: list[int] | None = None,
    page: bool = True,
    hidden: str = "",
    versus: str = "",
    least: dict[str, float] | None = None,
    only_run: bool = False,
) -> dict[str, Any]:
    """A page of a release's items. ``versus``: another version's id: only the images that differ from it, ``changed``
    that way (``version_diff.picked``; ``in``: images the other one has not), each with how many of its labels.
    ``suspect`` may be an 오토라벨 run instead of an evaluation (``findings``): then ``mistake`` is one of
    ``findings.CHECKS`` and ``least`` how doubtful, by check; ``only_run``: with it, only images the run put labels
    into or has something to say of. ``hidden``: ``yes`` (only images with places to hide) or ``no``.
    ``ids``: only these, in this order (이미지 탐색's results, opened one by one).
    ``page=False``: the whole list instead, as ``{"query": …}`` (a select of ``ReleaseItem, Item`` in the list's
    order), for a list file (``item_lists``).
    ``picks`` (검수, several checks at once): ``rule:<check>`` and ``model:<mistake>``
    (with ``suspect``): the images any of them found, the ones most of them found first; each image says what each
    found on it (``qa_by``, as ``qa`` for one). ``counting``: the thresholds a model check's findings are taken at
    (``checks.rule``; FiftyOne's by default). ``pred``: a model run's id (``checks.prediction_runs``): each image
    also carries what that run predicted for it, to lay over the thumbnail.
    ``class_id``: one class or several, the images holding any of them.
    ``edited``: only the images the dataset's work in progress changed.
    ``suspect``: an evaluation's id: only the images it measured, those with the most mistakes first.
    ``label_set`` (and ``part``): only a labeling set's images, in the set's order.
    ``check``: a label check's id (``qa.CHECKS``): only the images it flagged. ``mistake`` with ``suspect``:
    ``extra`` (objects the model found that no label has) or ``missed`` (labels it did not find),
    ``reclass`` (labels it gives another class), ``shifted`` (labels whose box is off the model's of the same object),
    ``fit`` (labels whose box fits less than the one several models draw alike, the surest first).
    ``changed``: with ``edited``, only the images the work in progress changed that way (``drafts.KINDS``).
    ``classes`` (검수): with ``check``, only what it flagged on a label of these classes (an image of other classes
    flagged is not one, though it holds one of them); with ``suspect`` and ``mistake``, only the images where the
    model's extra or missed objects are of these classes; otherwise the images holding any of them.
    With ``check`` (or ``suspect`` and ``mistake``), what someone judged right ("문제 없음") is left out;
    ``let_be`` lists only that instead."""
    release = get_release(db, release_id)
    draft = drafts.fixing(db, release)
    if edited and draft is None:
        return {"total": 0, "offset": 0, "limit": max(1, min(limit, MAX_PAGE)), "items": []}
    query = _item_filter(release_id, split, state, class_id, site, camera, q.strip(), hidden, label_source)
    if edited:
        query = query.where(ReleaseItem.item_id.in_(drafts.edited_items(draft)))
        if changed:
            if changed not in (*drafts.KINDS, "hidden"):
                raise ServiceError(400, "changed는 added, removed, moved, reclassed, hidden 중 하나여야 합니다.")
            query = query.where(ReleaseItem.item_id.in_(drafts.items_changed(db, draft, changed)))
    other = get_release(db, versus) if versus else None
    if other is not None and not edited:
        query = query.where(ReleaseItem.item_id.in_(version_diff.picked(db, release, other, changed)))
    limit = max(1, min(limit, MAX_PAGE))
    order = [ReleaseItem.item_id]
    run = findings.basis(db, release, suspect) if suspect and findings.is_run(db, suspect) else None
    floor = least or {}
    if run is not None:
        findings.ready(db, release, run)
        if only_run:
            query = query.where(findings.touched(run.id))
    if ids:
        wanted = list(dict.fromkeys(int(i) for i in ids))[:MAX_IDS]
        query = query.where(ReleaseItem.item_id.in_(wanted))
        order = [case({item_id: n for n, item_id in enumerate(wanted)}, value=ReleaseItem.item_id), ReleaseItem.item_id]
    if run is not None and mistake:
        if mistake not in findings.CHECKS:
            raise ServiceError(400, f"mistake는 {', '.join(findings.CHECKS)} 중 하나여야 합니다.")
        query = query.where(findings.over(run.id, mistake, floor.get(mistake, 0.0)))
        order = [findings.order_of(run.id, mistake).desc(), ReleaseItem.item_id]
    elif suspect and run is None:
        op = checks.check_of(db, release, suspect)
        by_box = mistake == "shifted" or "model:shifted" in (picks or [])
        by_conf = by_box and counting and counting.get("box_conf", 0) > checks.BOX_CONF
        checks.ready(db, release, wait=bool(by_conf) or not page, only=op.id)
        query = query.join(
            ItemPrediction, and_(ItemPrediction.op_id == op.id, ItemPrediction.item_id == ReleaseItem.item_id)
        ).outerjoin(ItemRecheck, checks.SINCE)
        order = [checks.now("wrong").desc(), checks.now("missed").desc(), ReleaseItem.item_id]
        if mistake == fit.CHECK:
            asked = fit.ask(db, release, suspect, counting)
            fit.ready(db, asked, wait=not page)
            found_here = fit.found_in(asked, classes or [])
            query = query.join(found_here, found_here.c.item_id == ReleaseItem.item_id)
            order = [found_here.c.rank.desc(), ReleaseItem.item_id]
        elif mistake in checks.MISTAKES:  # at the thresholds asked for: the surest (or biggest) first
            query = query.where(checks.over(mistake, counting or checks.rule()))
            order = [checks.order_of(mistake, counting).desc(), ReleaseItem.item_id]
    picked = {int(c) for c in classes or []}
    of_class: dict[int, list[int]] = {}
    chosen = parse_picks(picks or [])
    if chosen:
        if ("model", fit.CHECK) in chosen and run is None:
            fit.ready(db, fit.ask(db, release, suspect, counting), wait=not page)
        found_by, hits = picks_condition(db, release, chosen, suspect, counting, at, picked, let_be, run, floor)
        query = query.where(found_by)
        order = [hits.desc(), ReleaseItem.item_id]
    elif check:
        if check not in qa.CHECKS:
            raise ServiceError(400, "그런 검사가 없습니다.")
        qa.run(db, release)
        if check in qa.DEFAULTS and at is not None and at[check] != qa.DEFAULTS[check]:  # a box check at another threshold
            query = query.where(ReleaseItem.item_id.in_(qa.scored_items(release.id, check, at[check])))
        else:
            joined = and_(
                QaResult.release_id == release.id, QaResult.check == check, QaResult.item_id == ReleaseItem.item_id
            )
            query = query.join(QaResult, joined)
        if picked:
            of_class = qa.of_classes(db, release.id, check, picked, at)
            query = query.where(ReleaseItem.item_id.in_(list(of_class)))
    elif picked and run is not None and mistake:
        found_of = findings.of_classes(db, release, run.id, mistake, picked, floor.get(mistake, 0.0))
        query = query.where(ReleaseItem.item_id.in_(found_of))
    elif picked and suspect and mistake in checks.MISTAKES:
        found_of = checks.mistakes_of_classes(db, release, suspect, mistake, picked, counting)
        query = query.where(ReleaseItem.item_id.in_(list(found_of)))
    elif picked and not (suspect and mistake == fit.CHECK):
        holding = select(RevisionClass.revision_id).where(RevisionClass.class_id.in_(picked))
        query = query.where(ReleaseItem.revision_id.in_(holding))
    by_model = (*findings.CHECKS, fit.CHECK)
    judged = "" if chosen else check or (mistake if suspect and mistake in by_model else "")  # whose 문제 없음
    if judged:
        kept = checks.let_be(judged, ReleaseItem.item_id, ReleaseItem.revision_id)
        query = query.where(kept if let_be else ~kept)
    if label_set:
        labeling.get_set(db, label_set)
        joined = and_(LabelSetItem.set_id == label_set, LabelSetItem.item_id == ReleaseItem.item_id)
        query = query.join(LabelSetItem, joined)
        if part is not None:
            query = query.where(LabelSetItem.part == part)
        order = [LabelSetItem.position]
    if not page:
        return {"query": query.order_by(*order)}
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = db.execute(query.order_by(*order).offset(max(0, offset)).limit(limit)).all()
    # an evaluation's findings on each image, at the thresholds asked for, against this version's labels
    mistakes = (
        checks.page_counts(db, release, suspect, [item.id for _, item in rows], counting or checks.rule())
        if suspect and run is None and rows
        else {}
    )
    fixed = drafts.edited_ids(db, draft, [item.id for _, item in rows]) if draft is not None and rows else set()
    change = drafts.change_counts(db, draft, list(fixed)) if fixed else {}
    if other is not None and rows:
        change = version_diff.of_items(db, other, release, [item.id for _, item in rows])
    in_set = labeling.item_states(db, label_set, [item.id for _, item in rows]) if label_set else {}
    found_each: dict[str, dict[int, dict[str, Any]]] = {}  # several checks: what each found, by image
    for kind, key in chosen:
        ids = [item.id for _, item in rows]
        if kind == "rule":
            marks = qa.flagged(db, release.id, key, ids, at)
            if picked:  # only the labels of the chosen classes are marked
                mine = qa.of_classes(db, release.id, key, picked, at)
                marks = {i: {**m, "boxes": mine.get(i, [])} for i, m in marks.items() if i in mine}
        elif run is not None:
            marks = findings.flagged(db, release, run.id, key, ids, floor.get(key, 0.0), picked)
        elif key == fit.CHECK:
            marks = fit.flagged(db, fit.ask(db, release, suspect, counting), ids, picked)
        else:
            marks = checks.flagged(db, release, suspect, key, ids, counting)
        # an image judged right for this check is listed for the others only (or, listing those judged, for this one)
        judged_so = qa.judgements(db, release.id, key, ids)
        found_each[f"{kind}:{key}"] = {i: m for i, m in marks.items() if (i in judged_so) == let_be}
    if chosen:
        found = {}
    elif check:
        found = qa.flagged(db, release.id, check, [item.id for _, item in rows], at)
    elif run is not None and mistake:
        shown_items = [item.id for _, item in rows]
        found = findings.flagged(db, release, run.id, mistake, shown_items, floor.get(mistake, 0.0), picked)
    elif suspect and mistake == fit.CHECK:
        found = fit.flagged(db, fit.ask(db, release, suspect, counting), [item.id for _, item in rows], picked)
    elif suspect and mistake in checks.MISTAKES:  # the labels a model check is on, framed as a rule check's
        found = checks.flagged(db, release, suspect, mistake, [item.id for _, item in rows], counting)
    else:
        found = {}
    for item_id, mine in of_class.items():  # only the labels of the chosen classes are marked
        if item_id in found:
            found[item_id] = {**found[item_id], "boxes": mine}
    kept_as = qa.judgements(db, release.id, judged, [item.id for _, item in rows]) if judged and let_be else {}
    revisions, covers = {}, {}
    for rev in db.scalars(select(LabelRevision).where(LabelRevision.id.in_([m.revision_id for m, _ in rows]))):
        revisions[rev.id] = rev.boxes or []
        if rev.hidden:
            covers[rev.id] = rev.hidden
    # the labels the checks found on each image, to stand out on its thumbnail (which shows the first few labels only)
    marks: dict[int, list[list[float]]] = {}
    for member, item in rows:
        each = [found[item.id]] if item.id in found else [m[item.id] for m in found_each.values() if item.id in m]
        labels = revisions.get(member.revision_id, [])
        hit = dict.fromkeys(i for one in each for i in one["boxes"] if 0 <= i < len(labels) and len(labels[i]) >= 5)
        if hit:
            marks[item.id] = [labels[i][:5] for i in list(hit)[:GRID_BOXES]]
    predicted: dict[int, dict[str, Any]] = {}
    if pred:  # one model run's predictions, laid over the thumbnails
        shown = checks.page_predictions(db, release, pred, [item.id for _, item in rows], GRID_BOXES)
        predicted = {k: {"labels": [light_shape(b) for b in v["labels"]], "scores": v["scores"]} for k, v in shown.items()}
    return {
        "total": total,
        "offset": max(0, offset),
        "limit": limit,
        "items": [
            {
                "id": item.id,
                "file_name": item.file_name,
                "width": item.width,
                "height": item.height,
                "split": member.split,
                "state": member.state,
                "box_count": member.box_count,
                "thumb_url": media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
                "boxes": [light_shape(b) for b in revisions.get(member.revision_id, [])[:GRID_BOXES]],
                # places to hide: painted grey for trainings
                **({"hidden": covers[member.revision_id][:GRID_BOXES]} if member.revision_id in covers else {}),
                "fixed": item.id in fixed,  # changed in the work in progress
                # how: labels added, removed, moved, reclassed (against the base version)
                **({"change": change[item.id]} if item.id in change else {}),
                # the evaluation's found / missed / extra (sorting by likely wrong labels)
                **({"check": mistakes[item.id]} if item.id in mistakes else {}),
                # in a labeling set: how far it got (todo / labelled / approved / rejected) and why it was sent back
                **({"set": in_set[item.id]} if item.id in in_set else {}),
                # flagged by a label check: which labels (indices) and why
                **({"qa": found[item.id]} if item.id in found else {}),
                # several checks: the same by each that found something here
                **(
                    {"qa_by": {k: marks[item.id] for k, marks in found_each.items() if item.id in marks}}
                    if found_each
                    else {}
                ),
                # the flagged labels themselves, for the thumbnail
                **({"marks": marks[item.id]} if item.id in marks else {}),
                # judged right for the check in play ("문제 없음"): by whom, why
                **({"let_be": kept_as[item.id]} if item.id in kept_as else {}),
                # what the run asked for (``pred``) predicted for it: labels (light) and scores
                **({"pred": predicted[item.id]} if item.id in predicted else {}),
            }
            for member, item in rows
        ],
    }


def parse_picks(picks: list[str]) -> list[tuple[str, str]]:
    """검수's checks picked together: ``rule:<check>`` (a label check) or ``model:<mistake>`` (extra, reclass, missed,
    shifted, fit; of an 오토라벨 run also boxes, fresh, unsure)."""
    out: list[tuple[str, str]] = []
    for text in picks:
        kind, _, key = text.strip().partition(":")
        if (kind == "rule" and key in qa.CHECKS) or (kind == "model" and key in (*findings.CHECKS, fit.CHECK)):
            if (kind, key) not in out:
                out.append((kind, key))
        elif text.strip():
            raise ServiceError(400, f"그런 검사가 없습니다: {text}")
    return out


def picks_condition(
    db: Session,
    release: Release,
    chosen: list[tuple[str, str]],
    suspect: str,
    counting: dict[str, float] | None,
    at: dict[str, float] | None,
    classes: set[int],
    let_be: bool = False,
    run: findings.Run | None = None,
    least: dict[str, float] | None = None,
) -> tuple[Any, Any]:
    """SQL over ``ReleaseItem``: an image any of these checks found (what someone judged right for that check left
    out, or with ``let_be`` only that), and how many of them found it (to list those first). A model's check is the
    evaluation ``suspect``'s at ``counting``, or the 오토라벨 ``run``'s at ``least``; a box check at ``at``; ``classes``:
    only findings of these classes."""
    counting = counting or checks.rule()
    by_model = any(kind == "model" for kind, _ in chosen)
    op = checks.check_of(db, release, suspect) if by_model and run is None else None
    own = [key for kind, key in chosen if kind == "model" and key not in (*checks.MISTAKES, fit.CHECK)]
    if own and run is None:
        raise ServiceError(400, f"{', '.join(own)}은(는) 오토라벨을 기준으로 볼 때만 있습니다.")
    if any(kind == "rule" for kind, _ in chosen):
        qa.run(db, release)
    each = []
    for kind, key in chosen:
        if kind == "rule":
            if key in qa.DEFAULTS and at is not None and at[key] != qa.DEFAULTS[key]:  # a box check at another threshold
                found = ReleaseItem.item_id.in_(qa.scored_items(release.id, key, at[key]))
            else:
                found = ReleaseItem.item_id.in_(
                    select(QaResult.item_id).where(QaResult.release_id == release.id, QaResult.check == key)
                )
            if classes:
                found = and_(found, ReleaseItem.item_id.in_(list(qa.of_classes(db, release.id, key, classes, at))))
        elif run is not None:
            floor = (least or {}).get(key, 0.0)
            found = findings.over(run.id, key, floor)
            if classes:
                mine = findings.of_classes(db, release, run.id, key, classes, floor)
                found = and_(found, ReleaseItem.item_id.in_(mine))
        elif key == fit.CHECK:
            found = ReleaseItem.item_id.in_(
                select(fit.found_in(fit.ask(db, release, suspect, counting), classes).c.item_id)
            )
        else:
            assert op is not None
            found = ReleaseItem.item_id.in_(checks.found_on(release.id, op.id, checks.over(key, counting)))
            if classes:
                mine = checks.mistakes_of_classes(db, release, op.id, key, classes, counting)
                found = and_(found, ReleaseItem.item_id.in_(list(mine)))
        kept = checks.let_be(key, ReleaseItem.item_id, ReleaseItem.revision_id)
        each.append(and_(found, kept if let_be else ~kept))
    hits = sum((case((cond, 1), else_=0) for cond in each), start=literal(0))
    return or_(*each), hits


def _revision_view(rev: LabelRevision, spaces: dict[str, LabelSpace], with_boxes: bool = False) -> dict[str, Any]:
    space = spaces.get(rev.label_space_id)
    names = {c["id"]: c["name"] for c in (space.classes if space else [])}
    data = {
        "id": rev.id,
        "rev": rev.rev,
        "state": rev.state,
        "box_count": rev.box_count,
        "source": rev.source,
        "origin": rev.origin or "",  # where imported labels came from before that
        "created_at": iso(rev.created_at),
        "label_space": {"id": rev.label_space_id, "name": space.name if space else "", "classes": len(names)},
        "labelled_classes": [names.get(i, str(i)) for i in rev.labelled_class_ids or []],
    }
    if with_boxes:
        data["boxes"] = rev.boxes
        data["hidden"] = rev.hidden or []
        data["classes"] = space.classes if space else []
    return data


def item_detail(
    db: Session, settings: HubSettings, release_id: str, item_id: int, versus: str = ""
) -> dict[str, Any]:
    """``versus``: another version, whose labels of the image come along to be laid beside this one's."""
    release = get_release(db, release_id)
    member = db.get(ReleaseItem, (release_id, item_id))
    item = db.get(Item, item_id)
    if member is None or item is None:
        raise ServiceError(404, "이 버전에 없는 이미지입니다.")
    spaces = {s.id: s for s in db.scalars(select(LabelSpace).where(LabelSpace.project_id == item.project_id))}
    revisions = db.scalars(select(LabelRevision).where(LabelRevision.item_id == item_id).order_by(LabelRevision.rev)).all()
    rev_numbers = {r.id: r.rev for r in revisions}
    memberships = db.execute(
        select(ReleaseItem, Release, Dataset)
        .join(Release, Release.id == ReleaseItem.release_id)
        .join(Dataset, Dataset.id == Release.dataset_id)
        .where(ReleaseItem.item_id == item_id, Release.deleted_at.is_(None))
        .order_by(Release.created_at)
    ).all()
    return {
        "id": item.id,
        "file_name": item.file_name,
        "width": item.width,
        "height": item.height,
        "bytes": item.bytes,
        "sha256": item.sha256,
        "project_id": item.project_id,
        # it has a vector (이미지 탐색): its similar images can be looked for
        "embedded": db.scalar(select(ImageEmbedding.sha256).where(ImageEmbedding.sha256 == item.sha256).limit(1))
        is not None,
        "site": item.site,
        "camera": item.camera,
        "taken_at": item.taken_at.isoformat(sep=" ") if item.taken_at else "",
        # taken from a video (``camera``): when in it, and as people say it ("1:23")
        "frame_ms": item.frame_ms,
        "frame_at": video_import.clock(item.frame_ms / 1000) if item.frame_ms is not None else "",
        "rel_path": item.rel_path,
        "split": member.split,
        "revision_id": member.revision_id,
        "release_label_space_id": release.label_space_id,
        "thumb_url": media_url(settings, "thumb", item.thumb_key) if item.thumb_key else None,
        # The original: read here, or asked of the node that has it when the view opens.
        "image_url": media_url(settings, "item", str(item.id)) if item.location_id else None,
        "image_local": item_file(db, item) is not None,
        "edit": drafts.item_edit_view(db, release, item.id),
        **({"versus": version_diff.of_item(db, get_release(db, versus), release, item.id)} if versus else {}),
        "revisions": [_revision_view(r, spaces, with_boxes=True) for r in revisions],
        "releases": [
            {
                "id": rel.id,
                "dataset": ds.name,
                "version": rel.version,
                "split": m.split,
                "rev": rev_numbers.get(m.revision_id),
                "current": rel.id == release_id,
                "draft": rel.status == "draft",
            }
            for m, rel, ds in memberships
        ],
    }


def compare(db: Session, release_id: str, other_id: str) -> dict[str, Any]:
    """What changed going from ``other`` to ``release``."""
    current, other = get_release(db, release_id), get_release(db, other_id)
    mine = select(ReleaseItem.item_id).where(ReleaseItem.release_id == release_id)
    theirs = select(ReleaseItem.item_id).where(ReleaseItem.release_id == other_id)

    def count(*conditions) -> int:
        return db.scalar(select(func.count()).select_from(ReleaseItem).where(*conditions)) or 0

    added = count(ReleaseItem.release_id == release_id, ReleaseItem.item_id.not_in(theirs))
    removed = count(ReleaseItem.release_id == other_id, ReleaseItem.item_id.not_in(mine))
    a = ReleaseItem.__table__.alias("a")
    b = ReleaseItem.__table__.alias("b")
    both = (a.c.item_id == b.c.item_id) & (a.c.release_id == release_id) & (b.c.release_id == other_id)
    relabelled = db.scalar(select(func.count()).select_from(a.join(b, both)).where(a.c.revision_id != b.c.revision_id)) or 0
    moved = db.scalar(select(func.count()).select_from(a.join(b, both)).where(a.c.split != b.c.split)) or 0

    space_a, space_b = db.get(LabelSpace, current.label_space_id), db.get(LabelSpace, other.label_space_id)
    names_a = {str(c["id"]): c["name"] for c in space_a.classes}
    names_b = {str(c["id"]): c["name"] for c in space_b.classes}
    boxes_a = {names_a.get(k, k): v["boxes"] for k, v in (current.stats or {}).get("classes", {}).items()}
    boxes_b = {names_b.get(k, k): v["boxes"] for k, v in (other.stats or {}).get("classes", {}).items()}
    classes = [
        {
            "name": name,
            "boxes": boxes_a.get(name, 0),
            "other": boxes_b.get(name, 0),
            "delta": boxes_a.get(name, 0) - boxes_b.get(name, 0),
        }
        for name in sorted(set(boxes_a) | set(boxes_b))
    ]
    stats_a, stats_b = current.stats or {}, other.stats or {}
    changes = version_diff.between(db, other, current)  # as the work in progress's: labels, images, classes
    return {
        "release": {
            "id": current.id,
            "version": current.version,
            "items": stats_a.get("items", 0),
            "boxes": stats_a.get("boxes", 0),
            "hidden": hidden_images(current),
        },
        "other": {
            "id": other.id,
            "version": other.version,
            "items": stats_b.get("items", 0),
            "boxes": stats_b.get("boxes", 0),
            "hidden": hidden_images(other),
        },
        "changes": changes,
        "hidden": changes["hidden"],
        "added": added,
        "removed": removed,
        "relabelled": relabelled,
        "moved_split": moved,
        "label_space_changed": current.label_space_id != other.label_space_id,
        "classes": classes,
    }


# ---- new releases from existing ones ---------------------------------------------------
#
# A release is a list of (item, split, label revision). A new one is made on the Hub alone:
# pick items of one or more releases (all, those matching a filter, or all but those), and
# keep their splits or deal them out again. Nothing on the nodes changes; the images stay put.

def from_videos(release: Release | None) -> int:
    """How many of a version's images were taken from videos."""
    return int((((release.stats if release else None) or {}).get("frames") or {}).get("items") or 0)


def _class_plan(space: LabelSpace, wanted: dict[str, Any] | None) -> tuple[list[dict[str, Any]], dict[int, int]] | None:
    """New classes from the old: ``wanted`` maps an old class id to its new name. The same name merges, "" drops.

    Returns the new classes (numbered from 0 in their old order) and old id → new id, or None
    when nothing changes.
    """
    if not wanted:
        return None
    classes: list[dict[str, Any]] = []
    index: dict[str, int] = {}
    mapping: dict[int, int] = {}
    for c in space.classes:
        old = int(c["id"])
        name = str(wanted.get(str(old), c["name"]) or "").strip()[:128]
        if not name:
            continue
        if name not in index:
            index[name] = len(classes)
            classes.append({"id": len(classes), "name": name, **({"color": c["color"]} if c.get("color") else {})})
        mapping[old] = index[name]
    if not classes:
        raise ServiceError(400, "클래스를 하나 이상 남기세요.")
    if [(c["id"], c["name"]) for c in classes] == [(int(c["id"]), c["name"]) for c in space.classes]:
        return None
    return classes, mapping


def _without_dropped(db: Session, members: dict[int, ReleaseItem], kept: list[int]) -> dict[int, ReleaseItem]:
    """Classification: an image whose class was dropped leaves the new release (it has nothing left to say)."""
    labelled = [row.revision_id for row in members.values() if row.state == "labelled"]
    keep: set[int] = set()
    for start in range(0, len(labelled), 5000):
        chunk = labelled[start : start + 5000]
        keep.update(
            db.scalars(
                select(RevisionClass.revision_id).where(
                    RevisionClass.revision_id.in_(chunk), RevisionClass.class_id.in_(kept)
                )
            )
        )
    return {i: row for i, row in members.items() if row.state != "labelled" or row.revision_id in keep}


class _Pinned(NamedTuple):
    """The label revision an image gets in a version: what its row there says."""

    id: int
    state: str
    box_count: int


def _relabel(
    db: Session, members: dict[int, ReleaseItem], space: LabelSpace, mapping: dict[int, int], source: str,
    in_steps: bool = False,
) -> dict[int, _Pinned]:  # fmt: skip
    """Each item's labels under the new classes: an existing revision when one says the same, else a new one.

    ``in_steps`` commits every few thousand images: on some hundred thousand this takes a minute, and held in one
    transaction every other write of the Hub waited too long and failed ("database is locked"). Revisions of a step
    whose version is not made after all are each image's history, found again the next time."""
    in_steps = in_steps and not db.in_nested_transaction()  # a savepoint is kept or undone as a whole
    olds_of: dict[int, set[int]] = {}
    for old, new in mapping.items():
        olds_of.setdefault(new, set()).add(old)
    out: dict[int, _Pinned] = {}
    ids = list(members)
    rev = LabelRevision
    for start in range(0, len(ids), 2000):
        chunk = ids[start : start + 2000]
        wanted = [members[i].revision_id for i in chunk]
        labels = select(rev.id, rev.boxes, rev.hidden, rev.state, rev.labelled_class_ids, rev.origin)
        labels = labels.where(rev.id.in_(wanted))
        source_revs = {r.id: r for r in db.execute(labels)}
        ready: dict[int, dict[str, Any]] = {}
        for item_id in chunk:
            src = source_revs[members[item_id].revision_id]
            boxes = [[mapping[int(b[0])], *b[1:]] for b in src.boxes if int(b[0]) in mapping]
            if boxes and all(len(b) == 1 for b in boxes):  # classification: two merged classes are one label
                boxes = [list(b) for b in dict.fromkeys(tuple(b) for b in boxes)]
            # a place of a class that goes is still a place nobody could tell for sure
            hidden = [[mapping.get(int(b[0]), -1), *b[1:]] for b in src.hidden or []]
            state = src.state if boxes or src.state != "labelled" else "background"
            covered = set(src.labelled_class_ids or [])
            # A merged class was looked for everywhere only if every class merged into it was.
            labelled = [new for new, olds in sorted(olds_of.items()) if olds <= covered] if state != "unlabelled" else []
            ready[item_id] = {
                "item_id": item_id,
                "label_space_id": space.id,
                "source": source,
                "origin": src.origin or "",
                "state": state,
                "box_count": len(boxes),
                "boxes": boxes,
                "hidden": hidden,
                "hidden_count": len(hidden),
                "labelled_class_ids": labelled,
                "digest": _digest(space.id, state, boxes, hidden),
            }
        if in_steps:  # only from here on do others wait
            write_lock(db)
        last: dict[int, int] = {}
        known: dict[tuple[int, str], _Pinned] = {}
        history = select(rev.item_id, rev.rev, rev.digest, rev.id, rev.state, rev.box_count).where(rev.item_id.in_(chunk))
        for item_id, number, digest, *pinned in db.execute(history.order_by(rev.id)):
            last[item_id] = max(last.get(item_id, 0), number)
            known.setdefault((item_id, digest), _Pinned(*pinned))
        fresh = [
            {**row, "rev": last.get(item_id, 0) + 1}
            for item_id, row in ready.items()
            if (item_id, row["digest"]) not in known
        ]
        if fresh:
            db.execute(insert(rev), fresh)
            numbers = {(row["item_id"], row["rev"]): row for row in fresh}
            made = db.execute(select(rev.id, rev.item_id, rev.rev).where(rev.item_id.in_([r["item_id"] for r in fresh])))
            classes = []
            for made_id, item_id, number in made.all():
                row = numbers.get((item_id, number))
                if row is None:
                    continue
                known[item_id, row["digest"]] = _Pinned(made_id, row["state"], row["box_count"])
                counts = Counter(int(b[0]) for b in row["boxes"])
                classes += [{"revision_id": made_id, "class_id": cid, "count": n} for cid, n in counts.items()]
            if classes:
                db.execute(insert(RevisionClass), classes)
        for item_id, row in ready.items():
            out[item_id] = known[item_id, row["digest"]]
        if in_steps:
            db.commit()
            time.sleep(0.02)  # whoever waits for the database gets it
    return out


def next_version(db: Session, dataset_id: str) -> str:
    """The next version name: one past the highest vN, else after the count."""
    names = set(db.scalars(select(Release.version).where(Release.dataset_id == dataset_id)))
    numbers = [int(m.group(1)) for v in names if (m := re.fullmatch(r"[vV](\d+)", v or ""))]
    n = (max(numbers) if numbers else len(names)) + 1
    while f"v{n}" in names:
        n += 1
    return f"v{n}"


def free_place(db: Session, project_id: str, name: str, version: str, task: str) -> Dataset | None:
    """The dataset of this name in the project (None: a new one), when a version of that name and task can go in."""
    if not version:
        raise ServiceError(400, "버전 이름을 적으세요.")
    if version == drafts.DRAFT:
        raise ServiceError(400, f"'{version}'은 버전 이름으로 쓸 수 없습니다.")
    target = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name))
    if target is None:
        return None
    if db.scalar(select(Release.id).where(Release.dataset_id == target.id, Release.version == version)):
        raise ServiceError(409, f"{name} {version} 버전이 이미 있습니다. 다른 이름을 쓰세요.")
    if not task_names.same(dataset_task(target), task):
        raise ServiceError(
            400, f"데이터셋 {name}의 태스크는 {task_names.short(dataset_task(target))}입니다. 다른 데이터셋 이름을 쓰세요."
        )
    return target


def put_together(
    db: Session,
    user: User,
    *,
    project_id: str,
    name: str,
    version: str,
    task: str,
    space: LabelSpace,
    base_id: str | None,
    note: str,
    rows: list[tuple[int, str, int, str, int]],
    recipe: dict[str, Any] | None = None,
    made: dict[str, Any] | None = None,
    divided: dict[str, Any] | None = None,
) -> Release:
    """A finished version of images there already: ``rows`` are (image, split, label revision, state, labels). In the
    dataset of that name (``free_place`` said it can go in), or a new one."""
    target = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name))
    if target is None:
        target = Dataset(project_id=project_id, name=name, task=task)
        db.add(target)
        db.flush()
    release = Release(
        dataset_id=target.id,
        version=version,
        label_space_id=space.id,
        base_release_id=base_id,
        note=note.strip(),
        status="building",
        recipe=recipe or {},
        made=made or {},
        division=divided or {},
        created_by=user.id,
    )
    db.add(release)
    db.flush()
    keys = ("item_id", "split", "revision_id", "state", "box_count")
    for start in range(0, len(rows), 5000):
        part = [{"release_id": release.id, **dict(zip(keys, row, strict=True))} for row in rows[start : start + 5000]]
        db.execute(insert(ReleaseItem), part)
    db.flush()
    release.stats = compute_stats(db, release)
    release.status = "ready"
    stamp_digest(db, release)
    return release


def new_release(
    db: Session,
    user: User,
    *,
    sources: list[str],
    version: str,
    dataset: str = "",
    note: str = "",
    match: dict[str, Any] | None = None,
    exclude: bool = False,
    split: dict[str, Any] | None = None,
    group_by: str | None = None,
    classes: dict[str, Any] | None = None,
    dry_run: bool = False,
    via: str = "api",
    divide: dict[str, Any] | None = None,
    restart: bool = False,
) -> dict[str, Any]:
    """Make a release from the items of existing ones; ``dry_run`` only counts what it would hold.

    ``match`` takes the release screen's filters (split, state, class_id: one or several, site, camera, q): only
    the items matching it, or with ``exclude`` all but those. With several sources an item that is
    in more than one keeps the split and labels of the first. ``divide``: into train · val · test by a ratio, by hand
    or both (``division.clean``); with ``dry_run`` the answer's ``division`` says where every group would go ({}: where
    they are now). ``split`` and ``group_by`` are its short form: ratios such as {"train": 80, "val": 10, "test": 10}
    to deal the items out again, "camera", "site" or "folder" to keep each of those in one split, "" image by image.
    Not said: by video for images taken from videos, else image by image. ``restart``: ``going_on`` asks for it.
    ``classes``: {old class id: new name} to rename classes, merge them (the same new name) or
    drop them (""); the labels are rewritten as new revisions, the old versions stay as they were.
    """
    if not sources:
        raise ServiceError(400, "새 버전에 담을 버전을 하나 이상 고르세요.")
    releases = [get_release(db, rid) for rid in dict.fromkeys(sources)]
    for release in releases:
        require_ready(release, "끝난 뒤에 다시 시도하세요.")
    first = releases[0]
    first_dataset = db.get(Dataset, first.dataset_id)
    project_id = first_dataset.project_id
    for other in releases[1:]:
        if db.get(Dataset, other.dataset_id).project_id != project_id:
            raise ServiceError(400, "다른 프로젝트의 버전은 합칠 수 없습니다.")
        if other.label_space_id != first.label_space_id:
            raise ServiceError(400, "클래스 목록이 다른 버전은 합칠 수 없습니다.")
        if not task_names.same(release_task(db, other), dataset_task(first_dataset)):
            raise ServiceError(400, "태스크가 다른 버전은 합칠 수 없습니다.")
    if group_by not in (None, "", *division.BY):
        raise ServiceError(400, "split을 묶는 기준은 site, camera 또는 folder입니다.")
    if divide is None and split:
        divide = {"ratios": split, "by": group_by}
    wanted_split = division.clean(divide)
    old_space = db.get(LabelSpace, first.label_space_id)
    plan = _class_plan(old_space, classes)
    wanted = match or {}

    members: dict[int, ReleaseItem] = {}
    for release in releases:
        rows = db.scalars(select(ReleaseItem).where(ReleaseItem.release_id == release.id)).all()
        if match:
            matched_query = matching(release.id, wanted).with_only_columns(ReleaseItem.item_id)
            matched = set(db.scalars(matched_query))
            rows = [r for r in rows if (r.item_id in matched) != exclude]
        for row in rows:
            members.setdefault(row.item_id, row)
    if plan and dataset_task(first_dataset) == "classify":
        members = _without_dropped(db, members, list(plan[1]))
    divided = None
    if divide is not None:
        held = {i: division.Member(row.split or "", row.state == "labelled") for i, row in members.items()}
        divided = division.work_out(
            db, project_id, held, wanted_split,
            films=any(from_videos(r) for r in releases), last=first.division or {}, groups=dry_run,
            look=divide.get("by"),
        )  # fmt: skip
    splits = divided.splits if divided is not None else {item_id: row.split for item_id, row in members.items()}
    counts: dict[str, int] = {}
    for value in splits.values():
        counts[value] = counts.get(value, 0) + 1
    summary = {"items": len(members), "splits": counts, "classes": len(plan[0] if plan else old_space.classes)}
    if dry_run:
        return {**summary, **({"division": divided.view} if divided is not None else {})}
    if not members:
        raise ServiceError(400, "고른 조건에 맞는 이미지가 없어 버전을 만들 수 없습니다.")
    how = ["restart"] if restart else []
    how += ["join"] if len(releases) > 1 else ["part"] if match else []
    how += ["classes"] if plan else []
    how += ["split"] if wanted_split is not None else []
    made = {"how": how or ["copy"], "from": [r.id for r in releases]}
    kept = divided.record if divided is not None and wanted_split is not None else dict(first.division or {})

    version, name = version.strip(), (dataset.strip() or first_dataset.name)
    task = dataset_task(first_dataset)
    free_place(db, project_id, name, version, task)
    space = _space_for(db, project_id, plan[0]) if plan else old_space
    labels = {
        item_id: (row.revision_id, row.state, row.box_count) for item_id, row in members.items()
    }
    if plan:  # before the version is there: the database is given up in between
        labels.update(_relabel(db, members, space, plan[1], f"classes:{name} {version}", in_steps=True))
        free_place(db, project_id, name, version, task)
    rows = [(item_id, splits[item_id], *labels[item_id]) for item_id in members]
    release = put_together(
        db, user, project_id=project_id, name=name, version=version, task=task, space=space, base_id=first.id, note=note,
        rows=rows, made=made, divided=kept,
    )  # fmt: skip
    mixes.join_in(db, release, renamed=bool(plan))
    services.audit(
        db,
        user.id,
        via,
        "release.create",
        release.id,
        name=name,
        version=version,
        sources=[r.id for r in releases],
        items=len(members),
        resplit=wanted_split is not None,
        classes=summary["classes"] if plan else None,
    )
    return {**summary, "release_id": release.id, "dataset": name, "version": version}


def delete_dataset(db: Session, user: User, dataset_id: str) -> int:
    """Every version of a dataset to the trash (each comes back on its own). Returns how many went."""
    services.require_admin(user)
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ServiceError(404, "데이터셋을 찾을 수 없습니다.")
    get_project(db, dataset.project_id)
    live = list(db.scalars(select(Release).where(Release.dataset_id == dataset.id, Release.deleted_at.is_(None))))
    if any(r.status == "building" for r in live):
        raise ServiceError(409, f"{dataset.name}에 가져오는 중인 버전이 있습니다. 끝난 뒤에 지우세요.")
    for draft in [r for r in live if r.status == "draft"]:  # fixes not made a version go; their labels stay
        drafts.discard(db, user, draft.id, via="api")
        live.remove(draft)
    for release in live:
        release.deleted_at = utcnow()
    services.audit(db, user.id, "api", "dataset.delete", dataset.id, name=dataset.name, versions=len(live))
    return len(live)


def set_release_deleted(db: Session, user: User, release_id: str, deleted: bool) -> Release:
    services.require_admin(user)
    release = get_release(db, release_id, allow_deleted=True)
    if release.status == "draft":
        raise ServiceError(400, "작업 중은 휴지통으로 옮기지 않습니다. '모두 되돌리기'로 지우세요.")
    since, release.deleted_at = release.deleted_at, utcnow() if deleted else None
    if not deleted and since is not None:
        mixes.catch_up(db, release, since)
    services.audit(
        db, user.id, "api", "release.delete" if deleted else "release.restore", release.id, version=release.version
    )
    return release


# ---- media -----------------------------------------------------------------------
# <img> tags cannot send an Authorization header, so image URLs are signed and
# expire. They are rounded to the hour so the browser can cache them.


@lru_cache(maxsize=4)
def storage_for(root: str) -> Storage:
    return Storage(Path(root))


@lru_cache(maxsize=4)
def _media_secret(home: str) -> bytes:
    path = Path(home) / "media.key"
    if not path.is_file():
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip().encode()


def _sign(settings: HubSettings, kind: str, key: str, exp: int) -> str:
    message = f"{kind}:{key}:{exp}".encode()
    return hmac.new(_media_secret(str(settings.home)), message, hashlib.sha256).hexdigest()[:32]


def media_url(settings: HubSettings, kind: str, key: str) -> str:
    exp = (int(time.time()) // 3600 + 2) * 3600
    return f"/media/{kind}/{key}?exp={exp}&sig={_sign(settings, kind, key, exp)}"


def verify_media(settings: HubSettings, kind: str, key: str, exp: int, sig: str) -> bool:
    return exp >= time.time() and hmac.compare_digest(_sign(settings, kind, key, exp), sig)


def item_file(db: Session, item: Item) -> Path | None:
    """The image file, if this machine can read it (Hub-local data or a shared mount)."""
    location = db.get(StorageLocation, item.location_id) if item.location_id else None
    if location is None:
        return None
    root = Path(location.root).expanduser()
    try:
        path = (root / item.rel_path).resolve()
        # The size check guards against a same-named path on this machine holding other data.
        if root.resolve() not in path.parents or not path.is_file() or path.stat().st_size != item.bytes:
            return None
    except OSError:
        return None
    return path
