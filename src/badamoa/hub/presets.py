"""Training presets: a model kind's settings kept under a name, to start the next training from.

A kind's own defaults suit data in general; what suits one's own is found by trying, and then wanted again. A preset
is those values for one kind and task, Hub-wide. Which data to train on, where and under what name is asked each time.
Only what is not the kind's default is kept, so a preset also gets the settings a later version of the kind adds; one
that version no longer has, or a value it no longer takes, is left out and told of (``dropped``)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from badamoa.core import tasks as task_names
from badamoa.core.templates import TemplateError, TemplateManifest, resolve_params

from . import registry, services
from .db import iso, utcnow
from .models import User
from .services import ServiceError
from .train_models import Template, TrainPreset

MAX_NAME, MAX_NOTE = 80, 2000


def _fits(manifest: TemplateManifest, params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The values the kind takes as it is now, and the names of the settings it does not."""
    kept, dropped = {}, []
    for name, value in params.items():
        try:
            resolve_params(manifest, {name: value})
            kept[name] = value
        except TemplateError:
            dropped.append(name)
    return kept, dropped


def _kind(db: Session, template: str, task: str) -> tuple[Template, TemplateManifest, str]:
    row = registry.get_template(db, template)
    try:
        named = task_names.normalize(task) if task else row.task
    except ValueError as e:
        raise ServiceError(400, str(e)) from e
    if not registry.supports(row, named):
        raise ServiceError(400, f"{row.title}은(는) {task_names.short(named)} 데이터를 학습하지 않습니다.")
    return row, registry.manifest_of(row, named), named


def view(
    db: Session, preset: TrainPreset, manifest: TemplateManifest | None = None, who: str | None = None
) -> dict[str, Any]:
    if manifest is None:
        manifest = _kind(db, preset.template, preset.task)[1]
    kept, dropped = _fits(manifest, preset.params or {})
    if who is None:
        found = db.get(User, preset.created_by) if preset.created_by else None
        who = found.username if found else ""
    return {
        "id": preset.id,
        "name": preset.name,
        "note": preset.note,
        "template": preset.template,
        "task": preset.task,
        "params": kept,
        "dropped": dropped,
        "by": who,
        "created_by": preset.created_by,
        "updated_at": iso(preset.updated_at),
    }


def listed(db: Session, template: str, task: str) -> list[dict[str, Any]]:
    """The presets of a model kind for data of a task, by name."""
    row, manifest, named = _kind(db, template, task)
    rows = db.execute(
        select(TrainPreset, User.username)
        .outerjoin(User, User.id == TrainPreset.created_by)
        .where(TrainPreset.template == row.name, TrainPreset.task == named)
        .order_by(func.lower(TrainPreset.name))
    ).all()
    return [view(db, preset, manifest, who or "") for preset, who in rows]


def _values(manifest: TemplateManifest, params: dict[str, Any]) -> dict[str, Any]:
    """The settings as kept: checked, and without those at the kind's default."""
    try:
        given = resolve_params(manifest, {k: v for k, v in params.items() if v is not None})
    except TemplateError as e:
        raise ServiceError(400, str(e)) from e
    standard = resolve_params(manifest, {})
    return {k: v for k, v in given.items() if k in params and standard.get(k) != v}


def _name(db: Session, template: str, task: str, name: str, but: str = "") -> str:
    name = " ".join(name.split())
    if not name:
        raise ServiceError(400, "프리셋의 이름을 적으세요.")
    if len(name) > MAX_NAME:
        raise ServiceError(400, f"프리셋의 이름은 {MAX_NAME}자까지입니다.")
    same = select(TrainPreset).where(
        TrainPreset.template == template, TrainPreset.task == task, func.lower(TrainPreset.name) == name.lower()
    )
    found = db.scalar(same)
    if found is not None and found.id != but:
        raise ServiceError(409, f'"{found.name}" 프리셋이 이미 있습니다. 다른 이름을 쓰거나 그 프리셋에 덮어쓰세요.')
    return name


def create(
    db: Session, user: User, template: str, task: str, name: str, params: dict[str, Any], note: str = "", via: str = "ui"
) -> TrainPreset:
    row, manifest, named = _kind(db, template, task)
    preset = TrainPreset(
        template=row.name,
        task=named,
        name=_name(db, row.name, named, name),
        note=note.strip()[:MAX_NOTE],
        params=_values(manifest, params),
        created_by=user.id,
    )
    db.add(preset)
    db.flush()
    services.audit(db, user.id, via, "preset.create", preset.id, name=preset.name, template=row.name)
    return preset


def get(db: Session, ref: str, template: str = "", task: str = "") -> TrainPreset:
    """By id, or within a kind and task by name."""
    found = db.get(TrainPreset, ref)
    if found is None and template:
        found = db.scalar(
            select(TrainPreset).where(
                TrainPreset.template == template,
                TrainPreset.task == task,
                func.lower(TrainPreset.name) == ref.strip().lower(),
            )
        )
    if found is None:
        raise ServiceError(404, f"프리셋을 찾을 수 없습니다: {ref}")
    return found


def _mine(user: User, preset: TrainPreset) -> None:
    if user.role != "admin" and preset.created_by != user.id:
        raise ServiceError(403, "프리셋은 만든 사람이나 관리자만 바꿀 수 있습니다. 새 이름으로 저장하세요.")


def update(
    db: Session,
    user: User,
    preset_id: str,
    *,
    name: str | None = None,
    note: str | None = None,
    params: dict[str, Any] | None = None,
    via: str = "ui",
) -> TrainPreset:
    preset = get(db, preset_id)
    _mine(user, preset)
    if name is not None:
        preset.name = _name(db, preset.template, preset.task, name, but=preset.id)
    if note is not None:
        preset.note = note.strip()[:MAX_NOTE]
    if params is not None:
        preset.params = _values(_kind(db, preset.template, preset.task)[1], params)
    preset.updated_at = utcnow()
    services.audit(db, user.id, via, "preset.update", preset.id, name=preset.name, settings=params is not None)
    db.flush()
    return preset


def remove(db: Session, user: User, preset_id: str, via: str = "ui") -> None:
    """The trainings started from it keep their settings and its name."""
    preset = get(db, preset_id)
    _mine(user, preset)
    services.audit(db, user.id, via, "preset.delete", preset.id, name=preset.name, template=preset.template)
    db.delete(preset)
    db.flush()


def applied(
    db: Session, ref: str, row: Template, manifest: TemplateManifest, params: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings of a training started from a preset, those given on their own first, and what the run says of it:
    which one, and the settings that are not as the preset has them."""
    preset = get(db, ref, row.name, manifest.task)
    if preset.template != row.name or not task_names.same(preset.task, manifest.task):
        raise ServiceError(400, f'"{preset.name}" 프리셋은 이 모델 종류의 것이 아닙니다.')
    kept, _ = _fits(manifest, preset.params or {})
    try:
        plain, final = resolve_params(manifest, kept), resolve_params(manifest, {**kept, **params})
    except TemplateError as e:
        raise ServiceError(400, str(e)) from e
    changed = sorted(k for k in final if plain.get(k) != final[k])
    return {**kept, **params}, {"id": preset.id, "name": preset.name, **({"changed": changed} if changed else {})}
