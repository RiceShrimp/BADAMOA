"""What 새 학습 opens with. A run's own settings when it is to be done again (``of_run``): its data, kind, every setting
and what followed it, with a line for each thing that is not there any more. For a new one the data (``of_project``):
what the project trained on last, else its newest version that has something to train on."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from badamoa.core.templates import TemplateError, resolve_params

from . import catalog, mixes, pipelines, registry, training
from .catalog_models import Dataset, Project, Release
from .models import Job, Node
from .services import ServiceError
from .train_models import Environment, ModelVersion, Run, Template, TrainPreset

RULE = ("dataset", "release", "pick", "limits", "background", "filter", "takes")  # what a pick says of its dataset


def _there(release: Release | None, dataset: Dataset | None, project_id: str) -> bool:
    gone = release is None or dataset is None or release.deleted_at is not None or release.status != "ready"
    return not gone and dataset.project_id == project_id


def _picks(release: Release) -> dict[str, Any]:
    rule = mixes.rule_of(release)
    return {"picks": [{k: s[k] for k in RULE if k in s} for s in rule["sources"]], "seed": rule.get("seed", 0)}


def _combined(release: Release | None, dataset: Dataset | None) -> bool:
    """Put together for a training from the datasets picked for it, and not changed since."""
    if release is None or dataset is None or not dataset.name.startswith(mixes.TOGETHER):
        return False
    return bool(release.recipe) and not release.recipe.get("from")


def _comes_to(db: Session, project_id: str, picked: dict[str, Any]) -> str | None:
    """The version these picks are already ("" none yet); None: they cannot be picked, one of them is gone."""
    try:
        seen = mixes.together(db, None, project_id, picked["picks"], seed=picked["seed"], dry_run=True)
    except ServiceError:
        return None
    return seen.get("release_id") or ""


def _put_together_anew(db: Session, release: Release | None, dataset: Dataset | None, project_id: str) -> dict | None:
    if not _combined(release, dataset) or dataset.project_id != project_id:
        return None
    picked = _picks(release)
    return picked if _comes_to(db, project_id, picked) is not None else None


def _data(db: Session, release: Release, dataset: Dataset) -> dict[str, Any]:
    """A version as 새 학습 picks it: itself, or the datasets it was put together from for a training (``mixes.together``),
    when picking those again comes to the same version."""
    whole = {"picks": [{"dataset": dataset.id, "release": release.id}], "seed": 0}
    if not _combined(release, dataset):
        return whole
    picked = _picks(release)
    return picked if _comes_to(db, dataset.project_id, picked) == release.id else whole


def of_project(db: Session, project_id: str) -> dict[str, Any]:
    """The data a new training begins with. ``why``: ``last`` (what the project trained on last; ``newer``: that dataset
    has a version since) or ``newest``. No ``data``: nothing in the project can be trained on."""
    catalog.get_project(db, project_id)
    runs = select(Run.release_id).where(Run.project_id == project_id, Run.deleted_at.is_(None))
    for release_id in dict.fromkeys(db.scalars(runs.order_by(Run.created_at.desc()).limit(50))):
        release = db.get(Release, release_id) if release_id else None
        dataset = db.get(Dataset, release.dataset_id) if release else None
        if not _there(release, dataset, project_id):
            continue
        newest = pipelines.newest_release(db, dataset.id)
        together = dataset.name.startswith(mixes.TOGETHER)  # (picked anew, not by its versions)
        newer = {"id": newest.id, "version": newest.version} if newest and newest.id != release.id and not together else None
        return {"data": _data(db, release, dataset), "why": "last", "newer": newer}
    ready = (
        select(Release, Dataset)
        .join(Dataset, Dataset.id == Release.dataset_id)
        .where(Dataset.project_id == project_id, Release.status == "ready", Release.deleted_at.is_(None))
        .order_by(Release.created_at.desc())
    )
    for release, dataset in db.execute(ready):
        splits = mixes.usable(db, release)
        if splits.get("train") or splits.get(""):
            return {"data": _data(db, release, dataset), "why": "newest", "newer": None}
    return {"data": None, "why": "", "newer": None}


def of_run(db: Session, run: Run) -> dict[str, Any]:
    """A run as 새 학습 has it, to do it again as it was or with something changed. ``config``: as a pipeline's training
    step keeps it; ``data``: the versions; ``after``: the steps that followed it; ``lost``: what could not be taken over,
    a line each; ``told``: what is worth knowing though nothing is lost."""
    lost: list[str] = []
    told: list[str] = []
    release = db.get(Release, run.release_id) if run.release_id else None
    dataset = db.get(Dataset, release.dataset_id) if release else None
    data = None
    if _there(release, dataset, run.project_id):
        data = _data(db, release, dataset)
        if _combined(release, dataset) and data["picks"][0]["release"] == release.id:
            told.append(f"함께 고른 데이터셋이 그때와 달라져, 그때 합친 {release.version} 버전을 그대로 고릅니다.")
    elif rule := _put_together_anew(db, release, dataset, run.project_id):
        data = rule
        told.append("그때 합친 버전은 지워져, 같은 데이터셋에서 같은 규칙으로 다시 합칩니다.")
    else:
        name = f"{dataset.name} {release.version}" if release and dataset else "학습한 버전"
        newest = pipelines.newest_release(db, dataset.id) if dataset and dataset.project_id == run.project_id else None
        if newest is not None:
            data = _data(db, newest, dataset)
            lost.append(f"학습 데이터 {name}: 지워져서 같은 데이터셋의 {newest.version}을 골랐습니다.")
        else:
            data = of_project(db, run.project_id)["data"]
            then = "다른 것을 골라 두었으니 맞는지 보세요" if data else "데이터를 고르세요"
            lost.append(f"학습 데이터 {name}: 지워졌거나 다른 프로젝트로 옮겨 없습니다. {then}.")
    task = catalog.dataset_task(dataset) if dataset else ""
    return {
        "run": {"id": run.id, "name": run.name},
        "task": task,
        "data": data,
        "config": _settings(db, run, task, lost, told),
        "after": _after(db, run, dataset, lost),
        "lost": lost,
        "told": told,
    }


def _settings(db: Session, run: Run, task: str, lost: list[str], told: list[str]) -> dict[str, Any]:
    c = run.config or {}
    before = db.get(Template, (run.template or {}).get("id", ""))
    title = (run.template or {}).get("title") or run.trainer
    try:
        row = registry.successor(db, registry.get_template(db, run.trainer, offered_only=True))
        if task and not registry.supports(row, task):
            row = None
    except ServiceError:
        row = None
    out: dict[str, Any] = {"classes": c.get("classes") or [], "model_name": c.get("model_name", "")}
    out |= {k: c[k] for k in ("gpus", "gpu_indices", "data_after") if c.get(k) not in (None, "", [])}
    out["embed"] = bool(c.get("embed"))
    # what the dialog has no box for goes along as it was
    usual = {"unlabelled": "exclude", "val_fraction": 0.2, "min_vram_mb": 0}
    out["carried"] = {k: c[k] for k, v in usual.items() if c.get(k, v) != v}
    if tags := training.tags_of(db, "run", [run.id]).get(run.id, []):
        out["carried"]["tags"] = tags
    if row is None:
        lost.append(f"모델 종류 {title}: 이제 고를 수 없습니다. 다른 종류의 처음 값으로 둡니다.")
        return out
    out["template"] = row.name
    if row.name != run.trainer:
        told.append(f"모델 종류 {title}: {row.title}에 합쳐져 그것으로 학습합니다.")
    elif before is not None and before.id != row.id and before.version != row.version:
        moved = f"{before.version}에서 {row.version}(으)로"
        told.append(f"모델 종류 {row.title}의 코드가 {moved} 바뀌었습니다. 지금 것으로 학습합니다.")
    then = registry.manifest_of(before) if before is not None else None
    out["params"] = _params(c, then, registry.manifest_of(row, task), lost)
    _around(db, run, row, out, lost, told)
    return out


def _params(c: dict[str, Any], then: Any, now: Any, lost: list[str]) -> dict[str, Any]:
    """The run's settings the kind has now, and takes with these values."""
    kept: dict[str, Any] = {}
    for name in then.params if then is not None else now.params:
        if name not in c:
            continue
        spec = now.params.get(name)
        label = (spec.label if spec else (then.params[name].label if then is not None else "")) or name
        if spec is None:
            if c[name] != then.params[name].default:
                lost.append(f"설정 {label}({c[name]}): 이 모델 종류에 이제 없습니다.")
            continue
        try:
            resolve_params(now, {name: c[name]})
        except TemplateError:
            lost.append(f"설정 {label}({c[name]}): 이제 쓸 수 없는 값이라 처음 값으로 둡니다.")
            continue
        kept[name] = c[name]
    return kept


def _around(db: Session, run: Run, row: Template, out: dict[str, Any], lost: list[str], told: list[str]) -> None:
    """The environment, the weights it began with, its preset and its server, as far as they are there."""
    c, env = run.config or {}, run.environment or {}
    declared = registry.manifest_of(row).environment
    if env.get("id"):
        if db.get(Environment, env["id"]) is not None:
            out["environment"] = env["id"]
        else:
            lost.append(f"환경 {env.get('name') or ''}: 지워져서 자동으로 둡니다.")
    elif env.get("kind") == "docker" and declared.image:
        out["environment"] = registry.DECLARED_IMAGE
    elif env.get("kind") == "auto" and declared.default:
        out["environment"] = "auto"
    if base := c.get("base_model"):
        model = db.get(ModelVersion, base.get("id") or "")
        if model is not None and model.deleted_at is None and model.trainer == row.name:
            out["base_model_id"] = model.id
        else:
            lost.append(f"시작 가중치 {base.get('name')} v{base.get('version')}: 지워져서 사전학습 가중치로 둡니다.")
    if preset := c.get("from_preset"):
        if db.get(TrainPreset, preset.get("id") or "") is not None:
            out["preset"] = preset["id"]
        else:
            told.append(f"프리셋 {preset.get('name')}: 지워졌지만 그 설정은 그대로 채웠습니다.")
    job = db.get(Job, run.job_id) if run.job_id else None
    wanted = c.get("nodes") or ([job.node_id] if job is not None and job.node_id else [])
    nodes = [node for node in (db.get(Node, i) for i in wanted) if node is not None]
    out["nodes"] = [node.id for node in nodes]
    if len(nodes) < len(wanted):
        lost.append("학습한 서버: 이제 없습니다.")
    if job is not None and (c.get("gpus") or 0) > 1 and not c.get("gpu_indices") and len(nodes) == 1:
        out["gpu_indices"] = list(job.gpu_indices or [])  # several, whichever they were: named, or it would take one


def _after(db: Session, run: Run, dataset: Dataset | None, lost: list[str]) -> list[dict[str, Any]]:
    """The steps after it, those that can be done now."""
    followed = pipelines.following(db, run.id)
    if followed is None:
        return []
    steps = followed.steps or []
    at = next((n for n, s in enumerate(steps) if s["kind"] == "train"), -1)
    kept: list[dict[str, Any]] = []
    for step in steps[at + 1 :]:
        one = {"kind": step["kind"], "config": step.get("config") or {}}
        try:
            pipelines.clean_steps(db, dataset, [{"kind": "train", "config": {}}, *kept, one])
        except ServiceError as e:
            left = " · ".join(pipelines.LABEL.get(s["kind"], s["kind"]) for s in steps[at + 1 + len(kept) :])
            lost.append(f"학습 끝나면 할 일({left}): {e.message}")
            break
        kept.append(one)
    return pipelines.steps_view(db, db.get(Project, run.project_id), dataset, kept)


