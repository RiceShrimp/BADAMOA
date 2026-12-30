"""What each job is, in words a person knows it by: "평가 · 모델 v3 · 데이터셋 v2" instead of "모델 작업".

A job keeps ids, and the names behind them change; so they are looked up when a list is shown, all rows of it at once
(``tell``: a handful of queries however many rows). ``KINDS`` groups the job types as the 작업 screen filters them;
``counts`` counts every job there is, not only the newest."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from badamoa.core.jobs import BUILTIN_JOB_TYPES

from .catalog_models import Dataset, LabelSet, Project, Release
from .infer_models import InferTask, InferUpload
from .models import Job, Node
from .module_models import ModuleRun
from .train_models import Environment, ModelVersion, Run, Template

STATUSES = ("queued", "running", "succeeded", "failed", "canceled")

# The filter's groups, in the order they are offered. ``model.run`` is several kinds: its ``action`` tells which.
KINDS: dict[str, str] = {
    "train": "학습",
    "eval": "평가",
    "autolabel": "오토라벨",
    "infer": "추론",
    "convert": "모델 내보내기",
    "test": "모델 테스트",
    "import": "가져오기",
    "export": "내려받기 파일",
    "images": "이미지 받기 · 정리",
    "embed": "임베딩",
    "env": "환경",
    "template": "모델 종류 시험",
    "node": "서버 점검 · 정리",
}
TYPE_KIND = {
    "train.run": "train",
    "model.serve": "infer",
    "model.draw": "infer",
    "module.run": "autolabel",  # an installed labeler's models
    "data.import": "import",
    "data.videos": "import",
    "data.export": "export",
    "data.sync": "images",
    "data.check": "images",
    "data.frames": "images",
    "model.embed": "embed",
    "env.check": "env",
    "env.prepare": "env",
    "env.remove": "env",
    "env.push": "env",
    "template.check": "template",
    "node.clean": "node",
    "node.docker_move": "node",
    "system.info": "node",
    "system.gpu": "node",
    "debug.sleep": "node",
}
ACTION_KIND = {"eval": "eval", "autolabel": "autolabel", "export": "convert", "predict": "test"}

# What one job does, where its kind's name says less than that.
LABEL = {
    "data.videos": "영상 살펴보기",
    "data.sync": "이미지 받기",
    "data.check": "받아 둔 이미지 확인",
    "data.frames": "영상에서 뽑은 이미지 정리",
    "model.draw": "결과를 그린 영상",
    "env.check": "환경 확인",
    "env.prepare": "환경 준비",
    "env.remove": "환경 지우기",
    "env.push": "Docker 이미지 올리기",
    "node.docker_move": "Docker 이미지 옮기기",
    "system.info": "시스템 정보",
    "system.gpu": "GPU 점검",
    "debug.sleep": "테스트 대기",
}
# What a server is cleaned of (the names on the node screen).
STORED = {
    "envs": "가상환경",
    "containers": "Docker 이미지",
    "models": "모델 가중치",
    "templates": "모델 종류 코드",
    "template_data": "모델 종류 캐시",
    "runs": "작업 폴더",
    "painted": "칠한 사본",
    "uv": "uv 캐시",
}
FORMAT = {"yolo": "YOLO", "coco": "COCO", "imagefolder": "클래스별 폴더"}


def kind_of(job: Job) -> str:
    if job.type == "model.run":
        return ACTION_KIND.get(str((job.params or {}).get("action") or ""), "test")
    return TYPE_KIND.get(job.type, "node")


def label_of(job: Job) -> str:
    params = job.params or {}
    if job.type == "node.clean":
        return "서버 정리" if params.get("kind") else "서버 저장 공간 재기"
    if job.type == "data.check" and params.get("clean"):
        return "받아 둔 이미지 정리"
    if job.type == "module.run" and params.get("action") == "describe":
        return "오토라벨 서버 준비"
    if job.type in LABEL:
        return LABEL[job.type]
    if job.type in TYPE_KIND or job.type == "model.run":
        return KINDS[kind_of(job)]
    spec = BUILTIN_JOB_TYPES.get(job.type)  # a type nobody named yet: what it calls itself
    return spec.title if spec else job.type


def of_kind(kind: str) -> Any:
    """The condition for the jobs of one of ``KINDS``."""
    types = Job.type.in_([t for t, k in TYPE_KIND.items() if k == kind])
    if kind not in ACTION_KIND.values():
        return types
    action = Job.params["action"].as_string()
    if kind == "test":  # and whatever a model.run does that nobody named yet, as ``kind_of``
        others = [a for a, k in ACTION_KIND.items() if k != kind]
        return (Job.type == "model.run") & (action.is_(None) | action.not_in(others))
    return types | (Job.type == "model.run") & action.in_([a for a, k in ACTION_KIND.items() if k == kind])


def counts(db: Session) -> dict[tuple[str, str], int]:
    """How many jobs there are of each (kind, status): from an index, but for the actions of ``model.run``."""
    out: dict[tuple[str, str], int] = {}
    by_type = select(Job.type, Job.status, func.count()).where(Job.type != "model.run").group_by(Job.type, Job.status)
    action = Job.params["action"].as_string()
    by_action = select(action, Job.status, func.count()).where(Job.type == "model.run").group_by(action, Job.status)
    for names, unnamed, query in ((TYPE_KIND, "node", by_type), (ACTION_KIND, "test", by_action)):
        for name, status, n in db.execute(query):
            key = names.get(name or "", unnamed), status
            out[key] = out.get(key, 0) + n
    return out


# ---- what a job is about -------------------------------------------------------------------------


def _id(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _last(path: str) -> str:
    """A folder's own name, of a Linux or a Windows path."""
    cut = PureWindowsPath(path) if "\\" in path else PurePosixPath(path)
    return cut.name or path


def _rows(db: Session, model: type, ids: Iterable[str], *columns: Any) -> dict[str, Any]:
    wanted = {i for i in ids if i}
    return {row[0]: row for row in db.execute(select(model.id, *columns).where(model.id.in_(wanted)))} if wanted else {}


def _template(job: Job) -> str:
    """The name of the model kind a job is for (a trial's job carries the whole template)."""
    said = (job.params or {}).get("template")
    return _id(said.get("name")) if isinstance(said, dict) else _id(said)


class _Names:
    """The names behind the ids of some jobs, read together."""

    def __init__(self, db: Session, jobs: list[Job]) -> None:
        params = [job.params or {} for job in jobs]

        def ids(key: str) -> list[str]:
            return [_id(p.get(key)) for p in params]

        self.runs = _rows(
            db, Run, [_id(j.params.get("run_id")) for j in jobs if j.type == "train.run" and j.params],
            Run.name, Run.release_id, Run.project_id,
        )  # fmt: skip
        self.models = _rows(
            db, ModelVersion, ids("model_id"), ModelVersion.name, ModelVersion.version, ModelVersion.project_id
        )
        sets = [_id(p.get("set_id")) or _id((p.get("params") or {}).get("set_id")) for p in params]
        self.sets = _rows(db, LabelSet, sets, LabelSet.name)
        wanted = {*ids("release_id"), *(r.release_id for r in self.runs.values())} - {""}
        versions = (
            select(Release.id, Dataset.name, Release.version, Dataset.project_id)
            .join(Dataset, Dataset.id == Release.dataset_id)
            .where(Release.id.in_(wanted))
        )
        self.releases = {row[0]: row for row in db.execute(versions)} if wanted else {}
        self.environments = _rows(db, Environment, ids("environment_id"), Environment.name)
        wanted = {_template(j) for j in jobs if j.type in ("env.prepare", "env.remove", "template.check")} - {""}
        titles = select(Template.name, Template.title).where(Template.name.in_(wanted)).order_by(Template.created_at)
        self.templates = dict(db.execute(titles).all()) if wanted else {}
        module_runs = [_id(j.params.get("run_id")) for j in jobs if j.type == "module.run" and j.params]
        self.module_runs = _rows(db, ModuleRun, module_runs, ModuleRun.name, ModuleRun.project_id)
        self.nodes = {}
        if any(j.type in ("data.check", "node.clean", "system.info", "system.gpu") for j in jobs):
            self.nodes = dict(db.execute(select(Node.id, Node.name)).all())
        self.inputs = self._inputs(db, jobs)
        owners = [*self.runs.values(), *self.models.values(), *self.releases.values(), *self.module_runs.values()]
        projects = [*ids("project_id"), *(owner.project_id for owner in owners)]
        self.projects = _rows(db, Project, projects, Project.name)

    @staticmethod
    def _inputs(db: Session, jobs: list[Job]) -> dict[int, str]:
        """The file each ``model.draw`` draws on, where its job does not say (an upload's own name)."""
        wanted = {j.params["task_id"] for j in jobs if j.type == "model.draw" and (j.params or {}).get("task_id")}
        if not wanted:
            return {}
        asked = select(InferTask.id, InferTask.input).where(InferTask.id.in_(wanted))
        inputs = {i: spec or {} for i, spec in db.execute(asked)}
        uploads = _rows(db, InferUpload, [_id(s.get("id")) for s in inputs.values()], InferUpload.name)
        return {
            i: uploads[s["id"]].name if _id(s.get("id")) in uploads else _last(str(s.get("path") or ""))
            for i, s in inputs.items()
        }

    def release(self, release_id: Any) -> str:
        row = self.releases.get(_id(release_id))
        return f"{row.name} {row.version}" if row else "지워진 버전"

    def model(self, model_id: Any) -> str:
        row = self.models.get(_id(model_id))
        return f"{row.name} v{row.version}" if row else "지워진 모델"

    def template(self, job: Job) -> str:
        name = _template(job)
        return self.templates.get(name) or name


def _subject(job: Job, names: _Names) -> list[str]:
    """What the job is on, most telling first."""
    p = job.params or {}
    node = names.nodes.get(job.node_id or job.target_node_id or "", "")
    match job.type:
        case "train.run":
            run = names.runs.get(_id(p.get("run_id")))
            return [run.name if run else "지워진 학습", names.release(p.get("release_id"))]
        case "model.run":
            inner = p.get("params") or {}
            model = names.model(p.get("model_id"))
            match p.get("action"):
                case "eval":
                    return [model, names.release(p.get("release_id"))]
                case "autolabel":
                    named = names.sets.get(_id(inner.get("set_id")))
                    return [model, named.name if named else names.release(p.get("release_id"))]
                case "export":
                    return [model, str(inner.get("format") or "")]
            return [model]
        case "model.serve":
            module = p.get("module") or {}
            return [str(module.get("title") or module.get("name") or "")] if module else [names.model(p.get("model_id"))]
        case "model.draw":
            return [str((p.get("input") or {}).get("name") or names.inputs.get(p.get("task_id")) or "")]
        case "module.run":
            module = p.get("module") or {}
            run = names.module_runs.get(_id(p.get("run_id")))
            if p.get("action") == "describe":
                return [str(module.get("title") or module.get("name") or "")]
            return [str(run.name if run else p.get("name") or "")]
        case "data.import":
            return [f"{p.get('dataset') or ''} {p.get('version') or ''}".strip()]
        case "data.videos":
            return [_last(str(p.get("path") or ""))]
        case "data.export":
            what = FORMAT.get(str(p.get("format")), str(p.get("format") or ""))
            return [names.release(p.get("release_id")), what if p.get("images", True) else f"{what} 라벨만"]
        case "data.sync":
            only = names.sets.get(_id(p.get("set_id")))
            return [names.release(p.get("release_id")), only.name if only else ""]
        case "data.frames":
            return [f"폴더 {len(p.get('folders') or [])}개"]
        case "model.embed":
            return [names.release(p.get("release_id")), str(p.get("model") or "")]
        case "env.check":
            env = names.environments.get(_id(p.get("environment_id")))
            return [env.name if env else "지워진 환경"]
        case "env.prepare":
            return [f"{names.template(job)} {p.get('version') or ''}".strip()]
        case "env.remove":
            return [names.template(job)]
        case "env.push":
            return [str(p.get("image") or "")]
        case "template.check":
            return [f"{names.template(job)} {(p.get('template') or {}).get('version') or ''}".strip()]
        case "node.clean" if p.get("kind"):
            n = len(p.get("items") or [])
            return [STORED.get(str(p["kind"]), str(p["kind"])) + (f" {n}개" if n else ""), node]
        case "node.docker_move":
            return [str(p.get("target") or "")]
        case "debug.sleep":
            return [f"{p.get('seconds')}초"]
    return [node]


def _project(job: Job, names: _Names) -> str:
    p = job.params or {}
    if job.type == "train.run":
        owner = names.runs.get(_id(p.get("run_id")))
    elif job.type == "module.run":
        owner = names.module_runs.get(_id(p.get("run_id")))
    else:
        owner = names.models.get(_id(p.get("model_id"))) or names.releases.get(_id(p.get("release_id")))
    found = names.projects.get(owner.project_id if owner else _id(p.get("project_id")))
    return found.name if found else ""


def tell(db: Session, jobs: list[Job]) -> dict[str, dict[str, str]]:
    """For each job: ``kind`` (one of ``KINDS``), ``label`` (what it does), ``subject`` (what it is on) and the name
    of its ``project`` ("" for the Hub's own jobs)."""
    names = _Names(db, jobs)
    return {
        job.id: {
            "kind": kind_of(job),
            "label": label_of(job),
            "subject": " · ".join(part for part in _subject(job, names) if part),
            "project": _project(job, names),
        }
        for job in jobs
    }
