"""Model templates: a folder of training / evaluation / inference code plus one declaration file.

``badamoa.toml`` says what the code can do (entry points), what the user may
set (params, which become the form in the training dialog), which data format
it reads and which environment it needs. The built-in Ultralytics YOLO trainer
is a template like any other (``badamoa/templates/yolo``).

The code itself never imports BADAMOA: it gets a JSON config file and reports
through stdout lines starting with ``@@badamoa `` (see ``badamoa.templates``).
"""

from __future__ import annotations

import ast
import io
import re
import shlex
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from badamoa.core import tasks as task_names

MANIFEST = "badamoa.toml"
TASKS = ("detect", "segment", "classify", "pose")  # what the built-in templates train; a template may name any task
DATA_FORMATS = ("yolo", "yolo-seg", "imagefolder", "yolo-pose")  # coco and manifest come with the templates that need them
# Each built-in task's own format: what a template that trains several tasks reads for one it gives none for.
NATURAL_FORMAT = {"detect": "yolo", "segment": "yolo-seg", "classify": "imagefolder", "pose": "yolo-pose"}
# serve: the model stays loaded and answers image after image (추론 화면); without it predict runs once per image
ENTRYPOINTS = ("train", "eval", "predict", "export", "serve")
PARAM_TYPES = ("string", "integer", "number", "boolean", "object")
# Set by BADAMOA for every run; a template may not use these as param names.
RESERVED = {
    "classes", "unlabelled", "val_fraction", "gpus", "min_vram_mb", "model_name", "run_id", "release_id", "base_model",
    "resumed_from", "nodes", "data_after",
}  # fmt: skip
MAX_BUNDLE_BYTES = 64 * 1024**2
# What template code may rely on: the config's keys, the ``@@badamoa`` events, the SDK's calls. It goes up
# when one of them changes in a way old code would notice; runs and trials record it.
CONTRACT = 1
# ``.badamoa``: what ``badamoa template check --run`` writes beside the code (its report), never part of the bundle
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".idea", ".vscode", "runs", "wandb", ".badamoa"}
REPORT = ".badamoa/check-report.json"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
# registry/name:tag or …@sha256:…, as docker reads it (loosely: no spaces, no scheme)
IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:]*(@sha256:[0-9a-f]{64})?$")


def pinned_versions(installed: list[str], sources: dict[str, Any] | None = None) -> list[str]:
    """What a trial installed, as constraints another server can install with: ``name==version`` without a
    build label (``torch==2.5.1``, not ``+cu121``: the build follows each server's driver), leaving out
    packages that came from somewhere else than an index (their requirement names them by URL) and CUDA's
    own runtime wheels."""
    skip = {_normal(name) for name in (sources or {})}
    out = []
    for line in installed:
        name, _, version = str(line).partition("==")
        if not version or _normal(name) in skip or _normal(name).startswith("nvidia-"):
            continue
        out.append(f"{name}=={version.split('+')[0]}")
    return out


def _specifier(text: str) -> Any:
    """A version range as pip writes it; a bare version (``1.*``, ``1.2``) means that one (``==1.*``)."""
    from packaging.specifiers import SpecifierSet

    parts = [p.strip() for p in text.split(",")]
    return SpecifierSet(",".join(f"=={p}" if p[:1].isdigit() else p for p in parts))


def reads_weights(manifest: TemplateManifest, version: str) -> bool:
    """Whether this template version declares it works with models trained by ``version`` of it."""
    if not manifest.reads_weights_from:
        return False
    from packaging.specifiers import InvalidSpecifier
    from packaging.version import InvalidVersion, Version

    try:
        return _specifier(manifest.reads_weights_from).contains(Version(version), prereleases=True)
    except (InvalidSpecifier, InvalidVersion):
        return False


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


class TemplateError(ValueError):
    """The declaration or the bundle is not usable; the message is shown to whoever registers it."""


class TaskOverride(BaseModel):
    """What a setting is for one task of a template that trains several (``[params.model.by_task.segment]``)."""

    default: Any = None
    choices: list[Any] | None = None
    names: dict[str, str] | None = None
    label: str | None = None
    help: str | None = None


class ParamSpec(BaseModel):
    type: str = "string"
    default: Any = None
    label: str = ""
    help: str = ""
    choices: list[Any] = Field(default_factory=list)
    # what the screen calls a value: a choice (``{ auto = "자동" }``), a switch's two (``{ true = …, false = … }``: it is
    # then a list of both), a number that stands for something (``{ "0" = "자동" }``: shown in the empty box)
    names: dict[str, str] = Field(default_factory=dict)
    custom: bool = False  # with choices: also allow a value typed by hand
    minimum: float | None = None
    maximum: float | None = None
    advanced: bool = False  # folded under "세부 설정" in the dialog
    group: str = ""  # heading inside "세부 설정", e.g. "최적화"
    # The code does not use this setting while another one has one of these values:
    # ``unused_when = { optimizer = ["auto"] }`` (Ultralytics picks the learning rate itself then).
    unused_when: dict[str, list[Any]] = Field(default_factory=dict)
    # The setting is there only while another one has one of these values: settings that take each other's place,
    # ``only_when = { fit = ["square"] }``. The screen shows it then, and leaves it out otherwise.
    only_when: dict[str, list[Any]] = Field(default_factory=dict)
    # A template that trains several tasks: the tasks this setting is for (empty: all of them), and
    # what changes for one of them, e.g. the model list: ``by_task = { segment = { default = "yolo11n-seg.pt" } }``.
    tasks: list[str] = Field(default_factory=list)
    by_task: dict[str, TaskOverride] = Field(default_factory=dict)


class EnvironmentSpec(BaseModel):
    default: str = ""  # name of an environment registered on the Hub; empty = install automatically
    requirements: list[str] = Field(default_factory=list)
    python: str = "3.12"
    torch: bool = False  # pick the PyTorch build that matches the node's GPU driver
    # A Docker image that holds the environment (the code is mounted in). With no requirements the
    # template runs in it; with both, a virtual environment is the default and the image an option.
    image: str = ""


class ClassRange(BaseModel):
    min: int = 0  # 0: the task's own (2 for classification, 1 otherwise)
    max: int = 0  # 0: no limit


class DataSpec(BaseModel):
    """What data the code takes, checked against the chosen version before a run starts (``[data]``)."""

    classes: ClassRange = Field(default_factory=ClassRange)
    min_images: int = 1  # labelled images it needs at least
    keypoints: int = 0  # Kpt: points per object the model takes (0 = any number)

    def min_classes(self, task: str) -> int:
        return self.classes.min or (2 if task == "classify" else 1)


class CheckSpec(BaseModel):
    """How the trial run before a version is offered goes (``[check]``): short, on a CPU unless ``gpu``."""

    params: dict[str, Any] = Field(default_factory=dict)  # settings only the trial run uses, e.g. epochs = 1
    timeout_min: int = 15  # for the code's own runs; preparing the environment does not count
    gpu: bool = False  # code that cannot run on a CPU takes one GPU for the trial
    skip: list[str] = Field(default_factory=list)  # entry points not to try, e.g. ["export"]


# What each task's labels become in each format the node writes: "" as they are, a note when part of
# them is left out. A pair not here cannot be written, and a template declaring it is turned away.
_FITS = {
    ("detect", "yolo"): "",
    ("segment", "yolo-seg"): "",
    ("classify", "imagefolder"): "",
    ("pose", "yolo-pose"): "",
    ("segment", "yolo"): "윤곽은 버리고 박스만 넘깁니다",
    ("pose", "yolo"): "점은 버리고 박스만 넘깁니다",
    ("*", "yolo"): "박스 뒤의 값은 버리고 박스만 넘깁니다",  # a task a team named
}


def format_fit(task: str, data_format: str) -> str | None:
    """How a task's data fits a format: "" whole, a note on what is left out, None when it cannot be written."""
    key = (task if task in task_names.BUILTIN else "*", data_format)
    return _FITS.get(key)


def _formats_for(task: str) -> list[str]:
    kind = task if task in task_names.BUILTIN else "*"
    return [fmt for (t, fmt), note in _FITS.items() if t == kind]


class TemplateManifest(BaseModel):
    name: str
    title: str = ""
    version: str
    description: str = ""
    task: str = "detect"
    # Every task the code trains, for one template that does several (one library, one environment): the
    # task of each run is its dataset's, and the code reads it from its config (``task``). Empty: ``task``.
    tasks: list[str] = Field(default_factory=list)
    data_format: str = "yolo"
    # With ``tasks``: each task's data format; a task left out reads its own (``NATURAL_FORMAT``).
    data_formats: dict[str, str] = Field(default_factory=dict)
    # A kind merged into another: new runs use that one, while models trained with this one keep its code.
    replaced_by: str = ""
    license: str = ""
    hidden: bool = False  # not offered in the training dialog (test helpers)
    variant: str = ""  # the param that names the model variant, e.g. "model" → yolo11n
    # The train code can pick up where an interrupted run stopped (it reads ``resume_dir`` from its config).
    resume: bool = False
    # The predict code also labels a labeling set's images (``action = "autolabel"``): every image's
    # predictions in the dataset's label form through ``log_predictions``. Some tasks cannot, so it is declared.
    autolabel: bool = False
    # Earlier versions of this template whose models this version's code can work with (eval, export,
    # predict), e.g. ``"1.*"`` or ``">=1.0,<2"``: a model trained with one of them gets what this one adds.
    reads_weights_from: str = ""
    entrypoints: dict[str, str] = Field(default_factory=dict)
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    data: DataSpec = Field(default_factory=DataSpec)
    check: CheckSpec = Field(default_factory=CheckSpec)
    # What the checks found worth saying but not worth refusing (set by BADAMOA, not written by hand)
    notes: list[str] = Field(default_factory=list)

    def trains(self) -> list[str]:
        """The tasks the code trains."""
        return self.tasks or [self.task]

    def supports(self, task: str) -> bool:
        return any(task_names.same(t, task) for t in self.trains())

    def for_task(self, task: str) -> TemplateManifest:
        """The declaration as a run on data of ``task`` sees it: that task, its data format, the settings for it
        with their values for it. Unchanged for a template of one task or a task it does not train."""
        chosen = next((t for t in self.trains() if task_names.same(t, task)), None)
        if not self.tasks or chosen is None:
            return self
        out = self.model_copy(deep=True)
        out.task = chosen
        out.data_format = self.data_formats.get(chosen) or NATURAL_FORMAT.get(chosen, "yolo")
        params = {}
        for name, spec in self.params.items():
            if spec.tasks and not any(task_names.same(t, chosen) for t in spec.tasks):
                continue
            mine = spec.model_copy(deep=True)
            change = spec.by_task.get(chosen)
            if change is not None:
                for field, value in change.model_dump(exclude_none=True).items():
                    setattr(mine, field, value)
            mine.tasks, mine.by_task = [], {}
            params[name] = mine
        for mine in params.values():  # what goes by a setting this task does not have goes by nothing
            mine.unused_when = {k: v for k, v in mine.unused_when.items() if k in params}
            mine.only_when = {k: v for k, v in mine.only_when.items() if k in params}
        out.params = params
        return out


# ---- settings declared in the code itself (``badamoa_sdk.params(...)``) ---------------

_DECLARATIONS = {"choice": "string", "text": "string", "integer": "integer", "number": "number", "boolean": "boolean"}
_OPTIONS = {"label", "help", "group", "advanced", "names", "custom", "unused_when", "only_when"}


def entry_script(command: str) -> str:
    """The Python file a command starts, e.g. ``python train.py --config {config}`` → ``train.py``."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return ""
    return next((part for part in parts if part.endswith(".py")), "")


def _train_script(manifest_text: str) -> str:
    """The train script named in a declaration file, read leniently (full checks come later)."""
    try:
        command = tomllib.loads(manifest_text).get("entrypoints", {}).get("train", "")
    except tomllib.TOMLDecodeError:
        return ""
    return entry_script(command) if isinstance(command, str) else ""


def params_from_code(source: str, file_name: str = "train.py") -> dict[str, ParamSpec]:
    """Read the settings a script declares with ``params(name=integer(…), …)`` without running it.

    Only the syntax is looked at, so the values must be written out (numbers, strings,
    lists) — that is what makes it safe to do on the Hub, where the code never runs.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise TemplateError(f"{file_name}을 읽을 수 없습니다 ({e.lineno}행): {e.msg}") from e
    found: dict[str, ParamSpec] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", getattr(node.func, "id", "")) != "params":
            continue
        for keyword in node.keywords:
            call = keyword.value
            kind = getattr(getattr(call, "func", None), "attr", getattr(getattr(call, "func", None), "id", ""))
            if keyword.arg is None or not isinstance(call, ast.Call) or kind not in _DECLARATIONS:
                continue  # not a declaration of ours: some other function that happens to be called params
            where = f"{file_name} {call.lineno}행, 설정 {keyword.arg}"
            try:
                args = [ast.literal_eval(a) for a in call.args]
                options = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg}
            except (ValueError, SyntaxError):
                raise TemplateError(f"{where}: 선언에는 값을 직접 적어야 합니다 (변수나 계산식은 쓸 수 없습니다).") from None
            spec: dict[str, Any] = {"type": _DECLARATIONS[kind], **{k: v for k, v in options.items() if k in _OPTIONS}}
            if kind == "choice":
                choices = list(args[0] if args else options.get("options", []))
                if not choices:
                    raise TemplateError(f"{where}: choice에는 고를 값의 목록이 필요합니다.")
                spec["choices"] = choices
                spec["default"] = options.get("default", args[1] if len(args) > 1 else choices[0])
            else:
                spec["default"] = options.get("default", args[0] if args else ("" if kind == "text" else None))
                spec["minimum"], spec["maximum"] = options.get("min"), options.get("max")
            try:
                found[keyword.arg] = ParamSpec(**spec)
            except ValidationError:
                raise TemplateError(f"{where}: 선언의 값이 올바르지 않습니다.") from None
    return found


def parse_manifest(text: str, code: str | None = None) -> TemplateManifest:
    """``code`` is the source of the train script; settings it declares are added to those in the file."""
    try:
        manifest = TemplateManifest(**tomllib.loads(text))
    except tomllib.TOMLDecodeError as e:
        raise TemplateError(f"{MANIFEST}을 읽을 수 없습니다: {e}") from e
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:5])
        raise TemplateError(f"{MANIFEST}의 형식이 맞지 않습니다 — {problems}") from e
    if code:
        declared = params_from_code(code, entry_script(manifest.entrypoints.get("train", "")) or "train.py")
        # Code order first; what the file says about the same setting wins.
        manifest.params = {**declared, **manifest.params}
    for name, spec in manifest.params.items():
        for which in ("unused_when", "only_when"):
            for other in getattr(spec, which):
                if other not in manifest.params:
                    raise TemplateError(f"params.{name}.{which}: {other}라는 설정이 없습니다.")
    if not _NAME_RE.match(manifest.name):
        raise TemplateError("name은 영문 소문자·숫자·`-`·`_`·`.`로 2~63자여야 합니다 (예: inhouse-rtdetr).")
    if not manifest.version.strip():
        raise TemplateError("version을 적어 주세요 (예: 1.0.0).")
    _check_tasks(manifest)
    manifest.notes = []
    for task in manifest.trains():
        fmt = manifest.data_formats.get(task, manifest.data_format)
        fit = format_fit(task, fmt)
        shown = task_names.short(task)
        if fit is None:
            usable = _formats_for(task)
            hint = f" {', '.join(usable)}을(를) 쓰세요." if usable else " 이 태스크를 풀 수 있는 형식이 아직 없습니다."
            raise TemplateError(f"{shown} 데이터는 data_format {fmt}으로 풀 수 없습니다.{hint}")
        if fit:
            manifest.notes.append(f"{shown} 데이터를 {fmt}로 풀면 {fit}.")
    data = manifest.data
    if data.classes.min < 0 or data.classes.max < 0 or data.min_images < 1 or data.keypoints < 0:
        raise TemplateError("[data]의 값은 0 이상이어야 합니다 (min_images는 1 이상).")
    if data.classes.max and data.classes.max < max(data.min_classes(t) for t in manifest.trains()):
        raise TemplateError("[data] classes의 max가 min보다 작습니다.")
    _check_requirements(manifest.environment.requirements)
    manifest.environment.image = manifest.environment.image.strip()
    if manifest.environment.image and not IMAGE_RE.match(manifest.environment.image):
        raise TemplateError(f"environment.image '{manifest.environment.image}'은 Docker 이미지 이름이 아닙니다.")
    unknown = set(manifest.entrypoints) - set(ENTRYPOINTS)
    if unknown:
        raise TemplateError(f"알 수 없는 진입점: {', '.join(sorted(unknown))}. {', '.join(ENTRYPOINTS)}만 쓸 수 있습니다.")
    manifest.reads_weights_from = manifest.reads_weights_from.strip()
    if manifest.reads_weights_from:
        from packaging.specifiers import InvalidSpecifier

        try:
            _specifier(manifest.reads_weights_from)
        except InvalidSpecifier:
            raise TemplateError(
                f"reads_weights_from '{manifest.reads_weights_from}'은 버전 범위가 아닙니다 (예: \"1.*\", \">=1.0,<2\")."
            ) from None
    if manifest.autolabel and "predict" not in manifest.entrypoints:
        raise TemplateError("autolabel = true에는 predict 진입점이 필요합니다 (오토라벨은 predict 코드로 돕니다).")
    if not manifest.entrypoints.get("train", "").strip():
        raise TemplateError("[entrypoints]에 train 명령이 필요합니다 (예: train = \"python train.py --config {config}\").")
    for kind, command in manifest.entrypoints.items():
        if "{config}" not in command:
            raise TemplateError(f"{kind} 명령에 설정 파일이 들어갈 자리 {{config}}가 없습니다.")
    for name, spec in manifest.params.items():
        if name in RESERVED:
            raise TemplateError(f"설정 이름 {name}은 MOA가 쓰는 이름이라 사용할 수 없습니다.")
        if spec.type not in PARAM_TYPES:
            raise TemplateError(f"설정 {name}의 type은 {', '.join(PARAM_TYPES)} 중 하나여야 합니다.")
        for one in (spec, *spec.by_task.values()):
            known = {str(c) for c in (one.choices or spec.choices)}
            if spec.type == "boolean":
                known = {"true", "false"}
            elif spec.type in ("integer", "number") and not known:
                known = {k for k in one.names or {} if k.lstrip("-").replace(".", "", 1).isdigit()}
            if strange := set(one.names or {}) - known:
                said = ", ".join(sorted(strange))
                raise TemplateError(f"설정 {name}: names에 이 설정의 값이 아닌 것이 있습니다: {said}")
        _check_param_tasks(manifest, name, spec)
    for task in manifest.trains():  # each task's defaults, with what changes for it
        for name, spec in manifest.for_task(task).params.items():
            try:
                if spec.default is not None:
                    _coerce(name, spec, spec.default)
            except TemplateError as e:
                where = f" ({task_names.short(task)})" if manifest.tasks else ""
                raise TemplateError(f"기본값이 맞지 않습니다{where} — {e}") from e
        if manifest.variant and manifest.variant not in manifest.for_task(task).params:
            raise TemplateError(f"variant가 가리키는 설정 {manifest.variant}이 [params]에 없습니다.")
    for spec in manifest.params.values():
        if spec.default is not None and not spec.by_task and not spec.tasks:
            spec.default = _coerce("", spec, spec.default)
    if manifest.variant and manifest.variant not in manifest.params:
        raise TemplateError(f"variant가 가리키는 설정 {manifest.variant}이 [params]에 없습니다.")
    for task in manifest.trains():
        _check_check(manifest.for_task(task))
    manifest.replaced_by = manifest.replaced_by.strip()
    manifest.title = manifest.title or manifest.name
    return manifest


def _check_tasks(manifest: TemplateManifest) -> None:
    """``task`` and ``tasks`` as stored: built-in ids or named tasks, each once; with ``tasks``, every task's data
    format filled in (``data_formats``), ``task`` the first of them unless it names another, ``data_format`` its."""
    try:  # detect · segment · pose · classify (Det, Seg, Kpt, Cls), or a task a team names, such as ocr
        manifest.task = task_names.normalize(manifest.task) or "detect"
        tasks = [task_names.normalize(t) for t in manifest.tasks]
    except ValueError as e:
        raise TemplateError(f"task: {e}") from e
    if any(not t for t in tasks) or len({t.lower() for t in tasks}) != len(tasks):
        raise TemplateError("tasks에는 태스크를 하나씩, 겹치지 않게 적어 주세요 (예: [\"detect\", \"segment\"]).")
    for fmt in [manifest.data_format, *manifest.data_formats.values()]:
        if fmt not in DATA_FORMATS:
            raise TemplateError(f"data_format은 지금 {', '.join(DATA_FORMATS)}만 지원합니다.")
    if not tasks:
        if manifest.data_formats:
            raise TemplateError("data_formats는 tasks와 함께 씁니다. 태스크가 하나면 data_format을 쓰세요.")
        return
    named = "task" in manifest.model_fields_set
    if named and not any(task_names.same(t, manifest.task) for t in tasks):
        raise TemplateError(f"task {manifest.task}이(가) tasks에 없습니다.")
    manifest.tasks = tasks
    manifest.task = next(t for t in tasks if task_names.same(t, manifest.task)) if named else tasks[0]
    def plain(task: str) -> str:
        try:
            return task_names.normalize(task) or task
        except ValueError:
            return task

    given_formats = {plain(t): f for t, f in manifest.data_formats.items()}
    formats = {}
    for task in tasks:
        given = next((f for t, f in given_formats.items() if task_names.same(t, task)), "")
        if not given and task == manifest.task and "data_format" in manifest.model_fields_set:
            given = manifest.data_format
        formats[task] = given or NATURAL_FORMAT.get(task, "yolo")
    unknown = [t for t in given_formats if not any(task_names.same(t, task) for task in tasks)]
    if unknown:
        raise TemplateError(f"data_formats의 {', '.join(unknown)}은(는) tasks에 없습니다.")
    manifest.data_formats, manifest.data_format = formats, formats[manifest.task]


def _check_param_tasks(manifest: TemplateManifest, name: str, spec: ParamSpec) -> None:
    """A setting's ``tasks`` and ``by_task`` name tasks the template trains (stored as ``tasks`` writes them)."""
    if not (spec.tasks or spec.by_task):
        return
    if not manifest.tasks:
        raise TemplateError(f"설정 {name}: tasks · by_task는 tasks로 여러 태스크를 학습하는 모델 종류에서 씁니다.")

    def known(task: str) -> str:
        try:
            plain = task_names.normalize(task) or task
        except ValueError:
            plain = task
        found = next((t for t in manifest.tasks if task_names.same(t, plain)), None)
        if found is None:
            raise TemplateError(f"설정 {name}: 태스크 {task}은(는) tasks에 없습니다.")
        return found

    spec.tasks = [known(t) for t in spec.tasks]
    spec.by_task = {known(t): change for t, change in spec.by_task.items()}


def _check_check(manifest: TemplateManifest) -> None:
    check = manifest.check
    if not 1 <= check.timeout_min <= 180:
        raise TemplateError("[check] timeout_min은 1~180분이어야 합니다.")
    for entry in check.skip:
        if entry == "train":
            raise TemplateError("[check] skip에 train은 넣을 수 없습니다. 시험 실행은 학습부터 합니다.")
        if entry not in manifest.entrypoints:
            raise TemplateError(f"[check] skip의 {entry}은(는) [entrypoints]에 없는 진입점입니다.")
    try:
        check_params(manifest)
    except TemplateError as e:
        raise TemplateError(f"[check] params — {e}") from e


def check_params(manifest: TemplateManifest) -> dict[str, Any]:
    """The settings of a trial run: the defaults, one epoch where there is such a setting, and ``[check] params``."""
    short = {"epochs": 1} if "epochs" in manifest.params else {}
    given = manifest.check.params
    if manifest.tasks:  # one task's view of a template of several: what the trial sets for the others is not here
        given = {k: v for k, v in given.items() if k in manifest.params}
    return resolve_params(manifest, {**short, **given})


def _check_requirements(requirements: list[str]) -> None:
    """Each line is a package as pip and uv write them (``torch>=2.3``, ``mylib @ git+https://…``).

    Paths and options (``./libs/mylib``, ``--extra-index-url …``) are left to the installer.
    """
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:  # not installed with this BADAMOA (a node without it): the installer will say
        return
    for line in requirements:
        text = line.strip()
        if not text or text.startswith(("-", ".", "/", "\\")) or "://" in text.split("@")[0]:
            continue
        try:
            Requirement(text)
        except InvalidRequirement as e:
            raise TemplateError(f"environment.requirements의 '{text}'이 패키지 표기에 맞지 않습니다: {e}") from None


def check_code(manifest: TemplateManifest, names: list[str], read: Callable[[str], bytes]) -> None:
    """The scripts the entry points start are in the template, and every Python file in it parses.

    Only read, never run: the same check on the Hub (where code never runs) and by ``template check``.
    """
    present = {PurePosixPath(n).as_posix() for n in names}
    for kind, command in manifest.entrypoints.items():
        script = entry_script(command)
        if script and PurePosixPath(script.replace("\\", "/")).as_posix() not in present:
            raise TemplateError(f"{kind} 명령이 실행하는 {script}이(가) 템플릿에 없습니다.")
    for name in sorted(present):
        if not name.endswith(".py"):
            continue
        try:
            ast.parse(read(name), filename=name)
        except SyntaxError as e:
            raise TemplateError(f"{name} {e.lineno}행을 읽을 수 없습니다: {e.msg}") from None
        except ValueError as e:  # e.g. a null byte in the file
            raise TemplateError(f"{name}을 읽을 수 없습니다: {e}") from None


def _files_of(folder: Path) -> list[str]:
    """The template's files as a bundle holds them: no caches, environments or version-control data."""
    names = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and not any(part in SKIP_DIRS for part in relative.parts) and path.suffix != ".pyc":
            names.append(relative.as_posix())
    return names


def load_manifest(folder: Path) -> TemplateManifest:
    path = folder / MANIFEST
    if not path.is_file():
        raise TemplateError(f"{folder}에 {MANIFEST}이 없습니다. `badamoa template init`으로 뼈대를 만들 수 있습니다.")
    text = path.read_text(encoding="utf-8")
    script = folder / _train_script(text)
    manifest = parse_manifest(text, script.read_text(encoding="utf-8") if script.is_file() else None)
    check_code(manifest, _files_of(folder), lambda name: (folder / name).read_bytes())
    return manifest


def _coerce(name: str, spec: ParamSpec, value: Any) -> Any:
    try:
        if spec.type == "integer":
            if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
                raise ValueError
            value = int(value)
        elif spec.type == "number":
            if isinstance(value, bool):
                raise ValueError
            value = float(value)
        elif spec.type == "boolean":
            if not isinstance(value, bool):
                raise ValueError
        elif spec.type == "string":
            if isinstance(value, dict | list):
                raise ValueError
            value = str(value)
        elif spec.type == "object" and not isinstance(value, dict):
            raise ValueError
    except (TypeError, ValueError):
        raise TemplateError(f"{spec.label or name}: {spec.type} 값이어야 합니다.") from None
    if spec.type in ("integer", "number"):
        if spec.minimum is not None and value < spec.minimum:
            raise TemplateError(f"{spec.label or name}: {spec.minimum:g} 이상이어야 합니다.")
        if spec.maximum is not None and value > spec.maximum:
            raise TemplateError(f"{spec.label or name}: {spec.maximum:g} 이하여야 합니다.")
    if spec.choices and not spec.custom and value not in spec.choices:
        raise TemplateError(f"{spec.label or name}: {', '.join(str(c) for c in spec.choices)} 중 하나여야 합니다.")
    return value


def resolve_params(manifest: TemplateManifest, given: dict[str, Any]) -> dict[str, Any]:
    """Check user-supplied settings against the declaration and fill in defaults."""
    unknown = set(given) - set(manifest.params)
    if unknown:
        raise TemplateError(f"{manifest.title}에 없는 설정입니다: {', '.join(sorted(unknown))}")
    out: dict[str, Any] = {}
    for name, spec in manifest.params.items():
        value = given.get(name, spec.default)
        if value is None or value == "" and spec.type != "string":
            if spec.default is None:
                continue
            value = spec.default
        out[name] = _coerce(name, spec, value)
    return out


# ---- bundles (a template folder as one zip) ----------------------------------------


def bundle(folder: Path) -> bytes:
    """Zip a template folder, leaving out caches, virtual environments and version-control data."""
    load_manifest(folder)
    buffer = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(folder)
            if not path.is_file() or any(part in SKIP_DIRS for part in relative.parts) or path.suffix == ".pyc":
                continue
            total += path.stat().st_size
            if total > MAX_BUNDLE_BYTES:
                limit = MAX_BUNDLE_BYTES // 1024**2
                raise TemplateError(f"템플릿이 {limit} MB를 넘습니다. 가중치나 데이터는 템플릿에 넣지 마세요.")
            # A fixed timestamp keeps the bundle's hash the same for the same content.
            info = zipfile.ZipInfo(relative.as_posix(), date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def read_bundle(data: bytes) -> TemplateManifest:
    """The declaration inside a bundle; also rejects archives that are not safe to unpack."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            if sum(i.file_size for i in archive.infolist()) > MAX_BUNDLE_BYTES:
                raise TemplateError(f"템플릿을 풀면 {MAX_BUNDLE_BYTES // 1024**2} MB를 넘습니다.")
            for name in names:
                if name.startswith(("/", "\\")) or ".." in Path(name).parts or ":" in name:
                    raise TemplateError(f"압축 파일에 허용되지 않는 경로가 있습니다: {name}")
            if MANIFEST not in names:
                raise TemplateError(f"압축 파일의 맨 위에 {MANIFEST}이 없습니다. 템플릿 폴더의 내용을 그대로 압축하세요.")
            text = archive.read(MANIFEST).decode("utf-8")
            script = _train_script(text)
            manifest = parse_manifest(text, archive.read(script).decode("utf-8") if script in names else None)
            check_code(manifest, [n for n in names if not n.endswith("/")], archive.read)
            return manifest
    except zipfile.BadZipFile as e:
        raise TemplateError("zip 파일이 아닙니다.") from e
    except UnicodeDecodeError as e:
        raise TemplateError(f"{MANIFEST}은 UTF-8이어야 합니다.") from e


def unpack(data: bytes, target: Path) -> None:
    read_bundle(data)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(target)
