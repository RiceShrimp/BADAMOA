"""Built-in job types shared by Hub (validation, UI, MCP) and Node (execution).

Training runs the code of a model template in that template's environment
(``badamoa.core.templates``); the other types need nothing beyond the base install.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class JobTypeSpec(BaseModel):
    type: str
    title: str
    description: str
    params_schema: dict[str, Any] = Field(default_factory=dict)
    gpus: int = 0  # GPUs the job needs by default
    hidden: bool = False  # started from its own screen, not the generic job dialog


_TRAIN_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "run_id": {"type": "string"},
        "release_id": {"type": "string"},
        # Snapshots taken when the run was created, so the node needs nothing else to start:
        "template": {"type": "object"},  # id, name, version, builtin, sha256, entrypoint, data_format
        "environment": {"type": "object"},  # kind=auto: requirements, python, torch · kind=python: path
        "params": {"type": "object", "default": {}},  # the template's own settings
        # Class ids of the release's label space to train on; empty means all of them.
        "classes": {"type": "array", "default": []},
        # Images nobody labelled: leave them out, or feed them as background (the YOLO convention).
        "unlabelled": {"type": "string", "default": "exclude"},
        # Used only when the release has no val split: this share of train is held out.
        "val_fraction": {"type": "number", "minimum": 0, "maximum": 0.9, "default": 0.2},
        # Start from a registered model's weights: {"blob", "file_name"}.
        "init_weights": {"type": "object"},
        # Pick up an interrupted run: {"job_id", "blob", "file_name", "epoch"} of its last checkpoint.
        "resume": {"type": "object"},
    },
}

BUILTIN_JOB_TYPES: dict[str, JobTypeSpec] = {
    spec.type: spec
    for spec in [
        JobTypeSpec(
            type="data.sync",
            title="이미지 받기",
            description=(
                "학습 · 평가 · 오토라벨할 서버가 버전의 이미지(오토라벨은 그 묶음의 아직 안 한 이미지만)를 그 이미지가 있는 "
                "서버에서 직접 받아 둡니다(Hub를 거치지 않음)."
            ),
            hidden=True,
            # set_id: only a labeling set's images not labelled yet (a 오토라벨's)
            params_schema={"type": "object", "properties": {"release_id": {"type": "string"}, "set_id": {"type": "string"}}},
        ),
        JobTypeSpec(
            type="data.check",
            title="받아 둔 이미지 확인",
            description=(
                "다른 서버에서 받아 둔 이미지가 Hub의 기록과 맞는지 보고, clean이면 남길 버전이 쓰지 않는 사본을 지웁니다."
            ),
            hidden=True,
            params_schema={"type": "object", "properties": {"clean": {"type": "boolean", "default": False}}},
        ),
        JobTypeSpec(
            type="data.videos",
            title="영상 살펴보기",
            description="폴더의 영상이 몇 개이고 얼마나 긴지 재서, 가져오면 이미지가 몇 장쯤 나올지 알려 줍니다.",
            hidden=True,
            params_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        JobTypeSpec(
            type="data.frames",
            title="영상에서 뽑은 이미지 정리",
            description="영상에서 뽑은 이미지 가운데 어느 데이터셋도 쓰지 않는 것을 서버에서 지웁니다.",
            hidden=True,
            params_schema={"type": "object", "properties": {"folders": {"type": "array", "default": []}}},
        ),
        JobTypeSpec(
            type="system.info",
            title="시스템 정보",
            description="서버의 OS, CPU, 메모리, 디스크, GPU, 드라이버 정보를 수집합니다.",
            params_schema={"type": "object", "properties": {}},
        ),
        JobTypeSpec(
            type="system.gpu",
            title="GPU 점검",
            description="배정받은 GPU에서 nvidia-smi를 실행합니다. GPU 단위 배정 확인용.",
            params_schema={"type": "object", "properties": {}},
            gpus=1,
        ),
        JobTypeSpec(
            type="data.import",
            title="데이터셋 가져오기",
            description="서버에 있는 YOLO/COCO 형식 데이터셋을 복사 없이 등록합니다. 영상 폴더는 이미지를 뽑아 등록합니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "dataset": {"type": "string"},
                    "version": {"type": "string"},
                    "path": {"type": "string"},
                    "format": {"type": "string", "default": "auto"},
                    "label_space": {"type": "string", "default": ""},
                    "note": {"type": "string", "default": ""},
                    "base_release_id": {"type": "string", "default": ""},
                    "task": {"type": "string", "default": ""},
                    # an image without a label file: auto | background | unlabelled (not labelled yet)
                    "unlabelled": {"type": "string", "default": "auto"},
                    "classes": {"type": "array", "default": []},  # class names for a folder that names none
                    # going on with a paused import: its version (the files it holds are not read again)
                    "resume": {"type": "string", "default": ""},
                    # read every file, even those the project holds unchanged (same path, size and modification time)
                    "full_read": {"type": "boolean", "default": False},
                    # leave the folder's list of cameras, sites … alone (one that cannot be read stops the import)
                    "skip_info": {"type": "boolean", "default": False},
                    # a folder of videos: every, skip_same, max_frames, start, end (``badamoa.video.DEFAULTS``)
                    "video": {"type": "object"},
                },
            },
        ),
        JobTypeSpec(
            type="data.export",
            title="데이터셋 버전 내보내기",
            description="데이터셋 버전을 YOLO · COCO · 클래스별 폴더 형식의 zip으로 묶어 Hub에 올립니다 (내려받기용).",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "release_id": {"type": "string"},
                    "format": {"type": "string", "default": "yolo"},  # yolo | coco | imagefolder
                    "images": {"type": "boolean", "default": True},  # False: the labels only
                    "paint": {"type": "boolean", "default": True},  # places to hide painted grey (else hidden.json)
                    "task": {"type": "string", "default": "detect"},
                },
            },
        ),
        JobTypeSpec(
            type="train.run",
            title="학습",
            description="데이터셋 버전을 학습 형식으로 풀고 템플릿의 학습 코드를 실행해 지표와 모델을 Hub에 기록합니다.",
            hidden=True,
            gpus=1,
            params_schema=_TRAIN_PARAMS,
        ),
        JobTypeSpec(
            type="model.embed",
            title="이미지 임베딩",
            description=(
                "이미지 탐색에 쓸 이미지마다의 임베딩을 서버에서 만들어 Hub에 둡니다. 이미 만든 이미지(같은 내용)는 "
                "건너뜁니다."
            ),
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "release_id": {"type": "string"},
                    "model": {"type": "string"},  # embeddings.MODELS
                    "spec": {"type": "object"},  # the model's script, checkpoint, dimension
                    "environment": {"type": "object"},
                    "run_id": {"type": "string"},  # the training it goes with
                    "images": {"type": "integer"},  # the images it had to make when it started (its record)
                    "data_after": {"type": "string"},  # keep | delete: the copy its server received, once it is over
                },
            },
        ),
        JobTypeSpec(
            type="model.run",
            title="모델 작업",
            description="등록된 모델을 평가하거나, 다른 형식으로 내보내거나, 올린 이미지에 돌려 봅니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "data_after": {"type": "string"},  # keep | delete: the copy its server received, once over
                    "op_id": {"type": "string"},
                    "model_id": {"type": "string"},
                    "action": {"type": "string"},  # eval | export | predict
                    "template": {"type": "object"},
                    "environment": {"type": "object"},
                    "params": {"type": "object", "default": {}},
                    "train_params": {"type": "object", "default": {}},
                    "classes": {"type": "array", "default": []},
                    "weights": {"type": "object"},
                    "release_id": {"type": "string"},
                    "split": {"type": "string"},
                    "splits": {"type": "array"},  # an evaluation of several, one after the other
                    "class_ids": {"type": "array"},
                },
            },
        ),
        JobTypeSpec(
            type="model.serve",
            title="추론 (켜 둔 모델)",
            description="고른 모델을 서버에서 불러와 켜 두고, 추론 화면에서 넣는 이미지와 영상에 바로 답합니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "mode": {"type": "string"},  # serve · predict (one start per input) · module
                    "labels": {"type": "boolean"},  # predict: ask for labels (outlines, keypoints) as 오토라벨 does
                    "model_id": {"type": "string"},
                    "template": {"type": "object"},
                    "module": {"type": "object"},
                    "environment": {"type": "object"},
                    "train_params": {"type": "object", "default": {}},
                    "classes": {"type": "array", "default": []},
                    "weights": {"type": "object"},
                },
            },
        ),
        JobTypeSpec(
            type="model.draw",
            title="결과를 그린 영상",
            description="추론 화면에서 본 영상에 찾은 것을 그려 내려받을 파일로 만듭니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "input": {"type": "object"},  # the video: where it may lie on the node, its size
                    "classes": {"type": "array", "default": []},
                    "task": {"type": "string", "default": "detect"},
                    "conf": {"type": "number", "default": 0.25},
                    "off": {"type": "array", "default": []},  # class names not drawn
                    "tag": {"type": "string", "default": "both"},  # both | name | none
                    "fill": {"type": "boolean", "default": True},
                    "colours": {"type": "array", "default": []},
                    "format": {"type": "string", "default": "webm"},  # webm | mp4
                },
            },
        ),
        JobTypeSpec(
            type="module.run",
            title="설치한 모델로 오토라벨",
            description="설치한 모듈을 서버에서 돌립니다: 할 수 있는 것을 묻거나(describe), 버전의 이미지에 돌립니다(run).",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "action": {"type": "string"},  # describe | run
                    "module": {"type": "object"},  # name, title, version, sha256, entrypoint
                    "environment": {"type": "object"},
                    "run_id": {"type": "string"},
                    "release_id": {"type": "string"},
                    "request": {"type": "object"},  # models, labels, compare, settings
                    "gpus": {"type": "integer", "default": 0},  # how many were reserved for it (0: it sees none)
                },
            },
        ),
        JobTypeSpec(
            type="env.check",
            title="환경 확인",
            description="서버에 있는 Python 환경이 실행되는지, 어떤 라이브러리가 들어 있는지 확인합니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "environment_id": {"type": "string"},
                    "python": {"type": "string"},  # a server's Python
                    "kind": {"type": "string", "default": "python"},  # docker: run Python in ``image``
                    "image": {"type": "string", "default": ""},
                },
            },
        ),
        JobTypeSpec(
            type="env.prepare",
            title="환경 미리 준비",
            description="모델 종류의 학습 환경을 첫 학습 전에 미리 설치합니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "template": {"type": "string"},
                    "version": {"type": "string"},
                    "environment": {"type": "object"},  # kind=auto: requirements, python, torch · docker: image
                },
            },
        ),
        JobTypeSpec(
            type="env.remove",
            title="설치한 환경 지우기",
            description="모델 종류의 학습 환경(가상환경, 또는 MOA가 받은 Docker 이미지)을 서버에서 지웁니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {"template": {"type": "string"}, "environment": {"type": "object"}},
            },
        ),
        JobTypeSpec(
            type="template.check",
            title="모델 종류 시험 실행",
            description="새로 올린 모델 종류를 작은 합성 데이터로 짧게 학습 · 추론 · 평가 · 내보내기 해 봅니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "template_id": {"type": "string"},
                    "template": {"type": "object"},  # name, version, sha256, builtin, task, data_format, entrypoints
                    "environment": {"type": "object"},
                    "params": {"type": "object"},  # the trial run's settings
                    "check": {"type": "object"},  # timeout_min, gpu, skip
                    "data": {"type": "object"},  # classes min/max, min_images
                },
            },
        ),
        JobTypeSpec(
            type="node.clean",
            title="서버 정리",
            description="MOA가 서버에 둔 것(가상환경, Docker 이미지, 가중치 · 코드 캐시, 작업 폴더)을 지웁니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {"kind": {"type": "string"}, "items": {"type": "array", "items": {"type": "string"}}},
            },
        ),
        JobTypeSpec(
            type="env.push",
            title="Docker 이미지 올리기",
            description="모델 종류나 환경이 쓰는 Docker 이미지를 Hub의 PC에서 레지스트리로 올립니다.",
            hidden=True,
            params_schema={"type": "object", "properties": {"image": {"type": "string"}, "via": {"type": "string"}}},
        ),
        JobTypeSpec(
            type="node.docker_move",
            title="Docker 이미지 옮기기",
            description="서버의 Docker 이미지를 다른 디스크로 옮깁니다. 옮기는 동안 그 서버의 Docker가 멈춥니다.",
            hidden=True,
            params_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "remove_old": {"type": "boolean", "default": True},
                    "stop_containers": {"type": "boolean", "default": False},
                },
            },
        ),
        JobTypeSpec(
            type="debug.sleep",
            title="테스트 대기",
            description="지정한 초 동안 1초마다 로그를 출력합니다. 로그 스트리밍·취소 테스트용.",
            params_schema={
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 10},
                    "message": {"type": "string", "default": "tick"},
                    "fail": {"type": "boolean", "default": False},
                },
            },
        ),
    ]
}


def validate_params(job_type: str, params: dict[str, Any]) -> dict[str, Any]:
    """Light validation against the declared schema (types + bounds + defaults)."""
    spec = BUILTIN_JOB_TYPES.get(job_type)
    if spec is None:
        raise ValueError(f"unknown job type: {job_type}")
    props: dict[str, Any] = spec.params_schema.get("properties", {})
    out: dict[str, Any] = {}
    for name, schema in props.items():
        value = params.get(name, schema.get("default"))
        if value is None:
            continue
        kind = schema.get("type")
        if kind in ("integer", "number"):
            try:
                value = int(value) if kind == "integer" else float(value)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{name} must be a number") from e
            if "minimum" in schema and value < schema["minimum"]:
                raise ValueError(f"{name} must be >= {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                raise ValueError(f"{name} must be <= {schema['maximum']}")
        elif kind == "string":
            value = str(value)
        elif kind == "boolean":
            value = bool(value)
        elif kind == "array" and not isinstance(value, list):
            raise ValueError(f"{name} must be a list")
        elif kind == "object" and not isinstance(value, dict):
            raise ValueError(f"{name} must be an object")
        out[name] = value
    unknown = set(params) - set(props)
    if unknown:
        raise ValueError(f"unknown params for {job_type}: {sorted(unknown)}")
    return out
