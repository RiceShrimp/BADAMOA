"""The activity feed of the home screen: what the audit log holds, as sentences with what each was done to.

``SENTENCES`` has one for every action the Hub records (``services.audit``); a test reads the code and fails when an
action has none. An entry keeps ids and now and then a name; the names are looked up together for the lines shown."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import job_names
from .catalog_models import Dataset, LabelSet, Project, Release
from .db import iso
from .infer_models import InferSession
from .models import AuditLog, Job, Node, User
from .module_models import Module, ModuleRun
from .train_models import ModelVersion, Run

# action: (what was done, what to). The second is where the object's name is: "name" (kept with the entry, with its
# version), a kind of thing the entry's target is ("release", "job", "node" …: its name now), a detail's key, or "".
SENTENCES: dict[str, tuple[str, str]] = {
    "setup.admin_created": ("관리자 계정을 만들었습니다", ""),
    "user.create": ("사용자를 추가했습니다", "username"),
    "user.update": ("사용자 계정을 바꿨습니다", "username"),
    "user.delete": ("사용자 계정을 지웠습니다", "username"),
    "user.password": ("비밀번호를 바꿨습니다", ""),
    "token.create": ("에이전트 토큰을 발급했습니다", "name"),
    "gpu.busy": ("GPU 배정 기준을 바꿨습니다", ""),
    "hub.address": ("서버가 접속할 Hub 주소를 바꿨습니다", "url"),
    "hub.autostart": ("PC를 켤 때 Hub가 함께 켜지는 설정을 바꿨습니다", ""),
    "hub.export": ("Hub를 옮길 파일로 내보냈습니다", ""),
    "hub.export.cancel": ("Hub 내보내기를 취소했습니다", ""),
    "hub.hand_over": ("이 Hub를 새 PC로 옮겼습니다", "url"),
    "docker.registry": ("Docker 레지스트리 설정을 바꿨습니다", "address"),
    "docker.push": ("Docker 이미지를 레지스트리에 올렸습니다", "image"),
    "vectors.move": ("이미지 탐색의 임베딩을 둘 곳을 바꿨습니다", "to"),
    "node.join_token": ("서버 추가 명령을 만들었습니다", "name"),
    "node.register": ("서버가 등록되었습니다", "name"),
    "node.update": ("서버 설정을 바꿨습니다", "node"),
    "node.delete": ("서버를 제거했습니다", "name"),
    "node.clean": ("서버에 저장한 것을 정리했습니다", "node"),
    "node.measure": ("서버의 저장 공간을 다시 쟀습니다", "node"),
    "node.docker_move": ("서버의 Docker 이미지를 다른 디스크로 옮겼습니다", "node"),
    "copy.remove": ("서버가 받아 둔 이미지를 지웠습니다", "release"),
    "frames.remove": ("영상에서 뽑은 이미지를 정리했습니다", ""),
    "job.create": ("작업을 실행했습니다", "job"),
    "job.cancel": ("작업을 취소했습니다", "job"),
    "job.back": ("끊겼던 작업이 다시 이어졌습니다", "job"),
    "project.create": ("프로젝트를 만들었습니다", "name"),
    "project.update": ("프로젝트를 바꿨습니다", "project"),
    "project.settings": ("프로젝트 설정을 바꿨습니다", "project"),
    "project.delete": ("프로젝트를 휴지통으로 옮겼습니다", "name"),
    "project.restore": ("프로젝트를 되살렸습니다", "name"),
    "folder.create": ("폴더를 만들었습니다", "name"),
    "folder.rename": ("폴더 이름을 바꿨습니다", "renamed"),
    "folder.delete": ("폴더를 지웠습니다", "name"),
    "dataset.rename": ("데이터셋 이름을 바꿨습니다", "renamed"),
    "dataset.origins": ("데이터셋의 원본을 정했습니다", "name"),
    "dataset.move": ("데이터셋을 다른 프로젝트로 옮겼습니다", "moved"),
    "dataset.delete": ("데이터셋을 휴지통으로 옮겼습니다", "name"),
    "import.pause": ("가져오기를 일시정지했습니다", "job"),
    "import.resume": ("가져오기를 이어서 했습니다", "job"),
    "import.discard": ("가져오기를 그만두었습니다", "job"),
    "release.create": ("버전을 만들었습니다", "release"),
    "release.mix": ("데이터를 섞어 버전을 만들었습니다", "release"),
    "release.restart": ("예전 버전에서 다시 시작했습니다", "release"),
    "release.rename": ("버전 이름을 바꿨습니다", "release_renamed"),
    "release.no_label": ("라벨 파일이 없던 이미지를 배경 · 라벨할 이미지로 정했습니다", "release"),
    "release.info": ("이미지 정보 표를 넣었습니다", "release"),
    "release.delete": ("버전을 휴지통으로 옮겼습니다", "release"),
    "release.restore": ("버전을 되살렸습니다", "release"),
    "release.export": ("버전을 내려받을 파일로 만들었습니다", "release"),
    "release.rebase": ("작업 중을 최신 버전으로 옮겼습니다", "release"),
    "release.discard": ("작업 중을 버렸습니다", "release"),
    "classes.add": ("클래스를 추가했습니다", "release"),
    "items.names": ("파일 이름에서 사이트 · 카메라를 채웠습니다", "name"),  # recorded before 0.50.1
    "label.edit": ("이미지의 라벨을 고쳤습니다", "release"),
    "label.revert": ("고친 라벨을 되돌렸습니다", "release"),
    "label.undo": ("이미지에 저장한 라벨을 한 번 되돌렸습니다", "release"),
    "label.take_in": ("다른 버전에서 고친 라벨을 가져왔습니다", "release"),
    "label.from_origins": ("원본에서 바뀐 라벨을 가져왔습니다", "release"),
    "label.to_origins": ("고친 라벨을 원본에도 넣었습니다", "release"),
    "label.tidy": ("겹친 박스를 한 번에 정리했습니다", "release"),
    "label.tidy_undo": ("겹친 박스를 정리한 것을 되돌렸습니다", "release"),
    "label.bulk": ("검사에 걸린 라벨을 한 번에 고쳤습니다", "release"),
    "label.bulk_undo": ("한 번에 고친 라벨을 되돌렸습니다", "release"),
    "label.refit": ("라벨의 박스를 모델 박스로 한 번에 바꿨습니다", "release"),
    "label.refit_undo": ("모델 박스로 바꾼 것을 되돌렸습니다", "release"),
    "qa.let_be": ("검수에서 문제 없음으로 두었습니다", "release"),
    "qa.undo": ("검수의 문제 없음을 되돌렸습니다", "release"),
    "label_set.create": ("라벨링 묶음을 만들었습니다", "name"),
    "label_set.assign": ("라벨링할 사람을 정했습니다", "label_set"),
    "label_set.review": ("라벨링한 이미지를 확인했습니다", "label_set"),
    "label_set.autolabel": ("오토라벨을 시작했습니다", "label_set"),
    "label_set.delete": ("라벨링 묶음을 지웠습니다", "name"),
    "embedding.start": ("임베딩을 시작했습니다", "release"),
    "run.create": ("학습을 시작했습니다", "name"),
    "run.update": ("학습 정보를 바꿨습니다", "run"),
    "run.delete": ("학습을 휴지통으로 옮겼습니다", "name"),
    "run.restore": ("학습을 되살렸습니다", "name"),
    "sweep.create": ("학습 설정 탐색을 시작했습니다", "name"),
    "sweep.stop": ("탐색을 멈췄습니다", "name"),
    "model.create": ("모델을 등록했습니다", "name"),
    "model.upload": ("모델을 올렸습니다", "name"),
    "model.update": ("모델을 바꿨습니다", "name"),
    "model.rename": ("모델 이름을 바꿨습니다", "renamed"),
    "model.alias": ("모델의 별칭을 바꿨습니다", "alias"),
    "model.delete": ("모델을 휴지통으로 옮겼습니다", "name"),
    "model.restore": ("모델을 되살렸습니다", "name"),
    "model.eval": ("모델 평가를 시작했습니다", "name"),
    "model.export": ("모델 내보내기를 시작했습니다", "name"),
    "model.predict": ("모델을 올린 이미지에 돌려 보았습니다", "name"),
    "model.autolabel": ("모델로 오토라벨을 시작했습니다", "name"),
    "model.eval.delete": ("평가 결과를 지웠습니다", "model"),
    "model.export.delete": ("내보낸 모델 파일을 지웠습니다", "model"),
    "model.predict.delete": ("모델 추론 결과를 지웠습니다", "model"),
    "infer.look": ("모델을 이미지 · 영상에 돌려 보았습니다", ""),
    "infer.off": ("켜 둔 모델을 껐습니다", "session"),
    "infer.policy": ("추론 설정을 바꿨습니다", ""),
    "pipeline.create": ("파이프라인을 만들었습니다", "name"),
    "pipeline.update": ("파이프라인을 바꿨습니다", "name"),
    "pipeline.delete": ("파이프라인을 휴지통으로 옮겼습니다", "name"),
    "pipeline.run": ("파이프라인을 실행했습니다", "name"),
    "pipeline.stop": ("파이프라인을 멈췄습니다", "name"),
    "pipeline.retry": ("파이프라인을 멈춘 단계부터 다시 실행했습니다", "name"),
    "pipeline.template.create": ("파이프라인 템플릿을 등록했습니다", "name"),
    "pipeline.template.delete": ("파이프라인 템플릿을 지웠습니다", "name"),
    "preset.create": ("학습 프리셋을 만들었습니다", "name"),
    "preset.update": ("학습 프리셋을 바꿨습니다", "name"),
    "preset.delete": ("학습 프리셋을 지웠습니다", "name"),
    "template.register": ("모델 종류를 등록했습니다", "name"),
    "template.check": ("모델 종류를 시험 실행했습니다", "name"),
    "template.allow": ("모델 종류를 학습에 쓰도록 허용했습니다", "name"),
    "template.describe": ("모델 종류의 설명을 고쳤습니다", "name"),
    "template.memo": ("모델 종류의 메모를 고쳤습니다", "name"),
    "template.delete": ("모델 종류를 휴지통으로 옮겼습니다", "name"),
    "template.restore": ("모델 종류를 되살렸습니다", "name"),
    "environment.save": ("실행 환경을 저장했습니다", "name"),
    "environment.delete": ("실행 환경을 지웠습니다", "name"),
    "environment.prepare": ("실행 환경을 미리 준비했습니다", "template"),
    "environment.remove": ("서버에 설치한 실행 환경을 지웠습니다", "template"),
    "package.add": ("환경에 넣을 패키지를 올렸습니다", "filename"),
    "package.delete": ("환경에 넣을 패키지를 지웠습니다", "filename"),
    "module.install": ("모듈을 설치했습니다", "module_name"),
    "module.enable": ("모듈을 켰습니다", "module_name"),
    "module.disable": ("모듈을 껐습니다", "module_name"),
    "module.remove": ("모듈을 뺐습니다", "module_name"),
    "module.fetch": ("모듈을 주소에서 받아 설치했습니다", "module_name"),
    "module.forget": ("모듈을 받는 주소와 접근 키를 지웠습니다", "module_name"),
    "module.prepare": ("오토라벨에 쓸 서버를 준비했습니다", "node"),
    "module.run": ("오토라벨을 시작했습니다", "module_run"),
    "module.apply": ("오토라벨 결과를 데이터셋에 넣었습니다", "module_run"),
    "module.undo": ("작업 중에 넣은 오토라벨을 되돌렸습니다", "module_run"),
    "module.drop": ("오토라벨 결과를 버렸습니다", "module_run"),
    "module.take_back": ("버린 오토라벨 결과를 되살렸습니다", "module_run"),
    "module.run_delete": ("오토라벨 기록을 지웠습니다", "name"),
    "autolabel.delete": ("오토라벨 기록을 지웠습니다", "name"),
    "storage.cleanup": ("저장 공간을 정리했습니다", ""),
    "storage.compact": ("Hub의 데이터베이스를 줄였습니다", ""),
    "storage.policy": ("보관 기간을 바꿨습니다", ""),
    "trash.empty": ("휴지통을 비웠습니다", ""),
}

# Jobs whose start is recorded as what it is for, right beside: "학습을 시작했습니다" says it, "작업을 실행했습니다" would
# only say it again (and break up a row of the same).
TOLD_BESIDE = (
    "train.run", "model.run", "model.embed", "data.export", "node.clean", "node.docker_move", "env.prepare",
    "env.remove", "env.push", "module.run",
)  # fmt: skip

READ_AT_MOST = 1000  # entries looked through for one feed: someone who fixed that many labels in a row is one line


def _entry_name(d: dict[str, Any]) -> str:
    name, version = str(d.get("name") or ""), d.get("version")
    if not name or version in (None, ""):
        return name
    return f"{name} v{version}" if isinstance(version, int) else f"{name} {version}"


# Objects told by the entry itself.
_BY_DETAIL: dict[str, Callable[[dict[str, Any]], str]] = {
    "name": _entry_name,
    "renamed": lambda d: f"{d.get('old') or ''} → {_entry_name(d)}",
    "release_renamed": lambda d: f"{d.get('dataset') or ''} {d.get('old') or ''} → {d.get('version') or ''}".strip(),
    "moved": lambda d: f"{d.get('name') or ''} → {d.get('project_name') or ''}",
    "alias": lambda d: f"{_entry_name(d)} · {d.get('alias') or ''}{' 뗌' if d.get('removed') else ''}",
}


def _named(db: Session, model: type, column: Any, ids: set[str]) -> dict[str, str]:
    return dict(db.execute(select(model.id, column).where(model.id.in_(ids))).all()) if ids else {}


def _by_target(db: Session, entries: list[AuditLog]) -> dict[int, str]:
    """The names of the things some entries point at, a query for each kind of thing."""
    wanted: dict[str, set[str]] = {}
    for e in entries:
        wanted.setdefault(SENTENCES.get(e.action, ("", ""))[1], set()).add(e.target)
    names: dict[str, dict[str, str]] = {
        "node": _named(db, Node, Node.name, wanted.get("node", set())),
        "project": _named(db, Project, Project.name, wanted.get("project", set())),
        "label_set": _named(db, LabelSet, LabelSet.name, wanted.get("label_set", set())),
        "run": _named(db, Run, Run.name, wanted.get("run", set())),
        "release": {},
        "job": {},
        "session": {},
        "module_name": {},
        "module_run": {},
    }
    if ids := wanted.get("release"):
        found = select(Release.id, Dataset.name, Release.version).join(Dataset, Dataset.id == Release.dataset_id)
        names["release"] = {i: f"{name} {version}" for i, name, version in db.execute(found.where(Release.id.in_(ids)))}
    if ids := wanted.get("job"):
        told = job_names.tell(db, list(db.scalars(select(Job).where(Job.id.in_(ids)))))
        names["job"] = {i: " · ".join(p for p in (t["label"], t["subject"]) if p) for i, t in told.items()}
    if ids := wanted.get("module_name"):
        names["module_name"] = dict(db.execute(select(Module.name, Module.title).where(Module.name.in_(ids))).all())
    if ids := wanted.get("module_run"):
        names["module_run"] = _named(db, ModuleRun, ModuleRun.name, ids)
    if ids := wanted.get("session"):
        whats = _named(db, InferSession, InferSession.what, ids)
        models = {w.partition(":")[2] for w in whats.values() if w.startswith("model:")}
        rows = db.execute(
            select(ModelVersion.id, ModelVersion.name, ModelVersion.version).where(ModelVersion.id.in_(models))
        )
        titles = {i: f"{name} v{version}" for i, name, version in rows}
        names["session"] = {i: titles.get(w.partition(":")[2], w.split(":")[1]) for i, w in whats.items()}
    out = {}
    for e in entries:
        kind = SENTENCES.get(e.action, ("", ""))[1]
        d = e.detail or {}
        if kind in names:  # gone since: what the entry kept of it
            out[e.id] = names[kind].get(e.target) or _entry_name(d) or (e.target if kind == "module_name" else "")
        elif kind in _BY_DETAIL:
            out[e.id] = _BY_DETAIL[kind](d)
        else:
            out[e.id] = str(d.get(kind) or "")
    return out


def _again(line: list[AuditLog], entry: AuditLog) -> bool:
    last = line[-1]
    return (last.user_id, last.via, last.action) == (entry.user_id, entry.via, entry.action)


def feed(db: Session, limit: int = 8) -> list[dict[str, Any]]:
    """The newest lines: the same thing done again and again by the same person is one line, with how often."""
    limit = max(1, min(limit, 100))
    lines: list[list[AuditLog]] = []
    read, before = 0, None
    while read < READ_AT_MOST:
        q = select(AuditLog).order_by(AuditLog.id.desc()).limit(200)
        if before is not None:
            q = q.where(AuditLog.id < before)
        rows = db.scalars(q).all()
        if not rows:
            break
        read, before = read + len(rows), rows[-1].id
        for entry in rows:
            if entry.action == "job.create" and (entry.detail or {}).get("type") in TOLD_BESIDE:
                continue
            if lines and _again(lines[-1], entry):
                lines[-1].append(entry)
            elif len(lines) < limit:
                lines.append([entry])
            else:
                return _told(db, lines)
    return _told(db, lines)


def _told(db: Session, lines: list[list[AuditLog]]) -> list[dict[str, Any]]:
    objects = _by_target(db, [entry for line in lines for entry in line])
    people = _named(db, User, User.username, {line[0].user_id for line in lines if line[0].user_id})
    out = []
    for line in lines:
        newest = line[0]
        things = list(dict.fromkeys(name for e in line if (name := objects[e.id])))
        out.append(
            {
                "id": newest.id,
                "ts": iso(newest.ts),
                "since": iso(line[-1].ts),
                "username": people.get(newest.user_id or ""),
                "via": newest.via,
                "action": newest.action,
                "text": SENTENCES.get(newest.action, (newest.action, ""))[0],
                "object": things[0] if things else "",
                "others": max(0, len(things) - 1),  # how many other things the same was done to
                "count": len(line),
            }
        )
    return out
