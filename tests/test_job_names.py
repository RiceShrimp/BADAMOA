"""What the 작업 screen and the home feed say: each job by what it is on, true counts, a sentence for every action."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from sqlalchemy import event

from badamoa.core.jobs import BUILTIN_JOB_TYPES
from badamoa.hub import activity, job_names, services
from badamoa.hub.catalog_models import Dataset, LabelSet, LabelSpace, Project, Release
from badamoa.hub.db import Database
from badamoa.hub.models import AuditLog, Job, User
from badamoa.hub.train_models import ModelVersion, Run

HUB = Path(activity.__file__).parent


@pytest.fixture
def hub_db(client, admin, settings):
    """The database of a set-up Hub, with one project's things in it."""
    database = Database(settings.database_url)
    with database.session() as db:
        db.query(Job).delete()  # the samples' imports
        db.query(AuditLog).delete()
        db.add(Project(id="p1", name="shapes"))
        db.flush()
        db.add(LabelSpace(id="s1", project_id="p1", name="a", classes=[]))
        db.add(Dataset(id="d1", project_id="p1", name="boxes", task="detect"))
        db.flush()
        db.add(Release(id="r1", dataset_id="d1", version="v2", label_space_id="s1", status="ready"))
        db.flush()
        db.add(LabelSet(id="l1", project_id="p1", dataset_id="d1", release_id="r1", name="first 50"))
        db.add(Run(id="run1", project_id="p1", name="small-1", release_id="r1", trainer="yolo", created_by=None))
        db.add(ModelVersion(id="m1", project_id="p1", name="small", version=3, blob="x"))
    yield database
    database.engine.dispose()


def _add(db, type_, params=None, status="succeeded", **more):
    job = Job(type=type_, params=params or {}, status=status, **more)
    db.add(job)
    db.flush()
    return job


def test_every_job_type_says_what_it_is():
    assert set(BUILTIN_JOB_TYPES) == {*job_names.TYPE_KIND, "model.run"}
    assert set(job_names.TYPE_KIND.values()) | set(job_names.ACTION_KIND.values()) == set(job_names.KINDS)
    from badamoa.node.builtin import HANDLERS

    assert set(HANDLERS) == set(BUILTIN_JOB_TYPES)  # one the Hub does not know is refused when it is started


def test_jobs_by_name(hub_db):
    wanted = {
        ("train.run", '{"run_id": "run1", "release_id": "r1"}'): ("train", "학습", "small-1 · boxes v2", "shapes"),
        ("model.run", '{"action": "eval", "model_id": "m1", "release_id": "r1"}'): (
            "eval", "평가", "small v3 · boxes v2", "shapes",
        ),
        ("model.run", '{"action": "autolabel", "model_id": "m1", "release_id": "r1", "params": {"set_id": "l1"}}'): (
            "autolabel", "오토라벨", "small v3 · first 50", "shapes",
        ),
        ("model.run", '{"action": "export", "model_id": "m1", "params": {"format": "onnx"}}'): (
            "convert", "모델 내보내기", "small v3 · onnx", "shapes",
        ),
        ("model.run", '{"action": "predict", "model_id": "gone"}'): ("test", "모델 테스트", "지워진 모델", ""),
        ("model.serve", '{"model_id": "m1"}'): ("infer", "추론", "small v3", "shapes"),
        ("model.draw", '{"task_id": 1, "input": {"name": "a.mp4"}}'): ("infer", "결과를 그린 영상", "a.mp4", ""),
        ("data.import", '{"project_id": "p1", "dataset": "boxes", "version": "v3"}'): (
            "import", "가져오기", "boxes v3", "shapes",
        ),
        ("data.videos", '{"path": "/data/clips/june"}'): ("import", "영상 살펴보기", "june", ""),
        ("data.videos", '{"path": "D:\\\\clips\\\\june"}'): ("import", "영상 살펴보기", "june", ""),
        ("data.export", '{"release_id": "r1", "format": "yolo"}'): ("export", "내려받기 파일", "boxes v2 · YOLO", "shapes"),
        ("data.sync", '{"release_id": "r1"}'): ("images", "이미지 받기", "boxes v2", "shapes"),
        ("data.check", '{"clean": true}'): ("images", "받아 둔 이미지 정리", "", ""),
        ("model.embed", '{"release_id": "r1", "model": "m"}'): ("embed", "임베딩", "boxes v2 · m", "shapes"),
        ("module.run", '{"action": "run", "name": "try 1", "module": {"title": "Finder"}}'): (
            "autolabel", "오토라벨", "try 1", "",
        ),
        ("module.run", '{"action": "describe", "module": {"title": "Finder"}}'): (
            "autolabel", "오토라벨 서버 준비", "Finder", "",
        ),
        ("env.prepare", '{"template": "yolo", "version": "9"}'): ("env", "환경 준비", None, ""),
        ("env.push", '{"image": "here:5000/x:1"}'): ("env", "Docker 이미지 올리기", "here:5000/x:1", ""),
        ("template.check", '{"template": {"name": "mine", "version": "1"}}'): ("template", "모델 종류 시험", "mine 1", ""),
        ("node.clean", '{"kind": "envs", "items": ["a", "b"]}'): ("node", "서버 정리", "가상환경 2개", ""),
        ("node.clean", '{"kind": ""}'): ("node", "서버 저장 공간 재기", "", ""),
        ("debug.sleep", '{"seconds": 3}'): ("node", "테스트 대기", "3초", ""),
    }  # fmt: skip
    import json

    with hub_db.session() as db:
        jobs = [_add(db, t, json.loads(p)) for t, p in wanted]
        told = job_names.tell(db, jobs)
        for job, (kind, label, subject, project) in zip(jobs, wanted.values(), strict=True):
            said = told[job.id]
            assert (said["kind"], said["label"], said["project"]) == (kind, label, project), job.type
            assert said["subject"] == subject or subject is None and said["subject"]


def test_a_page_of_jobs_and_true_counts(hub_db, client, admin):
    with hub_db.session() as db:
        for n in range(230):
            _add(db, "debug.sleep", {"seconds": n}, status="failed" if n % 10 == 0 else "succeeded")
        for _ in range(3):
            _add(db, "model.run", {"action": "eval", "model_id": "m1", "release_id": "r1"})
        _add(db, "model.run", {"action": "export", "model_id": "m1"}, status="failed")

    def ask(**q):
        return client.get("/api/jobs/page", params=q, headers=admin).json()

    first = ask(page_size=100)
    assert (first["total"], len(first["jobs"])) == (234, 100)
    assert first["statuses"] == {"queued": 0, "running": 0, "succeeded": 210, "failed": 24, "canceled": 0}
    assert {k["kind"]: k["jobs"] for k in first["kinds"]} == {"eval": 3, "convert": 1, "node": 230}
    last = ask(page_size=100, page=2)
    assert len(last["jobs"]) == 34
    assert ask(page_size=100, page=99)["page"] == 2  # past the end: the last page there is
    seen = [j["id"] for page in range(3) for j in ask(page_size=100, page=page)["jobs"]]
    assert len(set(seen)) == 234
    # each filter's numbers are what picking it would show
    failed = ask(status="failed")
    assert failed["total"] == 24 and {k["kind"]: k["jobs"] for k in failed["kinds"]} == {"convert": 1, "node": 23}
    evals = ask(kind="eval")
    assert evals["total"] == 3 and evals["statuses"]["succeeded"] == 3 and evals["statuses"]["failed"] == 0
    assert evals["all"]["failed"] == 24
    assert {j["subject"] for j in evals["jobs"]} == {"small v3 · boxes v2"}
    assert ask(kind="eval", status="failed")["total"] == 0
    assert "result" not in evals["jobs"][0] and "params" not in evals["jobs"][0]
    assert client.get("/api/jobs/page?kind=none", headers=admin).status_code == 400
    # the lists that were there keep their fields and say it too
    [row] = client.get("/api/jobs?limit=1", headers=admin).json()
    assert row["title"] and "params" in row and row["label"] and "subject" in row
    assert client.get(f"/api/jobs/{evals['jobs'][0]['id']}", headers=admin).json()["label"] == "평가"


def test_names_take_no_query_per_row(hub_db):
    def queries(n):
        with hub_db.session() as db:
            jobs = [_add(db, "model.run", {"action": "eval", "model_id": "m1", "release_id": "r1"}) for _ in range(n)]
            asked = []
            event.listen(hub_db.engine, "before_cursor_execute", lambda *a: asked.append(a[2]))
            job_names.tell(db, jobs)
            return len(asked)

    assert queries(40) == queries(2)


def test_the_jobs_started_from_the_docker_screens_can_start(hub_db):
    with hub_db.session() as db:
        user = db.query(User).first()
        for type_, params in (("env.push", {"image": "a", "via": "b"}), ("node.docker_move", {"target": "/x"})):
            assert services.create_job(db, user, type_, params).status == "queued"


# ---- the feed ------------------------------------------------------------------------------------


def _recorded_actions() -> set[str]:
    """Every action the Hub's code gives ``audit``, read from the code."""
    found: set[str] = set()

    def read(node: ast.expr, where: str) -> None:
        if isinstance(node, ast.Constant):
            found.add(node.value)
        elif isinstance(node, ast.IfExp):
            read(node.body, where)
            read(node.orelse, where)
        elif isinstance(node, ast.JoinedStr):  # f"model.{kind}", f"model.{op.kind}.delete"
            text = "".join("{}" if isinstance(p, ast.FormattedValue) else p.value for p in node.values)
            kinds = {"model.{}": job_names.ACTION_KIND, "model.{}.delete": ("eval", "export", "predict")}
            assert text in kinds, f"{where}: write what {text} can be into this test"
            found.update(text.replace("{}", kind) for kind in kinds[text])
        else:
            raise AssertionError(f"{where}: the action is not written out, so nobody can tell what it is")

    for path in HUB.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "audit":
                read(node.args[3], f"{path.name}:{node.lineno}")
    return found


def test_every_action_has_a_sentence():
    actions = _recorded_actions()
    assert len(actions) > 90  # it does read them
    missing = sorted(actions - set(activity.SENTENCES))
    assert not missing, f"activity.SENTENCES has no sentence for: {', '.join(missing)}"
    assert all(text.endswith("다") for text, _ in activity.SENTENCES.values())


def test_the_feed_names_things_and_joins_what_repeats(hub_db, client, admin):
    with hub_db.session() as db:
        user = db.query(User).first().id
        services.audit(db, user, "ui", "preset.update", "x", name="fast")
        for item in range(12):
            services.audit(db, user, "ui", "label.edit", "r1", item=item)
        job = services.create_job(db, db.get(User, user), "debug.sleep", {"seconds": 2}, via="ui")
        services.audit(db, user, "ui", "label_set.review", "l1", item=1, approve=True)
        services.audit(db, user, "mcp", "label_set.review", "l1", item=2, approve=True)
        services.audit(db, None, "agent", "job.back", job.id)
        for version in ("v1", "v2"):  # job.create beside a training says nothing more than run.create
            services.audit(db, user, "ui", "job.create", "?", type="train.run")
            services.audit(db, user, "ui", "run.create", "?", name=f"r-{version}")
    lines = client.get("/api/activity/feed?limit=7", headers=admin).json()
    said = [(x["username"], x["text"], x["object"], x["count"], x["others"]) for x in lines]
    assert said == [
        ("admin", "학습을 시작했습니다", "r-v2", 2, 1),
        (None, "끊겼던 작업이 다시 이어졌습니다", "테스트 대기 · 2초", 1, 0),
        ("admin", "라벨링한 이미지를 확인했습니다", "first 50", 1, 0),
        ("admin", "라벨링한 이미지를 확인했습니다", "first 50", 1, 0),  # another way in: a line of its own
        ("admin", "작업을 실행했습니다", "테스트 대기 · 2초", 1, 0),
        ("admin", "이미지의 라벨을 고쳤습니다", "boxes v2", 12, 0),
        ("admin", "학습 프리셋을 바꿨습니다", "fast", 1, 0),
    ]
    assert len(client.get("/api/activity/feed?limit=2", headers=admin).json()) == 2


def test_every_sentences_object_can_be_read(hub_db):
    """Each action once, with nothing left behind it: no error and no raw id on screen."""
    with hub_db.session() as db:
        for action in activity.SENTENCES:
            services.audit(db, None, "api", action, "0123456789abcdef0123456789abcdef")
        db.flush()
        lines = activity.feed(db, 100)
        assert len(lines) == 100
        assert not [x for x in lines if "0123456789" in x["object"] and not x["action"].startswith("module.")]
