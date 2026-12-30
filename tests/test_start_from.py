"""What 새 학습 opens with: a run's own settings to do it again (and what of them is gone), and the data a new training
begins with. With a real node and the ``dummy`` kind, as ``test_training``."""

from __future__ import annotations

import pytest
from sample_data import make_yolo
from sqlalchemy import update
from test_catalog import _import
from test_training import _train, _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.hub.db import Database, utcnow
from badamoa.hub.models import Job, Node
from badamoa.hub.train_models import Environment, ModelVersion, Run, Template

EVAL = {"kind": "eval", "config": {"split": "val", "review": False}}
PROMOTE = {"kind": "promote", "config": {"alias": "best"}}


@pytest.fixture
def db(live_hub, settings):
    with Database(settings.database_url).session() as session:
        yield session


def _ok(resp):
    assert resp.status_code == 200, resp.text
    return resp.json()


def _started(hub, form, **changed):  # noqa: F811
    """What the dialog sends for a run done again as it was (or with something changed)."""
    config = {k: v for k, v in form["config"].items() if k != "carried"}
    train = {**config, **form["config"]["carried"], "source_run_id": form["run"]["id"], **changed}
    picks = form["data"]["picks"]
    of = picks[0]["release"]
    if len(picks) > 1 or set(picks[0]) > {"dataset", "release"}:
        project = _ok(hub.get(f"/api/runs/{form['run']['id']}"))["project_id"]
        body = {"picks": picks, "seed": form["data"]["seed"]}
        of = _ok(hub.post(f"/api/projects/{project}/training-data", json=body))["release_id"]
    after = [{"kind": s["kind"], "config": s["config"]} for s in form["after"]]
    if after:
        made = _ok(hub.post("/api/pipeline-runs", json={"release_id": of, "train": train, "after": after}))["train_run_id"]
    else:
        made = _ok(hub.post("/api/runs", json={"release_id": of, **train}))["id"]
    return _ok(hub.get(f"/api/runs/{made}"))


def test_a_run_is_done_again_as_it_was(hub, release):  # noqa: F811
    preset = _ok(hub.post("/api/training-presets", json={"template": "dummy", "name": "짧게", "params": {"epochs": 2}}))
    train = {
        "template": "dummy", "params": {"imgsz": 320}, "preset": preset["id"], "gpus": 0, "nodes": [hub.node_id],
        "classes": [0], "val_fraction": 0.3, "unlabelled": "background", "tags": ["시험"], "model_name": "small",
    }  # fmt: skip
    body = {"release_id": release["id"], "train": train, "after": [EVAL, PROMOTE]}
    first = _ok(hub.post("/api/pipeline-runs", json=body))["train_run_id"]
    first = _ok(hub.get(f"/api/runs/{first}"))
    count = len(_ok(hub.get(f"/api/projects/{release['project_id']}/runs")))

    form = _ok(hub.get(f"/api/runs/{first['id']}/again"))
    assert form["lost"] == form["told"] == [] and form["run"] == {"id": first["id"], "name": first["name"]}
    assert form["data"]["picks"][0]["release"] == release["id"] and len(form["data"]["picks"]) == 1
    config = form["config"]
    assert config["template"] == "dummy" and config["preset"] == preset["id"] and config["nodes"] == [hub.node_id]
    assert (config["params"]["epochs"], config["params"]["imgsz"], config["gpus"]) == (2, 320, 0)
    assert config["carried"] == {"unlabelled": "background", "val_fraction": 0.3, "tags": ["시험"]}
    assert [(s["kind"], s["label"]) for s in form["after"]] == [("eval", "평가"), ("promote", "승격")]
    assert len(_ok(hub.get(f"/api/projects/{release['project_id']}/runs"))) == count  # asked, nothing started

    again = _started(hub, form)
    assert again["config"] == first["config"] and again["tags"] == ["시험"] and again["source_run_id"] == first["id"]
    assert again["name"].startswith(first["name"].rsplit("-", 1)[0]) and again["name"] != first["name"]
    follow = _ok(hub.get(f"/api/runs/{again['id']}/follow"))["pipeline"]
    assert [s["kind"] for s in follow["steps"]] == ["train", "eval", "promote"]
    # the API's way starts at once, as before; a name of one's own is kept as it is
    assert _ok(hub.post(f"/api/runs/{first['id']}/rerun"))["config"]["epochs"] == 2
    other = _started(hub, form, name="my-try", params={**config["params"], "epochs": 3})
    assert other["name"] == "my-try" and other["config"]["epochs"] == 3 and other["config"]["from_preset"]["changed"]
    for run in (first, again, other):
        _wait(hub, run["job_id"])


def test_what_is_not_there_any_more_is_said(hub, release, db):  # noqa: F811
    run, _ = _train(hub, release, {"epochs": 1})
    row = db.get(Run, run["id"])
    kind = db.get(Template, row.template["id"])
    # the kind had a setting it has no more, another whose value it takes no more, and other code
    warp = {"type": "integer", "default": 1, "label": "비틀기"}
    same = {c.name: getattr(kind, c.name) for c in Template.__table__.columns if c.name not in ("id", "created_at")}
    old = Template(**same)
    old.manifest = {**kind.manifest, "params": {**kind.manifest["params"], "warp": warp}}
    old.version, old.builtin, old.deleted_at = "0", False, utcnow()
    db.add(old)
    db.flush()
    gone = "f" * 32
    row.template = {**row.template, "id": old.id, "version": "0"}
    row.environment = {"kind": "conda", "id": gone, "name": "옛 환경"}
    row.config = {
        **row.config, "warp": 5, "epochs": "many", "nodes": [gone], "from_preset": {"id": gone, "name": "옛 프리셋"},
        "base_model": {"id": gone, "name": "base", "version": 3},
    }  # fmt: skip
    db.commit()
    form = _ok(hub.get(f"/api/runs/{run['id']}/again"))
    assert [line.split(":")[0] for line in form["lost"]] == [
        "설정 epoch(many)", "설정 비틀기(5)", "환경 옛 환경", "시작 가중치 base v3", "학습한 서버",
    ]  # fmt: skip
    assert len(form["told"]) == 2 and "0에서" in form["told"][0] and "옛 프리셋" in form["told"][1]
    config = form["config"]
    assert "warp" not in config["params"] and "epochs" not in config["params"] and config["params"]["imgsz"]
    assert not {"environment", "base_model_id", "preset"} & set(config) and config["nodes"] == []
    assert db.get(Environment, gone) is None and db.get(ModelVersion, gone) is None and db.get(Node, gone) is None

    # a kind nobody can pick any more
    row.trainer = "gone"
    db.commit()
    form = _ok(hub.get(f"/api/runs/{run['id']}/again"))
    assert "모델 종류" in form["lost"][0] and "template" not in form["config"]


def test_the_data_of_a_run_that_was_deleted(hub, release, tmp_path):  # noqa: F811
    project = release["project_id"]
    more = _import(hub, project, make_yolo(tmp_path / "more", seed=5), "v1", dataset="more")
    picks = [{"release": release["id"], "share": 0.5, "pick": "random"}, {"release": more}]
    both = _ok(hub.post(f"/api/projects/{project}/training-data", json={"picks": picks, "seed": 4}))
    run, _ = _train(hub, {"id": both["release_id"]}, {"epochs": 1})
    ask = lambda: _ok(hub.get(f"/api/runs/{run['id']}/again"))  # noqa: E731
    form = ask()
    assert form["data"]["seed"] == 4 and [p["release"] for p in form["data"]["picks"]] == [more, release["id"]]
    assert form["data"]["picks"][1]["limits"] == {"train": {"share": 0.5}} and form["lost"] == form["told"] == []
    assert _started(hub, form)["release"]["id"] == both["release_id"]  # the same choice is the same version

    # the version they were put together into is thrown away: the same datasets are put together again
    _ok(hub.delete(f"/api/releases/{both['release_id']}"))
    form = ask()
    assert len(form["data"]["picks"]) == 2 and form["lost"] == [] and "다시 합칩니다" in form["told"][0]
    # … one of those too: something else is picked, and said
    _ok(hub.delete(f"/api/releases/{more}"))
    form = ask()
    assert "학습 데이터" in form["lost"][0] and len(form["data"]["picks"]) == 1

    # a version of a dataset that has others: its newest
    alone, _ = _train(hub, release, {"epochs": 1})
    v2 = _import(hub, project, make_yolo(tmp_path / "v2", seed=6), "v2", dataset="street")
    _ok(hub.delete(f"/api/releases/{release['id']}"))
    form = _ok(hub.get(f"/api/runs/{alone['id']}/again"))
    assert form["data"]["picks"][0]["release"] == v2 and "v2을" in form["lost"][0]


def test_a_new_training_begins_with_what_was_trained_on_last(hub, tmp_path):  # noqa: F811
    project = _ok(hub.post("/api/projects", json={"name": "처음"}))["id"]
    begins = lambda: _ok(hub.get(f"/api/projects/{project}/training-start"))  # noqa: E731
    assert begins() == {"data": None, "why": "", "newer": None}
    main = _import(hub, project, make_yolo(tmp_path / "a", seed=1), "v1", dataset="zebra")
    # newer, but only to measure with
    body = {"base_release_id": main, "dataset": "aside", "version": "v1", "split": {"train": 0, "val": 0, "test": 100}}
    made = hub.post("/api/releases", json=body)
    if made.status_code == 200:
        assert begins()["data"]["picks"][0]["release"] == main
    found = begins()
    assert found["why"] == "newest" and found["data"]["picks"][0]["release"] == main

    other = _import(hub, project, make_yolo(tmp_path / "b", seed=2), "v1", dataset="alpha")
    assert begins()["data"]["picks"][0]["release"] == other  # the newest, whatever its name
    run, _ = _train(hub, {"id": main}, {"epochs": 1})
    found = begins()
    assert (found["why"], found["data"]["picks"][0]["release"], found["newer"]) == ("last", main, None)
    v2 = _import(hub, project, make_yolo(tmp_path / "c", seed=3), "v2", dataset="zebra")
    assert begins()["newer"] == {"id": v2, "version": "v2"}
    _ok(hub.delete(f"/api/runs/{run['id']}"))
    assert begins()["why"] == "newest"


def test_a_kept_pipeline_takes_nothing_of_the_one_training(hub, release):  # noqa: F811
    run, _ = _train(hub, release, {"epochs": 1})
    train = {"template": "dummy", "params": {"epochs": 1}, "gpus": 0, "source_run_id": run["id"], "embed": True}
    body = {"release_id": release["id"], "train": train, "after": [EVAL], "save": {"name": "되풀이", "trigger": "manual"}}
    made = hub.post("/api/pipeline-runs", json=body)
    if made.status_code == 400:  # this test's server has no part in making vectors
        assert "임베딩" in made.json()["detail"]
        body["train"].pop("embed")
        made = hub.post("/api/pipeline-runs", json=body)
    started = _ok(made)
    assert _ok(hub.get(f"/api/runs/{started['train_run_id']}"))["source_run_id"] == run["id"]
    kept = _ok(hub.get(f"/api/pipelines/{started['pipeline']['id']}"))
    assert not {"source_run_id", "embed"} & set(kept["steps"][0]["config"])


def test_home_leads_through_ones_own_data_a_training_and_a_try(hub, tmp_path, db):  # noqa: F811
    start = lambda: _ok(hub.get("/api/home"))["start"]  # noqa: E731
    samples = _ok(hub.post("/api/projects", json={"name": "딸려 온 것"}))["id"]
    sample = _import(hub, samples, make_yolo(tmp_path / "s", seed=1), "v1", dataset="coco")
    db.execute(update(Job).where(Job.type == "data.import").values(created_via="setup"))  # as the setup imports them
    db.commit()
    _train(hub, {"id": sample}, {"epochs": 1})
    seen = start()
    assert (seen["data"], seen["train"], seen["tried"], seen["project"]) == (False, False, False, None)

    mine = _ok(hub.post("/api/projects", json={"name": "내 것"}))["id"]
    assert start()["project"]["id"] == mine and start()["data"] is False
    shapes = _import(hub, mine, make_yolo(tmp_path / "m", seed=2), "v1", dataset="shapes")
    assert start()["data"] is True and start()["train"] is False
    run, _ = _train(hub, {"id": shapes}, {"epochs": 1})
    model = _ok(hub.get(f"/api/runs/{run['id']}"))["model"]["id"]
    seen = start()
    assert (seen["train"], seen["tried"], seen["model"], seen["project"]["id"]) == (True, False, model, mine)
    image = next((tmp_path / "m" / "images" / "val").iterdir())
    upload = _ok(hub.post("/api/uploads", params={"name": "a.jpg"}, content=image.read_bytes()))
    _wait(hub, _ok(hub.post(f"/api/models/{model}/predict", json={"images": [upload]}))["job_id"])
    assert start()["tried"] is True
