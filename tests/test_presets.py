"""Training presets (a model kind's settings kept under a name) and several datasets picked for one training."""

from __future__ import annotations

from sample_data import make_yolo
from test_catalog import _import, hub  # noqa: F401  (the fixture)
from test_e2e import INIT, _rpc

URL = "/api/training-presets"


def _member(hub, name="kim"):  # noqa: F811
    """Another person of this Hub, signed in."""
    import httpx

    made = hub.post("/api/users", json={"username": name, "password": "a-long-password", "role": "member"})
    assert made.status_code == 200, made.text
    token = httpx.post(
        f"{str(hub.base_url).rstrip('/')}/api/auth/login", json={"username": name, "password": "a-long-password"}
    ).json()["token"]
    return httpx.Client(base_url=hub.base_url, headers={"Authorization": f"Bearer {token}"}, timeout=60)


def test_a_kinds_settings_are_kept_under_a_name(hub):  # noqa: F811
    body = {
        "template": "yolo",
        "task": "Det",
        "name": " 밤  카메라 ",
        "params": {"epochs": 7, "imgsz": 640, "batch": 16},
        "note": "야간",
    }
    made = hub.post(URL, json=body).json()
    assert (made["name"], made["note"], made["by"]) == ("밤 카메라", "야간", "admin")
    defaults = {p["name"]: p["default"] for p in hub.get("/api/templates", params={"task": "detect"}).json()[0]["params"]}
    assert made["params"] == {k: v for k, v in body["params"].items() if defaults[k] != v} and "epochs" in made["params"]
    assert [p["id"] for p in hub.get(URL, params={"template": "yolo", "task": "detect"}).json()] == [made["id"]]
    assert hub.get(URL, params={"template": "yolo", "task": "segment"}).json() == []  # another task's settings

    again = hub.post(URL, json={**body, "name": "밤 카메라"})
    assert again.status_code == 409 and "덮어쓰세요" in again.json()["detail"]
    assert hub.post(URL, json={**body, "name": ""}).status_code == 400
    assert hub.post(URL, json={**body, "name": "x", "params": {"nothing": 1}}).status_code == 400
    assert hub.post(URL, json={**body, "name": "x", "params": {"epochs": 0}}).status_code == 400

    # someone else may use it and make their own, not change this one
    kim = _member(hub)
    assert kim.get(URL, params={"template": "yolo", "task": "detect"}).json()[0]["name"] == "밤 카메라"
    assert kim.patch(f"{URL}/{made['id']}", json={"params": {"epochs": 1}}).status_code == 403
    assert kim.delete(f"{URL}/{made['id']}").status_code == 403
    theirs = kim.post(URL, json={**body, "name": "내 것"}).json()
    assert hub.patch(f"{URL}/{theirs['id']}", json={"name": "밤 카메라"}).status_code == 409  # a name there is
    changed = hub.patch(f"{URL}/{theirs['id']}", json={"name": "낮", "params": {"epochs": 3}}).json()
    assert changed["name"] == "낮" and changed["params"] == {"epochs": 3} and changed["note"] == "야간"
    assert hub.delete(f"{URL}/{theirs['id']}").status_code == 200
    assert len(hub.get(URL, params={"template": "yolo", "task": "detect"}).json()) == 1


def test_a_preset_outlives_the_settings_it_was_made_of(hub, settings):  # noqa: F811
    """A later version of the kind without one of the settings, or that no longer takes the value: left out, and told."""
    from badamoa.hub.db import Database
    from badamoa.hub.train_models import TrainPreset

    made = hub.post(URL, json={"template": "yolo", "task": "detect", "name": "옛것", "params": {"epochs": 7}}).json()
    database = Database(settings.database_url)
    with database.session() as db:
        row = db.get(TrainPreset, made["id"])
        row.params = {**row.params, "gone": 3, "batch": -5}
    database.engine.dispose()
    seen = hub.get(URL, params={"template": "yolo", "task": "detect"}).json()[0]
    assert seen["params"] == {"epochs": 7} and seen["dropped"] == ["gone", "batch"]


def test_a_training_says_which_preset_it_came_from(hub, tmp_path):  # noqa: F811
    root = make_yolo(tmp_path / "ds")
    project = hub.post("/api/projects", json={"name": "프리셋"}).json()
    v1 = _import(hub, project["id"], root, "v1")
    made = hub.post(URL, json={"template": "yolo", "task": "detect", "name": "빠르게", "params": {"epochs": 7}}).json()

    def start(**more):
        resp = hub.post("/api/runs", json={"release_id": v1, "template": "yolo", "gpus": 0, **more})
        assert resp.status_code == 200, resp.text
        run = resp.json()
        hub.post(f"/api/jobs/{run['job_id']}/cancel")
        return hub.get(f"/api/runs/{run['id']}").json()

    plain = start(preset=made["id"])
    assert plain["config"]["epochs"] == 7 and plain["config"]["from_preset"] == {"id": made["id"], "name": "빠르게"}
    changed = start(preset="빠르게", params={"batch": 2})  # by its name, one setting its own
    assert (changed["config"]["epochs"], changed["config"]["batch"]) == (7, 2)
    assert changed["config"]["from_preset"]["changed"] == ["batch"]
    assert "from_preset" not in start()["config"]
    assert hub.post("/api/runs", json={"release_id": v1, "template": "yolo", "preset": "없는 것"}).status_code == 404

    # deleted: a training started again from that run is as it was, and still says so
    assert hub.delete(f"{URL}/{made['id']}").status_code == 200
    again = hub.post(f"/api/runs/{changed['id']}/rerun").json()
    hub.post(f"/api/jobs/{again['job_id']}/cancel")
    assert again["config"]["batch"] == 2 and again["config"]["from_preset"]["name"] == "빠르게"


def test_several_datasets_are_picked_for_one_training(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "여럿"}).json()["id"]
    a = _import(hub, project, make_yolo(tmp_path / "a", seed=1), "v1", dataset="gate")
    b = _import(hub, project, make_yolo(tmp_path / "b", seed=2), "v1", dataset="yard")
    odd = make_yolo(tmp_path / "c", seed=3)
    (odd / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: x\n  1: y\n  2: z\n", "utf-8"
    )
    c = _import(hub, project, odd, "v1", dataset="other")
    url = f"/api/projects/{project}/training-data"

    def pick(*picks, **more):
        return hub.post(url, json={"picks": [p if isinstance(p, dict) else {"release": p} for p in picks], **more})

    assert pick(a).json()["release_id"] == a  # a single one is itself
    seen = pick(a, b, dry_run=True).json()
    assert seen["items"] == 16 and seen["again"] is False and "release_id" not in seen
    assert {d["name"] for d in hub.get(f"/api/projects/{project}/datasets").json()} == {"gate", "yard", "other"}
    made = pick(a, b).json()
    assert (made["dataset"], made["version"], made["again"]) == ("합친 학습 데이터", "v1", False)
    release = hub.get(f"/api/releases/{made['release_id']}").json()
    assert release["stats"]["items"] == 16 and release["status"] == "ready"
    # the same ones in another order: the same version, none made
    same = pick(b, a).json()
    assert same["release_id"] == made["release_id"] and same["again"] is True and same["items"] == 16
    assert pick(b, a, dry_run=True).json()["release_id"] == made["release_id"]
    # fewer of one of them: another version of the same dataset
    fewer = pick(a, {"release": b, "images": 2}).json()
    assert (fewer["version"], fewer["again"], fewer["items"]) == ("v2", False, 12)
    assert pick({"release": a, "images": 3}).json()["items"] == 5  # one dataset, not all of it

    assert pick().status_code == 400 and pick(a, a).status_code == 400
    refused = pick(a, c)
    assert refused.status_code == 400 and "클래스" in refused.json()["detail"]
    assert pick(made["release_id"], b).status_code == 200  # one of those again, with another: into its own place


def test_agents_use_presets_and_several_datasets(hub, tmp_path):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "에이전트"}).json()["id"]
    picks = [
        {"release": _import(hub, project, make_yolo(tmp_path / n, seed=i), "v1", dataset=n)}
        for i, n in enumerate(("a", "b"))
    ]
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200

    def call(tool, **arguments):
        result = _rpc(hub, "tools/call", {"name": tool, "arguments": arguments}, token).json()["result"]
        assert not result.get("isError"), result
        return result["structuredContent"]

    both = call("combine_for_training", project_id=project, picks=picks)["release_id"]
    some = [{**p, "share": 0.5, "pick": "random"} for p in picks]
    half = call("combine_for_training", project_id=project, picks=some, seed=3)
    assert half["release_id"] != both and sum(source["taken"]["train"] for source in half["sources"]) == 6
    assert call("combine_for_training", project_id=project, picks=some, seed=3)["release_id"] == half["release_id"]
    assert call("combine_for_training", project_id=project, picks=some, seed=4)["again"] is False
    over = call("combine_for_training", project_id=project, picks=[{**picks[0], "images": 900}], dry_run=True)
    assert "900장을 적었지만" in over["notes"][0]
    call("save_training_preset", template="yolo", name="짧게", params={"epochs": 2})
    assert call("list_training_presets", template="yolo")["result"][0]["name"] == "짧게"
    run = call("start_training", release_id=both, template="yolo", preset="짧게", gpus=0)
    hub.post(f"/api/jobs/{run['job_id']}/cancel")
    assert run["config"]["epochs"] == 2 and run["config"]["from_preset"]["name"] == "짧게"
