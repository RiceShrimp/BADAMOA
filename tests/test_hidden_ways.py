"""Places to hide on the ways labels take besides a training: judged by a model (검수), handed out to label, seen and
changed by an agent, and moved to another project."""

from __future__ import annotations

from test_e2e import INIT, _rpc
from test_hidden import PLACE, _items, _now, _save, _sources
from test_training import ADMIN, _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)

AWAY = [1, 0.15, 0.15, 0.1, 0.1]  # a car far from where the dummy model always sees a person: 0.5, 0.5


def test_a_models_finding_in_a_hidden_place_is_not_listed_as_missing(hub, release):  # noqa: F811
    val = [i["id"] for i in _items(hub, release["id"], split="val")]
    draft = _save(hub, release["id"], val[0], boxes=[AWAY], hidden=[PLACE])["release_id"]
    _save(hub, draft, val[1], boxes=[AWAY])
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    run, job = _train(hub, {"id": draft})
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    model = hub.get(f"/api/runs/{run['id']}").json()["model"]["id"]
    op = hub.post(f"/api/models/{model}/eval", json={"release_id": draft, "split": "val", "gpus": 0}).json()
    assert _wait(hub, op["job_id"])["status"] == "succeeded", _logs(hub, op["job_id"])

    def missing(version: str, **more) -> dict[int, int]:
        """image → how many findings have no label there, of the images listed for it"""
        params = {"suspect": op["id"], "mistake": "extra", "conf": 0.8, **more}
        listed = hub.get(f"/api/releases/{version}/items", params=params).json()["items"]
        return {i["id"]: i["check"]["extra"] for i in listed}

    assert missing(draft) == {val[1]: 1}  # the same finding on both: only where nothing is hidden is a label missing
    # hidden in the work in progress, it is no finding there any more; the version evaluated stays as it was
    later = _save(hub, draft, val[1], hidden=[PLACE])["release_id"]
    assert missing(later) == {} and missing(draft) == {val[1]: 1}
    assert missing(later, classes="0") == {} and missing(draft, classes="0") == {val[1]: 1}
    _save(hub, later, val[1], boxes=[AWAY, [0, 0.5, 0.5, 0.2, 0.2]], hidden=[])  # a label there does the same
    assert missing(later) == {}
    _save(hub, later, val[1], boxes=[AWAY], hidden=[])  # neither: found again
    assert missing(later) == {val[1]: 1}


def test_a_labeling_set_keeps_the_places(hub, release):  # noqa: F811
    ids = [i["id"] for i in _items(hub, release["id"])]
    draft = _save(hub, release["id"], ids[0], hidden=[PLACE])["release_id"]
    _save(hub, draft, ids[1], hidden=[[0, 0.5, 0.5, 0.2, 0.2]])
    made = hub.post("/api/label-sets", json={"release_id": draft, "name": "가린 것", "filter": {"hidden": "yes"}}).json()
    assert made["items"] == 2
    page = hub.get(f"/api/releases/{draft}/items", params={"label_set": made["id"], "part": 0}).json()["items"]
    assert {i["id"]: i["hidden"] for i in page} == {ids[0]: [PLACE], ids[1]: [[0, 0.5, 0.5, 0.2, 0.2]]}
    # labelled without a word of them: kept; taken away on purpose: gone; approved as it is: kept
    saved = _save(hub, draft, ids[0], boxes=[AWAY], label_set=made["id"])
    assert saved["set"]["state"] == "labelled" and _now(hub, draft, ids[0])["hidden"] == [PLACE]
    _save(hub, draft, ids[1], boxes=[AWAY], hidden=[], label_set=made["id"])
    assert _now(hub, draft, ids[1])["hidden"] == []
    for item in ids[:2]:
        done = hub.post(f"/api/label-sets/{made['id']}/items/{item}/review", json={"approve": True})
        assert done.json()["state"] == "approved"
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    assert hub.get(f"/api/releases/{draft}").json()["stats"]["hidden"] == {"items": 1, "places": 1}


def test_an_agent_can_do_all_of_it(hub, release):  # noqa: F811
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    assert _rpc(hub, "initialize", INIT, token).status_code == 200
    tools = {t["name"]: t for t in _rpc(hub, "tools/list", {}, token).json()["result"]["tools"]}

    def call(name, **arguments):
        res = _rpc(hub, "tools/call", {"name": name, "arguments": arguments}, token).json()["result"]
        assert not res.get("isError"), res
        return res["structuredContent"]

    assert "hidden" in tools["fix_labels"]["inputSchema"]["properties"]
    item = _items(hub, release["id"])[0]["id"]
    draft = call("fix_labels", release_id=release["id"], item_id=item, boxes=[AWAY], hidden=[PLACE])["release_id"]
    call("fix_labels", release_id=draft, item_id=item, boxes=[[0, 0.2, 0.2, 0.1, 0.1]])  # knows nothing of places
    call("confirm_draft", draft_id=draft, version="v2")
    assert call("get_release", release_id=draft)["stats"]["hidden"] == {"items": 1, "places": 1}
    run = call("start_training", release_id=draft, template="dummy", gpus=0)
    assert _wait(hub, run["job_id"])["status"] == "succeeded"
    assert hub.get(f"/api/runs/{run['id']}").json()["export"]["painted"] == 1


def test_a_dataset_that_moves_away_from_its_images_takes_the_places(hub, release, tmp_path):  # noqa: F811
    """Its images are in another dataset of the project too: the other project gets images and labels of its own."""
    ids = [i["id"] for i in _items(hub, release["id"])]
    draft = _save(hub, release["id"], ids[0], hidden=[PLACE, [1, 0.8, 0.8, 0.1, 0.1]])["release_id"]
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    later = _save(hub, draft, ids[1], hidden=[PLACE])["release_id"]  # and a work in progress goes along
    other = hub.post("/api/releases", json={"sources": [draft], "version": "v1", "dataset": "남는 것"}).json()["release_id"]
    sources = _sources(hub, tmp_path)

    target = hub.post("/api/projects", json={"name": "새 집"}).json()["id"]
    dataset = hub.get(f"/api/releases/{draft}").json()["dataset"]["id"]
    moved = hub.post(f"/api/datasets/{dataset}/move", json={"project_id": target})
    assert moved.status_code == 200, moved.text
    (one,) = _items(hub, draft, hidden="yes")
    assert one["id"] not in ids and one["hidden"] == [PLACE, [1, 0.8, 0.8, 0.1, 0.1]]  # a copy, with both places
    assert len(_items(hub, later, hidden="yes")) == 2
    (stays,) = _items(hub, other, hidden="yes")
    assert stays["id"] == ids[0] and stays["hidden"] == one["hidden"]
    for version in (draft, other):
        run, job = _train(hub, {"id": version})
        assert job["status"] == "succeeded", _logs(hub, job["id"])
        assert hub.get(f"/api/runs/{run['id']}").json()["export"]["painted"] == 1
    assert _sources(hub, tmp_path) == sources
