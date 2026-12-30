"""A training whose server is out of touch for a while goes on where it was: the node's connection is really cut here
(a relay between it and the Hub), and the Hub really switched off and on."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import httpx
import psutil
import pytest
from conftest import ADMIN
from sample_data import make_yolo

from badamoa.hub import app as hub_app
from badamoa.hub import pipelines, reconnect, services, sweeps, training
from badamoa.hub.config import HubSettings
from badamoa.hub.db import Database, utcnow
from badamoa.hub.models import Job, Node
from badamoa.hub.train_models import PipelineRun, Run, RunFile, Sweep
from badamoa.node import agent as node_agent
from badamoa.node import trainer

LOST_AFTER_S = 3.0


class Relay:
    """Carries the node's connections to the Hub, until it is cut."""

    def __init__(self, port: int) -> None:
        self._to, self._open, self._pairs = port, True, []
        self._door = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._door.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                near, _ = self._door.accept()
            except OSError:
                return
            try:
                if not self._open:
                    raise OSError
                far = socket.create_connection(("127.0.0.1", self._to))
            except OSError:
                near.close()
                continue
            self._pairs.append((near, far))
            for a, b in ((near, far), (far, near)):
                threading.Thread(target=self._carry, args=(a, b), daemon=True).start()

    @staticmethod
    def _carry(a: socket.socket, b: socket.socket) -> None:
        try:
            while data := a.recv(65536):
                b.sendall(data)
        except OSError:
            pass
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def cut(self) -> None:
        self._open = False
        pairs, self._pairs = self._pairs, []
        for pair in pairs:
            for s in pair:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def mend(self) -> None:
        self._open = True

    def close(self) -> None:
        self.cut()
        self._door.close()


def _until(ask, wanted=bool, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = ask()
        if wanted(found):
            return found
        time.sleep(0.1)
    raise AssertionError(f"still {found}")


@pytest.fixture
def settings(tmp_path) -> HubSettings:
    return HubSettings(home=tmp_path / "hub", web_dir=tmp_path / "no-web", node_lost_after_s=LOST_AFTER_S)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(hub_app, "_SWEEP_INTERVAL_S", 0.5)
    monkeypatch.setattr(node_agent, "HEARTBEAT_INTERVAL_S", 0.5)
    monkeypatch.setattr(node_agent, "CLAIM_WAIT_S", 1.0)  # a Hub that stops waits for no long one


def _join(client, url: str, home):
    home.mkdir()
    token = client.post("/api/nodes/join-tokens", json={}).json()["token"]
    runner = node_agent.NodeAgent(node_agent.join(url, token, home, name="far"), home)
    threading.Thread(target=runner.run_forever, daemon=True).start()
    return runner


def _version(client, runner, tmp_path) -> str:
    project = client.post("/api/projects", json={"name": "주차장"}).json()["id"]
    body = {"node_id": runner.config.node_id, "path": str(make_yolo(tmp_path / "ds")), "dataset": "street", "version": "v1"}
    job = client.post(f"/api/projects/{project}/imports", json=body).json()["id"]
    done = _until(lambda: client.get(f"/api/jobs/{job}").json(), lambda j: j["status"] == "succeeded")
    return done["result"]["release_id"]


@pytest.fixture
def far(quick, live_hub, settings, tmp_path):
    """A Hub, and a server that reaches it only through a relay."""
    relay = Relay(int(live_hub.rsplit(":", 1)[1]))
    token = httpx.post(f"{live_hub}/api/setup", json=ADMIN).json()["token"]
    with httpx.Client(base_url=live_hub, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
        runner = _join(client, relay.url, tmp_path / "node")
        client.relay, client.runner, client.settings = relay, runner, settings
        client.database = Database(settings.database_url)
        client.release = _version(client, runner, tmp_path)
        yield client
        relay.mend()
        runner.stop()
        relay.close()


def _start(client, epochs: int, sleep: float = 0.25, **params) -> dict:
    settings = {"epochs": epochs, "sleep": sleep, **params}
    resp = client.post("/api/runs", json={"release_id": client.release, "template": "dummy", "gpus": 0, "params": settings})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _see(client, run: dict) -> dict:
    return client.get(f"/api/runs/{run['id']}").json()


def _under_way(client, run: dict, epoch: int = 2) -> None:
    _until(lambda: _see(client, run), lambda r: (r["epoch"] or 0) >= epoch)


def _log(client, run: dict) -> str:
    return "\n".join(line["text"] for line in client.get(f"/api/jobs/{run['job_id']}/logs?limit=5000").json())


def _away(client, run: dict) -> dict:
    client.relay.cut()
    return _until(lambda: _see(client, run), lambda r: r["status"] == "failed")


# ---- the connection of the node ----------------------------------------------------------------------------------


@pytest.mark.parametrize("epochs", [40, 14], ids=["still training", "over meanwhile"])
def test_a_training_goes_on_where_it_was(far, epochs):
    run = _start(far, epochs, media=True)
    _under_way(far, run)
    lost = _away(far, run)
    assert lost["lost"] == "away" and "이어받습니다" in lost["error"] and not lost["model"]
    if epochs == 14:  # all of it trained, and the model waiting on the node
        out = far.runner.home / "runs" / run["job_id"] / "out"
        _until(lambda: (out / "epoch.txt").read_text(), lambda done: done == "14")
        time.sleep(1)
    else:
        time.sleep(1.5)
    assert run["job_id"] in far.runner._running
    far.relay.mend()
    back = _until(lambda: _see(far, run), lambda r: r["status"] != "failed")
    assert back["lost"] == "" and back["error"] is None and "끊겼다가 이어졌습니다" in back["story"]
    done = _until(lambda: _see(far, run), lambda r: r["status"] == "succeeded")
    assert done["model"] and done["history"]["steps"] == list(range(1, epochs + 1))  # none missing from in between
    assert done["epoch"] == epochs and "끊겼다가 이어졌습니다" in done["story"]
    with far.database.session() as db:  # and each step's picture
        steps = {f.step for f in db.query(RunFile).filter_by(run_id=run["id"], kind="image") if f.step}
    assert steps == set(range(1, epochs + 1))
    assert far.get(f"/api/jobs/{run['job_id']}").json()["note"] == done["story"]
    assert "Hub에 닿지 않습니다" in _log(far, run) and f"epoch {epochs}/{epochs}" in _log(far, run)


@pytest.mark.parametrize("taken", ["gpu", "again", "deleted", "stopped", "search stopped"])
def test_one_whose_place_was_taken_ends_and_can_be_continued(far, taken, monkeypatch):
    run = _start(far, 400)
    _under_way(far, run)
    _away(far, run)
    far.settings.node_lost_after_s = 600  # the job put there below is not to be given up in its turn
    with far.database.session() as db:
        job, row = db.get(Job, run["job_id"]), db.get(Run, run["id"])
        if taken == "gpu":  # given to another job meanwhile
            job.gpu_indices = [0]
            db.add(Job(type="model.run", status="running", node_id=job.node_id, gpu_indices=[0], started_at=utcnow()))
        elif taken == "stopped":  # pressed while nothing could be heard; the node hears of it before its heartbeat
            job.cancel_requested = True
            monkeypatch.setattr(node_agent, "HEARTBEAT_INTERVAL_S", 4.0)
        elif taken == "search stopped":
            sweep = Sweep(project_id=row.project_id, name="s", metric="map50_95", release_id=row.release_id)
            sweep.status = "stopped"
            db.add(sweep)
            db.flush()
            row.sweep_id = sweep.id
    if taken == "again":
        assert far.post(f"/api/runs/{run['id']}/rerun").status_code == 200
    elif taken == "deleted":
        assert far.delete(f"/api/runs/{run['id']}").status_code == 200
    here = lambda: int((far.runner.home / "runs" / run["job_id"] / "out" / "epoch.txt").read_text())  # noqa: E731
    reached = here()
    far.relay.mend()
    _until(lambda: far.runner._running, lambda going: run["job_id"] not in going)
    with far.database.session() as db:
        job, row = db.get(Job, run["job_id"]), db.get(Run, run["id"])
        assert job.status == ("canceled" if taken == "stopped" else "failed")
        said = {"gpu": "GPU를 다른 작업이", "again": "다시 시작해", "deleted": "지워", "stopped": "중단했습니다"}
        assert said.get(taken, "탐색을 멈춰") in job.error and not job.note
        assert row.checkpoint["epoch"] >= reached  # as far as it got, also while out of touch
    if taken == "deleted":
        return
    assert _see(far, run)["can_resume"]
    if taken == "gpu":
        with far.database.session() as db:
            for other in db.query(Job).filter_by(type="model.run"):
                other.status = "succeeded"
        after = far.post(f"/api/runs/{run['id']}/resume").json()
        _until(lambda: _see(far, after), lambda r: r["history"]["steps"][:1] and r["history"]["steps"][0] > reached)
        far.post(f"/api/jobs/{after['job_id']}/cancel")


def test_a_server_that_came_back_without_it_says_so_and_gets_no_job_before(far, tmp_path):
    run = _start(far, 400)
    _under_way(far, run)
    _away(far, run)
    with far.database.session() as db:
        node = db.get(Node, far.runner.config.node_id)
        db.add(Job(type="system.info", status="queued", target_node_id=node.id))
        db.flush()
        assert reconnect.awaited(db, node) and services.try_claim(db, node, HubSettings(home=tmp_path / "x")) is None
        # its program was started anew: it knows of nothing
        services.heartbeat(db, node, services.HeartbeatRequest(agent_version=node.agent_version, metrics={}))
        job = db.get(Job, run["job_id"])
        assert job.status == "failed" and job.lost == "left" and "다시 켜졌을 수" in job.error
        # what the training left is asked for until the server says it handed it in
        assert reconnect.left_behind(db, node, set()) == [job.id] == reconnect.left_behind(db, node, {"other"})
        assert reconnect.left_behind(db, node, {job.id}) == [] and job.lost == ""
        assert services.try_claim(db, node, HubSettings(home=tmp_path / "x")) is not None
        db.rollback()


def test_its_pipeline_and_search_go_on_with_it(far):
    run = _start(far, 60)
    with far.database.session() as db:
        row = db.get(Run, run["id"])
        sweep = Sweep(project_id=row.project_id, name="s", metric="map50_95", release_id=row.release_id, status="running")
        db.add(sweep)
        step = lambda kind, **refs: {"kind": kind, "config": {}, "status": "pending", "message": "", "refs": refs}  # noqa: E731
        steps = [{**step("train", run_id=run["id"], job_id=run["job_id"]), "status": "running"}, step("export")]
        owner = db.query(services.User).first().id
        flow = PipelineRun(project_id=row.project_id, name="p", release_id=row.release_id, steps=steps, created_by=owner)
        db.add(flow)
        db.flush()
        flow_id, sweep_id = flow.id, sweep.id
    _under_way(far, run)
    _away(far, run)
    look = lambda: far.get(f"/api/pipeline-runs/{flow_id}").json()  # noqa: E731
    failed = _until(look, lambda p: p["status"] == "failed")
    assert [s["status"] for s in failed["steps"]] == ["failed", "skipped"]
    with far.database.session() as db:  # a search whose last run it was: it seemed over
        db.get(Run, run["id"]).sweep_id = sweep_id
        db.get(Sweep, sweep_id).status = "finished"
    with far.database.session() as db:  # (a pipeline waits for a run or for a search, not both)
        row = db.get(Run, run["id"])
        job = db.get(Job, run["job_id"])
        reconnect._go_on(db, db.get(Node, job.node_id), job)
        assert db.get(Sweep, sweep_id).status == "running" and db.get(PipelineRun, flow_id).status == "failed"
        db.rollback()
        db.get(Run, run["id"]).sweep_id = None
    far.relay.mend()
    again = _until(look, lambda p: p["status"] == "running")
    assert again["steps"][0]["status"] == "running" and again["steps"][1]["status"] == "pending"
    far.post(f"/api/jobs/{run['job_id']}/cancel")
    assert pipelines and sweeps


def test_the_hub_gives_every_server_time_after_it_starts(far, settings):
    run = _start(far, 60)
    _under_way(far, run)
    with far.database.session() as db:
        node = db.get(Node, far.runner.config.node_id)
        node.last_seen_at = utcnow() - timedelta(hours=1)
        db.flush()
        assert services.sweep_lost_jobs(db, settings, utcnow()) == 0
        assert services.sweep_lost_jobs(db, settings, utcnow() - timedelta(seconds=LOST_AFTER_S + 1)) == 1
        job = db.get(Job, run["job_id"])
        assert job.lost == "away" and job.lost_since == node.last_seen_at
        other = Job(type="model.run", status="running", node_id=node.id)
        reconnect.give_up(other, node)
        assert other.status == "failed" and not other.lost  # only trainings are waited for
        db.rollback()
    far.post(f"/api/jobs/{run['job_id']}/cancel")


# ---- the Hub itself ----------------------------------------------------------------------------------------------

HUB = """
import sys
from pathlib import Path
import uvicorn
from badamoa.hub import app
from badamoa.hub.config import HubSettings
app._SWEEP_INTERVAL_S = 0.5
port = int(sys.argv[2])
settings = HubSettings(home=Path(sys.argv[1]), host="127.0.0.1", port=port, node_lost_after_s=3.0)
uvicorn.run(app.create_app(settings), host="127.0.0.1", port=port, log_level="error")
"""


@pytest.mark.parametrize("over", [False, True], ids=["still training", "over meanwhile"])
def test_a_hub_switched_off_and_on(quick, tmp_path, over):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def hub():
        proc = subprocess.Popen([sys.executable, "-c", HUB, str(tmp_path / "hub"), str(port)], env=dict(os.environ))
        _until(lambda: _answers(url))
        return proc

    proc, runner = hub(), None
    try:
        token = httpx.post(f"{url}/api/setup", json=ADMIN).json()["token"]
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
            runner = _join(client, url, tmp_path / "node")
            client.release = _version(client, runner, tmp_path)
            epochs = 16 if over else 60
            run = _start(client, epochs)
            _under_way(client, run)
        proc.kill()  # not even a word
        proc.wait()
        out = runner.home / "runs" / run["job_id"] / "out" / "epoch.txt"
        if over:
            _until(lambda: out.read_text(), lambda done: done == "16")
        time.sleep(5)  # longer than a server may be silent
        proc = hub()
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
            done = _until(lambda: _see(client, run), lambda r: r["status"] not in ("running", "queued"), timeout=60)
            assert done["status"] == "succeeded" and done["model"], (done["error"], _log(client, run))
            assert done["history"]["steps"] == list(range(1, epochs + 1))
    finally:
        if runner is not None:
            runner.stop()
        proc.kill()
        proc.wait()


def _answers(url: str) -> bool:
    try:
        return httpx.get(f"{url}/api/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


COMMAND = "from badamoa.cli import app; app()"


def _program(*args) -> subprocess.Popen:
    env = {**os.environ, "BADAMOA_NODE_DATA_PORT": "0", "BADAMOA_DOCKER_REGISTRY": "off"}
    return subprocess.Popen([sys.executable, "-c", COMMAND, *map(str, args)], env=env)


@pytest.mark.skipif(os.name == "nt", reason="signals")
@pytest.mark.parametrize(
    ("how", "sleep"),
    [("SIGTERM", 0.4), ("SIGKILL", 0.4), ("SIGKILL", 90)],
    ids=["asked to stop", "killed", "killed in a long epoch"],
)
def test_a_training_on_the_hubs_own_pc_goes_on_after_the_hub_was_off(tmp_path, how, sleep):
    """Its node stops with it: the training's last checkpoint is with the Hub all the same, long before the five
    minutes after which one is sent, and the screen says what happened and from where it goes on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    start = lambda: _program("hub", "run", "--home", tmp_path / "hub", "--host", "127.0.0.1", "--port", port, "--no-open")  # noqa: E731
    proc = start()
    try:
        _until(lambda: _answers(url))
        token = httpx.post(f"{url}/api/setup", json=ADMIN).json()["token"]
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
            (node,) = _until(lambda: client.get("/api/nodes").json(), lambda nodes: nodes and nodes[0]["status"] == "online")
            project = client.post("/api/projects", json={"name": "주차장"}).json()["id"]
            body = {"node_id": node["id"], "path": str(make_yolo(tmp_path / "ds")), "dataset": "street", "version": "v1"}
            job = client.post(f"/api/projects/{project}/imports", json=body).json()["id"]
            read = _until(lambda: client.get(f"/api/jobs/{job}").json(), lambda j: j["status"] == "succeeded")
            client.release = read["result"]["release_id"]
            long = sleep > 1  # it says nothing for longer than this test takes: nothing tells it that it is alone
            run = _start(client, 24, sleep=sleep)
            _under_way(client, run, 1 if long else 3)
        trains = psutil.Process(proc.pid).children(recursive=True)
        asked = time.monotonic()
        proc.send_signal(getattr(signal, how))
        proc.wait(30)
        assert time.monotonic() - asked < 15
        going = lambda: [p for p in trains if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]  # noqa: E731
        if long:
            time.sleep(2)
            assert going()  # with its GPU
        else:
            psutil.wait_procs(trains, timeout=10)
            assert not going()
        proc = start()
        _until(lambda: _answers(url))
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
            stopped = _until(lambda: _see(client, run), lambda r: r["status"] == "failed" and r["can_resume"])
            reached = stopped["checkpoint_epoch"]
            assert "Hub가 꺼지면서" in stopped["error"] and stopped["interrupted"] and reached >= (1 if long else 3)
            assert not going()  # ended before the Hub gives its GPU to another
            assert f"epoch {reached + 1}부터" in stopped["next_step"] and "이어서 실행" in stopped["next_step"]
            if long:
                return
            after = client.post(f"/api/runs/{run['id']}/resume").json()
            done = _until(lambda: _see(client, after), lambda r: r["status"] not in ("running", "queued"))
            assert done["status"] == "succeeded" and done["history"]["steps"] == list(range(reached + 1, 25))
            assert _until(lambda: _see(client, run), lambda r: r["lost"] == "", timeout=20)["can_resume"] is False
            assert f"{after['name']}(으)로 이어서 실행했습니다" in _see(client, run)["next_step"]
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.skipif(os.name == "nt", reason="signals")
def test_a_server_switched_off_hands_in_its_training_first(quick, live_hub, tmp_path):
    token = httpx.post(f"{live_hub}/api/setup", json=ADMIN).json()["token"]
    with httpx.Client(base_url=live_hub, headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
        home = tmp_path / "node"
        home.mkdir()
        join = client.post("/api/nodes/join-tokens", json={}).json()["token"]
        config = node_agent.join(live_hub, join, home, name="far")
        config.save(home)
        proc = _program("node", "run", "--home", home)
        try:
            client.release = _version(client, SimpleNamespace(config=config), tmp_path)
            run = _start(client, 200, sleep=0.3)
            _under_way(client, run, 3)
            proc.send_signal(signal.SIGTERM)
            proc.wait(20)
        finally:
            proc.kill()
            proc.wait()
        stopped = _see(client, run)
        assert stopped["status"] == "failed" and stopped["can_resume"] and stopped["checkpoint_epoch"] >= 3
        assert "MOA 프로그램이 다시 켜지면서" in stopped["error"] and stopped["interrupted"]
        # one that fails by itself points at its log, not at a checkpoint it never had
        by_itself = Job(error="프로세스가 종료 코드 1로 끝났습니다.")
        assert training._next_step(None, None, by_itself, "failed", True, False) == ""


def test_a_second_hub_leaves_the_first_alone(live_hub, tmp_path):
    """Started by mistake while one runs: it must not take the running one's jobs for leftovers and end them."""
    port = live_hub.rsplit(":", 1)[1]
    second = _program("hub", "run", "--home", tmp_path / "second", "--host", "127.0.0.1", "--port", port, "--no-open")
    assert second.wait(30) == 3 and not (tmp_path / "second" / "local-node").exists()


# ---- what the node holds -----------------------------------------------------------------------------------------


class _Hub:
    """Takes requests in, or is away."""

    def __init__(self) -> None:
        self.away, self.taken = False, []

    def _answer(self, what) -> httpx.Response:
        if self.away:
            raise httpx.ConnectError("no route")
        self.taken.append(what)
        return httpx.Response(200, json={})

    def post(self, url, json, timeout):
        return self._answer(json)

    def put(self, url, params, content, timeout):
        return self._answer((params["name"], params.get("step"), content))


def test_reports_and_files_wait_in_order_as_they_were(tmp_path, monkeypatch):
    hub, picture = _Hub(), tmp_path / "out.png"
    sender = trainer.Sender(hub, "/x", tmp_path)
    picture.write_bytes(b"one")
    sender.file(picture, {"step": 1})
    hub.away = True
    with pytest.raises(trainer.HubAway):
        sender.report("epoch", {"epoch": 1})
        sender.flush()
    for step in (2, 3):  # the same file, written again
        picture.write_bytes(b"step %d" % step)
        sender.file(picture, {"step": step})
        sender.report("epoch", {"epoch": step})
    sender.report("info", {"torch": "2"})
    sender.report("epoch", {"epoch": 4})
    hub.away = False
    sender.flush()
    epochs = lambda *n: {"event": "epoch", "data": {"batch": [{"epoch": i} for i in n]}}  # noqa: E731
    assert hub.taken == [
        ("out.png", 1, b"one"), epochs(1, 2, 3), {"event": "info", "data": {"torch": "2"}}, epochs(4),
        ("out.png", 2, b"step 2"), ("out.png", 3, b"step 3"),
    ]  # fmt: skip
    assert not sender.away and not list((tmp_path / "held").iterdir())


def test_a_result_waits_for_the_hub_but_not_for_ever(monkeypatch):
    slept = []
    monkeypatch.setattr(trainer.time, "sleep", slept.append)
    answers = iter([503, 502, "gone", 200])

    def call():
        said = next(answers)
        if said == "gone":
            raise httpx.ReadError("cut")
        return httpx.Response(said)

    assert trainer.until_back(call).status_code == 200 and slept == [1.0, 2.0, 4.0]
    assert trainer.until_back(lambda: httpx.Response(404)).status_code == 404  # refused: no use asking again
    clock = iter(range(0, 10**9, 400))
    monkeypatch.setattr(trainer.time, "monotonic", lambda: next(clock) + 1.0)
    with pytest.raises(RuntimeError, match="넘기지 못했습니다"):  # a Hub that answers, but only with an error of its own
        trainer.until_back(lambda: httpx.Response(500, text="boom"))
