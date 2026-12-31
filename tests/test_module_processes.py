"""A module's process ends, with all it started, the moment nobody waits for it: the Hub gave its run up, or the node
was killed and could not stop it."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys

import psutil
import pytest
from sample_data import make_yolo
from test_modules import NAME, call, ended, install, start, until
from test_training import _wait, hub, release  # noqa: F401 (fixtures)

from badamoa.hub.models import Job
from badamoa.node import modules

pytestmark = pytest.mark.skipif(os.name == "nt", reason="kills processes the POSIX way")


def _alive(pids):
    return [p for p in pids if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE]


def _slow(hub, release_id, tmp_path, name="pids", **options):  # noqa: F811
    """A run going on, with the processes of the module and its worker."""
    pids = tmp_path / name
    run_id = start(hub, release_id, act="slow", pids=str(pids), **options)
    family = until(lambda: pids.read_text().split() if pids.exists() else [], lambda found: len(found) == 2)
    return run_id, [int(p) for p in family]


@pytest.mark.parametrize("quiet", [False, True])  # told when it reports, or by the heartbeat when it says nothing
def test_a_run_the_hub_gave_up_ends_on_the_node(hub, release, tmp_path, quiet):  # noqa: F811
    install(hub)
    run_id, family = _slow(hub, release["id"], tmp_path, quiet=quiet)
    assert len(_alive(family)) == 2
    database = hub_database(hub)
    with database.session() as db:  # as the sweep does when a node was silent too long
        job = db.get(Job, call(hub, "runs.get", id=run_id)["job"])
        job.status, job.error = "failed", "노드 연결이 끊겨 작업을 잃었습니다."
    until(lambda: _alive(family), lambda left: not left, timeout=15)
    run = call(hub, "runs.get", id=run_id)
    assert run["state"] == "failed" and "연결이 끊겨" in run["error"]
    # its note goes once both have ended: a moment after they have
    until(lambda: list((hub.node_home / modules.STARTED).glob("*.json")), lambda left: not left, timeout=15)
    assert ended(hub, start(hub, release["id"]))["state"] == "done"  # the server is free again


def hub_database(hub):  # noqa: F811
    from badamoa.hub.db import Database

    return Database(f"sqlite:///{hub.hub_home / 'hub.db'}")


@pytest.fixture
def lone_node(hub, tmp_path):  # noqa: F811
    """A server whose program is a process of its own, which can be killed, with a version registered on it."""
    token = hub.post("/api/nodes/join-tokens", json={}).json()["token"]
    home = tmp_path / "lone"
    home.mkdir()
    code = (
        "import sys; from pathlib import Path; from badamoa.node import agent as a; a.HEARTBEAT_INTERVAL_S = 1.0\n"
        "home = Path(sys.argv[1]); a.NodeAgent(a.already_joined(sys.argv[2], home) or "
        "a.join(sys.argv[2], sys.argv[3], home, name='lone'), home).run_forever()"
    )
    begun = []

    def begin():
        env = {**os.environ, "BADAMOA_NODE_DATA_PORT": "0"}
        begun.append(subprocess.Popen([sys.executable, "-c", code, str(home), str(hub.base_url), token], env=env))
        return begun[-1]

    first = begin()
    nodes = until(lambda: hub.get("/api/nodes").json(), lambda found: any(n["name"] == "lone" for n in found))
    node_id = next(n["id"] for n in nodes if n["name"] == "lone")
    project = hub.post("/api/projects", json={"name": "혼자"}).json()["id"]
    body = {"node_id": node_id, "path": str(make_yolo(tmp_path / "alone")), "dataset": "alone", "version": "v1"}
    job = _wait(hub, hub.post(f"/api/projects/{project}/imports", json=body).json()["id"])
    yield first, begin, node_id, job["result"]["release_id"]
    for proc in begun:
        proc.kill()
        proc.wait()


def _on(hub, node_id, release_id, tmp_path):  # noqa: F811
    was, hub.node_id = hub.node_id, node_id
    try:
        until(lambda: call(hub, "servers.list"), lambda found: any(s["id"] == node_id and s["online"] for s in found))
        return _slow(hub, release_id, tmp_path)
    finally:
        hub.node_id = was


def test_a_killed_node_leaves_no_module(hub, lone_node, tmp_path):  # noqa: F811
    install(hub)
    node, _, node_id, release_id = lone_node
    _, family = _on(hub, node_id, release_id, tmp_path)
    node.send_signal(signal.SIGKILL)
    node.wait()
    until(lambda: _alive(family), lambda left: not left, timeout=10)  # the job's own process saw it go


def test_a_node_started_again_ends_what_is_left(hub, lone_node, tmp_path):  # noqa: F811
    install(hub)
    node, begin, node_id, release_id = lone_node
    home = tmp_path / "lone"
    _, family = _on(hub, node_id, release_id, tmp_path)
    jobs = psutil.Process(node.pid).children()  # the job's process is killed with it: nobody is left to look
    for proc in [node, *jobs]:
        proc.send_signal(signal.SIGKILL)
    node.wait()
    (note,) = (home / modules.STARTED).glob("*.json")
    assert json.loads(note.read_text())["pid"] == family[0] and len(_alive(family)) == 2
    os.kill(family[0], signal.SIGKILL)  # and the module itself: only its worker goes on
    until(lambda: _alive(family[:1]), lambda left: not left, timeout=5)
    assert _alive(family) == family[1:]
    begin()
    until(lambda: _alive(family), lambda left: not left, timeout=20)
    until(lambda: list((home / modules.STARTED).glob("*.json")), lambda left: not left)


def test_someone_elses_process_with_the_same_number_is_left_alone(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        folder = tmp_path / modules.STARTED
        folder.mkdir()
        started = psutil.Process(other.pid).create_time()
        (folder / "a.json").write_text(json.dumps({"pid": other.pid, "started": started - 100}))
        (folder / "b.json").write_text("{half")
        assert modules.end_leftovers(tmp_path) == 0
        assert other.poll() is None and not list(folder.glob("*"))
        (folder / "a.json").write_text(json.dumps({"pid": other.pid, "started": started}))
        assert modules.end_leftovers(tmp_path) == 1
        assert not psutil.pid_exists(other.pid)
    finally:
        other.kill()


def test_a_module_ended_by_the_system_says_so(hub, release):  # noqa: F811
    install(hub)
    failed = ended(hub, start(hub, release["id"], act="killed"))
    assert failed["state"] == "failed"
    assert "강제로 끝났습니다" in failed["error"] and "메모리가 모자라" in failed["error"]
    assert "모델을 불러오는 중" in failed["error"] and NAME not in failed["error"]


@pytest.mark.parametrize(
    ("code", "says"), [(-9, "강제로"), (137, "강제로"), (-11, "신호 11"), (3, "Traceback"), (139, "신호 11")]
)
def test_how_it_ended(code, says):
    assert says in modules._how_it_ended(code, ["Traceback"])
