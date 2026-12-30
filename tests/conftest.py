from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from badamoa.hub.app import create_app
from badamoa.hub.config import HubSettings

ADMIN = {"username": "admin", "password": "badamoa-test-pw"}


@pytest.fixture(autouse=True)
def _quiet_nodes(monkeypatch):
    """Node agents in tests: their image port on loopback, any free port (no firewall prompt, no clashes),
    and images received and the work folder kept in the node's own folder, never on a real disk the machine has."""
    from badamoa.node import cache, frames, places

    monkeypatch.setenv("BADAMOA_NODE_DATA_PORT", "0")
    monkeypatch.setenv("BADAMOA_NODE_DATA_HOST", "127.0.0.1")
    monkeypatch.setenv("BADAMOA_DOCKER_REGISTRY", "off")  # a test Hub never makes or adopts a registry container
    monkeypatch.delenv(places.ENV, raising=False)
    monkeypatch.setattr(cache, "choose", lambda home: home / "cache")
    monkeypatch.setattr(places, "choose", lambda home: home)
    monkeypatch.setattr(places, "_chosen", {})
    monkeypatch.setattr(frames, "choose", lambda home: home.parent / frames.FOLDER)


@pytest.fixture
def settings(tmp_path) -> HubSettings:
    return HubSettings(home=tmp_path / "hub", web_dir=tmp_path / "no-web")


@pytest.fixture
def client(settings) -> Iterator:
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def admin(client) -> dict[str, str]:
    """Authorization headers for a freshly created admin."""
    token = client.post("/api/setup", json=ADMIN).json()["token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def live_hub(settings) -> Iterator[str]:
    """A real Hub on a local port (for the Node Agent and MCP-over-HTTP tests)."""
    # its socket is held from here on: a port only looked up could be another process's by the time the Hub takes it
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    settings.port = held.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings), host="127.0.0.1", port=settings.port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [held]}, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{settings.port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/api/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:
        raise RuntimeError("hub did not start")
    yield url
    server.should_exit = True
    # A node's long-poll keeps the server open for up to 20 s; the thread is a daemon on its own port, so move on.
    thread.join(timeout=1)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """On GitHub, name each failed test on the run's page: the log itself is only for those signed in there."""
    if report.failed:
        path, line, _ = report.location
        _tell_github(f"{report.nodeid} ({report.when})", report.longrepr, path, (line or 0) + 1)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """The same for a test file that cannot even be read."""
    if report.failed:
        _tell_github(f"{report.nodeid} (not read)", report.longrepr, report.nodeid, 1)


def _tell_github(what: str, why: object, path: str, line: int) -> None:
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    said = str(getattr(getattr(why, "reprcrash", None), "message", None) or why)[-700:]
    said = said.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    print(f"\n::error file={path},line={line}::{what}: {said}", flush=True)
