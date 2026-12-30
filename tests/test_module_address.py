"""Installing a module from an https address: against a small server of the test's own, with a certificate of its own.

It answers under two names, ``files.test`` (where the key is for) and ``store.test`` (where that one leads on to), as a
place that keeps releases does. Both are this machine, so an admin has to say the address is meant.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from test_modules import NAME, bundle

from badamoa.core import modules as module_format
from badamoa.hub import module_sources

KEY = "ghp-very-secret-key"
INNER = "files.test,store.test"


def _certificate(folder):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.datetime.now(datetime.UTC)
    names = [x509.DNSName(n) for n in ("files.test", "store.test")]
    made = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    plain = serialization.NoEncryption()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, plain)
    path = folder / "cert.pem"
    path.write_bytes(pem + made.public_bytes(serialization.Encoding.PEM))
    return path


@pytest.fixture
def place(tmp_path, monkeypatch):
    """The server: ``place.asked`` is what it was asked, ``place.file`` what it gives out."""

    class Answer(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status, body=b"", **headers):
            self.send_response(status)
            for name, value in {"Content-Length": str(len(body)), **headers}.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            host = self.headers["Host"].split(":")[0]
            server.asked.append((host, self.path, self.headers.get("Authorization"), self.headers.get("Accept")))
            path = self.path.split("?")[0]
            there = f"https://store.test:{server.server_port}"
            if path == "/open":
                return self._send(200, server.file)
            if path == "/closed":  # as a private release's file: somewhere else, by an address that is a secret itself
                if self.headers.get("Authorization") != f"Bearer {KEY}":
                    return self._send(404)
                return self._send(302, Location=f"{there}/open?signature=also-secret")
            if path == "/denied":
                return self._send(401)
            if path == "/page":
                return self._send(200, b"<html>login</html>", Content_Type="text/html")
            if path == "/round":
                return self._send(302, Location="/round")
            if path == "/plain":
                return self._send(302, Location=f"http://store.test:{server.server_port}/open")
            if path == "/cut":
                self.send_response(200)
                self.send_header("Content-Length", str(len(server.file)))
                self.end_headers()
                return self.wfile.write(server.file[: len(server.file) // 2])
            if path == "/endless":  # says nothing of its size
                self.send_response(200)
                self.end_headers()
                try:
                    while True:
                        self.wfile.write(b"x" * 65536)
                except OSError:
                    return None
            return self._send(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    server.asked, server.file = [], bundle()
    cert = _certificate(tmp_path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"https://files.test:{server.server_port}"

    known = socket.getaddrinfo
    here = {"files.test": "127.0.0.1", "store.test": "127.0.0.1", "gone.test": None}

    def look_up(host, *args, **kwargs):
        if host in here:
            if here[host] is None:
                raise socket.gaierror("no such name")
            host = here[host]
        return known(host, *args, **kwargs)

    monkeypatch.setattr(module_sources.socket, "getaddrinfo", look_up)
    monkeypatch.setattr(module_sources, "_context", lambda: ssl.create_default_context(cafile=cert))
    yield server
    server.shutdown()
    server.server_close()


def _fetch(client, admin, **body):
    """Ask for it and wait: how it ended."""
    asked = client.post("/api/modules/_address", json=body, headers=admin)
    assert asked.status_code == 200, asked.text
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        told = client.get(f"/api/modules/_address/{asked.json()['id']}", headers=admin).json()
        if told["state"] != "running":
            return told
        time.sleep(0.02)
    raise AssertionError(f"still {told}")


def _nothing_left(client, admin, settings):
    assert client.get("/api/modules", headers=admin).json() == []
    assert not list((settings.storage_dir / "incoming").glob("*"))
    assert not [p for p in (settings.storage_dir / "blobs").rglob("*") if p.is_file()]
    assert not (settings.home / module_sources.KEYS).exists()


def test_a_module_from_an_open_address_is_installed_as_an_uploaded_one(client, admin, settings, place):
    done = _fetch(client, admin, url=f"{place.url}/open", inner=INNER)
    assert done["state"] == "done" and done["bytes"] == done["total"] == len(place.file), done
    assert done["module"]["name"] == NAME and done["module"]["enabled"]
    (row,) = client.get("/api/modules", headers=admin).json()
    assert row["version"] == "1.0.0" and row["source"] is None and row["installed_by"] == "admin"  # not asked to keep it
    assert place.asked == [("files.test", "/open", None, "application/octet-stream")]
    assert not list((settings.storage_dir / "incoming").glob("*"))
    assert client.get("/api/modules/_address/nope", headers=admin).status_code == 404


def test_the_key_goes_to_its_place_only_and_is_told_to_nobody(client, admin, settings, place, caplog):
    caplog.set_level(logging.DEBUG)
    done = _fetch(client, admin, url=f"{place.url}/closed", key=KEY, keep=True, inner=INNER)
    assert done["state"] == "done", done
    assert [(host, key) for host, _, key, _ in place.asked] == [("files.test", f"Bearer {KEY}"), ("store.test", None)]

    kept = settings.home / module_sources.KEYS
    assert KEY in kept.read_text() and (os.name == "nt" or kept.stat().st_mode & 0o077 == 0)
    listed = client.get("/api/modules", headers=admin)
    assert listed.json()[0]["source"] == {"address": f"{place.url}/closed", "key": True}
    client.post("/api/users", json={"username": "worker", "password": "badamoa-test-pw", "role": "member"}, headers=admin)
    login = client.post("/api/auth/login", json={"username": "worker", "password": "badamoa-test-pw"}).json()
    member = {"Authorization": f"Bearer {login['token']}"}
    assert "source" not in client.get("/api/modules", headers=member).json()[0]
    with client.app.state.hub.db.session() as db:
        rows = db.connection().exec_driver_sql("select detail from audit_logs").scalars().all()
        rows += db.connection().exec_driver_sql("select value from hub_settings").scalars().all()
    everything = json.dumps([done, listed.json(), rows]) + caplog.text
    assert KEY not in everything and "also-secret" not in everything

    # ---- the next version from the address that was kept, with its key
    place.asked.clear()
    place.file = bundle({'"1.0.0"': '"1.1.0"'})
    newer = _fetch(client, admin, name=NAME)
    assert newer["state"] == "done" and newer["module"]["version"] == "1.1.0", newer
    assert place.asked[0][2] == f"Bearer {KEY}" and place.asked[1][2] is None
    # an address elsewhere for the same module: the kept key is not for it
    place.asked.clear()
    elsewhere = _fetch(client, admin, name=NAME, url=f"https://store.test:{place.server_port}/open", inner=INNER)
    assert elsewhere["state"] == "done" and place.asked[0][2] is None
    # another module at the address: what is there stays
    place.file = bundle({'"fake-labeler"': '"other-labeler"'})
    other = _fetch(client, admin, name=NAME)
    assert other["state"] == "failed" and "다른 모듈" in other["error"]
    assert [m["name"] for m in client.get("/api/modules", headers=admin).json()] == [NAME]

    # ---- forgotten when asked, and with the module
    assert client.delete(f"/api/modules/{NAME}/address", headers=admin).status_code == 200
    assert KEY not in kept.read_text() and client.get("/api/modules", headers=admin).json()[0]["source"] is None
    assert client.post("/api/modules/_address", json={"name": NAME}, headers=admin).status_code == 404
    place.file = bundle()
    assert _fetch(client, admin, url=f"{place.url}/closed", key=KEY, keep=True, inner=INNER)["state"] == "done"
    assert client.delete(f"/api/modules/{NAME}", headers=admin).status_code == 200 and KEY not in kept.read_text()


def test_each_way_it_can_fail_is_said_and_leaves_nothing(client, admin, settings, place, monkeypatch):
    fails = lambda path, **more: _fetch(client, admin, url=place.url + path, inner=INNER, keep=True, **more)  # noqa: E731
    for path, more, why in [
        ("/closed", {"key": "wrong"}, "파일이 없습니다"),
        ("/closed", {}, "접근 키가 없거나"),
        ("/denied", {"key": "wrong"}, "접근 키가 틀렸거나"),
        ("/denied", {}, "접근 키를 함께"),
        ("/nothing", {}, "파일이 없습니다"),
        ("/page", {}, "웹 페이지"),
        ("/round", {}, "계속 넘어가"),
        ("/plain", {}, "https://로 시작하는"),
        ("/cut", {}, "연결이 끊겼"),
    ]:
        told = fails(path, **more)
        assert told["state"] == "failed" and why in told["error"], (path, told)
        _nothing_left(client, admin, settings)
    told = _fetch(client, admin, url="https://gone.test/m.moamod")
    assert told["state"] == "failed" and "찾을 수 없습니다" in told["error"]

    # ---- a file that is no module, and one of a contract this Hub does not know
    place.file = b"not a zip"
    assert "아니거나" in fails("/open")["error"]
    _nothing_left(client, admin, settings)
    place.file = bundle({"contract = 1": "contract = 2"})
    newer = fails("/open")
    assert newer["state"] == "done" and not newer["module"]["enabled"] and "규격 2번" in newer["module"]["problem"]
    client.delete(f"/api/modules/{NAME}", headers=admin)

    # ---- too big: by what it says of itself, and by what comes when it says nothing
    monkeypatch.setattr(module_format, "MAX_FILE_BYTES", 200_000)
    assert "너무 큽니다" in fails("/endless")["error"]
    place.file = b"x" * 300_000
    assert "너무 큽니다" in fails("/open")["error"]
    monkeypatch.setattr(module_sources, "TOTAL_S", -1.0)
    place.file = b"x" * 1000
    assert "시간 안에" in fails("/open")["error"]
    _nothing_left(client, admin, settings)

    # ---- a certificate nobody vouches for
    monkeypatch.setattr(module_sources, "_context", ssl.create_default_context)
    assert "인증서" in fails("/open")["error"]


def test_only_admins_only_https_and_inner_addresses_only_when_meant(client, admin, settings, place):
    client.post("/api/users", json={"username": "worker", "password": "badamoa-test-pw", "role": "member"}, headers=admin)
    login = client.post("/api/auth/login", json={"username": "worker", "password": "badamoa-test-pw"}).json()
    member = {"Authorization": f"Bearer {login['token']}"}
    body = {"url": f"{place.url}/open", "inner": INNER}
    assert client.post("/api/modules/_address", json=body).status_code == 401
    assert client.post("/api/modules/_address", json=body, headers=member).status_code == 403
    assert client.get("/api/modules/_address/x", headers=member).status_code == 403
    assert client.delete(f"/api/modules/{NAME}/address", headers=member).status_code == 403

    def refused(**body):
        resp = client.post("/api/modules/_address", json=body, headers=admin)
        assert resp.status_code == 400, resp.text
        return resp.json()["detail"]

    assert "https" in refused(url="http://files.test/m.moamod") and "https" in refused(url="file:///etc/passwd")
    assert "접근 키 칸" in refused(url="https://me:pw@files.test/m.moamod")
    assert "주소를 적으세요" in refused(url="") and "접근 키" in refused(url=place.url, key="a\nHost: x")
    assert place.asked == []

    # ---- this machine or the inner network: not even asked before the admin says it is meant, on every step
    told = _fetch(client, admin, url=f"{place.url}/open")
    assert told["state"] == "failed" and told["inner"] == "files.test" and place.asked == []
    for address in ("https://127.0.0.1/x", "https://10.0.0.7/x", "https://169.254.169.254/x", "https://[::1]/x"):
        assert _fetch(client, admin, url=address)["inner"], address
    told = _fetch(client, admin, url=f"{place.url}/closed", key=KEY, inner="files.test")
    assert told["state"] == "failed" and told["inner"] == "store.test" and len(place.asked) == 1
    _nothing_left(client, admin, settings)
