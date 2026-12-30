"""Installing a module from an https address instead of an uploaded file, and keeping the address (with the key a
closed place asks for) for its next version.

- ``fetch`` starts it in the background and answers with an id; ``progress`` says how far it is. The file goes through
  the same checks and the same install as an uploaded one (``modules.install``); nothing is kept of one that fails.
- Only https. Every address on the way, redirects included, is looked up first, and the connection is made to the
  address that was looked at. One of this machine or of an inner network is refused until the admin says it is meant.
- The key goes to the place it was given for and to no other, also not when that one leads on to another address.
  It is kept in a file of the Hub's own (like ``media.key``; not in an export of the Hub), and no answer, no record
  and no log line has it.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import shutil
import socket
import ssl
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from sqlalchemy.orm import Session

from badamoa.core import modules as module_format

from . import catalog, hub_storage, modules, services
from .config import HubSettings
from .db import Database, iso, utcnow
from .models import HubSetting, User
from .services import ServiceError

log = logging.getLogger("badamoa.hub.modules")

SETTING = "module.source."  # + the module's name: {"url", "host", "inner", "by", "at"}
KEYS = "module.keys"  # in the Hub's home: {module: {"origin", "key"}}, readable by the Hub's account only
MAX_URL = 2000
MAX_KEY = 4096
MAX_REDIRECTS = 5
CONNECT_S = 15.0
SILENT_S = 60.0  # nothing came for this long
TOTAL_S = 2 * 3600.0
CHUNK = 1024 * 256
KEPT_S = 3600.0  # how long the end of one is told

_fetches: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()
_keys_lock = threading.Lock()


class Failed(Exception):
    """Why the file could not be fetched, in words for the admin. ``inner``: the host to confirm first."""

    def __init__(self, message: str, inner: str = "") -> None:
        super().__init__(message)
        self.inner = inner


# ---- the address ----------------------------------------------------------------------------------------------


def _parts(url: str) -> tuple[str, int, str]:
    """(host, port, path with its query) of an address that may be asked."""
    try:
        split = urlsplit(url)
        host, port = (split.hostname or "").rstrip("."), split.port or 443
    except ValueError as e:
        raise Failed("주소의 형식이 올바르지 않습니다.") from e
    if split.scheme.lower() != "https":
        raise Failed("https://로 시작하는 주소만 쓸 수 있습니다.")
    if not host:
        raise Failed("주소의 형식이 올바르지 않습니다.")
    if split.username is not None or split.password is not None:
        raise Failed("주소에 아이디나 비밀번호를 넣지 말고 접근 키 칸에 적으세요.")
    path = (split.path or "/") + (f"?{split.query}" if split.query else "")
    if any(c <= " " or c > "~" for c in path + host):
        raise Failed("주소에 쓸 수 없는 글자가 있습니다. 브라우저에서 복사한 주소를 그대로 붙여 넣으세요.")
    return host, port, path


def _origin(url: str) -> str:
    host, port, _ = _parts(url)
    return f"{host.lower()}:{port}"


def shown(url: str) -> str:
    """An address without what may be a secret in it (what follows ``?``)."""
    split = urlsplit(url)
    return f"https://{split.netloc}{split.path}" + ("?…" if split.query else "")


def _is_inner(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return not ip.is_global or ip.is_multicast


def _look_up(host: str, port: int, confirmed: set[str]) -> list[str]:
    """The addresses to connect to. Any inner one among a name's addresses counts: the next lookup might give it."""
    try:
        found = [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except (OSError, UnicodeError) as e:
        raise Failed(f"{host}을(를) 찾을 수 없습니다. 주소와 Hub PC의 인터넷 연결을 확인하세요.") from e
    if host.lower() not in confirmed and any(_is_inner(a) for a in found):
        raise Failed(f"{host}은(는) 이 PC나 내부망의 주소입니다. 뜻한 곳이 맞으면 확인하고 다시 하세요.", inner=host)
    return list(dict.fromkeys(found))


def _context() -> ssl.SSLContext:
    context = httpx.create_ssl_context()  # the usual public certificates …
    context.load_default_certs()  # … and the system's own, where a company adds its
    return context


class _Connection(http.client.HTTPSConnection):
    """Connected to an address that was looked at, whatever the name leads to a moment later."""

    def __init__(self, host: str, port: int, addresses: list[str], context: ssl.SSLContext) -> None:
        super().__init__(host, port, timeout=CONNECT_S, context=context)
        self._addresses, self._tls = addresses, context

    def _reach(self) -> socket.socket:
        for n, address in enumerate(self._addresses, 1):
            try:
                return socket.create_connection((address, self.port), timeout=CONNECT_S)
            except OSError:
                if n == len(self._addresses):
                    raise
        raise OSError("no address")

    def connect(self) -> None:
        plain = self._reach()
        try:
            self.sock = self._tls.wrap_socket(plain, server_hostname=self.host)
        except BaseException:
            plain.close()
            raise
        self.sock.settimeout(SILENT_S)


# ---- getting the file -----------------------------------------------------------------------------------------


def _refusal(status: int, keyed: bool) -> str:
    if status in (401, 403):
        return (
            "접근할 수 없습니다. 접근 키가 틀렸거나 기한이 지났거나, 이 파일을 볼 권한이 없습니다."
            if keyed
            else "접근할 수 없습니다. 누구나 받을 수 있는 곳이 아니면 접근 키를 함께 적으세요."
        )
    if status in (404, 410):
        return (
            "그 주소에 파일이 없습니다. 비공개로 둔 곳은 접근 키가 없거나 틀려도 이렇게 답합니다. "
            "GitHub의 비공개 릴리스라면 웹 화면의 주소가 아니라 파일의 API 주소"
            "(https://api.github.com/repos/소유자/저장소/releases/assets/번호)를 적으세요."
        )
    if status >= 500:
        return f"파일이 있는 서버가 지금 답하지 못합니다 ({status}). 잠시 뒤에 다시 하세요."
    return f"파일이 있는 서버가 {status}(으)로 답했습니다."


def download(url: str, key: str, target: Path, confirmed: set[str], room: int, told: dict[str, Any]) -> None:
    """The file at ``url`` into ``target``. ``room``: bytes it may take on this disk; ``told``: the progress."""
    context, started, given_for = _context(), time.monotonic(), _origin(url)
    for _ in range(MAX_REDIRECTS + 1):
        host, port, path = _parts(url)
        connection = _Connection(host, port, _look_up(host, port, confirmed), context)
        headers = {"Accept": "application/octet-stream", "User-Agent": "BADAMOA", "Accept-Encoding": "identity"}
        keyed = bool(key) and _origin(url) == given_for
        if keyed:
            headers["Authorization"] = f"Bearer {key}"
        try:
            connection.request("GET", path, headers=headers)
            reply = connection.getresponse()
            if reply.status in (301, 302, 303, 307, 308):
                url = urljoin(url, reply.getheader("Location") or "")
                continue
            if reply.status != 200:
                raise Failed(_refusal(reply.status, keyed))
            return _save(reply, target, room, told, started)
        except Failed:
            raise
        except ssl.SSLCertVerificationError as e:
            raise Failed(f"{host}의 보안 인증서를 믿을 수 없어 받지 않았습니다 ({e.verify_message}).") from e
        except TimeoutError as e:
            raise Failed(f"{host}이(가) 제때 답하지 않았습니다. 잠시 뒤에 다시 하세요.") from e
        except (OSError, http.client.HTTPException) as e:
            raise Failed(f"{host}에서 받다가 연결이 끊겼거나 연결하지 못했습니다 ({type(e).__name__}).") from e
        finally:
            connection.close()
    raise Failed("주소가 다른 곳으로 계속 넘어가 받지 못했습니다.")


def _save(reply: http.client.HTTPResponse, target: Path, room: int, told: dict[str, Any], started: float) -> None:
    said = reply.getheader("Content-Length") or ""
    total = int(said) if said.isdigit() else 0
    limit = module_format.MAX_FILE_BYTES
    big = f"파일이 너무 큽니다. 모듈 파일은 {limit / 1024**3:.3g} GB까지입니다."
    full = "Hub의 디스크에 모듈을 둘 자리가 모자랍니다."
    if total > limit:
        raise Failed(big)
    if 2 * total > room:  # as it arrives, then in the storage
        raise Failed(full)
    told.update(total=total)
    size = 0
    with target.open("wb") as out:
        while chunk := reply.read(CHUNK):
            size += len(chunk)
            if size > limit:
                raise Failed(big)
            if 2 * size > room:
                raise Failed(full)
            if told.get("stop"):
                raise Failed("그만두었습니다.")
            if time.monotonic() - started > TOTAL_S:
                raise Failed(f"{TOTAL_S / 3600:.2g}시간 안에 다 받지 못해 그만두었습니다.")
            out.write(chunk)
            told.update(bytes=size)
    if size == 0:
        raise Failed("빈 파일입니다.")
    if total and size != total:
        raise Failed("다 받기 전에 연결이 끊겼습니다. 다시 하세요.")
    if "text/html" in (reply.getheader("Content-Type") or "").lower():
        where = "파일을 바로 받는 주소인지, 로그인이 필요한 곳인지 확인하세요."
        raise Failed(f"모듈 파일이 아니라 웹 페이지가 왔습니다. {where}")


# ---- what is kept for the next version ------------------------------------------------------------------------


def _read_keys(settings: HubSettings) -> dict[str, dict[str, str]]:
    try:
        found = json.loads((Path(settings.home) / KEYS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _keep_key(settings: HubSettings, name: str, origin: str, key: str) -> None:
    """Keep a module's key for one place ("" forgets it)."""
    with _keys_lock:
        keys = _read_keys(settings)
        if key:
            keys[name] = {"origin": origin, "key": key}
        elif keys.pop(name, None) is None:
            return
        path = Path(settings.home) / KEYS
        handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".module-", suffix=".part")  # only this account reads it
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                json.dump(keys, out)
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)


def source(db: Session, settings: HubSettings, name: str) -> dict[str, Any] | None:
    """What an admin sees of the address kept for a module: never the key, only that there is one."""
    row = db.get(HubSetting, SETTING + name)
    if row is None or not (row.value or {}).get("url"):
        return None
    return {"address": shown(row.value["url"]), "key": name in _read_keys(settings)}


def forget(db: Session, settings: HubSettings, name: str) -> None:
    row = db.get(HubSetting, SETTING + name)
    if row is not None:
        db.delete(row)
    _keep_key(settings, name, "", "")


def _keep(db: Session, settings: HubSettings, user: User, name: str, url: str, key: str, inner: set[str]) -> None:
    value = {"url": url, "host": _parts(url)[0], "inner": sorted(inner), "by": user.username, "at": iso(utcnow())}
    row = db.get(HubSetting, SETTING + name)
    if row is None:
        db.add(HubSetting(key=SETTING + name, value=value))
    else:
        row.value = value
    _keep_key(settings, name, _origin(url), key)


# ---- one install by address -----------------------------------------------------------------------------------


def fetch(
    database: Database, settings: HubSettings, user_id: str, *, url: str = "", key: str = "", keep: bool = False,
    inner: str = "", name: str = "",
) -> dict[str, Any]:  # fmt: skip
    """Start installing the module at ``url``, or the next version of the module ``name`` from its kept address.
    ``inner``: a host of this machine or an inner network the admin said is meant."""
    url, key = url.strip(), key.strip()
    confirmed = {h.strip().lower() for h in inner.split(",") if h.strip()}
    with database.session() as db:
        user = db.get(User, user_id)
        services.require_admin(user)
        if name and not url:
            modules.get(db, name)
            row = db.get(HubSetting, SETTING + name)
            if row is None or not (row.value or {}).get("url"):
                raise ServiceError(404, "이 모듈의 주소를 보관하고 있지 않습니다. 주소를 적으세요.")
            url, keep = str(row.value["url"]), True
            confirmed |= set(row.value.get("inner") or [])
            kept = _read_keys(settings).get(name) or {}
            if not key and kept.get("origin") == _origin(url):
                key = kept["key"]
    if not url or len(url) > MAX_URL:
        raise ServiceError(400, "모듈 파일의 주소를 적으세요.")
    if len(key) > MAX_KEY or any(c <= " " or c > "~" for c in key):
        raise ServiceError(400, "접근 키에 쓸 수 없는 글자가 있습니다. 앞뒤의 빈칸 없이 그대로 붙여 넣으세요.")
    try:
        _parts(url)
    except Failed as e:
        raise ServiceError(400, str(e)) from e
    told: dict[str, Any] = {
        "id": uuid.uuid4().hex, "home": str(settings.home), "state": "running", "step": "download", "bytes": 0, "total": 0,
        "host": urlsplit(url).hostname, "error": "", "inner": "", "module": None, "ended": 0.0,
    }  # fmt: skip
    with _lock:
        if any(f["state"] == "running" and f["home"] == str(settings.home) for f in _fetches.values()):
            raise ServiceError(409, "다른 모듈을 받고 있습니다. 끝난 뒤에 하세요.")
        for old in [i for i, f in _fetches.items() if f["ended"] and time.monotonic() - f["ended"] > KEPT_S]:
            del _fetches[old]
        _fetches[told["id"]] = told
    args = (database, settings, user_id, url, key, keep, confirmed, name, told)
    threading.Thread(target=_work, args=args, name="module-fetch", daemon=True).start()
    return progress(settings, told["id"])


def progress(settings: HubSettings, fetch_id: str) -> dict[str, Any]:
    told = _fetches.get(fetch_id)
    if told is None or told["home"] != str(settings.home):
        raise ServiceError(404, "받던 기록이 없습니다. Hub가 다시 켜졌으면 처음부터 다시 하세요.")
    return {k: told[k] for k in ("id", "state", "step", "host", "bytes", "total", "error", "inner", "module")}


def stop(settings: HubSettings, fetch_id: str) -> None:
    progress(settings, fetch_id)
    _fetches[fetch_id]["stop"] = True


def _work(
    database: Database, settings: HubSettings, user_id: str, url: str, key: str, keep: bool, confirmed: set[str], name: str,
    told: dict[str, Any],
) -> None:  # fmt: skip
    incoming = settings.storage_dir / "incoming"
    temp: Path | None = None
    try:
        incoming.mkdir(parents=True, exist_ok=True)
        handle, path = tempfile.mkstemp(dir=incoming, suffix=".part")
        os.close(handle)
        temp = Path(path)
        room = shutil.disk_usage(settings.storage_dir).free - hub_storage.keep_free(settings)
        download(url, key, temp, confirmed, room, told)
        told.update(step="install")
        try:
            manifest = module_format.read(temp)
        except module_format.ModuleError as e:
            raise Failed(str(e)) from e
        if name and manifest.name != name:
            raise Failed(f"그 주소의 파일은 다른 모듈({manifest.title})입니다. 지금 쓰는 것은 그대로 두었습니다.")
        with database.session() as db:
            user = db.get(User, user_id)  # still an admin: the install asks again
            row = modules.install(db, user, settings, catalog.storage_for(str(settings.storage_dir)), temp)
            if keep:
                _keep(db, settings, user, row.name, url, key, confirmed)
            services.audit(db, user_id, "ui", "module.fetch", row.name, host=_parts(url)[0], kept=keep)
            db.flush()
            told["module"] = modules.view(db, settings, row)
        told.update(state="done")
    except Failed as e:
        told.update(state="failed", error=str(e), inner=e.inner)
    except ServiceError as e:
        told.update(state="failed", error=e.message)
    except Exception as e:  # noqa: BLE001 - told by its kind only: its words may hold the address
        log.error("a module could not be installed from an address: %s", type(e).__name__)
        told.update(state="failed", error=f"설치하지 못했습니다 ({type(e).__name__}). Hub의 디스크를 확인하고 다시 하세요.")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
        told["ended"] = time.monotonic()
