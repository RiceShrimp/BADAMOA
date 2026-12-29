"""Module jobs (``module.run``): ask an installed module what it can do here, or run it over a version's images.

    1. get the module's file (kept by hash, unpacked once) and its environment (``envs``, built on first use)
    2. for a run, write ``images.jsonl``: where each image is on this server and its labels now
    3. start the entry point with a config file, in a process of its own without the node's credentials
    4. pass its progress on; everything else it prints is the job's log
    5. send its result to the Hub in batches, which checks every line

The module knows nothing of BADAMOA: files, ``@@module`` lines and its exit code are all that passes
(docs/MODULES.md). Images and labels are only read.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any

import httpx
import psutil

from badamoa.core import modules as module_format

from . import cache as image_cache
from . import envs, places, trainer

EVENT_PREFIX = "@@module "
REPORT_EVERY_S = 1.0
SEND_ROWS = 500
SEND_BYTES = 8 * 1024**2
LAST_LINES = 5  # of its output, shown when it ends badly without saying why
ORPHAN_WAIT_S = 5.0  # for output still coming from what a module that ended left running
WATCH_EVERY_S = 1.0  # is the node that started this job still there
STARTED = "module-processes"  # under the node's home: which processes run a module, to end those a crash left
MARK = "BADAMOA_MODULE_JOB"  # in the environment of a module and of all it starts: the job they belong to


class _Refused(RuntimeError):
    """The Hub turned something down, with why."""


def _post(client: httpx.Client, url: str, body: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
    resp = trainer.send(client.post, url, json=body, timeout=timeout)
    if resp.status_code != 200:
        try:
            why = str(resp.json().get("detail") or resp.text)
        except ValueError:
            why = resp.text
        raise _Refused(why[:2000])
    return resp.json()


def code_dir(client: httpx.Client, base: str, where: places.Places, module: dict[str, Any]) -> Path:
    """The folder holding the module's files on this node: unpacked once per file, found by its hash."""
    digest = str(module["sha256"])
    found = where.find("cache", "templates", digest)
    if (found / module_format.MANIFEST).is_file():
        return found
    folder = where.templates / digest
    folder.parent.mkdir(parents=True, exist_ok=True)
    download = folder.with_name(f"{digest}.{os.getpid()}.zip.part")
    staging = folder.with_name(f"{digest}.{os.getpid()}.part")
    print(f"모듈 {module.get('title')} {module.get('version')}을(를) Hub에서 받습니다.", flush=True)
    try:
        sha = hashlib.sha256()
        with client.stream("GET", f"{base}/bundle", timeout=3600) as resp:
            if resp.status_code != 200:
                resp.read()
                raise RuntimeError(f"모듈 파일을 받지 못했습니다 ({resp.status_code}): {resp.text[:300]}")
            with download.open("wb") as out:
                for chunk in resp.iter_bytes(1024 * 1024):
                    sha.update(chunk)
                    out.write(chunk)
        if sha.hexdigest() != digest:
            raise RuntimeError("Hub에서 받은 모듈 파일의 해시가 맞지 않습니다.")
        shutil.rmtree(staging, ignore_errors=True)
        module_format.unpack(download, staging)
        try:
            staging.rename(folder)
        except OSError:  # another job unpacked it first
            if not (folder / module_format.MANIFEST).is_file():
                raise
    finally:
        download.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    return folder


def _turned_size(path: Path) -> tuple[int, int] | None:
    """The width and height people see of a photo stored on its side (EXIF); None for any other image, whose
    registered size is right. (A photo registered by an older node has them as stored.)"""
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    from PIL import Image

    try:
        with Image.open(path) as image:
            return (image.height, image.width) if image.getexif().get(0x0112) in (5, 6, 7, 8) else None
    except (OSError, ValueError):
        return None


def _write_images(client: httpx.Client, base: str, target: Path, received: Path) -> tuple[int, int]:
    """``images.jsonl``: the version's images that are here, each with its labels by class name (null: nobody
    labelled it yet). Returns how many, and how many could not be found."""
    header, items = trainer.manifest_stream(client, base)
    names = {int(c["id"]): str(c["name"]) for c in header["classes"]}
    placed = missing = 0

    def look(item: dict[str, Any]) -> tuple[dict[str, Any], Path | None, tuple[int, int] | None]:
        root = header["locations"].get(str(item.get("location_id")))
        if root:
            path = Path(root).expanduser() / item["rel_path"]
        else:  # registered on another server: the copy received by its hash
            path = received / image_cache.rel_of(item["sha256"], Path(item["rel_path"]).suffix)
        try:
            here = path.stat().st_size == item["bytes"]
        except OSError:
            here = False
        return item, path if here else None, _turned_size(path) if here else None

    with target.open("w", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=8) as pool:
        while page := list(islice(items, 1000)):
            for item, path, turned in pool.map(look, page):
                if path is None:  # moved, deleted or replaced since it was registered
                    missing += 1
                    continue
                labels = None
                if item["state"] != "unlabelled":
                    labels = [[names[int(b[0])], *b[1:5]] for b in item["boxes"] or [] if int(b[0]) in names]
                w, h = turned or (item["width"], item["height"])
                line = {"id": str(item["id"]), "path": str(path), "w": w, "h": h, "labels": labels}
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                placed += 1
    name = f"{header['dataset']} {header['version']}"
    note = f" (이 서버에서 찾지 못한 이미지 {missing:,}장은 건너뜀)" if missing else ""
    print(f"{name}의 이미지 {placed:,}장{note}.", flush=True)
    return placed, missing


# ---- the module's process ------------------------------------------------------------------------


def _end_group(proc: subprocess.Popen) -> None:
    """The module, if it still runs, and whatever it started and left behind: its children, their children, and the
    process group of its own it runs in."""
    try:
        family = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        family = []
    if proc.poll() is None:
        proc.kill()
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for child in family:  # one that made a group of its own
        try:
            child.kill()
        except psutil.Error:
            pass


def _remember(home: Path, job_id: str, proc: subprocess.Popen) -> Path | None:
    """Write down which process runs this job's module: its number and when it started, for that number may be
    someone else's by the time a node looks again."""
    note = home / STARTED / f"{job_id}.json"
    try:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps({"pid": proc.pid, "started": psutil.Process(proc.pid).create_time()}), encoding="utf-8")
    except (OSError, psutil.Error):
        return None
    return note


def end_leftovers(home: Path) -> int:
    """At a node's start: end the modules a node that was killed left running, with everything they started. The
    Hub has given those jobs up. Returns how many processes were ended."""
    notes = list((home / STARTED).glob("*.json"))
    if not notes:
        return 0
    found: dict[int, psutil.Process] = {}
    for note in notes:
        try:
            said = json.loads(note.read_text(encoding="utf-8"))
            proc = psutil.Process(int(said["pid"]))
            if abs(proc.create_time() - float(said["started"])) < 1:
                found.update({p.pid: p for p in [proc, *proc.children(recursive=True)]})
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            continue
    jobs = {note.stem for note in notes}
    for proc in psutil.process_iter():  # what a module that ended itself left behind
        try:
            if proc.environ().get(MARK) in jobs:
                found[proc.pid] = proc
        except (psutil.Error, OSError):  # someone else's, or gone
            continue
    found.pop(os.getpid(), None)
    for proc in found.values():
        try:
            proc.kill()  # (psutil looks at the start time once more)
        except psutil.Error:
            pass
    psutil.wait_procs(list(found.values()), timeout=5)
    for note in notes:
        note.unlink(missing_ok=True)
    return len(found)


class _Watch:
    """Ends the module when nobody waits for it any more: the node that started this job is gone (killed: it could
    not say so), or the Hub gave the job up. ``why`` says which."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self.why = ""
        self._ended = threading.Event()
        try:
            self._node: psutil.Process | None = psutil.Process(os.getppid())
        except psutil.Error:
            self._node = None
        self._parent = os.getppid()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while not self._ended.wait(WATCH_EVERY_S):
            if os.getppid() != self._parent or (self._node is not None and not self._node.is_running()):
                return self.end("이 작업을 시작한 노드 프로그램이 꺼져 모듈을 끝냈습니다.")

    def end(self, why: str) -> None:
        self.why = self.why or why
        _end_group(self._proc)

    def close(self) -> None:
        self._ended.set()


class _Reporter:
    """Passes the newest progress and preview on, about once a second however often the module says them."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client, self._url = client, url
        self._lock = threading.Lock()
        self._waiting: dict[str, Any] = {}
        self.refused: Callable[[str], None] | None = None  # told when the Hub does not know this run as running
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def note(self, kind: str, event: dict[str, Any]) -> None:
        with self._lock:
            self._waiting[kind] = event

    def _loop(self) -> None:
        while not self._ended.wait(REPORT_EVERY_S):
            self._flush()

    def _flush(self) -> None:
        with self._lock:
            body, self._waiting = self._waiting, {}
        if body:
            try:
                resp = self._client.post(self._url, json=body, timeout=30)
            except httpx.HTTPError:
                return  # the next one says more anyway
            if resp.status_code == 404 and self.refused is not None:
                self.refused("Hub가 이 작업을 이미 끝난 것으로 처리해 모듈을 끝냈습니다.")

    def close(self) -> None:
        self._ended.set()
        self._thread.join(timeout=35)
        self._flush()


def _start(entrypoint: str, python: Path, config_path: Path, code: Path, gpu: bool, job_id: str = "") -> subprocess.Popen:
    command = trainer.command_for(entrypoint, python, config_path)
    plain = {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "NO_COLOR": "1", MARK: job_id}
    if not gpu:
        plain["CUDA_VISIBLE_DEVICES"] = ""  # no GPU was reserved for it: it sees none, whatever it tries
    try:
        return subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=envs.code_env(plain),  # never the node's credentials
            cwd=code,
            start_new_session=os.name != "nt",
        )
    except OSError as e:
        raise RuntimeError(f"모듈의 명령을 실행하지 못했습니다 ({command[0]}): {e}") from e


def _follow(proc: subprocess.Popen, reporter: _Reporter | None, wanted: str) -> dict[str, Any]:
    """Read the module's output to its end and return the event it had to say (``wanted``)."""
    said: dict[str, Any] = {}
    problem = ""
    last: list[str] = []

    def read() -> None:
        nonlocal problem
        assert proc.stdout is not None
        shown = 0.0
        for raw in proc.stdout:
            line = trainer.ANSI.sub("", raw).rstrip()
            if not line.startswith(EVENT_PREFIX):
                if not line.strip():
                    continue
                if trainer.PROGRESS.search(line) and "100%" not in line:  # a bar redrawn many times a second
                    if time.monotonic() - shown < trainer.PROGRESS_EVERY_S:
                        continue
                    shown = time.monotonic()
                last.append(line)
                del last[:-LAST_LINES]
                print(line, flush=True)
                continue
            try:
                event = json.loads(line[len(EVENT_PREFIX) :])
            except ValueError:
                print(f"읽을 수 없는 이벤트를 건너뜁니다: {line[:200]}", flush=True)
                continue
            if not isinstance(event, dict):
                continue
            kind = event.pop("event", "")
            if kind == wanted:
                said.clear()
                said.update(event)
            elif kind == "error":
                problem = str(event.get("message") or "")
                print(f"모듈: {problem}", flush=True)
            elif kind in ("progress", "live") and reporter is not None:
                reporter.note(kind, event)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    code = proc.wait()
    reader.join(timeout=ORPHAN_WAIT_S)  # what it printed last; a child it left may hold the pipe open
    _end_group(proc)
    reader.join(timeout=ORPHAN_WAIT_S)
    if code != 0:
        raise RuntimeError(problem or _how_it_ended(code, last))
    if not said:
        raise RuntimeError(f"모듈이 결과({wanted})를 알리지 않고 끝났습니다.")
    return said


def _how_it_ended(code: int, last: list[str]) -> str:
    """Why a module that said nothing itself ended badly, with what it printed last."""
    lines = " / ".join(last)
    number = -code if code < 0 else code - 128 if code in (137, 139, 134) else 0  # a shell reports 128 + the signal
    if number == 9:
        why = "모듈이 강제로 끝났습니다. 서버의 메모리가 모자라 시스템이 멈췄을 수 있습니다."
    elif number:
        why = f"모듈이 갑자기 끝났습니다 (신호 {number})."
    else:
        return lines or f"모듈이 종료 코드 {code}로 끝났습니다."
    return f"{why} 마지막 출력: {lines}" if lines else why


# ---- its result ----------------------------------------------------------------------------------


def _lines(out: Path, name: Any, what: str) -> Iterator[dict[str, Any]]:
    """The lines of a result file, which has to lie in the folder the module was given."""
    path = (out / str(name or "")).resolve()
    if not name or out.resolve() not in path.parents or not path.is_file():
        raise RuntimeError(f"모듈의 결과 파일({what})이 없습니다: {name}")
    with path.open(encoding="utf-8") as f:
        try:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as e:
                    raise RuntimeError(f"모듈의 결과가 규격과 다릅니다: {path.name} {n}번째 줄이 JSON이 아닙니다.") from e
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    raise RuntimeError(f"모듈의 결과가 규격과 다릅니다: {path.name} {n}번째 줄에 이미지 id가 없습니다.")
                yield row
        except UnicodeDecodeError as e:
            raise RuntimeError(f"모듈의 결과가 규격과 다릅니다: {path.name}이 UTF-8이 아닙니다.") from e


def _send_result(client: httpx.Client, base: str, out: Path, files: dict[str, Any]) -> int:
    """Send the lines in batches; returns how many the Hub kept. What it has no place for is named once."""
    findings: dict[str, list[dict[str, Any]]] = {}
    if files.get("findings"):
        for found in _lines(out, files["findings"], "findings"):
            findings.setdefault(found.pop("id"), []).append(found)
    batch: list[dict[str, Any]] = []
    size = sent = 0
    seen: set[str] = set()
    ignored: set[str] = set()

    def flush() -> None:
        nonlocal size, sent
        if batch:
            reply = _post(client, f"{base}/rows", {"rows": batch})
            sent += int(reply["rows"])
            ignored.update(str(name) for name in reply.get("ignored") or [])
            batch.clear()
            size = 0

    for row in _lines(out, files.get("labels"), "labels"):
        if row["id"] in seen:
            raise RuntimeError(f"모듈의 결과가 규격과 다릅니다: 이미지 {row['id'][:64]}이(가) 두 번 나옵니다.")
        seen.add(row["id"])
        row["findings"] = findings.pop(row["id"], [])
        batch.append(row)
        size += 40 * (len(row.get("labels") or []) + len(row.get("unsure") or []) + len(row["findings"]) + 1)
        if len(batch) >= SEND_ROWS or size >= SEND_BYTES:
            flush()
    if findings:
        example = next(iter(findings))
        raise RuntimeError(f"모듈의 결과가 규격과 다릅니다: findings에 labels에 없는 이미지가 있습니다 (id {example[:64]}).")
    flush()
    if ignored:
        print(f"규격에 없어 보관하지 않은 것: {', '.join(sorted(ignored))}", flush=True)
    return sent


# ---- the job -------------------------------------------------------------------------------------


def run(params: dict[str, Any]) -> dict[str, Any]:
    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    # stopped by the agent: end through ``finally``, so nothing the module started is left behind
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    base = f"/api/agent/jobs/{job_id}/module"
    where = places.of(Path(home).resolve())
    work = where.runs / job_id
    with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        try:
            return _work(client, base, where, work, params, job_id)
        except Exception as e:
            try:  # why, for the module's screen; the job's own error is only the exit code
                _post(client, f"{base}/fail", {"message": str(e) or type(e).__name__}, timeout=30)
            except (RuntimeError, httpx.HTTPError):
                pass
            if isinstance(e, httpx.HTTPError | OSError):
                raise RuntimeError(f"{type(e).__name__}: {e}") from e
            raise
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _work(
    client: httpx.Client, base: str, where: places.Places, work: Path, params: dict[str, Any], job_id: str
) -> dict[str, Any]:
    module, action = params["module"], params["action"]
    gpu = int(params.get("gpus") or 0) > 0
    shutil.rmtree(work, ignore_errors=True)
    out = work / "out"
    out.mkdir(parents=True)
    kept = where.find("cache", "template-data", f"module-{module['name']}")  # between runs: weights it fetched …
    kept.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "contract": module_format.CONTRACT,
        "action": action,
        "out": str(out),
        "cache": str(kept),
        "device": trainer._device() if gpu else "cpu",
    }
    missing = 0
    if action == "run":
        received = Path(os.environ.get("BADAMOA_CACHE_DIR") or where.home / "cache")
        placed, missing = _write_images(client, base, work / "images.jsonl", received)
        if not placed:
            raise RuntimeError("모듈을 돌릴 이미지를 이 서버에서 찾지 못했습니다.")
        config.update({**(params.get("request") or {}), "images": str(work / "images.jsonl")})
    code = code_dir(client, base, where, module)
    python = envs.resolve(where.home, params.get("environment") or {}, print, trainer.package_getter(client))
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    print(f"모듈 시작: {module.get('title')} {module.get('version')} · {action} · 장치 {config['device']}", flush=True)

    reporter = _Reporter(client, f"{base}/report") if action == "run" else None
    proc = _start(module["entrypoint"], python, config_path, code, gpu, job_id)
    note = _remember(where.home, job_id, proc)
    watch = _Watch(proc)
    if reporter is not None:
        reporter.refused = watch.end
    try:
        said = _follow(proc, reporter, "result" if action == "run" else "describe")
    except RuntimeError as e:
        if watch.why:
            raise RuntimeError(watch.why) from e
        raise
    finally:
        watch.close()
        if proc.poll() is None:  # stopped in the middle: it and everything it started
            _end_group(proc)
            proc.wait()
        if note is not None:
            note.unlink(missing_ok=True)
        if reporter is not None:
            reporter.close()
    if action == "describe":
        _post(client, f"{base}/finish", {"description": said})
        print(f"완료: 모델 {len(said.get('models') or [])}개", flush=True)
        return {"action": action}
    files = said.get("files") if isinstance(said.get("files"), dict) else {}
    sent = _send_result(client, base, out, files)
    # unsure boxes nobody decides about are hidden from trainings, unless the person asked to leave them
    paint_unsure = said.get("paint_unsure") is not False
    _post(client, f"{base}/finish", {"summary": said.get("summary") or {}, "paint_unsure": paint_unsure})
    print(f"완료: 이미지 {sent:,}장의 결과를 Hub에 보관했습니다.", flush=True)
    return {"action": action, "images": sent, "missing": missing}
