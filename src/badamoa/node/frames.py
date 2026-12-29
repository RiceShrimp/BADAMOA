"""Where a node keeps the pictures it took from videos: its data folder.

    <data>/frames/<video folder>-<id>/badamoa-frames.json            which video folder they are from
    <data>/frames/<video folder>-<id>/<video>-<id>/badamoa-video.json  what was taken from that video, by settings
    <data>/frames/<video folder>-<id>/<video>-<id>/<video>_00-01-23.400.jpg

These are registered originals: datasets point at them where they are, like images in any other folder, and nothing
else has them. So they are neither in the node's work folder nor in its cache, no clean-up of either reaches them, and
removing the node leaves them. They go one way only: the Hub asks (``sweep``) once a dataset was removed for good and
the admin said its pictures may go, or for an import that was stopped; and then only what no dataset points at.

The data folder is the one an admin set for the node, else the disk with the most room, picked once and remembered
(``data-dir.txt`` in the node's home). Changing it moves nothing: pictures registered stay where they are, and the
same video folder keeps adding to the folder it has (``DIRS`` remembers every data folder used).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psutil

from badamoa.core import sysinfo
from badamoa.node import cache, places

SAVED = "data-dir.txt"  # the node's own pick
DIRS = "data-dirs.json"  # every data folder it has used
ENV = "BADAMOA_DATA_DIR"  # the data folder, for the jobs the node starts
ERROR = "BADAMOA_DATA_ERROR"  # the admin's folder cannot be used: why
FOLDER = "badamoa-data"
FRAMES = "frames"
MARKER = "badamoa-frames.json"
VIDEO = "badamoa-video.json"
LOCK = ".lock"
SIZES = re.compile(r"_\d{2,}-\d{2}-\d{2}\.\d{3}\.jpg$")  # a picture's name (``extract.py``)


# ---- the data folder ----------------------------------------------------------------------------


def choose(home: Path) -> Path:
    """The disk with the most room that the node can write to; on the disk of the node's home, beside the home (not
    in it: the home goes with the node)."""
    beside = Path(home).parent / FOLDER
    disks = [d for d in sysinfo.MetricsSampler._disks() if (d.get("total_gb") or 0) >= cache.MIN_DISK_GB]
    at_home = cache.mount_of(home, disks)
    for disk in sorted(disks, key=lambda d: -(d.get("free_gb") or 0)):
        if disk.get("mount") == at_home:
            return beside
        folder = Path(str(disk["mount"])) / FOLDER
        if places.writable(folder):
            return folder
    return beside


def used(home: Path) -> list[Path]:
    try:
        return [Path(p) for p in json.loads((Path(home) / DIRS).read_text(encoding="utf-8")) if p]
    except (OSError, ValueError, TypeError):
        return []


def remember(home: Path, folder: Path) -> None:
    """Pictures are kept there now: looked for there from now on, whatever folder is set later."""
    known = used(home)
    if any(places.same(folder, p) for p in known):
        return
    target = Path(home) / DIRS
    partial = target.with_name(f"{DIRS}.{os.getpid()}.part")
    partial.write_text(json.dumps([str(p) for p in [*known, folder]], ensure_ascii=False), encoding="utf-8")
    partial.replace(target)


def root(home: Path, setting: str = "") -> tuple[Path, str]:
    """The data folder in use: the admin's choice, else the one picked before, else a new pick (remembered). With why
    the admin's cannot be used: pictures are then not put somewhere else instead, the import says so."""
    home = Path(home)
    if setting.strip():
        wanted = Path(setting.strip())
        for ours in (home, places.of(home).work):  # they go with the node, the pictures must not
            if places.same(wanted, ours) or Path(os.path.normpath(ours)) in Path(os.path.normpath(wanted)).parents:
                return wanted, f"{wanted}은(는) 노드 폴더나 작업 폴더 안이라 쓸 수 없습니다(노드를 지우면 함께 지워짐)."
        return wanted, "" if places.writable(wanted) else f"관리자가 정한 데이터 폴더 {wanted}에 쓸 수 없습니다."
    saved = home / SAVED
    try:
        text = saved.read_text(encoding="utf-8").strip()
        if text:
            return Path(text), ""
    except OSError:
        pass
    picked = choose(home)
    try:
        saved.write_text(str(picked), encoding="utf-8")
    except OSError:
        pass
    return picked, ""


def of_job(home: Path) -> Path:
    """The data folder for a job of this node, made if it is not there. Raises when it cannot be written."""
    if os.environ.get(ERROR):
        raise RuntimeError(f"{os.environ[ERROR]} 노드 설정의 '영상에서 뽑은 이미지 위치'를 확인하세요.")
    folder = Path(os.environ[ENV]) if os.environ.get(ENV) else root(home)[0]
    if not places.writable(folder):
        raise RuntimeError(f"데이터 폴더 {folder}에 쓸 수 없습니다. 노드 설정의 '영상에서 뽑은 이미지 위치'를 확인하세요.")
    return folder


def _roots(home: Path, now: Path | None = None) -> list[Path]:
    found: list[Path] = []
    for path in [*([now] if now else []), *used(home)]:
        if not any(places.same(path, p) for p in found):
            found.append(path)
    return found


# ---- a video folder's pictures ----------------------------------------------------------------------


def slug(name: str, most: int = 40) -> str:
    """A name as part of a file's: letters and digits of any language, short enough for Windows' long paths and the
    255 bytes a name may take on Linux."""
    text = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._") or "video"
    return text[:most].rstrip("._") or "video"


def folder_for(home: Path, data: Path, source: Path) -> Path:
    """Where the pictures of that video folder are kept: where they were before, else in ``data``. Made if new."""
    text = os.path.normpath(str(source))
    text = text.lower() if os.name == "nt" else text
    name = f"{slug(source.name)}-{hashlib.sha1(text.encode()).hexdigest()[:8]}"
    for base in _roots(home, data):
        if (base / FRAMES / name / MARKER).is_file():
            return (base / FRAMES / name).resolve()
    folder = data / FRAMES / name
    folder.mkdir(parents=True, exist_ok=True)
    made = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds") + "Z"
    about = {"what": "BADAMOA: 영상에서 뽑은 이미지(데이터셋의 원본). 지우지 마세요.", "source": str(source), "made": made}
    (folder / MARKER).write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    remember(home, data)
    return folder.resolve()


def _holder(lock: Path) -> bool:
    """Whether the process a lock names still runs."""
    try:
        pid, born = lock.read_text(encoding="utf-8").split()
        return abs(psutil.Process(int(pid)).create_time() - float(born)) < 2
    except (OSError, ValueError, psutil.Error):
        return False


@contextmanager
def locked(folder: Path, log: Callable[[str], Any] = print) -> Iterator[None]:
    """One job at a time in a video folder's pictures: two imports of it would write the same files, and a sweep
    must not take what an import has not registered yet. A lock whose job is gone counts for nothing."""
    lock = folder / LOCK
    mine = f"{os.getpid()} {psutil.Process().create_time()}"
    told = False
    while True:
        try:
            with open(lock, "x", encoding="utf-8") as f:
                f.write(mine)
            break
        except FileExistsError:
            pass
        except FileNotFoundError:  # a sweep that just ended took the folder with its last picture
            folder.mkdir(parents=True, exist_ok=True)
            continue
        if not _holder(lock):
            try:  # just made and not written yet: a moment more
                if time.time() - lock.stat().st_mtime > 5:
                    lock.unlink()
            except OSError:
                pass
        elif not told:
            told = True
            log("다른 작업이 같은 영상 폴더의 이미지를 쓰는 중입니다. 끝나기를 기다립니다…")
        time.sleep(0.5)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


# ---- what is kept, and removing what no dataset points at ---------------------------------------------


def _usage(folder: Path) -> tuple[int, int]:
    size = files = 0
    for current, _, names in os.walk(folder):
        for name in names:
            if not name.lower().endswith(".jpg"):
                continue
            try:
                size += os.path.getsize(os.path.join(current, name))
                files += 1
            except OSError:
                pass
    return size, files


def listing(home: Path, now: Path | None = None) -> list[dict[str, Any]]:
    """Every video folder pictures were taken from: where they are, how many and how much."""
    found = []
    for base in _roots(home, now):
        try:
            folders = sorted(p for p in (base / FRAMES).iterdir() if (p / MARKER).is_file())
        except OSError:
            continue
        for folder in folders:
            try:
                about = json.loads((folder / MARKER).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                about = {}
            size, files = _usage(folder)
            path = str(folder.resolve())
            found.append({"id": path, "path": path, "source": str(about.get("source") or ""), "bytes": size, "files": files})
    return found


def _registered(client: httpx.Client, base: str, folder: str) -> set[str]:
    """The pictures of a folder some dataset points at, of any project: these stay."""
    kept: set[str] = set()
    after = ""
    while True:
        resp = client.get(f"{base}/registered", params={"folder": folder, "after": after})
        if resp.status_code != 200:
            why = f"({resp.status_code}): {resp.text[:200]}"
            raise RuntimeError(f"남겨야 할 이미지 목록을 받지 못해 지우지 않았습니다 {why}")
        page = resp.json()
        kept.update(page["paths"])
        if not page.get("next"):
            return kept
        after = page["next"]


def _clear(folder: Path, kept: set[str]) -> tuple[int, int]:
    """Remove the pictures not in ``kept``, and what is left with none: only files this module and ``extract.py``
    write, so anything someone else put there stays."""
    removed = freed = 0
    for video in sorted(p for p in folder.iterdir() if p.is_dir()):
        stay = False
        for path in sorted(video.iterdir()):
            if path.is_dir():
                if path.name.startswith(".making-"):  # left by an import that was cut off
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    stay = True
            elif f"{video.name}/{path.name}" in kept:
                stay = True
            elif SIZES.search(path.name):
                size = path.stat().st_size
                path.unlink()
                removed, freed = removed + 1, freed + size
            elif path.name != VIDEO:
                stay = True
        if not stay:
            (video / VIDEO).unlink(missing_ok=True)
            video.rmdir()
    if not any(p.name not in (MARKER, LOCK) for p in folder.iterdir()):
        (folder / MARKER).unlink(missing_ok=True)
    return removed, freed


def sweep(params: dict[str, Any]) -> dict[str, Any]:
    """Job entry point (``data.frames``): of the named folders, remove the pictures no dataset points at any more."""
    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    bases = [(base / FRAMES).resolve() for base in _roots(Path(home))]
    removed = freed = 0
    with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        for text in params.get("folders") or []:
            folder = Path(text)
            if folder.resolve().parent not in bases or not (folder / MARKER).is_file():
                print(f"이 노드가 영상에서 뽑은 이미지를 둔 폴더가 아니라 건너뜁니다: {folder}")
                continue
            with locked(folder):
                kept = _registered(client, f"/api/agent/jobs/{job_id}/frames", text)
                count, size = _clear(folder, kept)
            if not (folder / MARKER).is_file():
                try:
                    folder.rmdir()
                except OSError:
                    pass
            removed, freed = removed + count, freed + size
            left = f", 데이터셋이 쓰는 {len(kept):,}장은 남김" if kept else ""
            print(f"{folder}: 이미지 {count:,}장을 지웠습니다 ({size / 1024**2:,.0f} MB{left}).", flush=True)
    return {"removed": removed, "bytes": freed}
