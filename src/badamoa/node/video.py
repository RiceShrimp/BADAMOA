"""Register a folder of videos as a dataset: pictures taken from them, which nobody has labelled yet.

The videos are only read. Their pictures go to the node's data folder (``frames``) and are registered there, so from
then on the version is one like any other folder of images. A video is told by its content, not its time: the same
video with the same settings gives the pictures taken before without reading it again, and a folder imported once
more gives the same images plus those of the videos that came since. A video replaced by another of the same name
gets a place of its own: pictures a version points at are never written over.

Each video is read by a process of its own (``badamoa.video.extract``) in the video environment, a few at a time: one
that is broken, even one that crashes the decoder, is left out with the reason and the rest go on.
"""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from badamoa import video as shared
from badamoa.core import image_info
from badamoa.node import envs, frames, hidden_list, importer, serving

PYTHON = "BADAMOA_VIDEO_PYTHON"  # a Python with OpenCV the server has already: nothing is installed then
SILENT_S = 300.0  # a reader that says nothing this long hangs (it says how far it is every second)
KEEP_FREE = 2 * 1024**3  # room left on the disk of the pictures
PROBED = 5000  # videos measured for the import window; of more, the rest are taken to be like these
LISTED = 1000  # videos named in what an import says
LOOK_S = 12.0  # the longest the import window waits for a folder to be counted


def _workers() -> int:
    """Videos read at once (each decodes on several cores already); BADAMOA_VIDEO_READERS sets it on a node."""
    try:
        wanted = int(os.environ.get("BADAMOA_VIDEO_READERS", "0"))
    except ValueError:
        wanted = 0
    return min(wanted, 32) if wanted > 0 else min(4, max(1, (os.cpu_count() or 4) // 4))


@dataclass
class Video:
    path: Path
    name: str  # its path in the folder, "/" between: what its pictures say they are from
    size: int = 0
    seconds: float = 0.0
    picture: int = 0  # bytes of one picture
    key: str = ""  # its content's fingerprint
    folder: Path = field(default_factory=Path)  # where its pictures are kept
    problem: str = ""


def is_video(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in shared.SUFFIXES


def survey(path: str, wait: float = LOOK_S) -> dict[str, Any]:
    """What a folder holds, for the import window: videos and images, counted for ``wait`` seconds at most."""
    folder = Path(path.strip()).expanduser()
    if not path.strip() or not folder.is_dir():
        raise ValueError(f"폴더가 아니거나 없습니다: {path}")
    out: dict[str, Any] = {"path": str(folder), "videos": 0, "bytes": 0, "images": 0, "partial": False}
    until = time.monotonic() + wait
    for entry in _walk(folder):
        if importer._is_image(entry.name):
            out["images"] += 1
        elif is_video(entry.name):
            out["videos"] += 1
            try:
                out["bytes"] += entry.stat().st_size
            except OSError:
                pass
        if time.monotonic() > until:
            out["partial"] = True
            break
    listed = hidden_list.survey(folder)  # places to hide that come with the labels
    info = image_info.survey(folder)  # cameras, sites …
    return {**out, **({"hidden": listed} if listed else {}), **({"info": info} if info else {})}


def _walk(root: Path):
    """Every file under a folder (linked folders followed, each once)."""
    folders, visited = [str(root)], set()
    while folders:
        folder = folders.pop()
        try:
            st = os.stat(folder)
            if (st.st_dev, st.st_ino) in visited:
                continue
            visited.add((st.st_dev, st.st_ino))
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir():
                    folders.append(entry.path)
                else:
                    yield entry
            except OSError:
                continue


def find(root: Path) -> list[Video]:
    paths = sorted(Path(e.path) for e in _walk(root) if is_video(e.name))
    return [Video(path=p, name=importer._relative(p, root)) for p in paths]


# ---- the library ------------------------------------------------------------------------------------


def python_for(home: Path, log: Callable[[str], Any] = print) -> Path:
    """The Python that reads videos: installed the first time this server needs it."""
    if os.environ.get(PYTHON):
        return envs.existing(os.environ[PYTHON])
    spec = shared.ENVIRONMENT
    if not (envs.env_dir(home, spec["requirements"], spec["python"], spec["torch"]) / "badamoa-env.json").is_file():
        log("영상을 읽는 라이브러리(OpenCV)를 이 서버에 설치합니다. 처음 한 번만 합니다.")
    return envs.ensure(home, spec["requirements"], spec["python"], spec["torch"], log)


def _lines(python: Path, what: str, config: dict[str, Any], say: Callable[[dict[str, Any]], Any]) -> str:
    """Run ``extract.py`` and hand each line it says to ``say``. Returns why it ended badly ("" when it did not)."""
    with tempfile.TemporaryDirectory(prefix="badamoa-video-", ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        env = envs.code_env({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        errors = open(Path(tmp) / "errors.txt", "w+b")
        try:
            proc = subprocess.Popen(
                [str(python), str(shared.SCRIPT), what, str(path)],
                cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                text=True, encoding="utf-8", errors="replace",
            )  # fmt: skip
        except BaseException:
            errors.close()
            raise
        said: queue.Queue[str | None] = queue.Queue()

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                said.put(line)
            said.put(None)

        threading.Thread(target=pump, daemon=True).start()
        try:
            while True:
                try:
                    line = said.get(timeout=SILENT_S)
                except queue.Empty:
                    return "영상을 읽다가 멈춰 있어 건너뛰었습니다."
                if line is None:
                    break
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                say(data)
            code = proc.wait(timeout=60)
            if code == 0:
                return ""
            errors.seek(0)
            tail = errors.read().decode("utf-8", "replace").strip().splitlines()
            why = f": {tail[-1][:200]}" if tail else ""
            return f"영상을 읽는 프로그램이 종료 코드 {code}로 끝났습니다{why}"
        finally:
            serving.end_tree(proc)
            errors.close()


def measure(python: Path, videos: list[Video], report: importer.Report = importer._quiet) -> None:
    """How long each video is and how big a picture of it gets; ``problem`` for one that cannot be read."""
    done = 0  # they are answered in order

    def took(data: dict[str, Any]) -> None:
        nonlocal done
        if done >= len(videos) or str(videos[done].path) != data.get("path"):
            return
        video = videos[done]
        done += 1
        video.seconds, video.picture = float(data.get("seconds") or 0), int(data.get("picture") or 0)
        video.problem = str(data.get("error") or "")
        report("probe", done, len(videos))

    while done < len(videos):
        paths = [str(v.path) for v in videos[done:]]
        why = _lines(python, "probe", {"videos": paths, "quality": shared.QUALITY}, took)
        if done < len(videos):  # it died on this one: said, and on with the next
            if not why:
                raise RuntimeError("영상을 살펴보지 못했습니다.")
            videos[done].problem = why
            done += 1


def look(params: dict[str, Any]) -> dict[str, Any]:
    """Job entry point (``data.videos``): how many videos a folder has, how long they are and how big a picture of
    each gets, so the import window can say what to expect before anything is taken."""
    home = os.environ.get("BADAMOA_NODE_HOME")
    if not home:
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    root = Path(params["path"]).expanduser()
    if not root.is_dir():
        raise RuntimeError(f"폴더를 찾을 수 없습니다: {root}")
    videos = find(root)
    print(f"영상 {len(videos):,}개: {root}", flush=True)
    size = 0
    for video in videos:
        try:
            size += video.path.stat().st_size
        except OSError:
            pass
    asked = videos[:PROBED]
    if asked:
        measure(python_for(Path(home).resolve()), asked)
    good = [v for v in asked if not v.problem]
    data = frames.of_job(Path(home))
    print(f"읽을 수 있는 영상 {len(good):,}개 · 모두 {shared.clock(sum(v.seconds for v in good))}", flush=True)
    return {
        "path": str(root),
        "videos": len(videos),
        "bytes": size,
        "measured": len(asked),
        "seconds": round(sum(v.seconds for v in good), 1),
        # [length, bytes of a picture] of each that can be read: the window counts for any settings from these
        "lengths": [[v.seconds, v.picture] for v in good],
        "bad": [{"name": v.name, "reason": v.problem} for v in asked if v.problem][:100],
        "bad_count": len(asked) - len(good),
        "folder": str(data),
        "free": shutil.disk_usage(data).free,
    }


# ---- one video ------------------------------------------------------------------------------------------


def fingerprint(path: Path) -> str:
    """A video's content by its size and 32 stretches spread over it: enough to tell files apart without reading
    hundreds of gigabytes, whatever time or folder a copy has."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    piece = 64 * 1024
    with path.open("rb") as f:
        if size <= 32 * piece:
            digest.update(f.read())
        else:
            for i in range(32):
                f.seek((size - piece) * i // 31)
                digest.update(f.read(piece))
    return digest.hexdigest()


def _setting_key(settings: dict[str, Any]) -> str:
    return json.dumps({"rule": 1, **{k: settings[k] for k in shared.DEFAULTS}}, sort_keys=True)


def _about(video: Video) -> dict[str, Any]:
    try:
        return json.loads((video.folder / frames.VIDEO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def taken_before(video: Video, settings: dict[str, Any]) -> dict[str, Any] | None:
    """What these settings gave of this video, when every picture of it is still there."""
    found = (_about(video).get("taken") or {}).get(_setting_key(settings))
    if not found:
        return None
    try:
        whole = all((video.folder / name).stat().st_size == size for name, _, size in found["frames"])
    except OSError:
        return None
    return found if whole else None


def take(
    python: Path, video: Video, settings: dict[str, Any], threads: int, tell: Callable[[float, int], Any]
) -> dict[str, Any]:
    """The pictures of one video: taken before, or taken now. ``{"error": why}`` when there are none. ``tell``: how
    far the video is read (0 to 1) and how many pictures it gave so far."""
    before = taken_before(video, settings)
    if before is not None:
        return {**before, "again": True}
    try:
        video.folder.mkdir(parents=True, exist_ok=True)
        for left in video.folder.glob(".making-*"):  # an import that was cut off
            shutil.rmtree(left, ignore_errors=True)
        if shutil.disk_usage(video.folder).free < KEEP_FREE / 2:
            raise RuntimeError(f"뽑은 이미지를 둘 디스크가 거의 찼습니다: {video.folder.parent}")
    except OSError as e:
        raise RuntimeError(f"뽑은 이미지를 둘 폴더에 쓸 수 없습니다: {e}") from e
    last: dict[str, Any] = {}

    def said(data: dict[str, Any]) -> None:
        nonlocal last
        last = data
        if data.get("of"):
            most, kept = settings["max_frames"], int(data.get("kept") or 0)
            tell(min(1.0, float(data.get("at") or 0) / float(data["of"])), min(kept, most) if most else kept)

    config = {
        **settings,
        "video": str(video.path),
        "out": str(video.folder),
        "stem": frames.slug(video.path.stem),
        "quality": shared.QUALITY,
        "threads": threads,
    }
    why = _lines(python, "frames", config, said)
    if not why and last.get("late"):
        long, start = shared.clock(last.get("seconds") or 0), shared.clock(settings["start"])
        why = f"영상 길이({long})가 시작 시각({start})보다 짧습니다."
    why = why or str(last.get("error") or "") or ("" if last.get("done") else "영상을 읽지 못했습니다.")
    if why:
        try:
            video.folder.rmdir()  # only when nothing was ever taken from it
        except OSError:
            pass
        return {"error": why}
    found = {k: last[k] for k in ("frames", "seconds", "looked", "same", "left", "read_to")}
    about = _about(video)
    about.update(video=video.name, bytes=video.size, fingerprint=video.key)
    about.setdefault("taken", {})[_setting_key(settings)] = found
    target = video.folder / frames.VIDEO
    partial = target.with_name(f"{frames.VIDEO}.part")
    partial.write_text(json.dumps(about, ensure_ascii=False), encoding="utf-8")
    partial.replace(target)
    return found


# ---- the import -------------------------------------------------------------------------------------------


def _sort_out(videos: list[Video], folder: Path) -> None:
    """Give each video its place; of the same video twice in the folder, one is taken (the one taken before)."""
    first: dict[str, Video] = {}
    for video in videos:
        if video.problem:
            continue
        try:
            video.size = video.path.stat().st_size
            video.key = fingerprint(video.path)
        except OSError as e:
            video.problem = f"파일을 읽을 수 없습니다: {e.strerror or e}"
            continue
        video.folder = folder / f"{frames.slug(os.path.splitext(video.name)[0])}-{video.key[:10]}"
    for video in sorted((v for v in videos if not v.problem), key=lambda v: not (v.folder / frames.VIDEO).is_file()):
        twin = first.setdefault(video.key, video)
        if twin is not video:
            try:
                alike = filecmp.cmp(twin.path, video.path, shallow=False)
            except OSError:
                alike = False
            if alike:
                video.problem = f"{twin.name}과(와) 같은 영상입니다."


def _expected(videos: list[Video], settings: dict[str, Any]) -> tuple[int, int]:
    """The most pictures these settings give of the videos not taken from yet, and their bytes."""
    count = size = 0
    for video in videos:
        # a file that does not say how long it is: as many as the limit allows
        n = shared.looks(video.seconds, settings) if video.seconds else settings["max_frames"] or 1000
        count, size = count + n, size + n * video.picture
    return count, size


def _gb(size: float) -> str:
    if size >= 1024**3:
        return f"{size / 1024**3:,.1f} GB"
    return f"{size / 1024**2:,.0f} MB" if size >= 1024**2 else f"{size / 1024:,.0f} KB"


def run(
    client: httpx.Client, base: str, params: dict[str, Any], root: Path, report: importer.Progress
) -> dict[str, Any]:
    """The import of a folder of videos (``importer.run`` hands it over)."""
    home = Path(os.environ["BADAMOA_NODE_HOME"]).resolve()
    settings = shared.clean(params.get("video"))
    if not root.is_dir():
        raise FileNotFoundError(f"폴더를 찾을 수 없습니다: {root}")
    videos = find(root)
    if not videos:
        kinds = " ".join(s[1:] for s in shared.SUFFIXES)
        raise RuntimeError(f"영상을 찾지 못했습니다. 경로를 확인하세요. 읽는 형식: {kinds}")
    most = f"영상마다 최대 {settings['max_frames']:,}장" if settings["max_frames"] else "장수 제한 없음"
    part = ""
    if settings["start"] or settings["end"]:
        part = f" · {shared.clock(settings['start'])}부터 {shared.clock(settings['end']) if settings['end'] else '끝'}까지"
    alike = " · 거의 같은 화면은 건너뜀" if settings["skip_same"] else ""
    print(f"영상 {len(videos):,}개 · {settings['every']:g}초마다 한 장 · {most}{alike}{part}", flush=True)
    data = frames.of_job(home)
    python = python_for(home, lambda text: print(text, flush=True))
    measure(python, videos, report)

    folder = frames.folder_for(home, data, root)
    with frames.locked(folder, lambda text: print(text, flush=True)):
        folder = frames.folder_for(home, data, root)  # (a sweep that held the lock may have taken it)
        print(f"뽑은 이미지를 두는 곳: {folder}", flush=True)
        _sort_out(videos, folder)
        for video in videos:
            if video.problem:
                print(f"뺀 영상: {video.name} — {video.problem}", flush=True)
        good = [v for v in videos if not v.problem]
        if not good:
            raise RuntimeError(f"읽을 수 있는 영상이 없습니다. {videos[0].name}: {videos[0].problem}")
        new = [v for v in good if taken_before(v, settings) is None]
        if len(new) < len(good):
            print(f"영상 {len(good) - len(new):,}개는 같은 설정으로 뽑아 둔 것을 씁니다.", flush=True)
        count, need = _expected(new, settings)
        free = shutil.disk_usage(folder).free
        if need > free - KEEP_FREE:
            raise RuntimeError(
                f"뽑은 이미지를 둘 공간이 모자랍니다: 많으면 {count:,}장 · {_gb(need)}, 남은 공간 {_gb(free)} ({folder}). "
                "간격을 늘리거나 영상마다 최대 장수를 줄이거나, 서버 설정에서 '영상에서 뽑은 이미지 위치'를 바꾸세요."
            )
        if new:
            print(f"많으면 {count:,}장 · {_gb(need)} (남은 공간 {_gb(free)})", flush=True)
        return _register(client, base, params, settings, root, folder, python, videos, good, new, report)


def _register(
    client: httpx.Client,
    base: str,
    params: dict[str, Any],
    settings: dict[str, Any],
    root: Path,
    folder: Path,
    python: Path,
    videos: list[Video],
    good: list[Video],
    new: list[Video],
    report: importer.Progress,
) -> dict[str, Any]:
    """Take the pictures, a few videos at a time, and register each video's as they come."""

    def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = client.post(base + path, json=body)
        if resp.status_code != 200:
            raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:300]}")
        return resp.json()

    before = {v.name: taken_before(v, settings) for v in good if v not in new}
    total = _expected(new, settings)[0] + sum(len(b["frames"]) for b in before.values() if b)
    began = post(
        "/begin",
        {"classes": [], "total": total, "format": "video", "folder": str(folder), "videos": len(good)},
    )
    known: set[str] = set()
    if began.get("resume") is not None:
        known = importer._known_paths(client, base)
        print(f"이어서 등록: 이미 등록된 {len(known):,}장은 건너뜁니다.", flush=True)

    readers = min(_workers(), max(1, len(new)))
    threads = max(1, min(8, (os.cpu_count() or 4) // readers))
    parts: dict[str, tuple[float, int]] = {}  # each video under way: how far it is, how many pictures so far
    done = sent = skipped = unchanged = 0
    stop = threading.Event()

    def progress() -> None:
        while not stop.wait(importer.PROGRESS_EVERY_S):
            going = list(parts.values())
            taken = len(known) + sent + sum(n for _, n in going)
            report("video", done, len(good), part=sum(share for share, _ in going), frames=taken)

    def one(video: Video) -> tuple[Video, dict[str, Any]]:
        if stop.is_set():
            return video, {"error": "멈췄습니다."}
        parts[video.name] = (0.0, 0)
        try:
            return video, take(python, video, settings, threads, lambda share, n: parts.update({video.name: (share, n)}))
        finally:
            parts.pop(video.name, None)

    said: list[dict[str, Any]] = [{"name": v.name, "reason": v.problem} for v in videos if v.problem]
    used: list[dict[str, Any]] = []
    started = time.monotonic()
    threading.Thread(target=progress, name="video-progress", daemon=True).start()
    try:
        with ThreadPoolExecutor(readers) as taking, ThreadPoolExecutor(importer.WORKERS) as reading:
            try:
                for video, found in importer._ordered(taking, one, good, readers + 1):
                    if found.get("error"):
                        said.append({"name": video.name, "reason": found["error"]})
                        print(f"뺀 영상: {video.name} — {found['error']}", flush=True)
                        done += 1
                        post("/items", {"items": [], "skipped": 0, "videos": [done, len(good)]})
                        continue
                    entries = [
                        importer.Entry(path=video.folder / name, state="unlabelled", camera=video.name, frame_ms=ms)
                        for name, ms, _ in found["frames"]
                    ]
                    rest = [e for e in entries if importer._relative(e.path, folder) not in known]
                    same = {} if params.get("full_read") else importer._unchanged(client, base, rest, folder)
                    unchanged += len(same)
                    scan = importer.Scan(format="video", classes=[], entries=rest)
                    for items, broken in importer._batches(
                        importer._ordered(reading, importer.reader(folder, same), scan.entries, importer.WORKERS * 4)
                    ):
                        post("/items", {"items": items, "skipped": len(broken), **({"broken": broken} if broken else {})})
                        sent, skipped = sent + len(items), skipped + len(broken)
                    done += 1
                    post("/items", {"items": [], "skipped": 0, "videos": [done, len(good)]})
                    row = {"name": video.name, "seconds": found["seconds"], "frames": len(entries), "same": found["same"]}
                    if found.get("read_to"):
                        row["note"] = f"{shared.clock(found['read_to'])}까지만 읽었습니다. 그 뒤는 깨져 있습니다."
                    used.append(row)
                    words = [f"{len(entries):,}장"]
                    if found["same"]:
                        words.append(f"거의 같은 화면 {found['same']:,}번 건너뜀")
                    if found["left"]:
                        words.append(f"최대 장수를 넘어 고르게 덜어 낸 것 {found['left']:,}장")
                    words += ["뽑아 둔 것을 씀"] if found.get("again") else []
                    words += [row["note"]] if row.get("note") else []
                    print(f"[{done:,}/{len(good):,}] {video.name} · {' · '.join(words)}", flush=True)
            except BaseException:
                stop.set()  # the videos not begun yet are left
                raise
    finally:
        stop.set()
    if not used:
        raise RuntimeError(f"읽을 수 있는 영상이 없습니다. {said[-1]['name']}: {said[-1]['reason']}")
    summary = {
        "source": str(root),
        "settings": settings,
        "found": len(videos),
        "used": len(used),
        "left_out": len(said),
        "videos": used[:LISTED],
        "skipped": said[:LISTED],
    }
    result = post("/finish", {"video": summary})
    seconds = time.monotonic() - started
    out = f" · 뺀 영상 {len(said):,}개" if said else ""
    print(
        f"완료: 버전 {result.get('version')} · 영상 {len(used):,}개에서 이미지 {result.get('items'):,}장{out}"
        f" · {seconds:,.0f}초"
    )
    return {
        **result, "skipped": skipped, "format": "video", "unchanged": unchanged,
        "video": {k: summary[k] for k in ("found", "used", "left_out", "skipped")},
    }  # fmt: skip
