"""A video in 추론: its frames to the model that is kept on, the answers and the copy to play to the Hub as they come.

The video is read by a process of its own in the video environment (``badamoa.video.watch``); this side asks the
model, tells the Hub, and drops the frames. Reading, asking and writing the copy go on at once, a few batches ahead
of each other, so nothing waits longer than for the slowest of them.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from badamoa import video as shared

from . import envs, serving
from . import video as videos

SCRIPT = Path(shared.__file__).with_name("watch.py")
BATCH = 8
TELL_S = 0.7  # how often the Hub is told
SILENT_S = 300.0


class Reader:
    """``watch.py`` at work: what it says, and the lines it is told."""

    def __init__(self, python: Path, what: str, config: dict[str, Any], folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{what}.json"
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        self.said: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._tail: deque[str] = deque(maxlen=5)
        env = envs.code_env({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        env["PYTHONDONTWRITEBYTECODE"] = "1"  # its folder is the installed package's
        self.proc = subprocess.Popen(
            [str(python), str(SCRIPT), what, str(path)],
            cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )  # fmt: skip
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                data = json.loads(line)
            except ValueError:
                self._tail.append(line.strip())
                continue
            if isinstance(data, dict):
                self.said.put(data)
        self.said.put(None)

    def tell(self, word: str) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(word + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass  # it ended

    def next(self, watch: Any) -> dict[str, Any]:
        """What it says next; ``ValueError`` in words for people when it ends without saying ``end``."""
        deadline = time.monotonic() + SILENT_S
        while time.monotonic() < deadline:
            watch()
            try:
                data = self.said.get(timeout=0.5)
            except queue.Empty:
                continue
            if data is None:
                last = next((t for t in reversed(self._tail) if t), "")
                raise ValueError(f"영상을 읽는 프로그램이 종료 코드 {self.proc.wait()}로 끝났습니다. {last}"[:400])
            if data.get("event") == "error":
                raise ValueError(str(data.get("error")))
            return data
        raise ValueError("영상을 읽다가 멈춰 있어 그만두었습니다.")

    def close(self) -> None:
        serving.end_tree(self.proc)


def _source(session: serving.Session, task: dict[str, Any], inputs: Path) -> Path:
    if task.get("source"):  # a dataset's original video, on this server
        path = Path(str(task["source"])).expanduser()
        if not path.is_file():
            raise ValueError(f"원본 영상이 그 자리에 없습니다: {path.name}")
        return path
    return session.input_file(task, inputs)


def look(
    session: serving.Session, engine: Any, task: dict[str, Any], work: Path, between: Callable[[], None]
) -> None:
    """One video, from beginning to end or until someone stops it. Trouble with it is told to the Hub, not raised.
    ``between`` answers what else came in, whenever the model is not at work on the video."""
    folder = work / f"video-{task['id']}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    reader: Reader | None = None
    try:
        home = Path(os.environ["BADAMOA_NODE_HOME"]).resolve()
        source = _source(session, task, work / "inputs")
        python = videos.python_for(home)
        reader = Reader(
            python,
            "watch",
            {
                "video": str(source),
                "out": str(folder),
                "every": float(task.get("every") or 0),
                "batch": getattr(engine, "per_video", BATCH),
                "copy": bool(task.get("copy", True)),
                "writers": max(1, min(4, (os.cpu_count() or 4) // 4)),
            },
            folder,
        )
        _go(session, engine, task, reader, between)
    except (ValueError, OSError) as e:
        session.call("answer", {"id": task["id"], "error": str(e) or e.__class__.__name__})
    finally:
        if reader is not None:
            reader.close()
        shutil.rmtree(folder, ignore_errors=True)
        for left in (work / "inputs").glob(f"{task['id']}*"):
            left.unlink(missing_ok=True)


def _go(
    session: serving.Session, engine: Any, task: dict[str, Any], reader: Reader, between: Callable[[], None]
) -> None:
    info: dict[str, Any] = {}
    rows: list[list[Any]] = []
    looked, spent, told, began = 0, 0.0, time.monotonic(), time.monotonic()
    stopped = False

    def tell(final: bool = False) -> None:
        nonlocal rows, told, stopped
        body = {"id": task["id"], "info": info, "rows": rows, "ms": round(spent / looked * 1000, 1) if looked else 0}
        body["elapsed"] = round(time.monotonic() - began, 1)
        rows, told = [], time.monotonic()
        reply = session.call("frames", body)
        if reply.get("stop") and not final and not stopped:  # stopped, or its owner deleted it
            stopped = True
            reader.tell("stop")

    def meanwhile() -> None:
        session.watch()
        between()

    taken = 0  # frames the reader handed over
    while True:
        between()
        said = reader.next(meanwhile)
        kind = said.pop("event", "")
        if kind == "open":
            info = said
            tell()
        elif kind == "part":
            _send_part(session, task, said)
        elif kind == "batch":
            frames = said["frames"]
            taken += len(frames)
            if not stopped:
                images = [Path(path) for _, _, path in frames]
                found, seconds = engine.answer(images, float(task.get("conf") or 0.05), session.watch)
                spent, looked = spent + seconds, looked + len(frames)
                for (n, now, _), row in zip(frames, found, strict=True):
                    top = row.get("top")
                    rows.append([n, now, [], [], top] if top else [n, now, row.get("labels") or [], row.get("scores") or []])
            for _, _, path in frames:
                Path(path).unlink(missing_ok=True)
            reader.tell("next")
            if time.monotonic() - told >= TELL_S:
                tell()
        elif kind == "end":
            if not said["stopped"] and taken != said["frames"]:  # better said than shown with a gap
                raise ValueError(f"영상의 화면 {said['frames']:,}장 가운데 {taken:,}장만 받았습니다. 다시 돌려 보세요.")
            info = {**info, "duration": said["duration"], "total": said["frames"], "whole": not said["stopped"]}
            tell(final=True)
            session.call("answer", {"id": task["id"], "result": {}, "ms": round(spent / max(1, looked) * 1000, 1)})
            return


def _send_part(session: serving.Session, task: dict[str, Any], said: dict[str, Any]) -> None:
    if said.get("error"):
        print(f"영상 조각 {said['number']}을(를) 만들지 못했습니다: {said['error']}", flush=True)
        session.put(f"part/{task['id']}", b"", {"number": said["number"], "samples": ""})  # played past, not waited for
        return
    path = Path(said["file"])
    query = {"number": said["number"], "samples": _runs(said["samples"])}
    session.put(f"part/{task['id']}", path.read_bytes(), query)
    path.unlink(missing_ok=True)


def _runs(samples: list[int]) -> str:
    """Which sample each picture of a part shows, shortly: "0x1 1x2 2x1" (sample × how many pictures)."""
    out: list[list[int]] = []
    for n in samples:
        if out and out[-1][0] == n:
            out[-1][1] += 1
        else:
            out.append([n, 1])
    return " ".join(f"{n}x{count}" for n, count in out)



# ---- the video with the boxes drawn on it (``model.draw``) ----------------------------------------------------


def draw(params: dict[str, Any]) -> dict[str, Any]:
    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    from . import places

    work = places.of(Path(home).resolve()).runs / job_id
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    base = f"/api/agent/jobs/{job_id}/draw"
    try:
        with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
            session = serving.Session(client, base)
            source = _source(session, params["input"], work)
            with client.stream("GET", f"{base}/rows", timeout=600) as resp, (work / "rows.jsonl").open("wb") as out:
                if resp.status_code != 200:
                    raise RuntimeError(f"Hub에서 결과를 받지 못했습니다 ({resp.status_code}).")
                for chunk in resp.iter_bytes():
                    out.write(chunk)
            python = videos.python_for(Path(home).resolve())
            keys = ("classes", "task", "conf", "off", "tag", "fill", "colours", "format")
            config = {
                **{k: params.get(k) for k in keys},
                "video": str(source),
                "out": str(work),
                "rows": str(work / "rows.jsonl"),
                "tags": str(work / "tags"),
                "every": float(params["input"].get("every") or 0),
                "side": 4096,
            }
            size = max(12, int(params["input"].get("side") or 1280) // 80)
            _write_tags(work / "tags", params.get("classes") or [], size)
            reader = Reader(python, "draw", config, work)
            try:
                while True:
                    said = reader.next(session.watch)
                    if said.get("event") == "progress" and said.get("total"):
                        session.call("progress", {"done": said["done"] / said["total"]})
                    if said.get("event") == "end":
                        break
            finally:
                reader.close()
            made = Path(said["file"])
            size_mb = made.stat().st_size / 1024**2
            print(f"그렸습니다: {said['duration']}초, 화면 {said['frames']:,}개, {size_mb:.1f} MB", flush=True)
            with made.open("rb") as stream:
                sent = client.put(f"{base}/file", content=stream, timeout=3600)
            if sent.status_code != 200:
                raise RuntimeError(f"그린 영상을 올리지 못했습니다 ({sent.status_code}).")
    except serving.Stop as e:
        raise RuntimeError(str(e)) from e
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"frames": said["frames"], "duration": said["duration"]}


FONTS = (
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc",
    "C:/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)


def _font(size: int) -> tuple[Any, bool]:
    """A font that writes Korean when this server has one, else Pillow's own (Latin only)."""
    from PIL import ImageFont

    found = list(FONTS)
    if shutil.which("fc-match"):
        said = subprocess.run(["fc-match", "-f", "%{file}", ":lang=ko:bold"], capture_output=True, text=True, check=False)
        found.append(said.stdout.strip())
    for file in found:
        try:
            if file and Path(file).is_file():
                return ImageFont.truetype(file, size), True
        except OSError:
            continue
    return ImageFont.load_default(size), False


def _write_tags(folder: Path, classes: list[str], size: int) -> None:
    """Names and scores as pictures: the program that draws (OpenCV) writes no Korean."""
    from PIL import Image, ImageDraw

    folder.mkdir(parents=True, exist_ok=True)
    font, korean = _font(size)
    above, below = font.getmetrics()
    tall, side = above + below + 4, max(3, size // 4)

    def write(name: str, text: str, left: int, right: int) -> None:
        wide = int(font.getlength(text)) + left + right
        picture = Image.new("L", (max(1, wide), tall))
        ImageDraw.Draw(picture).text((left, 2), text, font=font, fill=255)
        picture.save(folder / f"{name}.png")

    for n, name in enumerate(classes):
        write(f"name-{n}", str(name) if korean or str(name).isascii() else f"#{n}", side, side)
    for n in range(101):
        write(f"score-{n}", f"{n}%", 0, side)
