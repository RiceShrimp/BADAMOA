"""A model kept on (``model.serve``): the 추론 screen's inputs answered one after the other, without starting anew.

The job asks the Hub for the next input and waits there (a long poll: the node only calls out), answers it, and goes
on until the Hub says to stop: nobody used it for a while, someone turned it off, or a job waits for its GPU.

Three ways to answer (``params["mode"]``):

    serve     the template's ``serve`` entry point: the model is loaded once and stays; images go to it as lines on
              its standard input, answers come back as events
    predict   a template without one: its ``predict`` code is started for every input, as the test always was
    module    a model of an 오토라벨 module: the module's ``run`` for every input (``serving_module``)

Nothing is left holding a GPU when something dies: the template's process ends when its input closes, this job ends
when the node's agent is gone (``_watch_agent``) or when the Hub has not answered for a minute (``HUB_GONE_S``).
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
import psutil

from badamoa.core.pictures import MAX_PIXELS, eight_bits

from . import cache as image_cache
from . import containers, places, trainer
from .modelops import _fetch

WAIT_S = 20.0  # one question to the Hub stays open this long
HUB_GONE_S = float(os.environ.get("BADAMOA_SERVE_HUB_GONE_S", 60))  # the Hub silent this long: let the GPU go
READY_S = 1800.0  # loading a model, the longest
ANSWER_S = 1800.0  # one request, the longest
READ_AS_IS = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "WEBP": ".webp"}  # every template reads these
PLAIN_MODES = {"1", "L", "LA", "P", "RGB", "RGBA"}  # and these alike, whatever library reads them


class Stop(Exception):  # noqa: N818 - the end of the session, not an error
    """The Hub said to stop, or there is no Hub or agent to go on for."""


# ---- one image, as every template reads it the same ---------------------------------------------------


def readable(source: Path, folder: Path, name: str, builtin: bool) -> Path:
    """The file to hand to the template: the original when every reader sees the same in it, else an upright RGB copy.

    Turned photographs (EXIF) are read upright by the built-in kinds; a team's code may not, so it gets a turned
    copy. 16-bit, CMYK and formats a template may not know (TIFF …) are copied as 8-bit RGB for all."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None  # checked here, in words people understand
    try:
        with Image.open(source) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"이미지가 너무 큽니다 ({image.width:,}×{image.height:,}). {MAX_PIXELS:,}화소까지 봅니다.")
            turned = image.getexif().get(0x0112, 1) not in (0, 1)
            suffix = READ_AS_IS.get(image.format or "")
            if suffix and image.mode in PLAIN_MODES and (builtin or not turned):
                image.load()  # cut off half way: said here, where some libraries would fill in grey
                target = folder / f"{name}{suffix}"
                if source.suffix.lower() == suffix or (suffix == ".jpg" and source.suffix.lower() == ".jpeg"):
                    return source
                _link(source, target)
                return target
            picture = eight_bits(ImageOps.exif_transpose(image))
            target = folder / f"{name}.png"
            picture.convert("RGB").save(target, compress_level=1)
            return target
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - Pillow raises many kinds for a broken file
        raise ValueError(f"이미지를 읽지 못했습니다: {e}") from e


def _link(source: Path, target: Path) -> None:
    target.unlink(missing_ok=True)
    try:
        target.symlink_to(source)
    except OSError:  # Windows without the right to make links
        shutil.copyfile(source, target)


# ---- ways to answer --------------------------------------------------------------------------------------


class Kept:
    """The template's ``serve`` process: loaded once, asked over its standard input."""

    def __init__(self, command: list[str], env: dict[str, str], cwd: Path, inside: Callable[[Path], str]) -> None:
        self._inside = inside
        self._answers: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._said: deque[str] = deque(maxlen=12)  # its last lines: why it ended, when it does
        self._asked = 0
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=cwd,
        )
        threading.Thread(target=self._read, name="model-output", daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = trainer.ANSI.sub("", raw).rstrip()
            at = line.find(trainer.EVENT_PREFIX)  # a library may have left its own line unfinished before it
            if at >= 0:
                try:
                    event = json.loads(line[at + len(trainer.EVENT_PREFIX) :])
                except ValueError:
                    continue
                if event.get("event") in ("ready", "answer"):
                    self._answers.put(event)
                line = line[:at].rstrip()
            if line and not trainer.PROGRESS.search(line):
                self._said.append(line)
                print(line, flush=True)
        self._answers.put(None)  # it ended

    def _next(self, wait: float, watch: Callable[[], None]) -> dict[str, Any]:
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            watch()
            try:
                event = self._answers.get(timeout=0.5)
            except queue.Empty:
                continue
            if event is None:
                said = next((s for s in reversed(self._said) if s.strip()), "")
                raise RuntimeError(f"모델 프로세스가 끝났습니다 (종료 코드 {self.proc.wait()}). {said}"[:500])
            return event
        raise RuntimeError("모델이 정해진 시간 안에 답하지 않았습니다.")

    def ready(self, watch: Callable[[], None]) -> None:
        while self._next(READY_S, watch).get("event") != "ready":
            pass

    def answer(self, images: list[Path], conf: float, watch: Callable[[], None]) -> tuple[list[dict[str, Any]], float]:
        self._asked += 1
        request = {"id": self._asked, "images": [self._inside(p) for p in images], "conf": conf}
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass  # it ended: the reader says why
        while True:
            event = self._next(ANSWER_S, watch)
            if event.get("event") == "answer" and event.get("id") == self._asked:
                break
        if event.get("error"):
            raise ValueError(str(event["error"]))
        rows = event.get("images") or []
        if len(rows) != len(images):
            raise ValueError(f"모델이 이미지 {len(images)}장 가운데 {len(rows)}장만 답했습니다.")
        return rows, float(event.get("seconds") or 0)

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass
        end_tree(self.proc)


def end_tree(proc: subprocess.Popen) -> None:
    """The process and whatever it started, gone (a GPU is free only then)."""
    if proc.poll() is not None:
        return
    try:
        family = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        family = []
    proc.kill()
    for child in family:
        try:
            child.kill()
        except psutil.Error:
            pass
    proc.wait(timeout=10)


class OneByOne:
    """A template without ``serve``: its ``predict`` code started for each request, which loads the model each time.

    ``per_video``: of a video, this many frames are given to one start of the code.

    Where the code also labels images (``autolabel = true``) it is asked that way: the answer then carries outlines
    and keypoints, which a test's boxes do not."""

    per_video = 64
    together = 16  # images waiting for the same are given to one start of the code

    def __init__(self, begin: Callable[[dict[str, Any], int], subprocess.Popen], where: Callable[[str], Path], work: Path,
                 config: dict[str, Any], labels: bool) -> None:  # fmt: skip
        self._begin, self._where, self._work = begin, where, work
        self._config, self._labels, self._count = config, labels, 0
        self.proc: subprocess.Popen | None = None

    def ready(self, watch: Callable[[], None]) -> None:
        return

    def answer(self, images: list[Path], conf: float, watch: Callable[[], None]) -> tuple[list[dict[str, Any]], float]:
        self._count += 1
        turn = self._work / f"turn-{self._count}"
        shutil.rmtree(turn, ignore_errors=True)
        (turn / "inputs").mkdir(parents=True)
        (turn / "out").mkdir()
        names = []
        for n, image in enumerate(images):
            names.append(f"{n:06d}")
            shutil.copyfile(image, turn / "inputs" / f"{n:06d}{image.suffix.lower()}")
        started = time.perf_counter()
        config = {
            **self._config,
            "action": "autolabel" if self._labels else "predict",
            "source": str(turn / "inputs"),
            "out": str(turn / "out"),
            "params": {"conf": conf},
        }
        try:
            events = self._run(config, watch)
            took = time.perf_counter() - started
            return self._rows(events, names), took
        finally:
            shutil.rmtree(turn, ignore_errors=True)

    def _run(self, config: dict[str, Any], watch: Callable[[], None]) -> dict[str, Any]:
        proc = self.proc = self._begin(config, self._count)
        found: dict[str, Any] = {}
        said: deque[str] = deque(maxlen=5)

        def read() -> None:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = trainer.ANSI.sub("", raw).rstrip()
                if not line.startswith(trainer.EVENT_PREFIX):
                    if line.strip():
                        said.append(line)
                        print(line, flush=True)
                    continue
                try:
                    event = json.loads(line[len(trainer.EVENT_PREFIX) :])
                except ValueError:
                    continue
                if event.get("event") == "result":
                    found["result"] = event
                elif event.get("event") == "artifact" and event.get("media") == "predictions":
                    path = self._where(str(event.get("path", "")))
                    if path.is_file():
                        found["labels"] = json.loads(path.read_text(encoding="utf-8")).get("images") or []

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while proc.poll() is None:
                watch()
                time.sleep(0.1)
        finally:
            end_tree(proc)
        reader.join(timeout=10)
        if proc.returncode != 0:
            raise ValueError(f"테스트 코드가 종료 코드 {proc.returncode}로 끝났습니다. {said[-1] if said else ''}"[:500])
        return found

    def _rows(self, events: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
        if self._labels:
            by_name = {str(r.get("image")): r for r in events.get("labels") or []}
            rows = [by_name.get(n) or {} for n in names]
            return [{"labels": r.get("labels") or [], "scores": r.get("scores") or []} for r in rows]
        by_name = {Path(str(r.get("image"))).stem: r for r in (events.get("result") or {}).get("predictions") or []}
        out: list[dict[str, Any]] = []
        for name in names:
            row = by_name.get(name) or {}
            if row.get("top"):
                out.append({"top": row["top"][:5]})
            else:
                boxes = row.get("boxes") or []  # a test's boxes: [class, score, cx, cy, w, h]
                out.append({"labels": [[b[0], *b[2:6]] for b in boxes], "scores": [b[1] for b in boxes]})
        return out

    def close(self) -> None:
        if self.proc is not None:
            end_tree(self.proc)


# ---- the session --------------------------------------------------------------------------------------------


class Session:
    """The conversation with the Hub, and what ends it."""

    def __init__(self, client: httpx.Client, base: str) -> None:
        self.client, self.base = client, base
        self._heard = time.monotonic()
        self._agent = _agent()
        self.why = ""

    def watch(self) -> None:
        """Called while waiting for a model: the agent that would stop this job is still there."""
        if self._agent is not None and not self._agent.is_running():
            raise Stop("노드 프로그램이 꺼져 모델도 껐습니다.")

    def call(self, path: str, body: dict[str, Any], timeout: float = 60) -> dict[str, Any]:
        """One question to the Hub, asked again while it restarts; after a minute of silence there is no point."""
        while True:
            self.watch()
            try:
                resp = self.client.post(f"{self.base}/{path}", json=body, timeout=timeout)
                if resp.status_code < 500:
                    self._heard = time.monotonic()
                    if resp.status_code in (401, 404, 409):
                        raise Stop("Hub가 이 작업을 더 기다리지 않습니다.")
                    if resp.status_code != 200:
                        raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:200]}")
                    return resp.json()
            except httpx.HTTPError:
                pass
            if time.monotonic() - self._heard > HUB_GONE_S:
                raise Stop(f"Hub가 {HUB_GONE_S:.0f}초 넘게 답하지 않아 모델을 껐습니다.")
            time.sleep(1)

    def put(self, path: str, content: bytes, query: dict[str, Any]) -> None:
        """A file for the Hub, sent again while it restarts (``call``'s patience)."""
        while True:
            self.watch()
            try:
                resp = self.client.put(f"{self.base}/{path}", params=query, content=content, timeout=300)
                if resp.status_code < 500:
                    self._heard = time.monotonic()
                    if resp.status_code != 200:
                        print(f"Hub가 받지 않았습니다 ({resp.status_code}): {resp.text[:200]}", flush=True)
                    return
            except httpx.HTTPError:
                pass
            if time.monotonic() - self._heard > HUB_GONE_S:
                raise Stop(f"Hub가 {HUB_GONE_S:.0f}초 넘게 답하지 않아 모델을 껐습니다.")
            time.sleep(1)

    def input_file(self, task: dict[str, Any], folder: Path) -> Path:
        """The input where it lies when this server has it (nothing is copied), else as the Hub hands it over."""
        size = int(task.get("bytes") or 0)
        for text in task.get("paths") or []:
            path = Path(text).expanduser()
            try:
                if path.is_file() and path.stat().st_size == size:
                    return path
            except OSError:
                continue
        if task.get("sha256"):  # received here with a version before
            root = Path(os.environ.get("BADAMOA_CACHE_DIR") or "")
            suffix = Path(str(task.get("name") or "")).suffix
            if str(root) and image_cache.has(root, task["sha256"], suffix, size):
                return image_cache.path_of(root, task["sha256"], suffix)
        target = folder / f"{task['id']}{Path(str(task.get('file') or task.get('name') or '')).suffix.lower()}"
        with self.client.stream("GET", f"{self.base}/input/{task['id']}", timeout=600) as resp:
            if resp.status_code != 200:
                resp.read()
                try:
                    why = str(resp.json().get("detail"))
                except ValueError:
                    why = resp.text[:200]
                raise ValueError(why)
            with target.open("wb") as out:
                for chunk in resp.iter_bytes(1024 * 1024):
                    out.write(chunk)
        return target


def _agent() -> psutil.Process | None:
    try:
        return psutil.Process(os.getppid())
    except psutil.Error:
        return None


def _watch_agent(agent: psutil.Process | None, close: Callable[[], None]) -> None:
    """The agent killed outright cannot stop its jobs: this one notices, and takes its model down with it."""
    if agent is None:
        return

    def look() -> None:
        while agent.is_running() and agent.status() != psutil.STATUS_ZOMBIE:
            time.sleep(1)
        time.sleep(3)  # the session saw it too and is ending; if not, end it here
        close()
        os._exit(3)

    def guarded() -> None:
        try:
            look()
        except psutil.Error:
            close()
            os._exit(3)

    threading.Thread(target=guarded, name="agent-watch", daemon=True).start()


def run(params: dict[str, Any]) -> dict[str, Any]:
    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    where = places.of(Path(home).resolve())
    work = where.runs / job_id
    shutil.rmtree(work, ignore_errors=True)
    (work / "inputs").mkdir(parents=True)
    headers = {"Authorization": f"Bearer {token}"}
    timeout = httpx.Timeout(60, read=WAIT_S + 30)
    try:
        with httpx.Client(base_url=hub, headers=headers, timeout=timeout) as client:
            session = Session(client, f"/api/agent/jobs/{job_id}/serve")
            engine = None
            try:
                engine = _engine(client, session, Path(home).resolve(), work, job_id, params)
                _watch_agent(session._agent, engine.close)
                answered = _serve(session, engine, work, params)
            except Stop as e:
                session.why = str(e)
                answered = 0
            finally:
                if engine is not None:
                    engine.close()
                containers_used = (params.get("environment") or {}).get("kind") == "docker"
                if containers_used:
                    containers.kill(job_id)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(session.why or "모델을 껐습니다.", flush=True)
    return {"answered": answered, "why": session.why}


def _engine(client: httpx.Client, session: Session, home: Path, work: Path, job_id: str, params: dict[str, Any]) -> Any:
    if params.get("mode") == "module":
        from . import serving_module

        return serving_module.open_module(client, session, home, work, job_id, params)
    where = places.of(home)
    template = params["template"]
    weights_info = params["weights"]
    cached = where.find("cache", "models", f"{weights_info['blob']}{Path(weights_info['file_name']).suffix}")
    weights = _fetch(client, f"{session.base}/blob/weights", cached)
    cache = where.find("cache", "template-data", template["name"])
    cache.mkdir(parents=True, exist_ok=True)
    code = trainer.template_dir(client, f"{session.base}/blob", home, template)
    spec = params.get("environment") or {}
    python, _, _ = trainer.ready_environment(home, spec, client=client)
    in_container = spec.get("kind") == "docker"
    config: dict[str, Any] = {
        "action": "serve",
        "weights": str(weights),
        "out": str(work / "out"),
        "cache": str(cache),
        "device": trainer._device(),
        "classes": params.get("classes") or [],
        "params": {},
        "train_params": params.get("train_params") or {},
    }
    if template.get("task"):
        config["task"] = template["task"]
    (work / "out").mkdir(exist_ok=True)

    def launch(config: dict[str, Any], entrypoint: str) -> tuple[list[str], dict[str, str], Callable[[str], Path]]:
        command, env, place = trainer.launch(
            job_id=job_id, home=home, spec=spec, python=python, entrypoint=entrypoint, config=config,
            config_path=work / "config.json", code=code, work=work, mounts=[(weights.parent, True)],
        )  # fmt: skip
        if in_container:
            command.insert(command.index("run") + 1, "-i")  # its standard input stays open: images are asked there
        return command, env, place

    print(f"모델을 불러옵니다 ({'CPU' if config['device'] == 'cpu' else 'GPU ' + config['device']}).", flush=True)
    session.call("state", {"state": "loading"})
    if params.get("mode") == "predict":

        def begin(config: dict[str, Any], _: int) -> subprocess.Popen:
            command, env, _place = launch(config, template["entrypoint"])
            return subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", env=env, cwd=code,
            )  # fmt: skip

        def place(text: str) -> Path:
            path = Path(containers.outside(text)) if in_container else Path(text)
            return path if path.is_absolute() else code / path

        return OneByOne(begin, place, work, config, bool(params.get("labels")))
    command, env, _ = launch(config, template["entrypoint"])
    kept = Kept(command, env, code, (lambda p: containers.inside(p)) if in_container else str)
    try:
        kept.ready(session.watch)
        _warm_up(kept, session, work)
    except BaseException:
        kept.close()
        raise
    return kept


def _warm_up(kept: Kept, session: Session, work: Path) -> None:
    """The first image is slow in every library (memory, kernels): a blank one takes that, not the person's."""
    from PIL import Image

    blank = work / "inputs" / "warm.png"
    Image.new("RGB", (640, 480), (114, 114, 114)).save(blank)
    try:
        kept.answer([blank], 0.001, session.watch)  # low: finding something takes code of its own
    except ValueError:
        pass  # what is wrong shows on the first real image


class _Asker:
    """Asks the Hub for the next input, in a thread of its own so that a video under way can go on meanwhile.

    One question at a time, and only when there is room for the answer (``want``): an input the Hub gave out is one
    being worked on, not one lying here."""

    def __init__(self, session: Session, together: int = 1) -> None:
        self._session, self._together = session, together
        self._wanted = threading.Semaphore(0)
        self._got: queue.Queue[dict[str, Any] | BaseException] = queue.Queue()
        self._out = False  # a question is under way, or its answer waits to be taken
        self._held: dict[str, Any] | None = None
        threading.Thread(target=self._loop, name="next-input", daemon=True).start()

    def _loop(self) -> None:
        body = {"wait_seconds": WAIT_S, "together": self._together}
        while True:
            self._wanted.acquire()
            reply: dict[str, Any] | BaseException = {}
            while not reply:
                try:
                    reply = self._session.call("next", body, timeout=WAIT_S + 30)
                except (Stop, RuntimeError) as e:
                    reply = e
            self._got.put(reply)

    def _want(self) -> None:
        if not self._out:
            self._out = True
            self._wanted.release()

    def take(self, wait: bool = True) -> dict[str, Any] | None:
        """The Hub's next word: ``{"task"}`` or ``{"stop"}``; without ``wait``, None when it has not said any yet."""
        if self._held is not None:
            held, self._held = self._held, None
            return held
        self._want()
        while True:
            try:
                reply = self._got.get(timeout=0.5) if wait else self._got.get_nowait()
            except queue.Empty:
                if not wait:
                    return None
                self._session.watch()
                continue
            self._out = False
            if isinstance(reply, BaseException):
                raise reply
            return reply

    def hold(self, reply: dict[str, Any]) -> None:
        """Not now: the next ``take`` gives it."""
        self._held = reply

    @property
    def holding(self) -> bool:
        return self._held is not None


def _serve(session: Session, engine: Any, work: Path, params: dict[str, Any]) -> int:
    answered = 0
    asker = _Asker(session, getattr(engine, "together", 1))

    def between() -> None:
        """While a video is looked at: an image put in meanwhile is answered between two of its parts."""
        while not asker.holding:
            reply = asker.take(wait=False)
            if reply is None:
                return
            task = reply.get("task")
            if reply.get("stop"):
                raise Stop(str(reply["stop"]))
            if task and task["kind"] == "image":
                words = getattr(engine, "words", None)
                _look_at_images(session, engine, [task, *(reply.get("more") or [])], work, params)
                if words is not None:
                    engine.words = words
            elif task:
                asker.hold(reply)

    session.call("state", {"state": "ready"})
    print("모델이 켜져 있습니다. 볼 것을 기다립니다.", flush=True)
    while True:
        reply = asker.take() or {}
        if reply.get("stop"):
            session.why = str(reply["stop"])
            return answered
        task = reply.get("task")
        if not task:
            continue
        if task["kind"] == "video":
            from . import serving_video

            if hasattr(engine, "words"):
                engine.words = str(task.get("words") or "")
            serving_video.look(session, engine, task, work, between)
        else:
            _look_at_images(session, engine, [task, *(reply.get("more") or [])], work, params)
        answered += 1


def _look_at_images(
    session: Session, engine: Any, tasks: list[dict[str, Any]], work: Path, params: dict[str, Any]
) -> None:
    """One image, or as many as the engine takes at once. One's own trouble is told for that one; when the lot fails,
    each is tried alone, so that one bad image does not take the others with it."""
    inputs = work / "inputs"
    in_container = (params.get("environment") or {}).get("kind") == "docker"
    builtin = bool((params.get("template") or {}).get("builtin"))
    if hasattr(engine, "words"):  # a module's model that finds what is written
        engine.words = str(tasks[0].get("words") or "")
    conf = float(tasks[0].get("conf") or 0.05)

    def answer(some: list[tuple[dict[str, Any], Path]]) -> None:
        rows, seconds = engine.answer([image for _, image in some], conf, session.watch)
        for (task, _), row in zip(some, rows, strict=True):
            session.call("answer", {"id": task["id"], "result": row, "ms": round(seconds / len(some) * 1000, 1)})

    def failed(task: dict[str, Any], e: Exception) -> None:
        session.call("answer", {"id": task["id"], "error": str(e) or e.__class__.__name__})

    ready = []
    for task in tasks:
        try:
            source = session.input_file(task, inputs)
            image = readable(source, inputs, f"{task['id']}-read", builtin)
            if in_container and work not in image.parents:  # the container sees the session's folder only
                shutil.copyfile(image, inputs / f"{task['id']}-in{image.suffix.lower()}")
                image = inputs / f"{task['id']}-in{image.suffix.lower()}"
            ready.append((task, image))
        except (ValueError, OSError) as e:  # this input's own trouble: the model stays
            failed(task, e)
    try:
        if ready:
            answer(ready)
    except (ValueError, OSError) as e:
        for each in ready if len(ready) > 1 else []:
            try:
                answer([each])
            except (ValueError, OSError) as own:
                failed(each[0], own)
        if len(ready) == 1:
            failed(ready[0][0], e)
    for task in tasks:
        for left in inputs.glob(f"{task['id']}*"):
            left.unlink(missing_ok=True)
