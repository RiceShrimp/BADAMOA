"""Training jobs (``train.run``): export the release, run the template's code, report to the Hub.

    1. fetch the release's manifest from the Hub and write it in the template's data format
    2. get the template's code (built-in, or downloaded from the Hub and cached by hash)
    3. get the environment's Python (built on first use, or an existing one)
    4. run the template's train command, forwarding its log and metrics as they come
    5. upload the weights and register the model
    6. put whatever else the code left in its output folder on the Hub, then remove the folder

Nothing a run produced stays only on the server that ran it: the Hub keeps the record.

The template's code knows nothing about BADAMOA (see ``badamoa.templates``).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx

from badamoa import __version__
from badamoa import templates as shipped
from badamoa.core import templates as template_format

from . import cache as image_cache
from . import containers, envs, exporter, output, places, sync

# While a run is healthy its checkpoint goes to the Hub this often (protection against a crashed
# server); when a run is stopped or fails, the Node Agent sends the newest one right away.
CHECKPOINT_EVERY_S = 300.0
MANIFEST_PAGE = 2000
# Output files are kept one by one up to this many; a job that leaves more gets the rest as one archive.
KEEP_SEPARATELY = 150
SNAPSHOT_BYTES = 64 * 1024**2  # a recorded file up to this size is read whole before it is sent
UPLOADED = "uploaded.txt"  # the files of a job's working folder that are on the Hub already


def send(call, *args: Any, **kwargs: Any) -> httpx.Response:
    """A request to the Hub that survives a dropped connection.

    Reports are minutes apart during training, and the Hub closes idle connections;
    now and then a request goes out on one that has just been closed. Trying again
    is safe because the Hub treats repeated reports as the same report.
    """
    for attempt in range(3):
        try:
            return call(*args, **kwargs)
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


# ---- a Hub out of reach ----------------------------------------------------------------------------

CALL = httpx.Timeout(60, connect=10)  # reports and small files
UPLOAD = httpx.Timeout(600, connect=10, write=60)  # a connection that went dead is noticed, however big the file
HOLD_S = 7 * 24 * 3600.0  # a finished training waits this long to hand in its model
TROUBLE_S = 600.0  # and this long for a Hub that is there but answers with an error of its own


class HubAway(Exception):
    """The Hub cannot be reached, or is settling what became of this run while the node was out of touch
    (``hub.reconnect``): nothing was taken in, and the same can be sent again later."""

    def __init__(self, why: str, patience: float = HOLD_S) -> None:
        super().__init__(why)
        self.patience = patience


def once(call: Callable[[], httpx.Response]) -> httpx.Response:
    """One try. ``HubAway``: later, then."""
    try:
        resp = call()
    except httpx.TransportError as e:
        raise HubAway(str(e) or type(e).__name__) from e
    if resp.status_code >= 500:
        raise HubAway(resp.text[:200], HOLD_S if resp.status_code in (502, 503, 504) else TROUBLE_S)
    return resp


def until_back(call: Callable[[], httpx.Response], stopped: Callable[[], bool] | None = None) -> httpx.Response:
    """The same request until the Hub takes it (or refuses it): what hours of training made is not lost to a Hub that
    is being restarted, or a network that is down. ``stopped``: whoever asks is being stopped, and does not wait."""
    began, wait = 0.0, 1.0
    while True:
        try:
            resp = once(call)
        except HubAway as e:
            if stopped is not None and stopped():
                raise
            if not began:
                began = time.monotonic()
                print(f"Hub에 닿지 않습니다 ({e}). 다시 이어질 때까지 결과를 가지고 기다립니다.", flush=True)
            elif time.monotonic() - began > e.patience:
                raise RuntimeError(f"Hub에 닿지 않아 결과를 넘기지 못했습니다: {e}") from e
            time.sleep(wait)
            wait = min(wait * 2, 15.0)
            continue
        if began:
            print("Hub와 다시 이어졌습니다.", flush=True)
        return resp


class Sender:
    """What a training reports while it runs: metrics about once a second however often the code logs, and the files
    it records. The training never waits for the Hub: what cannot be sent is held, in order, and goes when the Hub is
    back. Files are copied meanwhile, for the code may write the same one again every epoch."""

    BATCH = 2000  # metrics of one report, after a long time apart

    def __init__(self, client: httpx.Client, base: str, work: Path) -> None:
        self._client, self._base, self._work = client, base, work
        self._events: list[tuple[str, dict[str, Any]]] = []
        self._files: list[tuple[Path, Path, dict[str, Any]]] = []  # (what to send, the file it is, the code's event)
        self._lock, self._sending = threading.Lock(), threading.Lock()
        self._copies = 0
        self.away = False

    def report(self, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._events.append((event, data))

    def went_away(self, why: object) -> None:
        if not self.away:
            self.away = True
            print(f"Hub에 닿지 않습니다 ({why}). 학습은 계속하고, 지표와 파일은 가지고 있다가 보냅니다.", flush=True)

    def file(self, path: Path, event: dict[str, Any]) -> None:
        """A file the code recorded (a plot, sample predictions): stored with the run, never fatal."""
        with self._lock:
            waiting = bool(self._files)
        if not self.away and not waiting:
            try:
                self._put(path, path, event, once)
                return
            except HubAway as e:
                self.went_away(e)
        kept = path
        if path.stat().st_size <= SNAPSHOT_BYTES:
            self._copies += 1
            kept = self._work / "held" / f"{self._copies}{path.suffix}"
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, kept)
        with self._lock:
            self._files.append((kept, path, event))

    def _put(self, kept: Path, path: Path, event: dict[str, Any], call: Any) -> None:
        media = {k: event.get(k) for k in ("key", "step", "caption", "media")}
        if put_run_file(self._client, self._base, kept, str(event.get("name") or path.name), call=call, **media):
            note_uploaded(self._work, path)

    def _next(self) -> tuple[int, dict[str, Any]]:
        """The next report and how many events it holds: metrics next to each other go together."""
        event, data = self._events[0]
        if event != "epoch":
            return 1, {"event": event, "data": data}
        batch = []
        for kind, entry in self._events[: self.BATCH]:
            if kind != "epoch":
                break
            batch.append(entry)
        return len(batch), {"event": "epoch", "data": {"batch": batch}}

    def flush(self, call: Any = once) -> None:
        """Send what waits. ``HubAway`` leaves it for the next time; what the Hub refuses is not sent again."""
        with self._sending:
            sent = 0
            while True:
                with self._lock:
                    if not self._events:
                        break
                    count, body = self._next()
                resp = call(lambda body=body: self._client.post(f"{self._base}/report", json=body, timeout=CALL))
                with self._lock:
                    del self._events[:count]
                if resp.status_code != 200:
                    raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:300]}")
                sent += count
            while True:
                with self._lock:
                    if not self._files:
                        break
                    kept, path, event = self._files[0]
                try:
                    self._put(kept, path, event, call)
                except OSError as e:
                    print(f"파일을 기록하지 못했습니다 ({path.name}): {e}", flush=True)
                with self._lock:
                    self._files.pop(0)
                if kept != path:
                    kept.unlink(missing_ok=True)
            if self.away and sent:  # (nothing to send says nothing of the Hub)
                self.away = False
                print("Hub와 다시 이어져, 그동안의 지표와 파일을 보냈습니다.", flush=True)

    def run(self, ended: threading.Event) -> None:
        """Until the training ends."""
        wait = 1.0
        while not ended.wait(wait):
            wait = 1.0
            try:
                self.flush()
            except HubAway as e:
                self.went_away(e)
                wait = 3.0
            except (RuntimeError, httpx.HTTPError):
                pass  # refused: said again, and for good, when the training is over


def last_checkpoint(job_dir: Path) -> tuple[Path, int] | None:
    """The newest checkpoint a training job recorded in its working folder, with its epoch."""
    try:
        info = json.loads((job_dir / "checkpoint.json").read_text(encoding="utf-8"))
        path = Path(info["path"])
    except (OSError, ValueError, KeyError):
        return None
    return (path, int(info.get("epoch") or 0)) if path.is_file() else None


def _put_file(client: httpx.Client, base: str, path: Path, query: dict[str, Any]) -> httpx.Response:
    with path.open("rb") as stream:
        return client.put(f"{base}/artifact", params=query, content=stream, timeout=UPLOAD)


def upload_checkpoint(client: httpx.Client, base: str, job_dir: Path, call: Any = once) -> bool:
    """Send a job's newest checkpoint to the Hub. True when the Hub now has it."""
    found = last_checkpoint(job_dir)
    if found is None:
        return False
    path, epoch = found
    query = {"name": path.name, "kind": "checkpoint", "epoch": epoch}
    return call(lambda: _put_file(client, base, path, query)).status_code == 200


def note_uploaded(job_dir: Path, path: Path) -> None:
    with (job_dir / UPLOADED).open("a", encoding="utf-8") as f:
        f.write(f"{path.resolve()}\n")


def output_files(job_dir: Path) -> list[tuple[Path, str]]:
    """What the code left in its output folder and is not on the Hub yet, with the name to keep each under."""
    out = job_dir / "out"
    if not out.is_dir():
        return []
    try:
        sent = set((job_dir / UPLOADED).read_text(encoding="utf-8").splitlines())
    except OSError:
        sent = set()
    everything = [p for p in out.rglob("*") if p.is_file()]
    # One folder holding everything (Ultralytics writes into "train") is not part of the names.
    tops = {p.relative_to(out).parts[0] for p in everything}
    root = out / next(iter(tops)) if len(tops) == 1 and (out / next(iter(tops))).is_dir() else out
    left = [
        (p, p.relative_to(root).as_posix())
        for p in everything
        if not p.name.endswith(".part") and p.stat().st_size > 0 and str(p.resolve()) not in sent
    ]
    return sorted(left, key=lambda entry: (entry[1].count("/"), entry[1]))


def keep_outputs(job_dir: Path, put: Callable[[Path, str], bool]) -> tuple[int, int]:
    """Put the rest of a job's output folder on the Hub: (files kept, their bytes). Never raises."""
    kept = size = 0
    try:
        files = output_files(job_dir)
        for path, name in files[:KEEP_SEPARATELY]:
            if put(path, name):
                kept, size = kept + 1, size + path.stat().st_size
        rest = files[KEEP_SEPARATELY:]
        if rest:
            archive = job_dir / "outputs.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
                for path, name in rest:
                    bundle.write(path, name)
            if put(archive, archive.name):
                kept, size = kept + len(rest), size + archive.stat().st_size
    except (OSError, httpx.HTTPError, HubAway) as e:
        print(f"결과 파일 일부를 Hub에 보관하지 못했습니다: {e}", flush=True)
    return kept, size


def put_run_file(client: httpx.Client, base: str, path: Path, name: str, call: Any = once, **media: Any) -> bool:
    """Store a file with the training run of this job. False (and a line in the log) when the Hub refused it.

    ``media``: ``key``, ``step``, ``caption`` and ``media`` ("table") of a per-step image or table.
    """
    query = {"name": name, "kind": "file", **{k: v for k, v in media.items() if v not in (None, "")}}
    if path.stat().st_size <= SNAPSHOT_BYTES:
        # Read it first: code that rewrites the file every epoch may be writing it right now,
        # and a body that grows while it is sent breaks the upload.
        whole = path.read_bytes()
        resp = call(lambda: client.put(f"{base}/artifact", params=query, content=whole, timeout=CALL))
    else:
        resp = call(lambda: _put_file(client, base, path, query))
    if resp.status_code != 200:
        print(f"파일을 기록하지 못했습니다 ({name}): {resp.text[:200]}", flush=True)
    return resp.status_code == 200


def _device() -> str:
    """The Hub exposes only the GPUs it reserved, so they are always numbered from 0 here."""
    visible = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    return ",".join(str(i) for i in range(len(visible))) if visible else "cpu"


def manifest_stream(client: httpx.Client, base: str) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
    """The manifest header plus a lazy stream of its items (paged by item id)."""

    def page(after: int) -> dict[str, Any]:
        # paints: this node hides what is to be hidden (the Hub gives a version with such places to no other)
        resp = send(client.get, f"{base}/manifest", params={"after": after, "limit": MANIFEST_PAGE, "paints": 1})
        if resp.status_code != 200:
            raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:300]}")
        return resp.json()

    first = page(0)

    def items() -> Iterator[dict[str, Any]]:
        current = first
        while True:
            yield from current["items"]
            if current.get("next") is None:
                return
            current = page(current["next"])

    return first, items()


def template_dir(client: httpx.Client, base: str, node_home: Path, template: dict[str, Any]) -> Path:
    """The folder holding the template's code on this node."""
    if template.get("builtin"):
        folder = shipped.builtin().get(template["name"])
        if folder is None:
            raise RuntimeError(f"이 서버의 MOA에는 내장 템플릿 {template['name']}이 없습니다. 서버의 MOA를 업데이트하세요.")
        return folder
    digest = template["sha256"]
    where = places.of(node_home)
    found = where.find("cache", "templates", digest)  # fetched before, maybe into the node's home
    if (found / template_format.MANIFEST).is_file():
        return found
    folder = where.templates / digest
    folder.parent.mkdir(parents=True, exist_ok=True)
    resp = client.get(f"{base}/template", timeout=300)
    if resp.status_code != 200:
        raise RuntimeError(f"템플릿을 받지 못했습니다 ({resp.status_code}): {resp.text[:300]}")
    staging = folder.with_name(f"{digest}.{os.getpid()}.part")
    shutil.rmtree(staging, ignore_errors=True)
    template_format.unpack(resp.content, staging)
    try:
        staging.rename(folder)
    except OSError:  # another job unpacked it first
        shutil.rmtree(staging, ignore_errors=True)
    return folder


def command_for(entrypoint: str, python: Path, config_path: Path) -> list[str]:
    """``python train.py --config {config}`` → the environment's Python and the real config path."""
    parts = shlex.split(entrypoint, posix=os.name != "nt")
    parts = [part.strip('"') for part in parts]
    if parts and parts[0] in ("python", "python3"):
        parts[0] = str(python)
    return [part.replace("{config}", str(config_path)) for part in parts]


def container_args(entrypoint: str, config_inside: str) -> list[str]:
    """``python train.py --config {config}`` as the container runs it: its own Python, the config's path inside."""
    parts = [part.strip('"') for part in shlex.split(entrypoint, posix=True)]
    return [part.replace("{config}", config_inside) for part in parts]


def package_getter(client: httpx.Client) -> Callable[[str], bytes]:
    """Fetches an in-house wheel from the Hub's package list by its hash."""

    def get(digest: str) -> bytes:
        resp = send(client.get, f"/api/agent/packages/{digest}", timeout=1800)
        if resp.status_code != 200:
            raise RuntimeError(f"Hub의 사내 패키지를 받지 못했습니다 ({resp.status_code}): {resp.text[:200]}")
        return resp.content

    return get


def ready_environment(
    home: Path, spec: dict[str, Any], log: Callable[[str], None] = print, client: httpx.Client | None = None
) -> tuple[Path | None, list[str], dict[str, Any]]:
    """Have a run's environment ready on this node.

    Returns the Python to start (None for a Docker image, which runs as a container), what is installed
    in it, and facts for the run's record: the image and its id, or where the packages that did not come
    from an index came from (``sources``). ``client`` fetches the Hub's in-house wheels when the spec names any.
    """
    if spec.get("kind") == "docker":
        image = str(spec.get("image") or "")
        image_id = containers.ensure(home, image, log)
        return None, containers.packages(image, envs.PACKAGES), {"image": image, "image_id": image_id}
    python = envs.resolve(home, spec, log, package_getter(client) if client is not None else None)
    # the node's own Python (code that needs only the standard library) is BADAMOA's, not the template's
    found = envs.sources(python) if python != Path(sys.executable) else {}
    return python, envs.packages(python), ({"sources": found} if found else {})


def launch(
    *,
    job_id: str,
    home: Path,
    spec: dict[str, Any],
    python: Path | None,
    entrypoint: str,
    config: dict[str, Any],
    config_path: Path,
    code: Path,
    work: Path,
    mounts: list[tuple[Path, bool]],
) -> tuple[list[str], dict[str, str], Callable[[str], Path]]:
    """How to start a template's entry point, and write its config.

    In a virtual environment (or a server's Python) the code runs as a process here; with a Docker image,
    as a container with ``work``, the code, the SDK, the caches and ``mounts`` (node folder, read-only)
    mounted in. Returns the command, the environment of the process that starts it (never the node's
    credentials), and how to turn a path the code reports into a path on this node.
    """
    plain = {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "NO_COLOR": "1"}
    where = places.of(home)
    ultralytics = where.ultralytics  # Ultralytics keeps its settings here, not in the user's own
    ultralytics.mkdir(parents=True, exist_ok=True)
    if spec.get("kind") != "docker":
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        env = envs.code_env(
            {
                **plain,
                # Template code can ``import badamoa_sdk`` without shipping or installing it.
                "PYTHONPATH": os.pathsep.join(p for p in (str(shipped.SDK), os.environ.get("PYTHONPATH", "")) if p),
                "YOLO_CONFIG_DIR": str(ultralytics),
            }
        )

        def here(text: str) -> Path:
            path = Path(text)
            return path if path.is_absolute() else code / path

        return command_for(entrypoint, python or Path(sys.executable), config_path), env, here

    folders = [work, *where.roots(), *(folder for folder, _ in mounts)]
    config_path.write_text(json.dumps(containers.translate(config, folders), ensure_ascii=False), encoding="utf-8")
    if config.get("data"):
        containers.rewrite_data_yaml(Path(str(config["data"])))
    cache = Path(str(config.get("cache") or work))
    inner = {
        **plain,
        "PYTHONPATH": containers.inside(shipped.SDK),
        "YOLO_CONFIG_DIR": containers.inside(ultralytics),
        # pretrained weights other libraries fetch: kept between runs like in a virtual environment
        "TORCH_HOME": containers.inside(cache / "torch"),
        "HF_HOME": containers.inside(cache / "huggingface"),
    }
    every = [(work, False), (code, True), (shipped.SDK, True), (ultralytics, False), (cache, False), *mounts]
    command = containers.command(
        str(spec.get("image") or ""),
        job_id,
        container_args(entrypoint, containers.inside(config_path)),
        mounts=every,
        workdir=code,
        env=inner,
        gpus=containers.gpu_list(),
    )

    def there(text: str) -> Path:
        path = Path(containers.outside(text))
        return path if path.is_absolute() else code / path

    return command, envs.code_env(), there


def run(params: dict[str, Any]) -> dict[str, Any]:
    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    node_home = Path(home).resolve()
    where = places.of(node_home)
    work = where.runs / job_id
    base = f"/api/agent/jobs/{job_id}/train"
    template = params["template"]

    with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:

        def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            resp = until_back(lambda: client.post(base + path, json=body, timeout=CALL))
            if resp.status_code != 200:
                raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:300]}")
            return resp.json()

        def stage(name: str) -> None:
            post("/report", {"event": "stage", "data": {"stage": name}})

        # 1. dataset (images registered on another node come from its cache here, fetched first if missing)
        stage("data")
        folder = Path(os.environ.get("BADAMOA_CACHE_DIR") or node_home / "cache")
        sync.receive(client, job_id, folder)
        header, listed = manifest_stream(client, base)
        local = set(header["locations"])
        locations = {**header["locations"], "cache": str(folder)}

        def placed(stream: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
            for item in stream:
                if str(item.get("location_id")) not in local:  # not registered here: the copy received
                    ext = Path(item["rel_path"]).suffix
                    item = {**item, "location_id": "cache", "rel_path": image_cache.rel_of(item["sha256"], ext)}
                yield item

        items = placed(listed)
        print(f"{header['dataset']} {header['version']} 버전을 학습 형식으로 준비합니다: {work / 'data'}")
        spec = params.get("environment") or {}
        in_container = spec.get("kind") == "docker"
        options = exporter.ExportOptions(
            classes=[int(c) for c in params.get("classes") or []],
            unlabelled=params.get("unlabelled") or "exclude",
            val_fraction=float(params.get("val_fraction", 0.2)),
            # a Linux container on Windows cannot follow a link to C:\…: hard links or copies
            symlinks=not (in_container and os.name == "nt"),
            painted=where.painted,
        )
        shutil.rmtree(work, ignore_errors=True)
        data_format = template.get("data_format", "yolo")
        build = exporter.BUILDERS.get(data_format)
        if build is None:
            raise RuntimeError(f"이 서버의 MOA는 데이터 형식 {data_format}을 지원하지 않습니다. MOA를 업데이트하세요.")
        summary = build(items, header["classes"], locations, work / "data", options)
        held = header.get("held")
        if held and summary["val_source"] == "release":  # the Hub chose what to validate on: whole videos
            summary["val_source"] = "video" if held["by"] == "video" else "video-end"
        counts, left_out = summary["items"], summary["excluded"]
        print(
            f"이미지 train {counts['train']:,} · val {counts['val']:,} · test {counts['test']:,} · "
            f"{'라벨' if data_format == 'imagefolder' else '박스'} {summary['boxes']:,} · 클래스 {len(summary['classes'])}개"
        )
        if summary["val_source"] == "holdout":
            print(f"버전에 val split이 없어 train의 {options.val_fraction:.0%}를 검증용으로 떼었습니다.")
        elif summary["val_source"] == "video":
            print(f"버전에 val split이 없어 영상 {held['videos']:,}개를 통째로 검증용으로 떼었습니다.")
        elif summary["val_source"] == "video-end":
            print("버전에 val split이 없고 영상이 하나뿐이라 그 영상의 뒤쪽을 검증용으로 떼었습니다.")
        elif summary["val_source"] == "test":
            print("버전에 val split이 없어 test split으로 검증합니다.")
        elif summary["val_source"] == "train":
            print("검증용으로 뗄 이미지가 부족해 train으로 검증합니다. 지표가 실제보다 높게 나옵니다.")
        if any(left_out.values()):
            print(
                f"제외: 미라벨 {left_out['unlabelled']:,} · 일부 클래스만 라벨 {left_out['partial']:,} · "
                f"파일 없음 {left_out['missing']:,}"
            )
        if summary.get("painted"):
            print(f"애매한 곳을 회색으로 칠한 이미지 {summary['painted']:,}장 (원본은 그대로입니다)")
        if left_out.get("over_half") or left_out.get("unreadable"):
            over, bad = left_out.get("over_half", 0), left_out.get("unreadable", 0)
            print(f"칠할 곳 때문에 뺀 이미지: 절반 넘게 가려야 함 {over:,}장 · 읽지 못함 {bad:,}장")
        post("/report", {"event": "export", "data": {k: v for k, v in summary.items() if k != "data_yaml"}})

        # 2–3. code and environment
        stage("env")
        code = template_dir(client, base, node_home, template)
        python, installed, facts = ready_environment(node_home, spec, client=client)
        # what ran: the packages and where the odd ones came from, the SDK and the promise it keeps
        record = {**({"packages": installed} if installed else {}), **facts, "sdk": __version__}
        post("/report", {"event": "info", "data": {**record, "contract": template_format.CONTRACT}})

        # 4. train
        cache = where.find("cache", "template-data", template["name"])
        cache.mkdir(parents=True, exist_ok=True)
        config = {
            "data": summary["data_yaml"],
            "data_dir": str(work / "data"),
            "out": str(work / "out"),
            "cache": str(cache),
            "device": _device(),
            "classes": summary["classes"],
            "params": params.get("params") or {},
        }
        if template.get("task"):  # what to train: a kind of several tasks reads it (detect, segment, classify, pose …)
            config["task"] = template["task"]
        if params.get("init_weights"):  # continue from a registered model instead of pretrained weights
            start = params["init_weights"]
            cached = where.find("cache", "models", f"{start['blob']}{Path(start['file_name']).suffix}")
            if not cached.is_file():
                resp = client.get(f"{base}/init-weights", timeout=3600)
                if resp.status_code != 200:
                    raise RuntimeError(f"시작할 모델의 가중치를 받지 못했습니다 ({resp.status_code}): {resp.text[:200]}")
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(resp.content)
            config["init_weights"] = str(cached)
            print(f"등록된 모델의 가중치에서 시작합니다: {cached.name}")
        resume = params.get("resume") or {}
        previous = where.find("runs", str(resume.get("job_id") or "-"))
        if resume:
            local = last_checkpoint(previous)
            if local is not None:  # the interrupted run was on this server and its folder is still here
                config["resume_checkpoint"] = str(local[0])
                print(f"이 서버에 남아 있는 체크포인트(epoch {local[1]})에서 이어 갑니다.")
            else:
                resp = send(client.get, f"{base}/checkpoint", timeout=3600)
                if resp.status_code != 200:
                    raise RuntimeError(f"체크포인트를 받지 못했습니다 ({resp.status_code}): {resp.text[:200]}")
                target = work / "resume" / Path(str(resume.get("file_name") or "checkpoint")).name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(resp.content)
                config["resume_checkpoint"] = str(target)
                print(f"Hub에 보관된 체크포인트(epoch {resume.get('epoch')})를 받아 이어 갑니다.")
        config_path = work / "config.json"
        # In a container the images' own folders are mounted too (the export links to them), read-only.
        mounts = [(Path(root), True) for root in locations.values() if root] if os.name != "nt" else []
        weights = Path(str(config["init_weights"])).parent if config.get("init_weights") else where.models
        mounts += [(weights, True), (previous, True)]
        # The node's environment without its credentials: the template's code never acts on the Hub itself.
        command, env, where = launch(
            job_id=job_id,
            home=node_home,
            spec=spec,
            python=python,
            entrypoint=template["entrypoint"],
            config=config,
            config_path=config_path,
            code=code,
            work=work,
            mounts=mounts,
        )
        place = f" · Docker {spec.get('image')}" if in_container else ""
        print(f"학습 시작: {template['name']} {template['version']} · 장치 {config['device']}{place}", flush=True)
        stage("train")
        try:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=code,
            )
        except OSError as e:
            raise RuntimeError(f"학습 명령을 실행하지 못했습니다 ({command[0]}): {e}") from e
        assert proc.stdout is not None
        outcome: dict[str, Any] | None = None

        sender = Sender(client, base, work)
        ended = threading.Event()

        def upload_file(event: dict[str, Any]) -> None:
            path = where(str(event.get("path", "")))
            if not path.is_file():
                print(f"기록할 파일을 찾을 수 없습니다: {path}", flush=True)
                return
            try:
                sender.file(path, event)
            except OSError as e:
                print(f"파일을 기록하지 못했습니다 ({path.name}): {e}", flush=True)

        sent_checkpoint = time.monotonic()

        def note_checkpoint(event: dict[str, Any]) -> None:
            """Remember where the newest checkpoint is; now and then put a copy on the Hub."""
            nonlocal sent_checkpoint
            path = where(str(event.get("path", "")))
            if not path.is_file():
                return
            # Keep our own copy: the code overwrites its file every epoch, and a run stopped in the
            # middle of that write would otherwise leave a broken checkpoint as the newest one.
            stable = work / "checkpoint" / path.name
            stable.parent.mkdir(parents=True, exist_ok=True)
            partial = stable.with_name(stable.name + ".part")
            try:
                before = path.stat()
                shutil.copyfile(path, partial)
                after = path.stat()
            except OSError:
                return
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                return  # it changed while being copied: the previous copy stays the newest good one
            partial.replace(stable)
            marker = {"path": str(stable), "epoch": int(event.get("epoch") or 0)}
            (work / "checkpoint.json").write_text(json.dumps(marker), encoding="utf-8")
            if time.monotonic() - sent_checkpoint >= CHECKPOINT_EVERY_S and not sender.away:
                try:
                    upload_checkpoint(client, base, work)
                except HubAway as e:  # the newest one goes when the Hub is back
                    sender.went_away(e)
                    return
                except (OSError, httpx.HTTPError):
                    pass  # the next one will do
                sent_checkpoint = time.monotonic()

        flusher = threading.Thread(target=sender.run, args=(ended,), daemon=True)
        flusher.start()
        for event in output.Output().events(proc.stdout):
            kind = event.pop("event", "")
            if kind == "result":
                outcome = event
            elif kind == "info":
                sender.report("info", event)
            elif kind == "epoch":  # one epoch finished: metrics at that epoch, and progress
                sender.report("epoch", event)
            elif kind == "log":  # metrics at any step, without touching progress
                sender.report("epoch", {"step": event.get("step", 0), "metrics": event.get("metrics")})
            elif kind == "progress":
                sender.report("epoch", {"epoch": event.get("current"), "epochs": event.get("total")})
            elif kind == "artifact":
                upload_file(event)
            elif kind == "checkpoint":
                note_checkpoint(event)
        ended.set()
        # A batch the thread is still sending must arrive before the final one and the result:
        # arriving after the result it would put the best-so-far back in place of the final metrics.
        flusher.join()
        sender.flush(until_back)
        if proc.wait() != 0:
            raise RuntimeError(f"학습 프로세스가 종료 코드 {proc.returncode}로 끝났습니다.")
        if outcome is None:
            raise RuntimeError("학습 코드가 결과를 알리지 않았습니다. 끝날 때 result(또는 finish)를 호출해야 합니다.")

        # 5. weights → Hub, then register the model
        stage("upload")
        uploaded: dict[str, Any] = {}
        weights = where(str(outcome["weights"])) if outcome.get("weights") else None
        if weights is not None and weights.is_file():
            print(f"가중치 업로드: {weights.name} ({weights.stat().st_size / 1024**2:.1f} MB)", flush=True)
            resp = until_back(lambda: _put_file(client, base, weights, {"name": weights.name}))
            if resp.status_code != 200:
                raise RuntimeError(f"가중치 업로드 실패 ({resp.status_code}): {resp.text[:300]}")
            uploaded = resp.json()
            note_uploaded(work, weights)
        elif weights is not None:
            raise RuntimeError(f"학습 코드가 알린 가중치 파일이 없습니다: {weights}")
        # 6. everything else the code wrote (plots, tables, the last weights): the Hub keeps the whole record
        kept, size = keep_outputs(work, lambda path, name: put_run_file(client, base, path, name, call=until_back))
        if kept:
            print(f"나머지 결과 파일 {kept:,}개 ({size / 1024**2:.1f} MB)를 Hub에 보관했습니다.", flush=True)
        final = {"metrics": outcome.get("metrics") or {}, "classes": outcome.get("classes") or [], "weights": uploaded}
        result = post("/finish", final)
    shutil.rmtree(work, ignore_errors=True)  # the export is links, and everything the run produced is on the Hub now
    if params.get("resume"):
        shutil.rmtree(previous, ignore_errors=True)  # the interrupted run's leftovers are no longer needed
    if result.get("model"):
        print(f"완료: 모델 {result['model']['name']} v{result['model']['version']} 등록")
    else:
        print("완료: 지표를 기록했습니다. 가중치를 알리지 않아 모델은 등록하지 않았습니다.")
    return result

