"""What was found in a video (추론), kept as files beside the database: ``<home>/infer/results/<task>/``.

    rows-<n>.jsonl     100 samples each: [number, time, labels, scores] ([…, [], [], top] for a classifier)
    part-<n>.webm      two seconds of the copy the screen plays, and part-<n>.txt which sample each picture shows
    bars.json          how many of each class at which confidence, over the length of the video
    drawn.<ext>        the video with what was found drawn on it, once someone asked for it

The task's own row has the numbers a screen follows (``result["video"]``).
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from badamoa.core import tasks as task_names
from badamoa.core.protocol import TERMINAL_STATUSES

from . import infer, services
from .config import HubSettings
from .db import write_lock
from .infer_models import InferLook, InferSession, InferTask
from .models import Job, Node, User
from .services import ServiceError
from .train_models import ModelVersion

ROWS = 100  # samples in one file
BINS = 240  # of the bar over the video
STEPS = 20  # of confidence, 5% each
MAX_ROWS_AT_ONCE = 2000


def folder(settings: HubSettings, task_id: int) -> Path:
    path = infer.frames_path(settings, task_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def fresh(settings: HubSettings, task_id: int) -> None:
    """A video looked at anew: what an earlier try left goes."""
    shutil.rmtree(infer.frames_path(settings, task_id), ignore_errors=True)


def wants_copy(db: Session, task: InferTask) -> bool:
    """Whether this one makes the copy to play: not when another model of the look is making (or made) the same."""
    others = db.scalars(
        select(InferTask).where(
            InferTask.look_id == task.look_id, InferTask.input_key == task.input_key, InferTask.id != task.id
        )
    )
    every = (task.options or {}).get("every") or 0
    for other in others:
        info = (other.result or {}).get("video") or {}
        if ((other.options or {}).get("every") or 0) == every and (other.state == "running" or info.get("whole")):
            return False
    return True


# ---- from the node --------------------------------------------------------------------------------------


def _task(db: Session, node: Node, job_id: str, task_id: int) -> InferTask | None:
    _, session = infer._serving(db, node, job_id)
    task = db.get(InferTask, task_id)
    return task if task is not None and task.session_id == session.id else None


def take_frames(db: Session, settings: HubSettings, node: Node, job_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Some samples' answers. ``{"stop": True}``: nobody waits for the rest."""
    task = _task(db, node, job_id, int(body.get("id") or 0))
    if task is None or task.state != "running":
        return {"stop": True}
    rows = [_clean(row) for row in (body.get("rows") or [])[:MAX_ROWS_AT_ONCE]]
    where = folder(settings, task.id)
    info = {k: v for k, v in (body.get("info") or {}).items() if isinstance(v, int | float | bool)}
    old = (task.result or {}).get("video") or {}
    if rows:
        files: dict[int, list[str]] = {}
        for row in rows:
            files.setdefault(row[0] // ROWS, []).append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        for number, lines in files.items():
            with (where / f"rows-{number:06d}.jsonl").open("a", encoding="utf-8") as out:
                out.write("\n".join(lines) + "\n")
        _count(where, rows, float(info.get("duration") or old.get("duration") or 0))
    write_lock(db)
    db.refresh(task)
    if task.state != "running":
        return {"stop": True}
    video = {**((task.result or {}).get("video") or {"parts": 0, "frames": 0, "upto": 0.0}), **info}
    video["frames"] += len(rows)
    if rows:
        video["upto"] = rows[-1][1]
    total, elapsed = video.get("total") or 0, float(body.get("elapsed") or 0)
    going = video["frames"] and total > video["frames"]
    video["left_s"] = round(elapsed / video["frames"] * (total - video["frames"])) if going else None
    task.result = {**(task.result or {}), "video": video}
    task.ms, task.changed = float(body.get("ms") or 0), infer._tick(db)
    session = db.get(InferSession, task.session_id)
    if session is not None:
        session.last_used_at = infer.utcnow()
    return {"stop": False}


def _clean(row: list[Any]) -> list[Any]:
    head = [int(row[0]), round(float(row[1]), 4)]
    if len(row) > 4:
        return [*head, [], [], infer._clean_result({"top": row[4]})["top"]]
    found = infer._clean_result({"labels": row[2], "scores": row[3]})
    return [*head, found["labels"], found["scores"]]


def _count(where: Path, rows: list[list[Any]], duration: float) -> None:
    """Add samples to the bars: by place in the video, class, and confidence in steps of 5%."""
    path = where / "bars.json"
    try:
        bars = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        bars = {"bin_s": max(duration / BINS, 0.05) if duration else 1.0, "samples": {}, "found": {}}
    for row in rows:
        place = str(int(row[1] / bars["bin_s"]))
        bars["samples"][place] = bars["samples"].get(place, 0) + 1
        for label, score in zip(row[2], row[3], strict=False):
            step = STEPS - 1 if score is None else min(STEPS - 1, int(score * STEPS + 1e-9))
            key = f"{place}:{label[0]}:{step}"
            bars["found"][key] = bars["found"].get(key, 0) + 1
    part = path.with_suffix(".part")
    part.write_text(json.dumps(bars), encoding="utf-8")
    part.replace(path)


def take_part(
    db: Session, settings: HubSettings, node: Node, job_id: str, task_id: int, number: int, samples: str, content: bytes
) -> None:
    task = _task(db, node, job_id, task_id)
    if task is None or task.state not in ("running", "stopped", "done") or not 0 <= number < 1_000_000:
        return
    where = folder(settings, task.id)
    if content:
        (where / f"part-{number:06d}.webm").write_bytes(content)
    (where / f"part-{number:06d}.txt").write_text(samples, encoding="utf-8")
    write_lock(db)
    db.refresh(task)
    video = dict((task.result or {}).get("video") or {"frames": 0, "upto": 0.0})
    ready = int(video.get("parts") or 0)
    while (where / f"part-{ready:06d}.txt").is_file():  # they may come out of order: only what plays through counts
        ready += 1
    video["parts"] = ready
    task.result = {**(task.result or {}), "video": video}
    task.changed = infer._tick(db)


# ---- for the screen -----------------------------------------------------------------------------------------


def mine(db: Session, user: User, task_id: int) -> InferTask:
    task = db.get(InferTask, task_id)
    look = db.get(InferLook, task.look_id) if task is not None else None
    if look is None or look.user_id != user.id:
        raise ServiceError(404, "본 기록을 찾을 수 없습니다.")
    return task


def rows_file(settings: HubSettings, task: InferTask, number: int) -> list[Any]:
    path = infer.frames_path(settings, task.id) / f"rows-{number:06d}.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def every_row(settings: HubSettings, task: InferTask) -> Iterator[list[Any]]:
    for path in sorted(infer.frames_path(settings, task.id).glob("rows-*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)


def bars(settings: HubSettings, task: InferTask) -> dict[str, Any]:
    path = infer.frames_path(settings, task.id) / "bars.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"bin_s": 1.0, "samples": {}, "found": {}}


def part(settings: HubSettings, task: InferTask, number: int) -> tuple[Path | None, str]:
    where = infer.frames_path(settings, task.id)
    file, samples = where / f"part-{number:06d}.webm", where / f"part-{number:06d}.txt"
    if not samples.is_file():
        raise ServiceError(404, "아직 만들지 않은 부분입니다.")
    return (file if file.is_file() else None), samples.read_text(encoding="utf-8")


def _names(db: Session, task: InferTask) -> tuple[list[str], str]:
    look = db.get(InferLook, task.look_id)
    spec = next((m for m in look.models if m["what"] == task.what), {"what": task.what})
    ref = infer._ref_of(db, spec)
    return list(ref["classes"]), ref["task"]


def download(db: Session, settings: HubSettings, task: InferTask, kind: str, conf: float, off: list[str]) -> Iterator[str]:
    """What was found at every sample, as the screen shows it (its confidence and classes), in the video's pixels."""
    names, model_task = _names(db, task)
    video = (task.result or {}).get("video") or {}
    width, height = int(video.get("width") or 1), int(video.get("height") or 1)
    hidden = set(off)

    def name(number: int) -> str:
        return names[number] if 0 <= number < len(names) else f"#{number}"

    def found(row: list[Any]) -> list[dict[str, Any]]:
        if len(row) > 4:
            return [{"class": name(c), "confidence": p} for c, p in row[4]]
        out = []
        for label, score in zip(row[2], row[3], strict=False):
            if (1 if score is None else score) < conf or name(label[0]) in hidden:
                continue
            cx, cy, w, h = label[1:5]
            box = {"x": (cx - w / 2) * width, "y": (cy - h / 2) * height, "width": w * width, "height": h * height}
            one: dict[str, Any] = {"class": name(label[0]), "confidence": score, **{k: round(v, 1) for k, v in box.items()}}
            if task_names.same(model_task, "segment") and len(label) >= 11:
                pairs = zip(label[5::2], label[6::2], strict=False)
                one["outline"] = [[round(x * width, 1), round(y * height, 1)] for x, y in pairs]
            elif task_names.same(model_task, "pose"):
                points = zip(label[5::3], label[6::3], label[7::3], strict=False)
                one["keypoints"] = [[round(x * width, 1), round(y * height, 1), seen > 0] for x, y, seen in points]
            out.append(one)
        return out

    if kind == "csv":
        cells = ["화면", "시각(초)", "클래스", "신뢰도", "x", "y", "폭", "높이"]
        yield "\ufeff" + ",".join(cells) + "\r\n"
        for row in every_row(settings, task):
            line = io.StringIO()
            write = csv.writer(line)
            for one in found(row):
                box = [one[k] for k in ("x", "y", "width", "height")] if "x" in one else []
                write.writerow([row[0], row[1], one["class"], one["confidence"], *box])
            yield line.getvalue()
        return
    head = {"width": width, "height": height, "duration": video.get("duration"), "min_confidence": conf}
    yield json.dumps(head, ensure_ascii=False)[:-1] + ', "frames": [\n'
    first = True
    for row in every_row(settings, task):
        one = {"frame": row[0], "time": row[1], "predictions": found(row)}
        yield ("" if first else ",\n") + json.dumps(one, ensure_ascii=False)
        first = False
    yield "\n]}\n"


# ---- the video with the boxes drawn on it -----------------------------------------------------------------------


def draw(db: Session, settings: HubSettings, user: User, task: InferTask, shown: dict[str, Any]) -> None:
    """Have the server that read the video draw it again with what the screen shows. A job of its own, without a GPU."""
    video = (task.result or {}).get("video") or {}
    if not video.get("frames"):
        raise ServiceError(409, "아직 나온 결과가 없습니다.")
    now = drawn_view(db, settings, task)
    if now is not None and now["state"] == "making":
        raise ServiceError(409, "그린 영상을 이미 만들고 있습니다.")
    session = db.get(InferSession, task.session_id) if task.session_id else None
    node = db.get(Node, session.node_id) if session is not None else None
    if node is None or services.node_status(node, settings) != "online":
        raise ServiceError(409, "이 영상을 읽은 서버가 응답하지 않습니다.")
    names, model_task = _names(db, task)
    colours = [[int(v) & 255 for v in c[:3]] for c in (shown.get("colours") or [])[: max(1, len(names))]]
    kind = "mp4" if shown.get("format") == "mp4" else "webm"
    params = {
        "task_id": task.id,
        "input": {
            **infer._for_node(db, settings, node, task),
            "side": max(int(video.get("width") or 0), int(video.get("height") or 0)),  # how large its tags are written
        },
        "classes": names,
        "task": model_task,
        "conf": min(1.0, max(0.0, float(shown.get("conf") or 0))),
        "off": [str(v) for v in shown.get("off") or []],
        "tag": shown.get("tag") if shown.get("tag") in ("both", "name", "none") else "both",
        "fill": bool(shown.get("fill")),
        "colours": colours,
        "format": kind,
    }
    job = services.create_job(db, user, "model.draw", params, node.id, via="ui", gpus=0)
    for old in infer.frames_path(settings, task.id).glob("drawn.*"):
        old.unlink(missing_ok=True)
    write_lock(db)
    db.refresh(task)
    task.result = {**(task.result or {}), "drawn": {"job_id": job.id, "format": kind, "done": 0.0}}
    task.changed = infer._tick(db)


def drawn_view(db: Session, settings: HubSettings, task: InferTask) -> dict[str, Any] | None:
    drawn = (task.result or {}).get("drawn")
    if not drawn:
        return None
    job = db.get(Job, drawn["job_id"])
    path = infer.frames_path(settings, task.id) / f"drawn.{drawn['format']}"
    if path.is_file():
        return {"state": "ready", "format": drawn["format"], "bytes": path.stat().st_size, "done": 1.0, "error": ""}
    if job is None or job.status in TERMINAL_STATUSES:
        why = infer._last_words(db, job) if job is not None else ""
        return {"state": "failed", "format": drawn["format"], "error": why or "그린 영상을 만들지 못했습니다.", "done": 0}
    return {"state": "making", "format": drawn["format"], "done": drawn.get("done") or 0, "error": ""}


def _drawing(db: Session, node: Node, job_id: str) -> tuple[Job, InferTask]:
    job = db.get(Job, job_id)
    if job is None or job.type != "model.draw" or job.node_id != node.id or job.status != "running":
        raise ServiceError(404, "이 서버에서 돌고 있는 작업이 아닙니다.")
    task = db.get(InferTask, int((job.params or {}).get("task_id") or 0))
    if task is None:
        raise ServiceError(404, "본 기록이 지워졌습니다.")
    return job, task


def draw_progress(db: Session, node: Node, job_id: str, done: float) -> None:
    _, task = _drawing(db, node, job_id)
    write_lock(db)
    db.refresh(task)
    drawn = {**((task.result or {}).get("drawn") or {}), "done": round(min(1.0, max(0.0, done)), 3)}
    task.result = {**(task.result or {}), "drawn": drawn}
    task.changed = infer._tick(db)


def draw_finish(db: Session, settings: HubSettings, node: Node, job_id: str, temp: Path) -> None:
    job, task = _drawing(db, node, job_id)
    temp.replace(folder(settings, task.id) / f"drawn.{(job.params or {}).get('format') or 'webm'}")
    write_lock(db)
    task.changed = infer._tick(db)


def file_name(db: Session, task: InferTask, ending: str) -> str:
    model = db.get(ModelVersion, task.what.partition(":")[2]) if task.what.startswith("model:") else None
    whose = f" {model.name} v{model.version}" if model is not None else ""
    return f"{Path(infer._input_name(db, task.input)).stem}{whose} 추론.{ending}"
