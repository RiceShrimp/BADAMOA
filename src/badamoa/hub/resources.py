"""Node resources: metric history, per-GPU occupancy, and disk forecasts.

Servers are shared with people who log in and run work by hand, so the Hub never
assumes it owns a GPU: a GPU is free only if no running BADAMOA job reserved it
*and* its current load says nobody else is using it.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import HubSettings
from .db import iso, utcnow
from .models import GpuSpan, Job, Node, NodeMetric

RESOLUTIONS = {"1m": 60, "10m": 600, "1h": 3600}
RETENTION = {"1m": timedelta(hours=24), "10m": timedelta(days=7), "1h": timedelta(days=30)}
# range → (resolution, span)
RANGES: dict[str, tuple[str, timedelta]] = {
    "1h": ("1m", timedelta(hours=1)),
    "6h": ("1m", timedelta(hours=6)),
    "24h": ("10m", timedelta(hours=24)),
    "7d": ("1h", timedelta(days=7)),
    "30d": ("1h", timedelta(days=30)),
}


# ---- metric history -----------------------------------------------------------


def flatten(metrics: dict[str, Any]) -> dict[str, float]:
    """Turn one heartbeat snapshot into scalar series (see docs/SCREEN_SPECS.md 3.2)."""
    series: dict[str, float] = {}

    def put(key: str, value: Any) -> None:
        if isinstance(value, int | float) and not isinstance(value, bool):
            series[key] = float(value)

    def pct(used: Any, total: Any) -> float | None:
        return used / total * 100 if isinstance(used, int | float) and total else None

    put("cpu", metrics.get("cpu_pct"))
    put("mem", pct(metrics.get("memory_used_mb"), metrics.get("memory_total_mb")))
    put("cpu_power", metrics.get("cpu_power_w"))

    gpus = metrics.get("gpus") or []
    gpu_power = [g["power_w"] for g in gpus if isinstance(g.get("power_w"), int | float)]
    for gpu in gpus:
        i = gpu.get("index")
        put(f"gpu{i}_util", gpu.get("utilization_pct"))
        put(f"gpu{i}_mem", pct(gpu.get("memory_used_mb"), gpu.get("memory_total_mb")))
        put(f"gpu{i}_temp", gpu.get("temperature_c"))
        put(f"gpu{i}_power", gpu.get("power_w"))
    utils = [g["utilization_pct"] for g in gpus if isinstance(g.get("utilization_pct"), int | float)]
    if utils:
        put("gpu_util", sum(utils) / len(utils))
    if gpu_power:
        put("gpu_power", sum(gpu_power))
    if gpu_power or "cpu_power" in series:
        put("power", sum(gpu_power) + series.get("cpu_power", 0.0))

    for disk in metrics.get("disks") or []:
        put(f"disk_pct:{disk.get('mount')}", disk.get("pct"))
        put(f"disk_used:{disk.get('mount')}", disk.get("used_gb"))
    for disk in metrics.get("physical_disks") or []:
        put(f"io_busy:{disk.get('name')}", disk.get("busy_pct"))
        put(f"io_read:{disk.get('name')}", disk.get("read_mbps"))
        put(f"io_write:{disk.get('name')}", disk.get("write_mbps"))
    return series


def _bucket(now: datetime, seconds: int) -> datetime:
    epoch = int((now - datetime(1970, 1, 1)).total_seconds())
    return now - timedelta(seconds=epoch % seconds, microseconds=now.microsecond)


def record(db: Session, node_id: str, metrics: dict[str, Any], now: datetime | None = None) -> None:
    """Fold one snapshot into the current bucket of every resolution."""
    values = flatten(metrics)
    if not values:
        return
    now = now or utcnow()
    for res, seconds in RESOLUTIONS.items():
        ts = _bucket(now, seconds)
        row = db.scalar(
            select(NodeMetric).where(NodeMetric.node_id == node_id, NodeMetric.res == res, NodeMetric.ts == ts)
        )
        if row is None:
            row = NodeMetric(node_id=node_id, res=res, ts=ts, data={})
            db.add(row)
        data = dict(row.data or {})
        for key, value in values.items():
            total, count, peak = data.get(key, (0.0, 0, value))
            data[key] = [total + value, count + 1, max(peak, value)]
        row.data = data


def history(db: Session, node_id: str, range_name: str, now: datetime | None = None) -> dict[str, Any]:
    if range_name not in RANGES:
        raise ValueError(f"range는 {list(RANGES)} 중 하나여야 합니다.")
    res, span = RANGES[range_name]
    now = now or utcnow()
    rows = db.scalars(
        select(NodeMetric)
        .where(NodeMetric.node_id == node_id, NodeMetric.res == res, NodeMetric.ts >= now - span)
        .order_by(NodeMetric.ts)
    ).all()
    keys = sorted({key for row in rows for key in row.data})
    series: dict[str, dict[str, list[float | None]]] = {key: {"avg": [], "max": []} for key in keys}
    for row in rows:
        for key in keys:
            cell = row.data.get(key)
            series[key]["avg"].append(round(cell[0] / cell[1], 2) if cell and cell[1] else None)
            series[key]["max"].append(round(cell[2], 2) if cell else None)
    return {
        "range": range_name,
        "resolution": res,
        "step_s": RESOLUTIONS[res],
        "from": iso(now - span),
        "to": iso(now),
        "timestamps": [iso(row.ts) for row in rows],
        "series": series,
    }


def window(db: Session, node_id: str, start: datetime, end: datetime) -> dict[str, Any]:
    """History of a node between two moments (the lifetime of a job), at the finest resolution still kept."""
    rows: list[NodeMetric] = []
    res = "1m"
    for res in RESOLUTIONS:  # minute buckets are pruned first; older jobs fall back to coarser ones
        first = _bucket(start, RESOLUTIONS[res])
        rows = list(
            db.scalars(
                select(NodeMetric)
                .where(NodeMetric.node_id == node_id, NodeMetric.res == res, NodeMetric.ts >= first, NodeMetric.ts <= end)
                .order_by(NodeMetric.ts)
            )
        )
        if rows:
            break
    keys = sorted({key for row in rows for key in row.data})
    series: dict[str, dict[str, list[float | None]]] = {key: {"avg": [], "max": []} for key in keys}
    for row in rows:
        for key in keys:
            cell = row.data.get(key)
            series[key]["avg"].append(round(cell[0] / cell[1], 2) if cell and cell[1] else None)
            series[key]["max"].append(round(cell[2], 2) if cell else None)
    return {
        "resolution": res,
        "step_s": RESOLUTIONS[res],
        "from": iso(_bucket(start, RESOLUTIONS[res])),
        "to": iso(end),
        "timestamps": [iso(row.ts) for row in rows],
        "series": series,
    }


ZOOM_POINTS = 1500  # at most this many buckets in a zoomed view: the finest resolution that stays under it


def zoom(db: Session, node_id: str, start: datetime, end: datetime, now: datetime | None = None) -> dict[str, Any]:
    """History between two moments someone picked on a chart (Grafana's drag-to-zoom).

    The resolution is the finest one that still keeps ``start`` and gives no more than
    ``ZOOM_POINTS`` buckets, so a zoom into the last hour shows minutes and a zoom into
    last week shows hours, with no hole where minute buckets were already pruned.
    """
    now = now or utcnow()
    end = min(end, now)
    if end <= start:
        raise ValueError("끝 시각이 시작 시각보다 뒤여야 합니다.")
    names = list(RESOLUTIONS)
    fits = [
        n for n in names if start >= now - RETENTION[n] and (end - start).total_seconds() / RESOLUTIONS[n] <= ZOOM_POINTS
    ]
    rows: list[NodeMetric] = []
    res = "1h"
    # The finest that fits; a coarser one when it holds nothing there (the node was away, or older data)
    for res in names[names.index(fits[0]) :] if fits else ["1h"]:
        first = _bucket(start, RESOLUTIONS[res])
        rows = list(
            db.scalars(
                select(NodeMetric)
                .where(NodeMetric.node_id == node_id, NodeMetric.res == res, NodeMetric.ts >= first, NodeMetric.ts <= end)
                .order_by(NodeMetric.ts)
            )
        )
        if rows:
            break
    keys = sorted({key for row in rows for key in row.data})
    series: dict[str, dict[str, list[float | None]]] = {key: {"avg": [], "max": []} for key in keys}
    for row in rows:
        for key in keys:
            cell = row.data.get(key)
            series[key]["avg"].append(round(cell[0] / cell[1], 2) if cell and cell[1] else None)
            series[key]["max"].append(round(cell[2], 2) if cell else None)
    return {
        "range": "custom",
        "resolution": res,
        "step_s": RESOLUTIONS[res],
        "from": iso(start),
        "to": iso(end),
        "timestamps": [iso(row.ts) for row in rows],
        "series": series,
    }


def summarize(db: Session, node_id: str, range_name: str) -> dict[str, Any]:
    """Average and peak per series over a range (compact form for agents)."""
    data = history(db, node_id, range_name)
    summary = {}
    for key, values in data["series"].items():
        avg = [v for v in values["avg"] if v is not None]
        peak = [v for v in values["max"] if v is not None]
        if avg:
            summary[key] = {"avg": round(sum(avg) / len(avg), 1), "max": round(max(peak), 1), "last": avg[-1]}
    return {"range": range_name, "samples": len(data["timestamps"]), "series": summary}


def prune(db: Session, now: datetime | None = None) -> int:
    now = now or utcnow()
    removed = 0
    for res, keep in RETENTION.items():
        result = db.execute(delete(NodeMetric).where(NodeMetric.res == res, NodeMetric.ts < now - keep))
        removed += result.rowcount or 0
    oldest = now - max(RETENTION.values())
    removed += db.execute(delete(GpuSpan).where(GpuSpan.ended_at < oldest)).rowcount or 0
    return removed


def disk_forecast(db: Session, node: Node, now: datetime | None = None) -> list[dict[str, Any]]:
    """Per mount: growth over the last 7 days and when it would fill at that rate."""
    now = now or utcnow()
    rows = db.scalars(
        select(NodeMetric)
        .where(NodeMetric.node_id == node.id, NodeMetric.res == "1h", NodeMetric.ts >= now - timedelta(days=7))
        .order_by(NodeMetric.ts)
    ).all()
    result = []
    for disk in (node.metrics or {}).get("disks") or []:
        key = f"disk_used:{disk.get('mount')}"
        oldest = next((row for row in rows if row.data.get(key)), None)
        entry = {"mount": disk.get("mount"), "history_days": 0.0, "delta_7d_gb": None, "days_until_full": None}
        if oldest is not None:
            days = (now - oldest.ts).total_seconds() / 86400
            entry["history_days"] = round(days, 1)
            if days >= 0.5:  # less history than this says nothing about a trend
                cell = oldest.data[key]
                per_day = (disk.get("used_gb", 0.0) - cell[0] / cell[1]) / days
                entry["delta_7d_gb"] = round(per_day * 7, 1)
                if per_day > 0.01 and disk.get("free_gb") is not None:
                    entry["days_until_full"] = round(disk["free_gb"] / per_day)
        result.append(entry)
    return result


# ---- GPU occupancy --------------------------------------------------------------


def assignments(db: Session) -> dict[str, dict[int, str]]:
    """node_id → {gpu index: job id} for running jobs."""
    result: dict[str, dict[int, str]] = {}
    for job in db.scalars(select(Job).where(Job.status == "running")):
        if job.node_id:
            for index in job.gpu_indices or []:
                result.setdefault(job.node_id, {})[index] = job.id
    return result


# Windows does not say how much memory each program holds. On a GPU that shows a desktop, with no program there that
# only computes, this much is taken to be the desktop's.
DESKTOP_GUESS_MB = 2048
BESIDE_MB = 1024  # a job that goes where there is room (``need_mb``) leaves this much more to whoever else is there


def gpu_load(now: dict[str, Any], total: float | None) -> dict[str, Any]:
    """How much of a GPU people's work takes: its memory without what a desktop shown with it holds.

    ``now``: a node's sample. Which programs only draw, and how much they hold, the driver says on Linux
    (``sysinfo.gpu_use``); a program that computes is never taken for the desktop. Where nothing is known (an older
    node, a GPU without a screen) all the memory counts, as it always did."""
    used = now.get("memory_used_mb")
    desktop = 0
    if isinstance(used, int | float):
        if now.get("drawing_mb") is not None:
            desktop = min(used, now["drawing_mb"])
        elif now.get("display") and not any(p.get("kind") != "C+G" and not p.get("own") for p in now.get("processes") or []):
            desktop = min(used, DESKTOP_GUESS_MB)
    work = used - desktop if isinstance(used, int | float) else None
    return {
        "used_mb": used,
        "desktop_mb": round(desktop),
        "work_mb": work,
        "work_pct": round(work / total * 100, 1) if work is not None and total else 0.0,
        "util_pct": now.get("utilization_pct") or 0,
        # who holds how much, the largest first
        "programs": sorted(
            ({"name": p.get("name") or "?", "user": p.get("user"), "memory_mb": p.get("memory_mb")}
             for p in now.get("processes") or [] if not p.get("own")),
            key=lambda p: -(p["memory_mb"] or 0),
        )[:6],
    }  # fmt: skip


def _over(load: dict[str, Any], settings: HubSettings) -> bool:
    return load["work_pct"] >= settings.gpu_busy_memory_pct or load["util_pct"] >= settings.gpu_busy_util_pct


def others_busy(node: Node, settings: HubSettings, index: int) -> bool:
    """Whether people keep a GPU busy beside the BADAMOA job on it: it would not be free if that job left."""
    now = next((g for g in (node.metrics or {}).get("gpus") or [] if g.get("index") == index), {})
    theirs = sum(p.get("memory_mb") or 0 for p in now.get("processes") or [] if not p.get("own"))
    total = now.get("memory_total_mb") or 0
    return bool(total) and theirs / total * 100 >= settings.gpu_busy_memory_pct


def gb(mb: float | None) -> str:
    return f"{(mb or 0) / 1024:.1f} GB"


def why_busy(state: dict[str, Any], settings: HubSettings) -> str:
    """What a busy GPU is busy with, against which level: "메모리 4.5 / 10.0 GB(45%, 기준 10%) · python(kgu) 4.4 GB"."""
    parts = []
    if state["work_pct"] >= settings.gpu_busy_memory_pct:
        parts.append(
            f"메모리 {gb(state['work_mb'])} / {gb(state['memory_total_mb'])}"
            f"({state['work_pct']:.0f}%, 기준 {settings.gpu_busy_memory_pct:g}%)"
        )
    if state["util_pct"] >= settings.gpu_busy_util_pct:
        parts.append(f"사용률 {state['util_pct']:.0f}%(기준 {settings.gpu_busy_util_pct:g}%)")
    who = [
        p["name"] + (f"({p['user']})" if p["user"] else "") + (f" {gb(p['memory_mb'])}" if p["memory_mb"] else "")
        for p in state["programs"][:3]
    ]
    if who:
        parts.append(", ".join(who))
    if state["desktop_mb"] >= 100:
        parts.append(f"화면이 쓰는 {gb(state['desktop_mb'])}는 뺀 값")
    return " · ".join(parts)


def gpu_states(node: Node, settings: HubSettings, assigned: dict[int, str] | None = None) -> list[dict[str, Any]]:
    """State of every GPU on a node: ``job`` (a BADAMOA job has it), ``busy`` (someone else is using it),
    ``reserved`` (kept for people, idle now) or ``free``."""
    assigned = assigned or {}
    kept = set(node.reserved_gpus or [])
    live = {g.get("index"): g for g in (node.metrics or {}).get("gpus") or []}
    states = []
    for gpu in (node.info or {}).get("gpus") or []:
        index = gpu.get("index")
        now = live.get(index, {})
        total = now.get("memory_total_mb") or gpu.get("memory_total_mb")
        load = gpu_load(now, total)
        if index in assigned:
            state = "job"
        elif _over(load, settings):
            state = "busy"
        elif index in kept:
            state = "reserved"
        else:
            state = "free"
        states.append(
            {
                "index": index,
                "state": state,
                "job_id": assigned.get(index),
                "users": now.get("users") or [],
                "memory_total_mb": total,
                "reserved": index in kept,
                **load,
            }
        )
    return states


def shown_state(node: Node, state: dict[str, Any] | None) -> str:
    """What a screen says of one GPU of a node that answers: its state, or ``resting`` when it is idle and the node
    takes no new jobs (비활성화)."""
    now = (state or {}).get("state", "free")
    return "resting" if not node.enabled and now in ("free", "reserved") else now


SPAN_GAP_S = 180  # a person's use continues across a missed heartbeat or two
SPAN_WRITE_S = 20  # how often an open span's end is moved forward


def record_people(db: Session, node: Node, assigned: dict[int, str] | None, now: datetime) -> None:
    """Note who holds each GPU outside BADAMOA's own jobs, as spans of time (see ``GpuSpan``)."""
    assigned = assigned or {}
    for gpu in (node.metrics or {}).get("gpus") or []:
        index = gpu.get("index")
        processes = gpu.get("processes") or []
        if index is None or index in assigned or not processes:
            continue
        who = ", ".join(gpu.get("users") or [])[:255]
        programs = ", ".join(sorted({str(p.get("name")) for p in processes if p.get("name")}))[:255]
        memory = int(sum(p.get("memory_mb") or 0 for p in processes))
        span = db.scalar(
            select(GpuSpan)
            .where(GpuSpan.node_id == node.id, GpuSpan.gpu_index == index)
            .where(GpuSpan.ended_at >= now - timedelta(seconds=SPAN_GAP_S))
            .order_by(GpuSpan.ended_at.desc())
            .limit(1)
        )
        if span is not None and span.who == who:
            span.memory_mb = max(span.memory_mb or 0, memory)
            if programs and programs not in span.programs:
                span.programs = ", ".join(sorted(set(filter(None, (span.programs + ", " + programs).split(", ")))))[:255]
            if (now - span.ended_at).total_seconds() >= SPAN_WRITE_S:
                span.ended_at = now
            continue
        span = GpuSpan(node_id=node.id, gpu_index=index, who=who, programs=programs, memory_mb=memory)
        span.started_at = span.ended_at = now
        db.add(span)


def free_gpus(
    node: Node, settings: HubSettings, assigned: dict[int, str] | None = None, min_vram_mb: int = 0, need_mb: int = 0
) -> list[int]:
    """The GPUs a job may have now. ``need_mb`` (추론): a GPU someone uses will do too, after the free ones, when that
    much and ``BESIDE_MB`` more is unused; never one kept for people or one a BADAMOA job has."""
    states = [g for g in gpu_states(node, settings, assigned) if (g["memory_total_mb"] or 0) >= min_vram_mb]
    free = [g["index"] for g in states if g["state"] == "free"]
    if need_mb:
        beside = [g for g in states if g["state"] == "busy" and not g["reserved"] and g["used_mb"] is not None]
        roomy = [g for g in beside if g["memory_total_mb"] - g["used_mb"] >= need_mb + BESIDE_MB]
        free += [g["index"] for g in sorted(roomy, key=lambda g: g["used_mb"] - g["memory_total_mb"])]
    return free
