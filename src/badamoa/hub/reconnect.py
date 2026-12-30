"""Trainings a server went on with while it was out of touch.

A server not heard from for a while (``services.sweep_lost_jobs``) has its jobs failed: other work must not wait for
one that may never come back. But often only the network, or the Hub, was away, and the training went on all the same.
``Job.lost`` remembers that it was given up for that reason alone:

- ``away``: nobody knows. The server's next heartbeat (``came_back``) says whether it still runs. If so the job goes on
  where it was: the node kept what it could not send and sends it now, and at the end the model is registered.
- ``turned_down``: it still ran, but its place was taken meanwhile (its GPUs, a person who started it again, threw it
  away or stopped it). The node is told to end it; its last checkpoint is still taken in, so it can be continued.
- ``left``: it stopped with the program that ran it (a server switched off, the Hub on its own PC). What it left in its
  work folder is asked for with every heartbeat until the server handed it in (``left_behind``): a checkpoint goes to
  the Hub every five minutes only, and the newest may be there alone.

Only trainings: hours of work that can wait to be handed in. An evaluation, an auto-labelling or an import sends the
Hub something at every step and ends by itself when it cannot; what an import had registered is removed at once. A
module's run is ended when the Hub gives it up (docs/MODULES.md).
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from badamoa.core import stopped as words

from . import resources, services
from .db import utcnow
from .models import Job, Node

AWAY, TURNED_DOWN, LEFT = "away", "turned_down", "left"
HANDS_IN_SINCE = (0, 126, 0)  # nodes from here on hand in what a training left
LOST = "서버와 연결이 끊겼습니다. 서버에서 학습이 계속되고 있으면, 다시 이어질 때 이어받습니다."
GONE = f"{words.AWAY} 학습이 멈췄습니다 (서버나 MOA 프로그램이 다시 켜졌을 수 있음)."


def give_up(job: Job, node: Node | None) -> None:
    """A running job whose server is not heard from any more."""
    job.status, job.finished_at = "failed", utcnow()
    job.error = "서버 연결이 끊겨 작업을 잃었습니다."
    if job.type == "train.run" and node is not None:
        job.lost, job.error = AWAY, LOST
        job.lost_since = node.last_seen_at or job.finished_at


def stopped(job: Job, node: Node) -> None:
    """A running job whose server came back without it: the program that ran it was started anew."""
    job.status, job.finished_at = "failed", utcnow()
    job.error = words.why(job.type, node.is_local)
    _ask_for_it(job, node)


def _ask_for_it(job: Job, node: Node) -> None:
    from . import asks

    asked = job.type == "train.run" and asks.answers_questions(node.agent_version or "", HANDS_IN_SINCE)
    job.lost = LEFT if asked else ""


def left_behind(db: Session, node: Node, handed_in: set[str]) -> list[str]:
    """The trainings whose leftovers this server is to hand in; ``handed_in``: those it says it did."""
    from .train_models import Run

    wanted = []
    for job in db.scalars(select(Job).where(Job.node_id == node.id, Job.lost == LEFT)).all():
        run = db.scalar(select(Run).where(Run.job_id == job.id))
        if job.id in handed_in or run is None or run.deleted_at is not None:
            job.lost = ""
        else:
            wanted.append(job.id)
    return wanted


def awaited(db: Session, node: Node) -> bool:
    """Whether the server may still be running something the Hub gave up: until its heartbeat says, it gets no other
    job (that could take the GPUs from under it)."""
    return db.scalar(select(Job.id).where(Job.node_id == node.id, Job.lost == AWAY).limit(1)) is not None


def came_back(db: Session, node: Node, reported: set[str]) -> list[str]:
    """A heartbeat: what becomes of the jobs given up on this server, now that it says what it runs. Returns those it
    has to end."""
    end = []
    for job in db.scalars(select(Job).where(Job.node_id == node.id, Job.lost.in_((AWAY, TURNED_DOWN)))).all():
        if job.id not in reported:  # it ended (or the node's program was started anew): nothing more will come
            if job.lost == AWAY:
                job.error = GONE
                _ask_for_it(job, node)
            else:
                job.lost = ""
            continue
        why = "" if job.lost == TURNED_DOWN else _why_not(db, node, job)
        if job.lost == AWAY and not why:
            _go_on(db, node, job)
            continue
        if job.lost == AWAY:
            job.lost, job.error = TURNED_DOWN, why
            job.status = "canceled" if job.cancel_requested else "failed"
        end.append(job.id)
    return end


def _why_not(db: Session, node: Node, job: Job) -> str:
    """Why the training a server still runs is not taken back, or ""."""
    from .train_models import Run, Sweep

    run = db.scalar(select(Run).where(Run.job_id == job.id))
    if run is None or run.deleted_at is not None:
        return "서버와 연결이 끊긴 사이 이 학습을 지워, 다시 이어졌을 때 서버의 학습을 끝냈습니다."
    if job.cancel_requested:
        return "중단했습니다. 서버와 연결이 끊겨 있어, 다시 이어졌을 때 끝냈습니다."
    sweep = db.get(Sweep, run.sweep_id) if run.sweep_id else None
    if sweep is not None and sweep.status == "stopped":
        return "서버와 연결이 끊긴 사이 탐색을 멈춰, 다시 이어졌을 때 서버의 학습을 끝냈습니다."
    again = (
        select(Run.name)
        .join(Job, Job.id == Run.job_id)
        .where(
            Run.source_run_id == run.id, Run.deleted_at.is_(None), Run.created_at >= job.lost_since,
            Job.status.not_in(("failed", "canceled")),
        )
    )  # fmt: skip
    name = db.scalar(again.limit(1))
    if name:
        return f"서버와 연결이 끊긴 사이 {name}(으)로 다시 시작해, 다시 이어졌을 때 먼저 하던 학습은 끝냈습니다."
    taken = resources.assignments(db).get(node.id, {})
    if set(job.gpu_indices or []) & set(taken):
        return "서버와 연결이 끊긴 사이 이 학습의 GPU를 다른 작업이 쓰게 되어, 다시 이어졌을 때 끝냈습니다."
    return ""


def _clock(moment: datetime) -> str:
    return moment.replace(tzinfo=UTC).astimezone().strftime("%m/%d %H:%M")


def happened(job: Job) -> str:
    """The line that stays with a training that went through it."""
    since, now = job.lost_since or job.finished_at or utcnow(), utcnow()
    minutes = max(1, round((now - since).total_seconds() / 60))
    long = f"{minutes}분" if minutes < 120 else f"{minutes // 60}시간 {minutes % 60}분"
    return f"서버와 연결이 {long} 동안 끊겼다가 이어졌습니다 ({_clock(since)} ~ {_clock(now)}). 그동안의 지표도 받았습니다."


def _go_on(db: Session, node: Node, job: Job) -> None:
    """The training is under way again, and so is what followed from its failing: its search, its pipeline."""
    from .models import NodeRelease
    from .train_models import PipelineRun, Run, Sweep

    job.note = "\n".join([*[line for line in (job.note or "").split("\n") if line][-4:], happened(job)])
    job.status, job.finished_at, job.error, job.lost = "running", None, None, ""
    services.audit(db, None, "agent", "job.back", job.id)
    run = db.scalar(select(Run).where(Run.job_id == job.id))
    # the images it reads: what a search that seemed over asked to remove
    copies = select(NodeRelease).where(NodeRelease.node_id == node.id, NodeRelease.release_id == run.release_id)
    for copied in db.scalars(copies.where(NodeRelease.state.in_(("remove", "removing")))):
        cleaning = db.get(Job, copied.job_id) if copied.job_id else None
        if cleaning is not None and cleaning.status == "queued":
            cleaning.status, cleaning.finished_at = "canceled", utcnow()
        copied.state, copied.job_id = "remove", None  # it goes once this training is over
    refs = {"run_id": run.id}
    sweep = db.get(Sweep, run.sweep_id) if run.sweep_id else None
    if sweep is not None:
        refs = {"sweep_id": sweep.id}
        if sweep.status != "finished":
            return  # it never seemed over: its pipeline waits for it as before
        sweep.status, sweep.finished_at = "running", None
    ended = select(PipelineRun).where(PipelineRun.status == "failed", PipelineRun.finished_at >= job.lost_since)
    for pipeline in db.scalars(ended):
        steps = copy.deepcopy(pipeline.steps)
        if _waits_again(steps, refs):
            pipeline.steps, pipeline.status, pipeline.error, pipeline.finished_at = steps, "running", "", None


def _waits_again(steps: list[dict[str, Any]], refs: dict[str, str]) -> bool:
    """The step that failed with this training goes on, and those skipped after it are to come. False: not its."""
    for n, step in enumerate(steps):
        mine = step.get("refs") or {}
        if step["status"] == "failed" and all(mine.get(k) == v for k, v in refs.items()):
            step.update(status="running", message="", finished_at=None)
            for later in steps[n + 1 :]:
                if later["status"] == "skipped":
                    later["status"] = "pending"
            return True
    return False
