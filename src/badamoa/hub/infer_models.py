"""추론 tables: what people uploaded to look at, the models kept on, and what was looked at with them.

None of this is part of a dataset or a model's record: it is kept for some days (``infer.POLICY``) and then goes.
An upload, and what was found in it, belongs to the person who put it in; nobody else sees it.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, utcnow


def _uuid() -> str:
    return uuid.uuid4().hex


class InferUpload(Base):
    """An image or video someone put in. The file: ``<home>/infer/uploads/<id><suffix>``."""

    __tablename__ = "infer_uploads"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    kind: Mapped[str] = mapped_column(String(8))  # image | video
    suffix: Mapped[str] = mapped_column(String(8), default="")
    bytes: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)  # as seen (turned as its EXIF says); 0: not known (a video)
    height: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class InferSession(Base):
    """A model kept on: one ``model.serve`` job, shared by everyone who looks with that model on that server."""

    __tablename__ = "infer_sessions"
    __table_args__ = (Index("ix_infer_sessions_state", "state", "what"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    what: Mapped[str] = mapped_column(String(255))  # model:<id> | module:<name>:<model>
    node_id: Mapped[str] = mapped_column(String(32))
    device: Mapped[str] = mapped_column(String(8), default="cpu")  # gpu | cpu
    mode: Mapped[str] = mapped_column(String(8), default="serve")  # serve | predict | module
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    # waiting (its job is queued) · loading · ready · closing (told to stop) · closed
    state: Mapped[str] = mapped_column(String(8), default="waiting")
    why: Mapped[str] = mapped_column(Text, default="")  # why it closed
    last_used_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class InferLook(Base):
    """What someone looked at together: some inputs, with one to three models. Reopened from "최근에 본 것"."""

    __tablename__ = "infer_looks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    # [{"what": "model:<id>" | "module:<name>:<model>", "words": "…"}]
    models: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # [{"kind": "upload", "id"} | {"kind": "item", "release", "id"} | {"kind": "source", "location", "path"}]
    inputs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    options: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # node, device, every (video: images a second)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    used_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class InferTask(Base):
    """One input for one model of a look, and what it found."""

    __tablename__ = "infer_tasks"
    __table_args__ = (
        Index("ix_infer_tasks_look", "look_id", "changed"),
        Index("ix_infer_tasks_session", "session_id", "state"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    look_id: Mapped[str] = mapped_column(ForeignKey("infer_looks.id", ondelete="CASCADE"))
    session_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    what: Mapped[str] = mapped_column(String(255))
    input_key: Mapped[str] = mapped_column(String(255))  # which input of the look (``infer.key_of``)
    input: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    options: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # words, every
    state: Mapped[str] = mapped_column(String(8), default="queued")  # queued | running | done | failed | stopped
    tries: Mapped[int] = mapped_column(Integer, default=0)
    # {"labels", "scores"} in the dataset's label form, or {"top"}; a video: {"video": {…}, "frames": n}
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    ms: Mapped[float] = mapped_column(Float, default=0.0)  # what the model took (a video: for one frame)
    # counts up over the whole table at every change: a screen asks for what changed since it last looked
    changed: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
