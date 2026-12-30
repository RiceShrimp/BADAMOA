"""Module tables: the modules an admin installed, what each server's copy of one can do, and their runs.

A run belongs to its project, not to the module: taking the module out leaves its runs, what people decided
in them and every label already put into a dataset. Installing it again (by name) finds them.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, utcnow


def _uuid() -> str:
    return uuid.uuid4().hex


class Module(Base):
    """An installed module: one version of it at a time (``badamoa.core.modules``)."""

    __tablename__ = "modules"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(32), unique=True)
    title: Mapped[str] = mapped_column(String(64), default="")
    version: Mapped[str] = mapped_column(String(32))
    manifest: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    blob: Mapped[str] = mapped_column(String(64))  # sha256 of the file in Hub storage
    bytes: Mapped[int] = mapped_column(Integer, default=0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    installed_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    installed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ModuleDescription(Base):
    """What a module said it can do on one server (its ``describe``): the models there, its settings."""

    __tablename__ = "module_descriptions"

    module: Mapped[str] = mapped_column(String(32), primary_key=True)
    node_id: Mapped[str] = mapped_column(ForeignKey("nodes.id", ondelete="CASCADE"), primary_key=True)
    blob: Mapped[str] = mapped_column(String(64))  # the module file that said it
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True)  # the newest time it was asked
    description: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    told: Mapped[bool] = mapped_column(Boolean, default=False)  # its failure was shown: the next asking tries again


class ModuleRun(Base):
    """One run of a module over a version's images."""

    __tablename__ = "module_runs"
    __table_args__ = (Index("ix_module_runs_project", "project_id", "module"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    module: Mapped[str] = mapped_column(String(32))
    version: Mapped[str] = mapped_column(String(32), default="")  # of the module
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    dataset_id: Mapped[str] = mapped_column(String(32), index=True)
    release_id: Mapped[str] = mapped_column(String(32), index=True)
    name: Mapped[str] = mapped_column(String(160))
    request: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # what was asked: models, labels, compare …
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    progress: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    live: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # the image it is on, with what it found
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    # unsure boxes nobody decides about are places to hide (False: whoever ran it chose to leave them alone)
    paint_unsure: Mapped[bool] = mapped_column(Boolean, default=True)
    # [{"as": "draft"|"version", "release", "version", "images", "labels", "skipped", "by", "at"}]
    applied: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    # 버리기: its result is not to be used (it stays in the records and can be taken back)
    dropped_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ModuleRunItem(Base):
    """An image of a run: the labels the module read (``revision_id``), what it answered and what a person decided."""

    __tablename__ = "module_run_items"
    __table_args__ = (
        Index("ix_module_run_items_item", "item_id"),  # an image deleted: its rows found at once
        # counted whenever a run is looked at
        Index("ix_module_run_items_counts", "run_id", "open", "hides", "unnamed", "lost", "decided_at"),
    )

    run_id: Mapped[str] = mapped_column(ForeignKey("module_runs.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    split: Mapped[str] = mapped_column(String(8), default="")
    revision_id: Mapped[int] = mapped_column(Integer)
    done: Mapped[bool] = mapped_column(Boolean, default=False)  # its row came back
    # For the run screen's filters: how many labels (as decided, else as the module left them), unsure boxes and
    # findings; ``classes`` and ``kinds`` are ",0,3," and ",missing,class," (found with LIKE)
    labels: Mapped[int] = mapped_column(Integer, default=0)
    unsure: Mapped[int] = mapped_column(Integer, default=0)
    found: Mapped[int] = mapped_column(Integer, default=0)
    open: Mapped[bool] = mapped_column(Boolean, default=False)  # unsure boxes nobody decided about, to be hidden
    hides: Mapped[bool] = mapped_column(Boolean, default=False)  # it has places to hide, as decided or answered
    # labels the image came with whose name nobody settled and the run's labels do not hold (``was``), and labels it
    # came with that the answer neither holds nor accounts for
    unnamed: Mapped[int] = mapped_column(Integer, default=0)
    lost: Mapped[int] = mapped_column(Integer, default=0)
    classes: Mapped[str] = mapped_column(Text, default=",")
    kinds: Mapped[str] = mapped_column(String(128), default=",")
    decided_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # the revision this run put into the work in progress for the image: putting it in again may change that one
    applied_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    row: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # labels.jsonl's line, without its id
    findings: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    decision: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True), nullable=True)


class RunFinding(Base):
    """What an 오토라벨 run has to say about one image as it is labelled in one revision (``findings``): kept per
    revision, so it holds in every version that has these labels and is worked out anew only for labels that changed.

    ``run_id`` is a ``ModuleRun`` (an installed labeler's) or a ``ModelJob`` (a registered model's). For each of
    검수's checks the surest thing found that the labels do not settle yet, how doubtful it is from 0 to 1 (-1:
    nothing): counting images at any threshold reads no finding. ``found`` holds the findings themselves."""

    __tablename__ = "run_findings"
    __table_args__ = (Index("ix_run_findings_item", "item_id"),)

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mine: Mapped[bool] = mapped_column(Boolean, default=False)  # the run put labels into this image, here or before
    extra: Mapped[float] = mapped_column(Float, default=-1)
    missed: Mapped[float] = mapped_column(Float, default=-1)
    reclass: Mapped[float] = mapped_column(Float, default=-1)
    shifted: Mapped[float] = mapped_column(Float, default=-1)
    boxes: Mapped[float] = mapped_column(Float, default=-1)
    fresh: Mapped[float] = mapped_column(Float, default=-1)
    unsure: Mapped[float] = mapped_column(Float, default=-1)
    found: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON(none_as_null=True), nullable=True)


class RunLook(Base):
    """The labels of a version a run's findings were last worked out for: the same fingerprint, nothing to do."""

    __tablename__ = "run_looks"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64), default="")


class RunVerdict(Base):
    """A person said of one finding that there is nothing to do: ``key`` names it within the run's answer for the image,
    whatever the labels are later."""

    __tablename__ = "run_verdicts"
    __table_args__ = (Index("ix_run_verdicts_item", "item_id"),)

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(16), primary_key=True)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
