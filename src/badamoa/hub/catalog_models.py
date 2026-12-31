"""Dataset catalog tables (see docs/SCREEN_SPECS.md, section 2).

Project → label spaces, items (images identified by sha256), label revisions
(labels are never overwritten; each import or edit adds a revision), and
dataset families whose immutable releases point at one revision per item.

Kept in SQLite for now: filters and paging over a few hundred thousand items
are index lookups. A columnar store comes in when embeddings do (Phase 2).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, utcnow


def _uuid() -> str:
    return uuid.uuid4().hex


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    # Before 0.34.0 a project had one task; it is now each dataset's (``Dataset.task``) and this stays empty.
    task: Mapped[str] = mapped_column(String(16), default="")
    folder: Mapped[str] = mapped_column(String(128), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # dialog defaults, e.g. {"template": "yolo"}
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class LabelSpace(Base):
    """A versioned set of classes, e.g. ``od11``. ``classes`` is ``[{"id": 0, "name": "person"}, …]``."""

    __tablename__ = "label_spaces"
    __table_args__ = (UniqueConstraint("project_id", "name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    classes: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class StorageLocation(Base):
    """Where image files live: a folder on a node. Files are registered in place, never copied."""

    __tablename__ = "storage_locations"
    __table_args__ = (UniqueConstraint("node_id", "root"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    node_id: Mapped[str] = mapped_column(String(32), index=True)
    root: Mapped[str] = mapped_column(String(1024))
    # The folder of videos its pictures were taken from ("" = an ordinary folder of images): the node made these
    # files, in its data folder (``frames``)
    source: Mapped[str] = mapped_column(String(1024), default="")
    # pictures no dataset points at may be left there: gone through once the import filling it ends (``frames.settle``)
    leftover: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Batch(Base):
    """One import. Every item and label revision remembers the batch it came from."""

    __tablename__ = "batches"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    source: Mapped[str] = mapped_column(String(32), default="")  # yolo | coco | imagefolder | video
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    location_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Item(Base):
    __tablename__ = "items"
    __table_args__ = (
        UniqueConstraint("project_id", "sha256"),
        Index("ix_items_project_name", "project_id", "file_name"),
        Index("ix_items_project_path", "project_id", "rel_path"),  # a later import finds unchanged files by path
        Index("ix_items_location", "location_id", "rel_path"),  # which pictures of a place anyone points at (``frames``)
        Index("ix_items_thumb", "thumb_key"),  # a thumbnail about to go: is it someone's again?
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    sha256: Mapped[str] = mapped_column(String(64))
    file_name: Mapped[str] = mapped_column(String(512))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    bytes: Mapped[int] = mapped_column(Integer)
    site: Mapped[str] = mapped_column(String(64), default="", index=True)
    # which camera it is from; of a picture taken from a video, the video: its path in the folder of videos
    camera: Mapped[str] = mapped_column(String(1024), default="")
    # when in that video, in milliseconds (none: not taken from a video)
    frame_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # when the image was taken, by the clock where it was (a list says so: ``image_info``)
    taken_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    location_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    rel_path: Mapped[str] = mapped_column(String(1024), default="")
    # the file's modification time when registered (ns; 0 not known): with the path and size, a later import of a
    # copy (rsync -a, cp -p) or the same folder knows the file unchanged and does not read it again
    mtime_ns: Mapped[int] = mapped_column(Integer, default=0)
    thumb_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # The thumbnail's size on the Hub: 0 not known yet (filled in the background), -1 the file is gone
    thumb_bytes: Mapped[int] = mapped_column(Integer, default=0)
    # 0: an older thumbnail the Hub shrinks in the background; 1: of today's kind (256 px WebP); 2: and it, width and
    # height are as people see the image (a photo stored on its side turned as its EXIF says: ``upright``)
    thumb_v: Mapped[int] = mapped_column(Integer, default=0)
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class LabelRevision(Base):
    """Labels of one item at one point in time. ``boxes`` is ``[[class_id, cx, cy, w, h], …]`` (0..1)."""

    __tablename__ = "label_revisions"
    __table_args__ = (UniqueConstraint("item_id", "rev"), Index("ix_label_revisions_hidden", "hidden_count"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), index=True)
    rev: Mapped[int] = mapped_column(Integer)
    label_space_id: Mapped[str] = mapped_column(String(32))
    # import:<batch> | human:<name> (fixed on screen) | classes:<version> | autolabel:<model> | tidy:<name>:<when>
    # (modules, screens and undo go by the word before the first colon)
    source: Mapped[str] = mapped_column(String(255), default="")
    # where imported labels came from before that, in the words of whoever made the list (``image_info``)
    origin: Mapped[str] = mapped_column(String(255), default="")
    # labelled | background (looked at, nothing to find) | unlabelled (nobody has looked yet)
    state: Mapped[str] = mapped_column(String(12))
    box_count: Mapped[int] = mapped_column(Integer, default=0)
    boxes: Mapped[list[list[float]]] = mapped_column(JSON, default=list)
    # Classes that were labelled exhaustively: a missing box of these means "not there",
    # of any other class it means "nobody looked".
    labelled_class_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    # Places to hide, ``[[class_id or -1, cx, cy, w, h], …]``: something is there nobody could tell for sure, or that
    # must not be learned. Trainings and evaluations get the image with them painted grey (``badamoa.node.paint``),
    # so nothing there is learned as background. ``hidden_count``: how many, to find the images that have some.
    hidden: Mapped[list[list[float]]] = mapped_column(JSON, default=list)
    hidden_count: Mapped[int] = mapped_column(Integer, default=0)
    digest: Mapped[str] = mapped_column(String(40))
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True)  # the revision a person fixed
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class RevisionClass(Base):
    """Boxes per class in a revision; makes "items containing class X" an index lookup."""

    __tablename__ = "revision_classes"
    __table_args__ = (Index("ix_revision_classes_class", "class_id", "revision_id"),)

    revision_id: Mapped[int] = mapped_column(ForeignKey("label_revisions.id", ondelete="CASCADE"), primary_key=True)
    class_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    count: Mapped[int] = mapped_column(Integer)


class Dataset(Base):
    """A dataset family; its content lives in releases."""

    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("project_id", "name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(128))
    # What its labels are for: detect | segment | pose | classify, or a task a team named (badamoa.core.tasks)
    task: Mapped[str] = mapped_column(String(32), default="")
    # the datasets it was put together from, when no rule says so (``origins``): their label changes come into this one
    origins: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Release(Base):
    __tablename__ = "releases"
    __table_args__ = (UniqueConstraint("dataset_id", "version"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    version: Mapped[str] = mapped_column(String(64))
    label_space_id: Mapped[str] = mapped_column(String(32))
    base_release_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    # building | ready | draft: the dataset's work in progress, fixed labels not yet made a version (one per dataset)
    status: Mapped[str] = mapped_column(String(12), default="building")
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # A fingerprint of the content, like a commit hash (``catalog.release_digest``); "" until it is ready
    digest: Mapped[str] = mapped_column(String(64), default="")
    # The statistics tab's image sizes and box spread, kept once computed (``overview.release_charts``):
    # {"key": what they were computed for, "sizes": …, "boxes": …}
    charts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # How a version put together by a rule was: which versions, how many of each, the seed and what came of it
    # (``mixes``); {} for any other
    recipe: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # How it came to be, for the list of versions (``versions.how``): {"how": ["labels", "split", …], and what of it is
    # not to be read elsewhere}; {} for one made before this was kept, until the list is asked for
    made: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # What its images were divided into train · val · test by (``division``): {"by", "ratios", "hand"}, or {"left": true}
    # when someone was asked and left them undivided; {}: nobody divided it here
    division: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # 검수 when a work in progress became this version: problems before and after, what was fixed or let be
    review: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ReleaseItem(Base):
    """Membership of an item in a release: its split and the label revision the release pins."""

    __tablename__ = "release_items"
    __table_args__ = (
        Index("ix_release_items_split", "release_id", "split", "item_id"),
        Index("ix_release_items_state", "release_id", "state", "item_id"),
        Index("ix_release_items_item", "item_id"),
    )

    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    split: Mapped[str] = mapped_column(String(8), default="")
    revision_id: Mapped[int] = mapped_column(Integer)
    state: Mapped[str] = mapped_column(String(12))
    box_count: Mapped[int] = mapped_column(Integer, default=0)
    # The imported folder had no label file for it: nobody said it is background, or to be labelled (``came_in``).
    # Of the version the import made only; versions made from it do not carry it
    no_label: Mapped[bool] = mapped_column(Boolean, default=False)


class VersionDiff(Base):
    """What changed from one version to another (``version_diff``), worked out once: versions do not change. ``key``:
    the fingerprints of the two it was worked out for."""

    __tablename__ = "version_diffs"

    before_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    after_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True, index=True)
    key: Mapped[str] = mapped_column(String(140))
    data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    made_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class VersionDiffItem(Base):
    """An image in both versions whose labels changed: how many of its labels, by kind (only images with any)."""

    __tablename__ = "version_diff_items"
    __table_args__ = (Index("ix_version_diff_items_after", "after_id"), Index("ix_version_diff_items_item", "item_id"))

    before_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    after_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    added: Mapped[int] = mapped_column(Integer, default=0)
    removed: Mapped[int] = mapped_column(Integer, default=0)
    moved: Mapped[int] = mapped_column(Integer, default=0)
    reclassed: Mapped[int] = mapped_column(Integer, default=0)
    hidden: Mapped[int] = mapped_column(Integer, default=0)


class ImportNote(Base):
    """A file an import tells of: a label file nobody could read, a picture that does not open … (``came_in``)."""

    __tablename__ = "import_notes"
    __table_args__ = (Index("ix_import_notes_kind", "release_id", "kind", "id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(12))  # ``import_notes.KINDS``
    file: Mapped[str] = mapped_column(String(1024))  # its path in the folder
    detail: Mapped[str] = mapped_column(String(400), default="")


class MixFix(Base):
    """An image whose labels were changed in a version picked by a rule (``mixes``) rather than in the dataset it was
    picked from: its labels there (``revision_id``) and those the dataset had (``was_id``). Kept with every later version
    of the dataset until the labels are in that dataset's own version, so applying the rule again loses none."""

    __tablename__ = "mix_fixes"
    __table_args__ = (Index("ix_mix_fixes_item", "item_id"),)

    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer)
    was_id: Mapped[int] = mapped_column(Integer)


class OriginSeen(Base):
    """An image fixed in a dataset and changed in its original as well (``origins``): this dataset's labels were kept, with
    the original's as they were then (``revision_id``). Told of again once those change."""

    __tablename__ = "origin_seen"
    __table_args__ = (Index("ix_origin_seen_item", "item_id"),)

    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)


class EmbeddingPart(Base):
    """Image vectors a node made with a model and sent in one file (``blob`` in the Hub's storage): a JSON header
    line ``{"model", "dim", "shas"}``, then a float16 vector a row, L2-normalised, in ``shas``' order."""

    __tablename__ = "embedding_parts"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    model: Mapped[str] = mapped_column(String(64), index=True)
    dim: Mapped[int] = mapped_column(Integer)
    count: Mapped[int] = mapped_column(Integer)
    blob: Mapped[str] = mapped_column(String(64))
    job_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    release_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ImageEmbedding(Base):
    """An image's vector by a model, found by the image's content (the same picture in any version, dataset or
    project has one): which part file holds it and at which row."""

    __tablename__ = "image_embeddings"

    model: Mapped[str] = mapped_column(String(64), primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    part_id: Mapped[str] = mapped_column(ForeignKey("embedding_parts.id", ondelete="CASCADE"), index=True)
    row: Mapped[int] = mapped_column(Integer)


class Compared:
    """What an evaluation found on an image held against its labels, as counts and as the values any threshold counts by
    (``checks._stored``)."""

    found: Mapped[int] = mapped_column(Integer, default=0)
    missed: Mapped[int] = mapped_column(Integer, default=0)
    extra: Mapped[int] = mapped_column(Integer, default=0)
    reclass: Mapped[int] = mapped_column(Integer, default=0)  # labels whose class the model is sure is another
    shifted: Mapped[int] = mapped_column(Integer, default=0)  # labels whose box is off the model's of the same object
    wrong: Mapped[int] = mapped_column(Integer, default=0)  # missed + extra + reclass + shifted
    # The same before any threshold (``checks.judge``): the surest prediction no label has, the surest of another
    # class than its label, the biggest label nothing touches (a share of the image); 0 when none. Counting at any
    # threshold is then one query (검수's 확신도 · 최소 크기)
    extra_top: Mapped[float] = mapped_column(Float, default=0.0)
    reclass_top: Mapped[float] = mapped_column(Float, default=0.0)
    missed_area: Mapped[float] = mapped_column(Float, default=0.0)
    # the least the nearest prediction overlapped any label paired with none (IoU; 1 when every label is paired):
    # 물체가 없을 수 있는 라벨 at any IoU threshold is one query
    missed_near: Mapped[float] = mapped_column(Float, default=1.0)
    # the least a label's box overlapped the model's of the same object (1 when none is off), and apart from those,
    # the least where one box lies in the other: 박스가 어긋난 라벨 at any threshold is one query
    box_near: Mapped[float] = mapped_column(Float, default=1.0)
    box_inside: Mapped[float] = mapped_column(Float, default=1.0)
    # the same of the model's boxes it is at least this sure of (``checks.BOX_CONFS``; the two above: 0.5). None: an
    # evaluation from before 0.133.0 nobody has looked at since (``checks.ready`` fills it in)
    box_near_60: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_near_70: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_near_80: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_near_90: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_inside_60: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_inside_70: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_inside_80: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_inside_90: Mapped[float | None] = mapped_column(Float, nullable=True)


class ItemPrediction(Compared, Base):
    """What a model predicted for one image in one evaluation (``model_jobs.id``), and how it compared with the
    labels then, those of the version it evaluated (with labels changed since: ``ItemRecheck``): found, missed (labels
    it did not find) and extra (predictions no label backs). Many mistakes on an image often mean its labels are
    wrong; the dataset screen sorts by them.

    ``labels`` are in the evaluated release's label space: ``[[class_id, cx, cy, w, h, …]]`` like a revision.
    """

    __tablename__ = "item_predictions"
    __table_args__ = (
        Index("ix_item_predictions_wrong", "op_id", "wrong", "item_id"),
        Index("ix_item_predictions_item", "item_id"),  # an image deleted: its rows found at once
    )

    op_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    labels: Mapped[list[list[float]]] = mapped_column(JSON, default=list)
    scores: Mapped[list[float]] = mapped_column(JSON, default=list)


class ItemRecheck(Compared, Base):
    """An evaluation's predictions held against labels an image was given since (``revision_id``: not those of the version
    it evaluated): a label fixed is no longer found, in any version that has it (``checks.ready`` works them out)."""

    __tablename__ = "item_rechecks"
    __table_args__ = (Index("ix_item_rechecks_item", "item_id"),)

    op_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)


class CheckCurve(Base):
    """How often an evaluation's predictions were right, by score (``checks.recommend``): counts per hundredth of the
    score and the labels there were to find, so 검수 can say which threshold suits the model."""

    __tablename__ = "check_curves"

    op_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class LabelSet(Base):
    """A labeling set: images of a dataset picked to be labelled by people, split into parts of ``part_size``.

    The labels themselves are saved like any fix: as revisions in the dataset's work in progress, which
    becomes a version when confirmed. The set keeps who does which part and how far each image got.
    """

    __tablename__ = "label_sets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    release_id: Mapped[str] = mapped_column(String(32))  # the version its images were picked from
    name: Mapped[str] = mapped_column(String(128))
    instructions: Mapped[str] = mapped_column(Text, default="")
    part_size: Mapped[int] = mapped_column(Integer, default=50)
    review: Mapped[bool] = mapped_column(Boolean, default=True)  # every image is checked by a reviewer
    # the last 오토라벨: op id, model, confidences, how many images it was asked for, what came of it
    autolabel: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class LabelSetPart(Base):
    """One part of a set: who labels it and who reviews it."""

    __tablename__ = "label_set_parts"

    set_id: Mapped[str] = mapped_column(ForeignKey("label_sets.id", ondelete="CASCADE"), primary_key=True)
    part: Mapped[int] = mapped_column(Integer, primary_key=True)
    assignee: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(32), nullable=True)


class LabelSetItem(Base):
    """An image of a set: its part and place, and how far it got (todo → labelled → approved, or rejected)."""

    __tablename__ = "label_set_items"
    __table_args__ = (
        Index("ix_label_set_items_part", "set_id", "part", "position"),
        Index("ix_label_set_items_item", "item_id"),
    )

    set_id: Mapped[str] = mapped_column(ForeignKey("label_sets.id", ondelete="CASCADE"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    part: Mapped[int] = mapped_column(Integer)
    position: Mapped[int] = mapped_column(Integer)
    state: Mapped[str] = mapped_column(String(12), default="todo")  # todo | labelled | approved | rejected
    note: Mapped[str] = mapped_column(Text, default="")  # why a reviewer sent it back
    labelled_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    labelled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class QaRun(Base):
    """The label checks of a release were run on these labels (``fingerprint``: its items and revisions)."""

    __tablename__ = "qa_runs"

    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    computed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class QaResult(Base):
    """An image a label check flagged: which of its labels (indices in the release's revision) and why."""

    __tablename__ = "qa_results"
    __table_args__ = (
        Index("ix_qa_results_check", "release_id", "check", "item_id"),
        Index("ix_qa_results_item", "item_id"),
    )

    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    check: Mapped[str] = mapped_column(String(24), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    boxes: Mapped[list[int]] = mapped_column(JSON, default=list)
    note: Mapped[str] = mapped_column(String(255), default="")


class QaScore(Base):
    """A box check a threshold decides (``qa.DEFAULTS``), before any threshold: the image's value (the most two
    boxes overlap, the shortest side in pixels, the biggest share of the image) and each label's, from a loose bound
    (``qa.LOOSE``). 검수 counts at whatever threshold it asks for from these; ``QaResult`` keeps the defaults."""

    __tablename__ = "qa_scores"
    __table_args__ = (
        Index("ix_qa_scores_check", "release_id", "check", "score"),
        Index("ix_qa_scores_item", "item_id"),
    )

    release_id: Mapped[str] = mapped_column(ForeignKey("releases.id", ondelete="CASCADE"), primary_key=True)
    check: Mapped[str] = mapped_column(String(24), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    labels: Mapped[list[list[float]]] = mapped_column(JSON, default=list)  # [[label index, value, partner or -1]]


class QaDismissal(Base):
    """Someone looked at what a check flagged and found the labels right ("문제 없음").

    Kept for the labels they looked at (``revision_id``): a later version with the same labels for the image
    keeps the judgement; once the labels change, the check counts it again. ``check`` is a rule check's id or
    ``extra`` / ``missed`` (what a model's evaluation found).
    """

    __tablename__ = "qa_dismissals"
    __table_args__ = (Index("ix_qa_dismissals_dataset", "dataset_id", "check"),)

    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    check: Mapped[str] = mapped_column(String(24), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    note: Mapped[str] = mapped_column(String(255), default="")
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class BoxFitLook(Base):
    """A set of opinions on a dataset's labels looked at together (``fit``): an evaluation, the basis, with other models'
    evaluations and runs of 오토라벨, at thresholds that decide who agrees with whom."""

    __tablename__ = "box_fit_looks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(512), unique=True)
    op_id: Mapped[str] = mapped_column(String(32), index=True)  # the basis
    opinions: Mapped[list[str]] = mapped_column(JSON, default=list)  # evaluations and runs by id, the basis first
    counts: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)  # how many images each had seen then
    made_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class BoxFitImage(Base):
    """An image, labelled so (``revision_id``), was looked at."""

    __tablename__ = "box_fit_images"
    __table_args__ = (Index("ix_box_fit_images_item", "item_id"), {"sqlite_with_rowid": False})

    look: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    seen: Mapped[int] = mapped_column(Integer, default=0)  # by which of the opinions: bits


class BoxFit(Base):
    """A label whose box fits less than the one the opinions draw alike, before the threshold (``fit.Found``)."""

    __tablename__ = "box_fits"
    __table_args__ = (Index("ix_box_fits_item", "item_id"), {"sqlite_with_rowid": False})

    look: Mapped[int] = mapped_column(Integer, primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), primary_key=True)
    revision_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    label: Mapped[int] = mapped_column(Integer, primary_key=True)  # its index in the revision
    class_id: Mapped[int] = mapped_column(Integer)
    level: Mapped[int] = mapped_column(Integer)  # 3 three kinds of model agree, 2 two, 1 one sure model
    off: Mapped[float] = mapped_column(Float)  # how far its worst side is off, a share of the object's width or height
    own: Mapped[float] = mapped_column(Float)  # how far it and the basis's box overlap
    score: Mapped[float] = mapped_column(Float)
    spread: Mapped[float] = mapped_column(Float)
    who: Mapped[int] = mapped_column(Integer)
    apart: Mapped[int] = mapped_column(Integer, default=0)  # why it is no plain correction: bits (``fit.APART``)
    box: Mapped[list[float]] = mapped_column(JSON, default=list)  # the box they draw: [cx, cy, w, h]
