"""Wire models for the Node Agent ↔ Hub protocol (``/api/agent/*``).

Nodes always connect outbound to the Hub, so remote machines behind NAT or a
firewall work without opening inbound ports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

NodeRole = Literal["compute", "autolabel", "inference", "storage", "embedding"]
ALL_ROLES: list[str] = ["compute", "autolabel", "inference", "storage", "embedding"]
# What each role is called on screen. compute: training runs here. autolabel: a labeling set's images are
# auto-labelled on the server holding them only when it has this role. Templates' environments go to servers
# with either. storage: datasets are imported only there. embedding: image vectors for 이미지 탐색 are made there
# (with a training on the copy it received). inference: shown on the server, nothing is sent by it yet.
ROLE_LABELS: dict[str, str] = {
    "compute": "학습용",
    "autolabel": "오토라벨용",
    "inference": "추론용",
    "storage": "데이터 서버용",
    "embedding": "임베딩용",
}

JobStatus = Literal["queued", "running", "succeeded", "failed", "canceled"]
TERMINAL_STATUSES = {"succeeded", "failed", "canceled"}


class RegisterRequest(BaseModel):
    join_token: str
    agent_version: str
    info: dict[str, Any]
    name: str | None = None


class RegisterResponse(BaseModel):
    node_id: str
    node_token: str
    roles: list[str]


class HeartbeatRequest(BaseModel):
    agent_version: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    running_job_ids: list[str] = Field(default_factory=list)
    info: dict[str, Any] | None = None
    # What BADAMOA keeps on the node, by kind (``node.storage``): sent after each measurement, not every beat
    storage: dict[str, Any] | None = None
    # Trainings of ``hand_in`` whose leftovers were sent, or had none
    handed_in: list[str] = Field(default_factory=list)


class HeartbeatResponse(BaseModel):
    cancel_job_ids: list[str] = Field(default_factory=list)
    # Trainings that stopped with the node's program: what they left in their work folders (the last checkpoint, the
    # files written so far) is to be sent, until the node says it did
    hand_in: list[str] = Field(default_factory=list)
    hub_version: str
    # Work folders older than this many days that no job is using go (0: keep them).
    workdir_days: int = 0
    # Where to keep images copied from other nodes, as an admin set it ("" = the node chooses).
    cache_dir: str = ""
    # Where to keep environments, work folders and fetched files, as an admin set it ("" = the node chooses).
    work_dir: str = ""
    # Where to keep pictures taken from videos, as an admin set it ("" = the node chooses).
    data_dir: str = ""
    # The Hub moved to another PC: the node switches there once that Hub knows it ("" = stay).
    hub_url: str = ""


class ClaimRequest(BaseModel):
    wait_seconds: float = Field(default=20.0, ge=0, le=60)


class ClaimedJob(BaseModel):
    id: str
    type: str
    params: dict[str, Any]
    created_at: datetime
    gpu_indices: list[int] = Field(default_factory=list)


class ClaimResponse(BaseModel):
    job: ClaimedJob | None = None


class LogLine(BaseModel):
    ts: datetime
    stream: Literal["stdout", "stderr", "system"] = "stdout"
    text: str


class LogBatch(BaseModel):
    lines: list[LogLine]


class LogAck(BaseModel):
    cancel_requested: bool = False


class ImportBegin(BaseModel):
    """First call of a dataset import: the class names, in id order."""

    classes: list[str]
    total: int = 0
    format: str = ""
    keypoints: dict[str, Any] | None = None  # pose data: {"count", "names", "skeleton"}
    outlines: bool = False  # some labels carry an outline (segmentation data)
    # a folder of videos (format "video"): where their pictures are kept on the node, and how many videos
    folder: str = ""
    videos: int = 0
    # what the folder's list of places to hide holds and what of it did not fit (``hidden_list.give``; None: no list)
    hidden: dict[str, Any] | None = None
    # the same of the folder's list of cameras, sites … (``core.image_info``; None: no list)
    info: dict[str, Any] | None = None
    # labels nobody could read, class numbers out of the list, folders named twice … (``core.import_notes``: counts and
    # words; the files come after, by ``ImportNotes``). None: a node that does not know of them (before 0.130)
    told: dict[str, Any] | None = None


class ImportNotes(BaseModel):
    """Files an import tells of, a page at a time: [kind (``import_notes.KINDS``), path in the folder, what is wrong]."""

    rows: list[list[str]] = Field(max_length=5000)


class ImportItem(BaseModel):
    sha256: str
    file_name: str
    rel_path: str  # relative to the import root on the node
    width: int
    height: int
    bytes: int
    split: str = ""  # train | val | test | ""
    state: Literal["labelled", "background", "unlabelled"]
    # [class_id, cx, cy, w, h] normalised to 0..1 (YOLO convention)
    boxes: list[list[float]] = Field(default_factory=list)
    thumb_b64: str | None = None
    upright: bool = False  # width, height and thumbnail are as people see the image (a node before 0.124: as stored)
    hidden: list[list[Any]] | None = None  # places to hide: [class name or None, cx, cy, w, h] each
    camera: str = ""  # a picture taken from a video: the video's path in the folder of videos
    frame_ms: int | None = None  # and when in it, in milliseconds
    # what the folder's list says of the image (``core.image_info``): camera, site, taken_at, label_source, frame_ms
    info: dict[str, Any] | None = None
    mtime_ns: int = 0  # the file's modification time (0: not known), to know it unchanged on a later import
    # "none": the folder has no label file for it (what it is was decided by the import's rule); "unread": it has one
    # and nothing in it could be read. "": anything else, or a node that does not say
    label_file: Literal["", "none", "unread"] = ""


class ImportSame(BaseModel):
    """Files of an import's folder ([path in the folder, size, modification time ns]): which the project holds
    unchanged already."""

    files: list[list[Any]] = Field(default_factory=list)


class ImportChunk(BaseModel):
    items: list[ImportItem]
    skipped: int = 0  # files in this stretch that were not readable images
    broken: list[list[str]] = Field(default_factory=list)  # which those are: [path in the folder, why]
    videos: list[int] | None = None  # of a folder of videos: how many are done, of how many


class ImportFinish(BaseModel):
    """Last call: of a folder of videos, what was taken from each and which were left out and why."""

    video: dict[str, Any] | None = None


class ImportProgress(BaseModel):
    """How far an import got before its version exists: "find" (images found so far), "labels" (label files
    read of ``total``) or "same" (files looked up of ``total``: which the project holds unchanged). Reading and
    sending the images (the last step) the Hub counts from what it is sent. Of a folder of videos: "probe" (videos
    looked at), then "video": videos done of ``total``, ``part`` how far those under way are together (1.5: one and
    a half), ``frames`` the pictures taken so far."""

    step: str = Field(max_length=20)
    done: int = 0
    total: int = 0
    part: float = 0.0
    frames: int = 0


class TrainReport(BaseModel):
    """Progress of a training job: ``stage`` (what it is doing now), ``export`` (dataset written),
    ``info`` (library versions, device), ``epoch`` (metrics)."""

    event: Literal["stage", "export", "info", "epoch"]
    data: dict[str, Any] = Field(default_factory=dict)


class TrainFinish(BaseModel):
    metrics: dict[str, float] = Field(default_factory=dict)
    # Per class: {"id", "name", "precision", "recall", "map50", "map50_95"}
    classes: list[dict[str, Any]] = Field(default_factory=list)
    # The uploaded weights: {"blob", "bytes", "file_name"}
    weights: dict[str, Any] = Field(default_factory=dict)


class CompleteRequest(BaseModel):
    status: Literal["succeeded", "failed", "canceled"]
    result: dict[str, Any] | None = None
    error: str | None = None
