"""What an 오토라벨 run found, as a basis of 검수 beside the evaluation of a model.

A run answers once, about the labels it read. Here each thing it said is held against the labels an image has now, in
whatever version: what they settle already is no finding any more, whoever changed them and wherever. So a label the
run put in is 새로 단 라벨 until somebody looked at it, and one it only proposed is 라벨이 없는 물체 until there is one.

- ``judge`` does that for one image. Its answer depends on the run's answer, the labels and what people said of single
  findings (``RunVerdict``), so it is kept per label revision (``RunFinding``) and shared by every version with these
  labels. Only images whose labels changed are judged again (``ready``).
- The checks are 검수's own where it has them (``CHECKS``), so 문제 없음, filters, lists and labeling sets work alike.
- How doubtful a finding is (0 to 1) is the threshold of these cards, as the confidence is for an evaluation.

The basis can be an installed labeler's run (``ModuleRun``) or a registered model's (``ModelJob``), whose labels 자동
승인 put in. A later kind of run needs its answer turned into the same findings, and nothing else here.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import and_, case, delete, exists, func, or_, select
from sqlalchemy.orm import Session, aliased

from . import checks
from .catalog_models import (
    Dataset,
    Item,
    ItemPrediction,
    LabelRevision,
    LabelSet,
    LabelSpace,
    QaDismissal,
    Release,
    ReleaseItem,
)
from .db import insert_new, iso, utcnow, write_lock
from .models import Job, User
from .module_models import ModuleDescription, ModuleRun, ModuleRunItem, RunFinding, RunLook, RunVerdict
from .services import ServiceError
from .train_models import ModelJob, ModelVersion

log = logging.getLogger("badamoa.hub.findings")

# 검수's checks a run has something to say for: the four of an evaluation, and three of its own
CHECKS = (*checks.MISTAKES, "boxes", "fresh", "unsure")
OWN = ("boxes", "fresh", "unsure")
OF_KIND = {
    "missing": "extra", "new": "extra", "ghost": "missed", "class": "reclass", "shift": "shifted", "double": "boxes",
    "size": "boxes",
}  # fmt: skip
LEVELS = (0.8, 0.5, 0.0)  # how doubtful: 높음 · 보통까지 · 모두
COVER = 0.5  # a label over a finding's place by this much (IoU) is a label for it
PARTNER = 0.5
SAME = 1e-4
DOT_PX, WHOLE = 3, 0.98  # what the rule checks tiny and huge find at their defaults
TWICE = 0.95  # ... and duplicate, class_overlap
CHUNK = 500
AT_ONCE = 3000  # images judged while somebody waits; more go on in the background


# ---- one image -----------------------------------------------------------------------------------------------


@dataclass
class Labels:
    """An image's labels in one revision, by class name."""

    id: int
    names: list[str] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)  # [cx, cy, w, h]
    hidden: list[list[float]] = field(default_factory=list)
    source: str = ""
    parent: int | None = None

    @property
    def by_person(self) -> bool:
        return self.source.startswith("human:")


@dataclass
class Answer:
    """What a run said about an image. ``names``: its labels' names, by number; ``put``: the revision it put into the
    work in progress; ``said``: findings a person has settled by a word."""

    row: dict[str, Any]
    findings: list[dict[str, Any]]
    names: list[str]
    decision: dict[str, Any] | None = None
    put: int | None = None
    source: str = ""  # of the revisions it makes
    said: set[str] = field(default_factory=set)


def _near(a: Iterable[float], b: Iterable[float]) -> bool:
    return all(abs(x - y) < SAME for x, y in zip(a, b, strict=False))


def _twice(box: list[float], k: int, now: Labels) -> tuple[bool, bool]:
    """(another label lies on the same object, a rule check finds the pair by itself)."""
    most = max((checks._iou(box, b) for j, b in enumerate(now.boxes) if j != k), default=0.0)
    return most >= PARTNER, most >= TWICE


def judge(answer: Answer, read: Labels, now: Labels, size: tuple[int, int] = (0, 0)) -> tuple[list[dict[str, Any]], bool]:
    """What of a run's answer the labels an image has now (``now``) leave open, and whether the run put labels into
    it. ``read``: the labels the run read.

    Each finding: ``key`` (which of the answer's), ``check``, ``kind`` (the labeler's word for it), ``s`` (how
    doubtful, 0 to 1), ``at`` (which label it is about, None where there is none), ``box`` (the place: for ``shifted`` the
    box the models draw), ``name`` (the label's class, or the proposed one), ``to`` (the class it should have), ``word``,
    ``among`` and ``was`` (a label that was there and may be one of several), ``p`` (how sure the model was)."""
    row, names = answer.row, answer.names
    ours = now.id == answer.put or (now.parent == read.id and now.source == answer.source and now.id != read.id)
    later = answer.put is not None and now.id > answer.put and not now.source.startswith("import:")
    since = ours or later  # the run's labels went in, here or before
    seen = now.by_person and now.id > max(read.id, answer.put or 0)  # a person saved the image after it
    out: list[dict[str, Any]] = []
    if row.get("error") and answer.decision is None:
        return out, since
    taken: set[int] = set()  # labels there now that are one of the answer's already

    def add(key: str, check: str, s: float, **more: Any) -> None:
        if key not in answer.said:
            out.append({"key": key, "check": check, "s": round(min(1.0, max(0.0, s)), 4), **more})

    def label_of(box: list[float], name: str) -> int | None:
        """A label of this class at this place now."""
        best, at = COVER, None
        for k, b in enumerate(now.boxes):
            if k not in taken and now.names[k] == name and (v := checks._iou(box, b)) >= best:
                best, at = v, k
        if at is not None:
            taken.add(at)
        return at

    before = list(zip(read.names, read.boxes, strict=True))

    def covered(box: list[float], name: str | None) -> bool:
        """There is a label for this place: one of its class, or any that came since the run looked."""
        for k, b in enumerate(now.boxes):
            if checks._iou(box, b) < COVER:
                continue
            if name is None or now.names[k] == name or not any(n == now.names[k] and _near(b, o) for n, o in before):
                return True
        return False

    def unsure(j: int, box: list[float]) -> None:
        """A box it was not sure of, or a label that was there and it could not name."""
        among, was = (row.get(k) or [] for k in ("among", "was"))
        old = was[j] if j < len(was) else None
        place = box[1:5]
        if old:
            at = next((k for k, b in enumerate(now.boxes) if now.names[k] == old and _near(b, place)), None)
            if at is None and not any(_near(place, h) for h in now.hidden):
                return  # it has a name now, or is gone
            choices = [names[n] for n in (among[j] if j < len(among) else None) or []]
            add(f"u{j}", "unsure", 1.0, kind="name", at=at, box=place, name=old, among=choices, was=old)
        elif not covered(place, names[int(box[0])]):
            if ours and paints and not any(_near(place, h) for h in now.hidden):
                return
            add(f"u{j}", "unsure", box[5], kind="unsure", at=None, box=place, name=names[int(box[0])], p=box[5])

    paints = row.get("paint_unsure") is not False
    decided = answer.decision
    if decided is not None:  # a person went through the image: what they left open, and what has not gone in yet
        if not since and not seen:
            _not_in_yet(row, names, decided, now, add)
        if not seen:
            for j in decided.get("open") or []:
                unsure(j, (row.get("unsure") or [])[j])
        return out, since

    labels, by, scores = row.get("labels") or [], row.get("by") or [], row.get("scores") or []
    of_label: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for n, f in enumerate(answer.findings):
        if f.get("label") is not None:
            of_label.setdefault(int(f["label"]), []).append((n, f))
    for i, box in enumerate(labels):
        name, place = names[int(box[0])], box[1:5]
        if i < len(by) and by[i] != "original":  # a label of the run's own
            sure = scores[i] if i < len(scores) else None
            doubt = next((f["score"] for _, f in of_label.get(i, []) if f["kind"] in ("missing", "new")), None)
            at = label_of(place, name)
            if at is not None:
                if since and not seen:
                    add(f"l{i}", "fresh", 1.0 - (1.0 if sure is None else sure), kind="fresh", at=at, box=now.boxes[at],
                        name=name, p=sure)  # fmt: skip
            elif not since and not covered(place, name):
                s = doubt if doubt is not None else 0.0 if sure is None else sure
                add(f"l{i}", "extra", s, kind="missing", at=None, box=place, name=name, p=sure)
            continue
        old = next((n for n, b in before if _near(b, place)), name)
        at = next((k for k, b in enumerate(now.boxes) if now.names[k] in (name, old) and _near(b, place)), None)
        if at is None:
            continue  # moved, deleted or given another class since
        taken.add(at)
        for n, f in of_label.get(i, []):
            check = OF_KIND[f["kind"]]
            if check == "extra":
                continue  # there is a label
            to = names[f["to"]] if f.get("to") is not None else None
            more = {"kind": f["kind"], "at": at, "box": now.boxes[at], "name": now.names[at]}
            if check == "reclass":
                if to == now.names[at]:
                    continue
                more |= {"to": to, **({"word": f["word"]} if f.get("word") else {})}
            elif check == "shifted":
                if _near(f["box"], now.boxes[at]):
                    continue
                more["box"] = f["box"]
            elif f["kind"] == "double":
                partner, ruled = _twice(now.boxes[at], at, now)
                if not partner or ruled:
                    continue  # one of the two is gone, or 같은 물체에 박스 둘 counts it by itself
            elif f["kind"] == "size":
                w, h = now.boxes[at][2:4]
                if (size[0] and min(w * size[0], h * size[1]) < DOT_PX) or w * h >= WHOLE:
                    continue  # 아주 작은 박스 · 이미지를 거의 덮는 박스 count it by themselves
            add(f"f{n}", check, f["score"], **more)
    for n, f in enumerate(answer.findings):
        if f.get("label") is None and OF_KIND[f["kind"]] == "extra":
            name = names[f["to"]] if f.get("to") is not None else None
            again = any(checks._iou(f["box"], u[1:5]) >= 0.97 for u in row.get("unsure") or [])  # 애매한 박스 has it
            if not covered(f["box"], name) and not again:
                word = {"word": f["word"]} if f.get("word") else {}
                add(f"f{n}", "extra", f["score"], kind=f["kind"], at=None, box=f["box"], name=name, p=None, **word)
    if not seen:
        for j, box in enumerate(row.get("unsure") or []):
            unsure(j, box)
    return out, since


def _not_in_yet(row: dict[str, Any], names: list[str], decided: dict[str, Any], now: Labels, add: Any) -> None:
    """What a person decided for an image in the run itself and never put in: where it differs from the labels there."""
    met: set[int] = set()
    for i, (n, *place) in enumerate(decided.get("labels") or []):
        name, place = names[int(n)], place[:4]
        near = [k for k, b in enumerate(now.boxes) if k not in met and _near(b, place)]
        same = next((k for k in near if now.names[k] == name), None)
        if same is not None:
            met.add(same)
        elif near:
            met.add(near[0])
            add(f"d{i}", "reclass", 1.0, kind="class", at=near[0], box=now.boxes[near[0]], name=now.names[near[0]], to=name)
        else:
            over = {k: checks._iou(place, b) for k, b in enumerate(now.boxes) if k not in met and now.names[k] == name}
            k = max(over, key=lambda j: over[j]) if over else -1
            if k >= 0 and over[k] >= COVER:
                met.add(k)
                add(f"d{i}", "shifted", 1.0, kind="shift", at=k, box=place, name=name)
            else:
                add(f"d{i}", "extra", 1.0, kind="missing", at=None, box=place, name=name, p=None)
    by, waiting = row.get("by") or [], [(row.get("unsure") or [])[j][1:5] for j in decided.get("open") or []]
    for i, box in enumerate(row.get("labels") or []):
        if i < len(by) and by[i] != "original":
            continue
        k = next((k for k, b in enumerate(now.boxes) if k not in met and _near(b, box[1:5])), None)
        if k is not None and not any(_near(w, now.boxes[k]) for w in waiting):
            met.add(k)
            add(f"g{i}", "missed", 1.0, kind="ghost", at=k, box=now.boxes[k], name=now.names[k])


# ---- which runs --------------------------------------------------------------------------------------------------


@dataclass
class Run:
    """A run as a basis, whichever kind."""

    id: str
    kind: str  # engine: an installed labeler's · model: a registered model's
    dataset_id: str
    name: str
    names: list[str]  # its labels
    source: str  # of the label revisions it makes
    created_at: Any
    created_by: str | None
    row: Any


def _of_module(run: ModuleRun) -> Run:
    names = [str(entry["name"]) for entry in (run.request or {}).get("labels") or []]
    source = f"model:{run.module} {run.version}"
    return Run(run.id, "engine", run.dataset_id, run.name, names, source, run.created_at, run.created_by, run)


def _of_op(db: Session, op: ModelJob) -> Run | None:
    release = db.get(Release, op.release_id) if op.release_id else None
    model = db.get(ModelVersion, op.model_id)
    if release is None or model is None:
        return None
    label = f"{model.name} v{model.version}"
    return Run(op.id, "model", release.dataset_id, label, [], f"model:{label}", op.created_at, op.created_by, op)


def get(db: Session, run_id: str) -> Run:
    """A run that has ended well, by its id."""
    row = db.get(ModuleRun, run_id)
    if row is not None:
        job = db.get(Job, row.job_id) if row.job_id else None
        if job is None or job.status != "succeeded":
            raise ServiceError(409, "끝까지 돈 오토라벨만 검수의 기준으로 쓸 수 있습니다.")
        return _of_module(row)
    op = db.get(ModelJob, run_id)
    found = _of_op(db, op) if op is not None and op.kind == "autolabel" else None
    if found is None:
        raise ServiceError(404, "오토라벨 기록을 찾을 수 없습니다.")
    return found


def is_run(db: Session, run_id: str) -> bool:
    """Whether a basis is an 오토라벨 run (else an evaluation)."""
    if db.scalar(select(ModuleRun.id).where(ModuleRun.id == run_id)) is not None:
        return True
    return db.scalar(select(ModelJob.id).where(ModelJob.id == run_id, ModelJob.kind == "autolabel")) is not None


def basis(db: Session, release: Release, run_id: str) -> Run:
    """The run as this version's basis. One of another dataset is none: its images are others."""
    run = get(db, run_id)
    if run.dataset_id != release.dataset_id:
        raise ServiceError(404, "이 데이터셋에 돌린 오토라벨이 아닙니다.")
    return run


def draft_entry(run: ModuleRun, draft_id: str | None) -> dict[str, Any] | None:
    """The run's last going into this work in progress that was not taken back."""
    mine = [a for a in run.applied or [] if a.get("as") == "draft" and a.get("release") == draft_id and not a.get("undone")]
    return mine[-1] if draft_id and mine else None


def bases(db: Session, release: Release) -> list[dict[str, Any]]:
    """The 오토라벨 runs 검수 can go by on this dataset, newest first: installed labelers' that ended well and were not
    thrown away, and registered models' whose labels went in by themselves (자동 승인)."""
    from . import drafts  # noqa: PLC0415  (it reads this for the record of a version)

    draft = drafts.draft_of(db, release.dataset_id)
    called = {
        (d.module, str(m["id"])): str(m.get("name") or m["id"])
        for d in db.scalars(select(ModuleDescription))
        for m in (d.description or {}).get("models") or []
    }
    out = []
    rows = db.execute(
        select(ModuleRun)
        .join(Job, Job.id == ModuleRun.job_id)
        .where(ModuleRun.dataset_id == release.dataset_id, Job.status == "succeeded", ModuleRun.dropped_at.is_(None))
        .order_by(ModuleRun.created_at.desc())
    ).scalars()
    for run in rows:
        request = run.request or {}
        out.append(
            {
                "id": run.id,
                "kind": "engine",
                "name": run.name,
                "models": [called.get((run.module, m), m) for m in request.get("models") or []],
                "created_at": iso(run.created_at),
                "images": int((run.summary or {}).get("images") or 0),
                "compare": (request.get("compare") or {}).get("mode"),
                "in_draft": draft_entry(run, draft.id if draft else None) is not None,
                "by": run.created_by,
            }
        )
    own = select(Release.id).where(Release.dataset_id == release.dataset_id)
    for op in db.scalars(select(ModelJob).where(ModelJob.kind == "autolabel", ModelJob.release_id.in_(own))):
        result = (op.result or {}).get("autolabel") or {}
        run = _of_op(db, op) if result.get("accepted") else None
        if run is not None:
            found = db.get(LabelSet, str((op.params or {}).get("set_id") or ""))
            out.append(
                {
                    "id": op.id,
                    "kind": "model",
                    "name": found.name if found is not None else "",
                    "models": [run.name],
                    "created_at": iso(op.created_at),
                    "images": int(result.get("images") or 0),
                    "compare": None,
                    "in_draft": False,
                    "by": op.created_by,
                }
            )
    people = dict(db.execute(select(User.id, User.username).where(User.id.in_({b["by"] for b in out if b["by"]}))).all())
    for entry in out:
        entry["by"] = people.get(entry["by"] or "", "")
    return sorted(out, key=lambda b: b["created_at"] or "", reverse=True)


# ---- judging, kept per label revision ----------------------------------------------------------------------------


def _labels(db: Session, revision_ids: Iterable[int], spaces: dict[str, dict[int, str]]) -> dict[int, Labels]:
    out: dict[int, Labels] = {}
    for r in db.scalars(select(LabelRevision).where(LabelRevision.id.in_(set(revision_ids)))):
        if r.label_space_id not in spaces:
            space = db.get(LabelSpace, r.label_space_id)
            spaces[r.label_space_id] = {int(c["id"]): str(c["name"]) for c in (space.classes if space else [])}
        names, boxes = spaces[r.label_space_id], [b for b in r.boxes or [] if len(b) >= 5]
        out[r.id] = Labels(
            r.id, [names.get(int(b[0]), str(b[0])) for b in boxes], [list(b[1:5]) for b in boxes],
            [list(h[1:5]) for h in r.hidden or []], r.source or "", r.parent_id,
        )  # fmt: skip
    return out


def _answers(db: Session, run: Run, item_ids: list[int]) -> dict[int, tuple[Answer, int | None]]:
    """The run's word on these images, each with the revision it read (a registered model's: none, it labels images
    that have no labels)."""
    said: dict[int, set[str]] = {}
    for item_id, key in db.execute(
        select(RunVerdict.item_id, RunVerdict.key).where(RunVerdict.run_id == run.id, RunVerdict.item_id.in_(item_ids))
    ):
        said.setdefault(item_id, set()).add(key)
    out: dict[int, tuple[Answer, int | None]] = {}
    if run.kind == "engine":
        rows = select(ModuleRunItem).where(ModuleRunItem.run_id == run.id, ModuleRunItem.item_id.in_(item_ids))
        for m in db.scalars(rows):
            answer = Answer(m.row or {}, m.findings or [], run.names, m.decision, m.applied_id, run.source)
            answer.said = said.get(m.item_id, set())
            out[m.item_id] = (answer, m.revision_id)
        return out
    rows = select(ItemPrediction).where(ItemPrediction.op_id == run.id, ItemPrediction.item_id.in_(item_ids))
    for p in db.scalars(rows):
        row = {"labels": p.labels or [], "scores": p.scores or []}
        out[p.item_id] = (Answer(row, [], [], None, None, run.source, said.get(p.item_id, set())), None)
    return out


def _accepted(answer: Answer, now: Labels, made: bool) -> tuple[list[dict[str, Any]], bool]:
    """A registered model's labels that 자동 승인 put in and nobody has looked at. ``made``: this revision is that
    run's own (another run of the model makes others)."""
    if not made:
        return [], False
    guesses = list(zip(answer.row["labels"], answer.row["scores"], strict=False))
    out = []
    for k, box in enumerate(now.boxes):
        sure = max((s for b, s in guesses if len(b) >= 5 and _near(b[1:5], box)), default=None)
        if f"l{k}" not in answer.said:
            doubt = round(1.0 - (1.0 if sure is None else sure), 4)
            out.append({"key": f"l{k}", "check": "fresh", "kind": "fresh", "s": doubt, "at": k, "box": box,
                        "name": now.names[k], "p": sure})  # fmt: skip
    return out, True


def look(db: Session, run: Run, wanted: dict[int, int], spaces: dict[str, dict[int, str]] | None = None) -> int:
    """Judge these images (image → label revision) and keep it. Writes; the caller commits."""
    spaces = {} if spaces is None else spaces
    ids = list(wanted)
    answers = _answers(db, run, ids)
    revisions = _labels(db, [*wanted.values(), *(r for _, r in answers.values() if r is not None)], spaces)
    sizes = {i: (w or 0, h or 0) for i, w, h in db.execute(select(Item.id, Item.width, Item.height).where(Item.id.in_(ids)))}
    made: set[int] = set()
    if run.kind == "model":  # of this run, not of another of the same model
        job = db.get(Job, run.row.job_id) if run.row.job_id else None
        own = select(LabelRevision.id).where(
            LabelRevision.id.in_(list(wanted.values())),
            LabelRevision.source == run.source,
            LabelRevision.created_at >= run.created_at,
        )
        if job is not None and job.finished_at:
            own = own.where(LabelRevision.created_at <= job.finished_at)
        made = set(db.scalars(own))
    rows = []
    for item_id, revision_id in wanted.items():
        if item_id not in answers or revision_id not in revisions:
            continue
        answer, read = answers[item_id]
        now = revisions[revision_id]
        if run.kind == "model":
            found, mine = _accepted(answer, now, revision_id in made)
        else:
            found, mine = judge(answer, revisions.get(read or 0) or Labels(read or 0), now, sizes.get(item_id, (0, 0)))
        tops = {check: max((f["s"] for f in found if f["check"] == check), default=-1.0) for check in CHECKS}
        rows.append(
            {"run_id": run.id, "item_id": item_id, "revision_id": revision_id, "mine": mine, **tops, "found": found or None}
        )
    insert_new(db, RunFinding, rows, ["run_id", "item_id", "revision_id"])
    return len(rows)


def _members(run: Run) -> tuple[Any, Any]:
    """(the table with the run's images, the condition for those it answered about)."""
    if run.kind == "engine":
        return ModuleRunItem, and_(ModuleRunItem.run_id == run.id, ModuleRunItem.done)
    return ItemPrediction, ItemPrediction.op_id == run.id


def _waiting(run: Run, release_id: str) -> Any:
    """SQL: (image, its labels in this version) the run answered about and that are not judged yet."""
    table, mine = _members(run)
    known = exists().where(
        RunFinding.run_id == run.id,
        RunFinding.item_id == ReleaseItem.item_id,
        RunFinding.revision_id == ReleaseItem.revision_id,
    )
    return (
        select(ReleaseItem.item_id, ReleaseItem.revision_id)
        .select_from(table)
        .join(ReleaseItem, and_(ReleaseItem.item_id == table.item_id, ReleaseItem.release_id == release_id))
        .where(mine, ~known)
    )


_working: dict[tuple[str, str], dict[str, int]] = {}  # judged in the background: (run, version) → done, total
_working_lock = threading.Lock()


def ready(db: Session, release: Release, run: Run, wait: bool = False) -> dict[str, int] | None:
    """See to it that the run is held against the labels this version has now. None: it is; else how far it is
    (``done`` of ``total`` images): many at once are judged in the background while the counts grow (``wait``: here and
    now, however long it takes)."""
    from . import qa  # noqa: PLC0415  (its summary asks here)

    now = qa._fingerprint(db, release)
    seen = db.get(RunLook, (run.id, release.id), populate_existing=True)
    if seen is not None and seen.fingerprint == now:
        return None
    going = _working.get((run.id, release.id))
    if going is not None and not wait:
        return dict(going)
    waiting = _waiting(run, release.id)
    rows = db.execute(waiting if wait else waiting.limit(AT_ONCE + 1)).all()
    if len(rows) > AT_ONCE and not wait:
        total = db.scalar(select(func.count()).select_from(waiting.subquery())) or 0
        return _in_background(db, release.id, run.id, total)
    spaces: dict[str, dict[int, str]] = {}
    for start in range(0, len(rows), CHUNK):
        write_lock(db)
        look(db, run, dict(rows[start : start + CHUNK]), spaces)
        if start + CHUNK < len(rows):
            db.commit()  # the others get their turn
    if seen is None:
        db.add(RunLook(run_id=run.id, release_id=release.id, fingerprint=now))
    else:
        seen.fingerprint = now
    db.flush()
    return None


def _in_background(db: Session, release_id: str, run_id: str, total: int) -> dict[str, int]:
    key, engine = (run_id, release_id), db.get_bind()
    with _working_lock:
        if key in _working:
            return dict(_working[key])
        told = _working[key] = {"done": 0, "total": total}

    def work() -> None:
        try:
            spaces: dict[str, dict[int, str]] = {}
            with Session(engine, expire_on_commit=False) as mine:
                while True:
                    run, release = get(mine, run_id), mine.get(Release, release_id)
                    if release is None:
                        return
                    rows = mine.execute(_waiting(run, release_id).limit(CHUNK)).all()
                    mine.rollback()  # what is read is not held while it is judged
                    write_lock(mine)
                    if not rows or not look(mine, run, dict(rows), spaces):
                        break
                    mine.commit()
                    mine.expunge_all()
                    told["done"] += len(rows)
                    time.sleep(0.005)
                mine.rollback()
        except Exception:  # noqa: BLE001 - the next look at it starts again
            log.exception("holding a run against a version's labels")
        finally:
            with _working_lock:
                _working.pop(key, None)

    threading.Thread(target=work, name="run-findings", daemon=True).start()
    return dict(told)


def floors(text: str) -> dict[str, float]:
    """How doubtful a finding must be, by check, as a screen asks for it: ``extra:0.5,unsure:0.8``."""
    out = {}
    for part in (text or "").split(","):
        check, _, value = part.partition(":")
        if check.strip() in CHECKS:
            try:
                out[check.strip()] = min(1.0, max(0.0, float(value)))
            except ValueError:
                continue
    return out


# ---- asking ----------------------------------------------------------------------------------------------------


def _here(run_id: str) -> tuple[Any, ...]:
    """SQL: the run's word on the image as this version has it labelled (joined to ``ReleaseItem``)."""
    return (
        RunFinding.run_id == run_id,
        RunFinding.item_id == ReleaseItem.item_id,
        RunFinding.revision_id == ReleaseItem.revision_id,
    )


def over(run_id: str, check: str, least: float) -> Any:
    """SQL over ``ReleaseItem``: the run found this there, at least so doubtful, and the labels do not settle it."""
    return exists().where(*_here(run_id), getattr(RunFinding, check) >= least)


def touched(run_id: str) -> Any:
    """SQL over ``ReleaseItem``: 이번 오토라벨만: the images the run put labels into, or has something to say of."""
    said = or_(RunFinding.mine, *(getattr(RunFinding, check) >= 0 for check in CHECKS))
    return exists().where(*_here(run_id), said)


def counts(db: Session, release: Release, run: Run, least: dict[str, float] | None = None) -> dict[str, Any]:
    """The run's cards: for each check the images still open at its threshold, those let be, and the count at each
    level. One pass over the run's rows, and one over the few images somebody let be."""
    least = least or {}
    wanted: list[tuple[str, Any]] = []
    for check in CHECKS:
        column = getattr(RunFinding, check)
        wanted.append((check, column >= least.get(check, 0.0)))
        wanted += [(check, column >= v) for v in LEVELS]
    base = (  # (starting from the version's images: its rows and the run's are both found by their keys)
        select(*[func.coalesce(func.sum(case((cond, 1), else_=0)), 0) for _, cond in wanted], func.count())
        .select_from(ReleaseItem)
        .join(RunFinding, and_(*_here(run.id)))
        .where(ReleaseItem.release_id == release.id)
    )
    *every, images = (int(n) for n in db.execute(base).one())
    same = and_(ReleaseItem.item_id == QaDismissal.item_id, ReleaseItem.revision_id == QaDismissal.revision_id)
    let_be = db.execute(  # (only the images let be: few)
        select(QaDismissal.check, RunFinding)
        .join(ReleaseItem, same)
        .join(RunFinding, and_(*_here(run.id)))
        .where(ReleaseItem.release_id == release.id, QaDismissal.check.in_(CHECKS))
    ).all()
    floors_ = [floor for check in CHECKS for floor in (least.get(check, 0.0), *LEVELS)]
    kept = [
        sum(1 for of, row in let_be if of == check and getattr(row, check) >= floor)
        for (check, _), floor in zip(wanted, floors_, strict=True)
    ]
    left = [n - gone for n, gone in zip(every, kept, strict=True)]
    out: dict[str, Any] = {"id": run.id, "images": images, "checks": {}}
    step = 1 + len(LEVELS)
    for n, check in enumerate(CHECKS):
        at = n * step
        out["checks"][check] = {
            "images": left[at],
            "let_be": kept[at],
            "least": least.get(check, 0.0),
            "levels": [[v, c] for v, c in zip(LEVELS, left[at + 1 : at + step], strict=True)],
        }
    return out


def order_of(run_id: str, check: str) -> Any:
    """SQL (descending): the most doubtful first."""
    return select(getattr(RunFinding, check)).where(*_here(run_id)).correlate(ReleaseItem).scalar_subquery()


def _found(db: Session, release: Release, run_id: str, item_ids: Iterable[int]) -> dict[int, list[dict[str, Any]]]:
    rows = db.execute(
        select(RunFinding.item_id, RunFinding.found)
        .join(ReleaseItem, and_(*_here(run_id)))
        .where(ReleaseItem.release_id == release.id, RunFinding.item_id.in_(list(item_ids)), RunFinding.found.is_not(None))
    )
    return {item_id: found or [] for item_id, found in rows}


def _class_ids(db: Session, release: Release) -> dict[str, int]:
    space = db.get(LabelSpace, release.label_space_id)
    return {str(c["name"]): int(c["id"]) for c in (space.classes if space else [])}


def _is_of(f: dict[str, Any], names: set[str]) -> bool:
    return bool(names & {f.get("name"), f.get("to"), *(f.get("among") or [])})


def of_classes(db: Session, release: Release, run_id: str, check: str, classes: set[int], least: float) -> list[int]:
    """The images with such a finding about one of these classes (the label's, or the one proposed)."""
    names = {name for name, cid in _class_ids(db, release).items() if cid in classes}
    rows = db.execute(
        select(RunFinding.item_id, RunFinding.found)
        .join(ReleaseItem, and_(*_here(run_id)))
        .where(ReleaseItem.release_id == release.id, getattr(RunFinding, check) >= least)
    )
    return [i for i, found in rows if any(f["check"] == check and f["s"] >= least and _is_of(f, names) for f in found or [])]


def _said(f: dict[str, Any]) -> str:
    sure = f" {round(f['p'] * 100)}%" if f.get("p") is not None else ""
    name = f.get("name") or f.get("word") or "물체"
    if f["check"] == "reclass":
        return f"{name} → {f.get('to') or f.get('word') or '다른 것'}"
    if f["kind"] == "name":
        return f"{name}: 이름을 골라야 함"
    if f["kind"] in ("double", "size"):
        return f"{name}: {'라벨 둘' if f['kind'] == 'double' else '크기가 이상함'}"
    return f"{name}{sure}"


def flagged(
    db: Session, release: Release, run_id: str, check: str, item_ids: list[int], least: float = 0.0,
    classes: set[int] | None = None,
) -> dict[int, dict[str, Any]]:  # fmt: skip
    """For a page of images what the run found there, in the form an evaluation's findings have (``checks.flagged``):
    labels (``boxes``: which), or the models' own boxes where there is no label (``predicted``, with ``scores``)."""
    ids = _class_ids(db, release)
    names = {name for name, cid in ids.items() if cid in (classes or set())}
    out = {}
    for item_id, found in _found(db, release, run_id, item_ids).items():
        mine = [f for f in found if f["check"] == check and f["s"] >= least and (not classes or _is_of(f, names))]
        if not mine:
            continue
        mine.sort(key=lambda f: -f["s"])
        entry: dict[str, Any] = {"boxes": [f["at"] for f in mine if f["at"] is not None]}
        loose = mine if check == "shifted" else [f for f in mine if f["at"] is None]
        if loose:
            entry["predicted"] = [[ids.get(f.get("name") or "", -1), *f["box"]] for f in loose]
            entry["scores"] = [f["p"] if f.get("p") is not None else f["s"] for f in loose]
        if check == "shifted":
            entry["ious"] = [0.0 for _ in loose]
            entry["inside"], entry["covers"] = [0 for _ in loose], [False for _ in loose]
        words = list(dict.fromkeys(_said(f) for f in mine))
        entry["note"] = " · ".join(words[:4]) + (f" 외 {len(words) - 4}" if len(words) > 4 else "")
        out[item_id] = entry
    return out


def of_item(db: Session, release: Release, run_id: str, item_id: int) -> dict[str, Any]:
    """Everything the run found on one image that its labels here leave open, to be settled one by one: classes by
    number in this version's list too (``cls``, ``to_cls``, ``among_cls``; None: it has no such class)."""
    run = basis(db, release, run_id)
    ready(db, release, run)
    ids = _class_ids(db, release)
    found = _found(db, release, run.id, [item_id]).get(item_id, [])
    known = db.scalar(select(func.count()).select_from(_members(run)[0]).where(
        _members(run)[1], _members(run)[0].item_id == item_id
    ))  # fmt: skip
    return {
        "run": run.id,
        "looked": bool(known),  # the run answered about this image
        "findings": [
            {
                **f,
                "cls": ids.get(f.get("name") or ""),
                "to_cls": ids.get(f.get("to") or ""),
                "among_cls": [ids.get(n) for n in f.get("among") or []],
            }
            for f in sorted(found, key=lambda f: (CHECKS.index(f["check"]), -f["s"]))
        ],
    }


# ---- a person's word on single findings --------------------------------------------------------------------------


def settle(
    db: Session, user: User, release: Release, run_id: str, item_id: int, keys: list[str], undo: bool = False
) -> dict[str, Any]:
    """Nothing to do about these findings of an image (``undo``: count them again). Kept for the run, whatever becomes of
    the labels; the image is judged again with it, in every version."""
    run = basis(db, release, run_id)
    keys = list(dict.fromkeys(str(k)[:16] for k in keys if k))
    if not keys:
        raise ServiceError(400, "어느 것인지 고르세요.")
    table, mine = _members(run)
    if db.scalar(select(table.item_id).where(mine, table.item_id == item_id)) is None:
        raise ServiceError(404, "이 오토라벨이 본 이미지가 아닙니다.")
    write_lock(db)
    if undo:
        db.execute(
            delete(RunVerdict).where(RunVerdict.run_id == run.id, RunVerdict.item_id == item_id, RunVerdict.key.in_(keys))
        )
    else:
        by = {"run_id": run.id, "item_id": item_id, "created_by": user.id, "created_at": utcnow()}
        rows = [{**by, "key": k} for k in keys]
        insert_new(db, RunVerdict, rows, ["run_id", "item_id", "key"])
    judge_again(db, run, [item_id])
    return of_item(db, release, run.id, item_id)


def step_back(db: Session, user: User, release_id: str, item_id: int, now: int, to: int, via: str = "ui") -> dict[str, Any]:
    """Undo one save of an image in the work in progress: its labels are those of revision ``to`` again, as if it had
    not been saved (what nobody had looked at then is still to be looked at). Only while ``now`` is what it has."""
    from . import drafts, services  # noqa: PLC0415

    write_lock(db)
    draft = drafts._get_draft(db, release_id)
    member = db.get(ReleaseItem, (draft.id, item_id), populate_existing=True)
    revision = db.get(LabelRevision, to)
    if member is None or revision is None or revision.item_id != item_id:
        raise ServiceError(404, "되돌릴 이미지를 찾을 수 없습니다.")
    if member.revision_id != now:
        raise ServiceError(409, "그 뒤에 라벨이 또 바뀐 이미지라 되돌리지 않았습니다.")
    drafts.put(db, draft, {item_id: (revision.id, revision.state, revision.box_count)})
    services.audit(db, user.id, via, "label.undo", draft.id, item=item_id)
    db.flush()
    return {"release_id": draft.id, "revision_id": revision.id, "edited": drafts.edited_count(db, draft)}


def judge_again(db: Session, run: Run, item_ids: list[int]) -> None:
    """Images whose answer changed (a verdict, a decision): every revision judged before, once more."""
    for start in range(0, len(item_ids), CHUNK):
        part = item_ids[start : start + CHUNK]
        mine = (RunFinding.run_id == run.id, RunFinding.item_id.in_(part))
        rows = db.execute(select(RunFinding.item_id, RunFinding.revision_id).where(*mine)).all()
        db.execute(delete(RunFinding).where(*mine))
        by_turn: dict[int, dict[int, int]] = {}  # one revision of an image at a time
        for item_id, revision_id in rows:
            turn = next(n for n in range(len(by_turn) + 1) if item_id not in by_turn.get(n, {}))
            by_turn.setdefault(turn, {})[item_id] = revision_id
        for wanted in by_turn.values():
            look(db, run, wanted)


def forget(db: Session, run_ids: Any) -> None:
    """What was kept of these runs (a select of ids, or a list): worked out anew when asked."""
    db.execute(delete(RunFinding).where(RunFinding.run_id.in_(run_ids)))
    db.execute(delete(RunLook).where(RunLook.run_id.in_(run_ids)))


# ---- what the work in progress still has to be looked at ---------------------------------------------------------


def left(db: Session, draft: Release) -> dict[str, Any]:
    """Of the images the work in progress changed: how many hold something an 오토라벨 run put there and nobody has
    looked at (새로 단 라벨, 애매한 박스), over all runs in it."""
    runs: list[str] = []
    for run in db.scalars(select(ModuleRun).where(ModuleRun.dataset_id == draft.dataset_id)):
        if draft_entry(run, draft.id) is not None:
            runs.append(run.id)
            ready(db, draft, _of_module(run))
    # a registered model's: those with labels here now, whichever run made them
    base = aliased(ReleaseItem)
    changed = and_(base.release_id == draft.base_release_id, base.item_id == ReleaseItem.item_id)
    accepted = (
        select(func.count())
        .select_from(ReleaseItem)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
        .outerjoin(base, changed)
        .where(
            ReleaseItem.release_id == draft.id,
            or_(base.revision_id.is_(None), base.revision_id != ReleaseItem.revision_id),
            LabelRevision.source.startswith("model:"),
            LabelRevision.created_by.is_not(None),
            ~checks.let_be("fresh", ReleaseItem.item_id, ReleaseItem.revision_id),
        )
    )
    open_ = []
    for run_id in runs:
        for check in ("fresh", "unsure"):
            open_.append(
                and_(over(run_id, check, 0.0), ~checks.let_be(check, ReleaseItem.item_id, ReleaseItem.revision_id))
            )
    found = 0
    if open_:
        found = db.scalar(
            select(func.count()).select_from(ReleaseItem).where(ReleaseItem.release_id == draft.id, or_(*open_))
        )
    return {"images": int(found or 0) + int(db.scalar(accepted) or 0), "runs": runs}


def dataset_name(db: Session, run: Run) -> str:
    dataset = db.get(Dataset, run.dataset_id)
    return dataset.name if dataset is not None else ""
