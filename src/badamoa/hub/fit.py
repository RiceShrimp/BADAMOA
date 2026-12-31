"""검수's 모델 박스가 더 맞는 라벨: labels that are of the right object while their box is loose or cuts it off.

``checks`` finds labels whose box is off one model's altogether (박스가 어긋난 라벨, an overlap under 0.7). Between that
and a box that fits lies what a hand draws in a hurry, and there one model's word is not enough. So this check asks every
*opinion* there is on an image: the evaluation chosen as the basis, other models' evaluations, runs of 오토라벨.

- The reference is, for each side, the middle one of what the opinions draw. They agree when every side of every one lies
  within ``fit_same`` of the object's width or height of it; the label is off when any side lies further than ``fit_off``.
  Side by side, because one overlap is unfair to small objects and blind to one side cut off.
- How sure that is goes by how many *kinds* of model agree, not by how many models: two trainings of one kind make the
  same mistakes. ``SURE`` (three kinds), ``LIKELY`` (two kinds, or two models of one kind that are both sure of the
  object), ``HINT`` (one sure model).
- Set apart (``apart``), found but not counted unless asked for: objects another label lies on (the whole object against
  its visible part are two ways to draw, no mistake), places to hide, objects at the picture's edge, and a reference that
  takes in a neighbour.

What is found is kept per label revision and set of opinions (``BoxFit`` under a ``BoxFitLook``): counting reads no label,
every version with these labels shares it, and only images whose labels changed are looked at again (``ready``), many of
them in the background.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import and_, case, delete, exists, func, select, text, true
from sqlalchemy.orm import Session, aliased

from badamoa.core import tasks as task_names

from . import checks, memo
from .catalog_models import BoxFit, BoxFitImage, BoxFitLook, ItemPrediction, LabelSpace, QaDismissal, Release, ReleaseItem
from .db import insert_new, iso, utcnow, write_lock
from .models import Job
from .module_models import ModuleDescription, ModuleRun, ModuleRunItem
from .services import ServiceError
from .train_models import ModelJob, ModelVersion

log = logging.getLogger("badamoa.hub")

CHECK = "fit"
VERSION = 1  # bumped when what is kept changes: everything is looked at again

SURE, LIKELY, HINT = 3, 2, 1
LEVEL_NAMES = {SURE: "확실", LIKELY: "유력", HINT: "참고"}

DRAWN_FROM = 0.5  # a box a model is less sure of than this is no opinion
SAME_OBJECT = 0.5  # (IoU) ... and one that overlaps the label less is of another object
SAME_PX, OFF_PX = 2.0, 3.0  # so many pixels are forgiven, however small the object
KEPT_FROM = 0.04  # labels off by less are not kept: ``fit_off`` can be no lower
OFF_LEVELS = (0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2)  # the counts beside the threshold chosen

COVERED, HIDDEN, EDGE, NEIGHBOUR = 1, 2, 4, 8
APART = {COVERED: "covered", HIDDEN: "hidden", EDGE: "edge", NEIGHBOUR: "neighbour"}
APART_WORDS = {
    COVERED: "다른 라벨과 겹친 물체", HIDDEN: "가릴 곳에 걸침", EDGE: "이미지 가장자리", NEIGHBOUR: "옆 물체까지 덮음",
}  # fmt: skip
COVERS = 0.05  # so much of the object under another label
HIDES = 0.02  # so much of either box at a place to hide
EDGE_PX = 3.0
UNKNOWN_SIZE = 640  # an image whose size nobody noted: the pixels above are of this one

MOST = 0.5  # an opinion is taken by itself when it saw this share of the images
MOST_OPINIONS = 6  # looked at together
CHOICES = 20  # offered
CHUNK = 1000
FEW = 200  # images a board looks at by itself
AT_ONCE = 2000  # images looked at while somebody waits; more go on in the background
OLD_LOOKS = 4  # kept per basis besides the newest (thresholds and opinions someone tried)


# ---- one image ------------------------------------------------------------------------------------------------


@dataclass
class Drawn:
    """What one opinion drew on an image."""

    labels: list[list[float]]
    scores: list[float | None]  # None: a labeler that does not say how sure it is
    kinds: frozenset[str] = frozenset()  # the kind of its model (several: a labeler that ran them together)
    known: set[int] = field(default_factory=set)  # the classes it can tell; empty: all


@dataclass
class Found:
    """A label whose box fits less than what the opinions draw alike (a row of ``BoxFit``)."""

    label: int  # its index in the revision
    box: list[float]  # the reference [cx, cy, w, h]
    off: float  # how far its worst side is off, as a share of the object's width or height
    own: float  # how far label and the basis's box overlap (``checks._eased_iou``); 1 where the basis drew none
    level: int  # SURE | LIKELY | HINT
    score: float  # how sure the least sure of those that agree is
    spread: float  # how far the worst side of any of them is from the reference
    who: int  # which opinions agree: bits, by their order in the look
    apart: int


def _count_kinds(drawn: list[Drawn]) -> int:
    """How many kinds of model these are: a labeler that ran several together is one more only if it shares none."""
    seen: set[str] = set()
    n = 0
    for one in sorted(drawn, key=lambda d: len(d.kinds)):
        if one.kinds and not one.kinds & seen:
            n += 1
        seen |= one.kinds
    return n


def level_of(agreeing: list[Drawn], scores: list[float | None], conf: float) -> int:
    """How sure one can be of what these opinions draw alike (0: not enough to say anything)."""
    kinds = _count_kinds(agreeing)
    if kinds >= 3:
        return SURE
    sure = sum(1 for s in scores if s is not None and s >= conf)
    if kinds == 2 or sure >= 2:
        return LIKELY
    return HINT if sure else 0


def _sides(boxes: list[list[float]], w: float, h: float) -> Any:
    import numpy as np  # noqa: PLC0415

    b = np.array(boxes, float).reshape(-1, 4)
    half = b[:, 2:] / 2
    return np.concatenate([b[:, :2] - half, b[:, :2] + half], 1) * [w, h, w, h]


def _overlap(a: Any, b: Any) -> Any:
    """(what each of ``a`` shares with each of ``b``, their IoU), of sides."""
    import numpy as np  # noqa: PLC0415

    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(-1)  # noqa: E731
    return shared, shared / np.maximum(area(a)[:, None] + area(b)[None] - shared, 1e-9)


def _apart_from(middle: list[float], other: list[float], forgiven: float) -> float:
    """How far the worst side of ``other`` is from ``middle``'s, as a share of its width or height; a side within the
    pixels ``forgiven`` is not off."""
    w, h = max(middle[2] - middle[0], 1e-6), max(middle[3] - middle[1], 1e-6)
    worst = 0.0
    for n in range(4):
        gap = abs(other[n] - middle[n])
        if gap > forgiven + 1e-6:
            worst = max(worst, gap / (h if n % 2 else w))
    return worst


def _middle(boxes: list[list[float]]) -> list[float]:
    out = []
    for n in range(4):
        side = sorted(b[n] for b in boxes)
        half = len(side) // 2
        out.append(side[half] if len(side) % 2 else (side[half - 1] + side[half]) / 2)
    return out


def alike(boxes: list[list[float]], same: float) -> tuple[list[float], list[int], float] | None:
    """The box these draw alike (sides ``[left, top, right, bottom]`` in pixels): each side the middle one of theirs, which
    of them agree, and how far the worst side of any is from it. One that draws the object otherwise is left out as long
    as more than half agree; None: they do not."""
    group = list(range(len(boxes)))
    while True:
        middle = _middle([boxes[n] for n in group])
        spread = {n: _apart_from(middle, boxes[n], SAME_PX) for n in group}
        near = [n for n in group if spread[n] <= same + 1e-9]
        if len(near) == len(group):
            return middle, group, max(spread.values())
        if len(near) < 2 or 2 * len(near) <= len(boxes):
            return None
        group = near


def _why_apart(
    middle: list[float], j: int, truth: Any, hidden: Any, wh: tuple[float, float], truth_shapes: list[list[float]], box: Any
) -> int:
    import numpy as np  # noqa: PLC0415

    why = 0
    ref = np.array([middle])
    area = max((middle[2] - middle[0]) * (middle[3] - middle[1]), 1e-9)
    on = _overlap(ref, truth)[0][0]
    on[j] = 0.0
    if on.max(initial=0.0) > COVERS * area * (1 + 1e-6):
        why |= COVERED
    if len(hidden):
        both = np.concatenate([ref, truth[j : j + 1]])
        sizes = np.maximum((both[:, 2:] - both[:, :2]).prod(-1), 1e-9)
        if (_overlap(both, hidden)[0] >= HIDES * sizes[:, None]).any():
            why |= HIDDEN
    if any(b[0] < EDGE_PX or b[1] < EDGE_PX or b[2] > wh[0] - EDGE_PX or b[3] > wh[1] - EDGE_PX for b in (middle, truth[j])):
        why |= EDGE
    if why & COVERED and checks._takes_in(box, j, truth_shapes):
        why |= NEIGHBOUR
    return why


def judge(
    truth: list[list[float]],
    drawn: list[Drawn | None],
    conf: float = checks.FIT_RULE["fit_conf"],
    same: float = checks.FIT_RULE["fit_same"],
    hidden: list[list[float]] | None = None,
    size: tuple[int, int] | None = None,
) -> list[Found]:
    """An image's labels held against what each opinion drew there (None: it did not see the image), the basis first."""
    import numpy as np  # noqa: PLC0415

    width, height = (float(v) if v else float(UNKNOWN_SIZE) for v in size or (0, 0))
    where = [j for j, b in enumerate(truth) if len(b) >= 5]
    if not where:
        return []
    shapes = [truth[j] for j in where]
    labels = _sides([b[1:5] for b in shapes], width, height)
    classes = np.array([int(b[0]) for b in shapes])
    # by opinion: a label (its place in ``where``) → what it drew for it
    said: list[dict[int, tuple[list[float], float | None]]] = []
    for one in drawn:
        mine: dict[int, tuple[list[float], float | None]] = {}
        said.append(mine)
        if one is None:
            continue
        scores = [one.scores[i] if i < len(one.scores) else None for i in range(len(one.labels))]
        use = [i for i, b in enumerate(one.labels) if len(b) >= 5 and (scores[i] is None or scores[i] >= DRAWN_FROM)]
        if not use:
            continue
        boxes = _sides([one.labels[i][1:5] for i in use], width, height)
        near = _overlap(labels, boxes)[1]
        near[classes[:, None] != np.array([int(one.labels[i][0]) for i in use])[None]] = 0.0
        best, nearest = near.argmax(1), near.argmax(0)
        for k in np.nonzero(near.max(1) >= SAME_OBJECT)[0].tolist():
            i = int(best[k])
            if nearest[i] == k and (not one.known or int(classes[k]) in one.known):  # each other's nearest
                mine[k] = (boxes[i].tolist(), scores[use[i]])
    covers = _sides([p[1:5] for p in hidden or [] if len(p) >= 5], width, height)
    out = []
    for k, j in enumerate(where):
        voices = [n for n, mine in enumerate(said) if k in mine]
        if not voices:
            continue
        found = alike([said[n][k][0] for n in voices], same)
        if found is None:
            continue
        middle, agreeing, spread = found
        off = _apart_from(middle, labels[k].tolist(), OFF_PX)
        if off < KEPT_FROM:
            continue
        who = [voices[n] for n in agreeing]
        scores = [said[n][k][1] for n in who]
        level = level_of([drawn[n] for n in who], scores, conf)  # type: ignore[misc]
        if not level:
            continue
        box = _box(middle, width, height)
        own = 1.0
        if k in said[0]:
            own = checks._eased_iou(_box(said[0][k][0], width, height), shapes[k][1:5], checks._ease(size))
        out.append(
            Found(
                label=j, box=box, off=round(off, 4), own=round(own, 4), level=level,
                score=round(min((s for s in scores if s is not None), default=0.0), 4), spread=round(spread, 4),
                who=sum(1 << n for n in who), apart=_why_apart(middle, k, labels, covers, (width, height), shapes, box),
            )
        )  # fmt: skip
    return out


def _box(sides: list[float], w: float, h: float) -> list[float]:
    x0, x1 = (min(1.0, max(0.0, v / w)) for v in (sides[0], sides[2]))
    y0, y1 = (min(1.0, max(0.0, v / h)) for v in (sides[1], sides[3]))
    return [round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6), round(x1 - x0, 6), round(y1 - y0, 6)]


# ---- the opinions ------------------------------------------------------------------------------------------------

_KINDS = (  # (how a kind's names begin, letters and digits only; its name)
    ("rfdetr", "RF-DETR"), ("rtdetr", "RT-DETR"), ("yolo", "YOLO"), ("fasterrcnn", "R-CNN"), ("maskrcnn", "R-CNN"),
    ("keypointrcnn", "R-CNN"), ("retinanet", "RetinaNet"), ("fcos", "FCOS"), ("ssd", "SSD"),
)  # fmt: skip


def kind_of(*names: str) -> str:
    """The kind (family) of a model by the first of these names that says something: its architecture, its template …
    Sizes and versions of one architecture are one kind."""
    for name in names:
        plain = re.sub(r"[^a-z0-9]", "", (name or "").lower())
        for begin, kind in _KINDS:
            if plain.startswith(begin):
                return kind
    return next((n.strip() for n in names[1:] if n and n.strip()), "")


@dataclass
class Opinion:
    """Someone's view of the images: an evaluation, a run of 오토라벨 by a registered model (``ModelJob``) or by an
    installed labeler (``ModuleRun``)."""

    id: str
    source: str  # eval | autolabel | labeler
    name: str
    created_at: Any
    model: str = ""  # the registered model's id
    kinds: frozenset[str] = frozenset()
    names: tuple[str, ...] = ()  # a labeler's classes, by number
    images: int = 0  # of those the basis saw
    share: float = 0.0

    @property
    def labeler(self) -> bool:
        return self.source == "labeler"


def _of_op(db: Session, op: ModelJob) -> Opinion:
    model = db.get(ModelVersion, op.model_id)
    if model is None:
        return Opinion(op.id, op.kind, "지운 모델", op.created_at, op.model_id)
    kind = kind_of(model.arch, str((model.template or {}).get("name") or ""), model.trainer)
    return Opinion(op.id, op.kind, f"{model.name} v{model.version}", op.created_at, model.id, frozenset({kind} - {""}))


def _of_run(db: Session, run: ModuleRun) -> Opinion:
    asked = [str(m) for m in (run.request or {}).get("models") or []]
    known: dict[str, dict[str, Any]] = {}
    for told in db.scalars(select(ModuleDescription).where(ModuleDescription.module == run.module)):
        known.update({str(m.get("id")): m for m in (told.description or {}).get("models") or []})
    kinds = {kind_of(str(known.get(m, {}).get("family") or ""), str(known.get(m, {}).get("family") or ""), m) for m in asked}
    called = ", ".join(str(known.get(m, {}).get("name") or m) for m in asked) or run.name
    names = tuple(str(one.get("name", "")) for one in (run.request or {}).get("labels") or [])
    return Opinion(run.id, "labeler", called, run.created_at, kinds=frozenset(kinds - {""}), names=names)


def _classes(db: Session, release: Release) -> list[dict[str, Any]]:
    space = db.get(LabelSpace, release.label_space_id)
    return list(space.classes) if space else []


def others(db: Session, release: Release, op: ModelJob) -> tuple[int, list[Opinion]]:
    """How many of the version's images the basis saw, and the other opinions there are on them, newest first: none by the
    basis's own model."""
    found = [_of_op(db, o) for o in checks.prediction_runs(db, release) if o.id != op.id and o.model_id != op.model_id]
    mine = {str(c["name"]) for c in _classes(db, release)}
    runs = select(ModuleRun).where(ModuleRun.dataset_id == release.dataset_id).order_by(ModuleRun.created_at.desc())
    found += [one for run in db.scalars(runs.limit(CHOICES)) if mine & set((one := _of_run(db, run)).names)]
    found = sorted(found, key=lambda o: o.created_at, reverse=True)[:CHOICES]
    a, ri = aliased(ItemPrediction), aliased(ReleaseItem)
    here = and_(ri.release_id == release.id, ri.item_id == a.item_id)
    every = db.scalar(select(func.count()).select_from(a).join(ri, here).where(a.op_id == op.id)) or 0
    for one in found:
        table: Any = ModuleRunItem if one.labeler else ItemPrediction
        by = (table.run_id == one.id, table.done) if one.labeler else (table.op_id == one.id,)
        both = select(func.count()).select_from(table).join(a, and_(a.op_id == op.id, a.item_id == table.item_id))
        one.images = db.scalar(both.join(ri, here).where(*by)) or 0
        one.share = one.images / every if every else 0.0
    return every, [one for one in found if one.images]


def by_itself(basis: Opinion, choices: list[Opinion]) -> list[Opinion]:
    """The opinions taken when nobody chose: the newest of every other kind of model that saw most of the images; when
    there is none, the newest of another model of the same kind."""
    wide = [o for o in choices if o.share >= MOST]
    seen, out = set(basis.kinds), []
    for one in sorted(wide, key=lambda o: len(o.kinds) > 1):  # (one model by itself before a labeler's mix of several)
        if one.kinds and not one.kinds & seen and len(out) < MOST_OPINIONS - 1:
            out.append(one)
            seen |= one.kinds
    return out or wide[:1]


@dataclass
class Asked:
    """The check as asked for on a version: the opinions, the basis first, and the thresholds (``checks.rule``)."""

    release: Release
    op: ModelJob
    opinions: list[Opinion]
    choices: list[Opinion]
    rule: dict[str, Any]
    look: int = 0  # what is kept of them (``BoxFitLook``)

    @property
    def key(self) -> str:
        ids = [self.opinions[0].id, *sorted(o.id for o in self.opinions[1:])]
        return f"{VERSION}:{self.rule['fit_conf']:g}:{self.rule['fit_same']:g}:{':'.join(ids)}"

    @property
    def levels(self) -> tuple[int, ...]:
        """The levels listed: those asked for; by itself 확실 and 유력, or 참고 where there is one opinion only."""
        picked = tuple(int(n) for n in str(self.rule.get("fit_levels") or "") if n in "123")
        return picked or ((SURE, LIKELY) if len(self.opinions) > 1 else (HINT,))


def offered(db: Session, release: Release) -> bool:
    """Whether the check is for this version's kind of labels: a box that is drawn (an outline has its box by itself)."""
    from . import catalog  # noqa: PLC0415  (it reads the checks)

    task = catalog.release_task(db, release) or "detect"
    return not any(task_names.same(task, other) for other in ("classify", "segment"))


def ask(db: Session, release: Release, op_id: str, rule: dict[str, Any] | None = None) -> Asked:
    """``rule["others"]``: the opinions beside the basis, ids with commas; ``none``; "" the ones chosen by itself."""
    op = checks.check_of(db, release, op_id)
    if not offered(db, release):
        raise ServiceError(400, "박스를 그리는 데이터셋(검출 · 포즈)에만 있는 검사입니다.")
    rule = {**checks.FIT_RULE, "box_iou": checks.DEFAULT_RULE["box_iou"], **(rule or {})}
    seen = db.info.setdefault("fit.others", {})  # (a list asks several times over while it is put together)
    if (release.id, op.id) not in seen:
        seen[release.id, op.id] = others(db, release, op)
    basis, (every, choices) = _of_op(db, op), seen[release.id, op.id]
    basis.images, basis.share = every, 1.0
    wanted = [i for i in str(rule.get("others") or "").split(",") if i]
    if not wanted:
        more = by_itself(basis, choices)
    elif wanted == ["none"]:
        more = []
    else:
        more = [o for o in choices if o.id in wanted]
        if len(more) < len(set(wanted)):
            raise ServiceError(404, "비교할 수 있는 평가나 오토라벨이 아닙니다.")
        if len(more) >= MOST_OPINIONS:
            raise ServiceError(400, f"한 번에 {MOST_OPINIONS}개까지 비교합니다.")
    more = sorted(more, key=lambda o: o.id)  # (the order the bits of ``who`` go by)
    asked = Asked(release, op, [basis, *more], choices, rule)
    asked.look = _look_id(db, asked)
    return asked


def _look_id(db: Session, asked: Asked) -> int:
    """The number what is kept goes under; the marks of images an opinion has come to since are taken off."""
    found = db.scalar(select(BoxFitLook).where(BoxFitLook.key == asked.key))
    if found is None:
        found = _new_look(db, asked)
    counts = _counts(db, asked.opinions)
    if found.counts != counts:
        write_lock(db)
        for n, one in enumerate(asked.opinions):
            if n and (found.counts or {}).get(one.id) != counts[one.id]:
                has = _has(one, BoxFitImage.item_id)
                late = and_(BoxFitImage.look == found.id, BoxFitImage.seen.op("&")(1 << n) == 0, has)
                same = and_(BoxFitImage.item_id == BoxFit.item_id, BoxFitImage.revision_id == BoxFit.revision_id)
                db.execute(delete(BoxFit).where(BoxFit.look == found.id, exists().where(same, late)))
                db.execute(delete(BoxFitImage).where(late))
        found.counts = counts
        db.commit()
    return found.id


def _new_look(db: Session, asked: Asked) -> BoxFitLook:
    write_lock(db)
    ids = [o.id for o in asked.opinions]
    row = {"key": asked.key, "op_id": ids[0], "opinions": ids, "counts": _counts(db, asked.opinions), "made_at": utcnow()}
    insert_new(db, BoxFitLook, [row], ["key"])
    old = select(BoxFitLook).where(BoxFitLook.op_id == ids[0]).order_by(BoxFitLook.made_at.desc(), BoxFitLook.id.desc())
    for gone in db.scalars(old.offset(OLD_LOOKS + 1)).all():
        if not any(key[1] == gone.id for key in _GOING):
            _drop(db, [gone.id])
    db.commit()
    return db.scalar(select(BoxFitLook).where(BoxFitLook.key == asked.key))


def _has(one: Opinion, item_id: Any) -> Any:
    if one.labeler:
        return exists().where(ModuleRunItem.run_id == one.id, ModuleRunItem.item_id == item_id, ModuleRunItem.done)
    return exists().where(ItemPrediction.op_id == one.id, ItemPrediction.item_id == item_id)


def _counts(db: Session, opinions: list[Opinion]) -> dict[str, int]:
    """How many images each opinion has seen by now: evaluations of several splits and labelers' runs grow."""
    out = {}
    for one in opinions:
        table: Any = ModuleRunItem if one.labeler else ItemPrediction
        by = (table.run_id == one.id, table.done) if one.labeler else (table.op_id == one.id,)
        out[one.id] = db.scalar(select(func.count()).select_from(table).where(*by)) or 0
    return out


# ---- looking at the images ----------------------------------------------------------------------------------------

_GOING: dict[tuple[str, int], dict[str, Any]] = {}  # (version, look) → how far, in this process
_LOCK = threading.Lock()

_TODO = """
 FROM release_items ri JOIN item_predictions p ON p.op_id = :op AND p.item_id = ri.item_id
 WHERE ri.release_id = :release AND ri.box_count > 0 AND NOT EXISTS (
   SELECT 1 FROM box_fit_images g WHERE g.look = :look AND g.item_id = ri.item_id AND g.revision_id = ri.revision_id)
"""


def _todo(asked: Asked) -> dict[str, Any]:
    return {"op": asked.op.id, "look": asked.look, "release": asked.release.id}


def _loads(value: Any, empty: Any) -> Any:
    return (json.loads(value) if isinstance(value, str) else value) or empty


def _by_labeler(row: Any, findings: Any, names: tuple[str, ...], ids: dict[str, int]) -> tuple[list, list]:
    """What an installed labeler drew itself: not the labels it found there and left as they were."""
    row, findings = _loads(row, {}), _loads(findings, [])
    held, by, said = row.get("labels") or [], row.get("by") or [], row.get("scores") or []
    labels: list[list[float]] = []
    scores: list[float | None] = []

    def add(n: Any, box: list[float], score: Any) -> None:
        if isinstance(n, int | float) and 0 <= int(n) < len(names) and names[int(n)] in ids:
            labels.append([ids[names[int(n)]], *box[:4]])
            scores.append(float(score) if isinstance(score, int | float) else None)

    for k, b in enumerate(held):
        if (by[k] if k < len(by) else "model") != "original":
            add(b[0], b[1:5], said[k] if k < len(said) else None)
    for one in findings:  # a box it would draw otherwise (its score says how far off the label is, not how sure it is)
        at = one.get("label")
        if one.get("kind") == "shift" and one.get("box") and isinstance(at, int) and 0 <= at < len(held):
            add(held[at][0], one["box"], None)
    return labels, scores


def _marks(name: str, values: list[Any]) -> tuple[str, dict[str, Any]]:
    return ", ".join(f":{name}{n}" for n in range(len(values))), {f"{name}{n}": v for n, v in enumerate(values)}


def _look(db: Session, asked: Asked, rows: list[tuple[int, int]]) -> None:
    """Hold these images' labels (image, revision) against the opinions, and keep what is found."""
    if not rows:
        return
    ids = {str(c["name"]): int(c["id"]) for c in _classes(db, asked.release)}
    items = sorted({i for i, _ in rows})
    marks, where = _marks("i", items)
    said: list[dict[int, tuple[list, list]]] = []
    known: list[set[int]] = []
    for one in asked.opinions:
        if one.labeler:
            told = "SELECT item_id, row, findings FROM module_run_items WHERE run_id = :of AND done AND item_id IN"
            answers = db.execute(text(f"{told} ({marks})"), {"of": one.id, **where})
            said.append({i: _by_labeler(row, findings, one.names, ids) for i, row, findings in answers})
            known.append({ids[n] for n in one.names if n in ids})
        else:
            told = f"SELECT item_id, labels, scores FROM item_predictions WHERE op_id = :of AND item_id IN ({marks})"
            answers = db.execute(text(told), {"of": one.id, **where})
            said.append({i: (_loads(labels, []), _loads(scores, [])) for i, labels, scores in answers})
            known.append(checks._known(db, db.get(ModelJob, one.id)))
    sizes = {i: (w, h) for i, w, h in db.execute(text(f"SELECT id, width, height FROM items WHERE id IN ({marks})"), where)}
    marks, where = _marks("r", sorted({r for _, r in rows}))
    read = db.execute(text(f"SELECT id, boxes, hidden FROM label_revisions WHERE id IN ({marks})"), where)
    truths = {i: (_loads(boxes, []), _loads(hidden, [])) for i, boxes, hidden in read}
    looked, kept = [], []
    for item_id, revision_id in dict.fromkeys(rows):
        if revision_id not in truths or item_id not in sizes:
            continue
        truth, hidden = truths[revision_id]
        drawn = [
            Drawn(*by[item_id], kinds=one.kinds, known=can) if item_id in by else None
            for one, by, can in zip(asked.opinions, said, known, strict=True)
        ]
        here = {"look": asked.look, "item_id": item_id, "revision_id": revision_id}
        found = judge(truth, drawn, asked.rule["fit_conf"], asked.rule["fit_same"], hidden, sizes[item_id])
        kept += [{**here, "class_id": int(truth[f.label][0]), **f.__dict__} for f in found]
        looked.append({**here, "seen": sum(1 << n for n, one in enumerate(drawn) if one is not None)})
    write_lock(db)
    if db.scalar(select(BoxFitLook.id).where(BoxFitLook.id == asked.look)) is None:
        raise ServiceError(409, "비교하던 평가나 오토라벨이 지워졌습니다.")
    unique = ["look", "item_id", "revision_id"]
    insert_new(db, BoxFitImage, looked, unique)
    insert_new(db, BoxFit, kept, [*unique, "label"])


def _work(db: Session, asked: Asked, state: dict[str, Any]) -> None:
    query = text(f"SELECT ri.item_id, ri.revision_id {_TODO} AND ri.item_id > :last ORDER BY ri.item_id LIMIT :chunk")
    last = 0
    while rows := db.execute(query, {**_todo(asked), "last": last, "chunk": CHUNK}).all():
        _look(db, asked, [(i, r) for i, r in rows])
        db.commit()
        last = rows[-1][0]
        state["done"] += len(rows)
        time.sleep(0.01)  # whoever waits for the database gets it


def ready(db: Session, asked: Asked, wait: bool = False) -> dict[str, int] | None:
    """Everything of the version is looked at as it is labelled now: None. Many images still to look at: how far that is
    (``done`` of ``total``), going on in the background; ``wait``: only then come back. Commits."""
    key = (asked.release.id, asked.look)
    while True:
        total = db.scalar(text(f"SELECT COUNT(*) {_TODO}"), _todo(asked)) or 0
        with _LOCK:
            going = _GOING.get(key)
            if going is None:
                if not total:
                    return None
                state = _GOING[key] = {"done": 0, "total": total, "over": threading.Event()}
                break
        if not wait:
            return {"done": going["done"], "total": going["total"]}
        db.commit()  # (nothing is held while waiting, and what is kept meanwhile is seen after)
        going["over"].wait()

    def end() -> None:
        with _LOCK:
            _GOING.pop(key, None)
        state["over"].set()

    if wait or total <= AT_ONCE:
        try:
            _work(db, asked, state)
        finally:
            end()
        return None
    release_id, op_id, rule = asked.release.id, asked.op.id, dict(asked.rule)
    rule["others"] = ",".join(o.id for o in asked.opinions[1:]) or "none"

    def behind(bind: Any) -> None:
        try:
            with Session(bind, expire_on_commit=False) as own:
                _work(own, ask(own, own.get(Release, release_id), op_id, rule), state)
        except Exception:
            log.exception("검수: 모델 박스가 더 맞는 라벨을 찾다가 멈췄습니다")
        finally:
            end()

    threading.Thread(target=behind, args=(db.get_bind(),), name="qa-fit", daemon=True).start()
    return {"done": 0, "total": total}


# ---- counting and listing -----------------------------------------------------------------------------------------


def _within(
    asked: Asked, classes: Iterable[int] = (), levels: Iterable[int] | None = None, off: float | None = None
) -> list[Any]:
    """SQL: a label counts as asked for, those set apart among them. One the other check counts already (박스가 어긋난 라벨:
    under ``box_iou`` of the basis) does not."""
    out = [
        BoxFit.look == asked.look,
        BoxFit.off > (asked.rule["fit_off"] if off is None else off),
        BoxFit.own >= asked.rule["box_iou"],
        BoxFit.level.in_(list(asked.levels if levels is None else levels)),
    ]
    if picked := list(classes):
        out.append(BoxFit.class_id.in_(picked))
    return out


def _in(release_id: str) -> tuple[Any, Any]:
    """(the version's images, as they are labelled there)."""
    ri = aliased(ReleaseItem)
    return ri, and_(ri.release_id == release_id, ri.item_id == BoxFit.item_id, ri.revision_id == BoxFit.revision_id)


def found_in(asked: Asked, classes: Iterable[int] = ()) -> Any:
    """SQL: the images found (``item_id``), each with ``rank``: the surest level first, the furthest off within it."""
    ri, here = _in(asked.release.id)
    rank = func.max(BoxFit.level * 10 + case((BoxFit.off < 9, BoxFit.off), else_=9)).label("rank")
    query = select(BoxFit.item_id, rank).join(ri, here).where(*_within(asked, classes))
    if not asked.rule.get("fit_apart"):
        query = query.where(BoxFit.apart == 0)
    return query.group_by(BoxFit.item_id).subquery()


def counts(db: Session, asked: Asked) -> dict[str, Any]:
    """Images and labels as asked for (what someone judged right left out), at every level, at other thresholds, and what
    is set apart by why."""
    limit, every = asked.rule["fit_off"], bool(asked.rule.get("fit_apart"))
    ri, here = _in(asked.release.id)
    judged = exists().where(
        QaDismissal.item_id == BoxFit.item_id, QaDismissal.check == CHECK, QaDismissal.revision_id == BoxFit.revision_id
    )
    shown = BoxFit.level.in_(list(asked.levels))
    plain = true() if every else BoxFit.apart == 0
    most = lambda cond: func.max(case((cond, BoxFit.off), else_=0))  # noqa: E731
    some = lambda cond: func.sum(case((and_(cond, BoxFit.off > limit), 1), else_=0))  # noqa: E731
    each = (
        select(
            most(and_(shown, plain)).label("off"), some(and_(shown, plain)).label("n"),
            some(and_(shown, BoxFit.apart != 0)).label("apart"),
            *[some(and_(BoxFit.level == level, plain)).label(f"level{level}") for level in LEVEL_NAMES],
            *[some(and_(shown, BoxFit.apart.op("&")(bit) != 0)).label(f"why{bit}") for bit in APART],
            func.max(case((judged, 1), else_=0)).label("judged"),
        )
        .join(ri, here)
        .where(*_within(asked, levels=LEVEL_NAMES, off=min(KEPT_FROM, limit) - 1e-6))
        .group_by(BoxFit.item_id)
        .subquery()
    )  # fmt: skip
    c, left = each.c, each.c.judged == 0
    add = lambda cond, value=1: func.coalesce(func.sum(case((cond, value), else_=0)), 0)  # noqa: E731
    row = [
        int(v or 0)
        for v in db.execute(
            select(
                add(and_(left, c.off > limit)), add(left, c.n), add(and_(c.judged == 1, c.off > limit)),
                add(and_(left, c.apart > 0)), add(left, c.apart),
                *[v for n in LEVEL_NAMES for v in (add(and_(left, c[f"level{n}"] > 0)), add(left, c[f"level{n}"]))],
                *[add(left, c[f"why{bit}"]) for bit in APART],
                *[add(and_(left, c.off > step)) for step in OFF_LEVELS],
            )
        ).one()
    ]  # fmt: skip
    by_level, whys, steps = row[5:11], row[11 : 11 + len(APART)], row[11 + len(APART) :]
    return {
        "images": row[0],
        "labels": row[1],
        "let_be": row[2],
        "apart": {"images": row[3], "labels": row[4], **dict(zip(APART.values(), whys, strict=True))},
        "sure": [
            {"level": n, "name": LEVEL_NAMES[n], "images": by_level[2 * k], "labels": by_level[2 * k + 1]}
            for k, n in enumerate(LEVEL_NAMES)
        ],
        "levels": [[step, n] for step, n in zip(OFF_LEVELS, steps, strict=True)],
    }


def kept(db: Session, release: Release, op_id: str) -> int | None:
    """The images found as the check opens, when all but a few (just fixed) were looked at already: the boards of all
    datasets wait for nothing."""
    if not offered(db, release):
        return None

    def work() -> int | None:
        asked = ask(db, release, op_id)
        left = db.scalar(text(f"SELECT COUNT(*) FROM (SELECT 1 {_TODO} LIMIT {FEW + 1})"), _todo(asked)) or 0
        if left > FEW or ready(db, asked):
            return None
        return counts(db, asked)["images"]

    stamp = (checks.labels_stamp(db, release), _opinions_stamp(db, release))
    return memo.kept(("fit", release.id, op_id), stamp, work)


def _opinions_stamp(db: Session, release: Release) -> tuple[Any, ...]:
    """What the opinions there are on a version's images change with (``memo``): which there are, and of those that can
    still grow (no job that ended made them) how many images each has."""
    runs = db.execute(select(ModuleRun.id, ModuleRun.job_id).where(ModuleRun.dataset_id == release.dataset_id)).all()
    found = [(op.id, op.job_id, ItemPrediction.op_id) for op in checks.prediction_runs(db, release)]
    found += [(run, job, ModuleRunItem.run_id) for run, job in runs]
    jobs = [job for _, job, _ in found if job]
    done = select(Job.id, Job.finished_at).where(Job.id.in_(jobs), Job.finished_at.is_not(None))
    ended = {i: at for i, at in db.execute(done)}
    says = ModuleDescription  # the models of a labeler
    told = db.execute(select(says.module, says.node_id, says.blob, says.job_id).order_by(says.module, says.node_id)).all()
    count = lambda column, i: db.scalar(select(func.count()).where(column == i))  # noqa: E731
    return (*map(tuple, told), *((i, ended.get(job) or count(column, i)) for i, job, column in found))


def _told(one: Opinion) -> dict[str, Any]:
    return {
        "id": one.id,
        "source": one.source,
        "name": one.name,
        "kinds": sorted(one.kinds),
        "created_at": iso(one.created_at),
        "images": one.images,
        "share": round(one.share, 4),
    }


def summary(db: Session, release: Release, op_id: str, rule: dict[str, Any] | None = None) -> dict[str, Any]:
    """The check's card: whose opinions, the counts (None while many images are first looked at: ``judging`` says how far
    that is), the thresholds, and the other opinions there are."""
    asked = ask(db, release, op_id, rule)
    judging = ready(db, asked)
    empty = dict.fromkeys(("images", "labels", "let_be", "apart", "sure", "levels"))
    return {
        "op": asked.op.id,
        "opinions": [_told(o) for o in asked.opinions],
        "choices": [_told(o) for o in asked.choices],
        "chosen": bool(asked.rule.get("others")),  # by someone, not by itself
        "judging": judging,
        **(empty if judging else counts(db, asked)),
        "rule": {**{k: asked.rule[k] for k in checks.FIT_RULE}, "fit_levels": "".join(str(n) for n in asked.levels)},
        "defaults": {k: checks.FIT_RULE[k] for k in ("fit_conf", "fit_same", "fit_off")},
    }


def found_of(
    db: Session, asked: Asked, members: dict[int, int] | None, item_ids: list[int], classes: Iterable[int] = ()
) -> dict[int, list[BoxFit]]:
    """What is found on these images, the surest first: as the version labels them, or in these revisions (``members``)."""
    out: dict[int, list[BoxFit]] = {}
    for start in range(0, len(item_ids), checks.CHUNK):
        some = item_ids[start : start + checks.CHUNK]
        query = select(BoxFit).where(*_within(asked, classes), BoxFit.item_id.in_(some))
        if members is None:
            query = query.join(*_in(asked.release.id))
        if not asked.rule.get("fit_apart"):
            query = query.where(BoxFit.apart == 0)
        for row in db.scalars(query.order_by(BoxFit.level.desc(), BoxFit.off.desc(), BoxFit.label)):
            if members is None or members[row.item_id] == row.revision_id:
                out.setdefault(row.item_id, []).append(row)
    return out


def reasons(apart: int) -> list[str]:
    return [name for bit, name in APART.items() if apart & bit]


def flagged(db: Session, asked: Asked, item_ids: list[int], classes: Iterable[int] = ()) -> dict[int, dict[str, Any]]:
    """For a page of images, as ``checks.flagged`` tells labels whose box is off: each label (``boxes``) with the box the
    opinions draw alike (``predicted``), and by it ``level``, ``off`` (how far the worst side is off), ``who`` (which
    opinions, by their place in ``opinions``) and why it is set ``apart``, if it is."""
    found = found_of(db, asked, None, item_ids, classes)
    out = {}
    for item_id, rows in found.items():
        more = f" 외 {len(rows) - 1}" if len(rows) > 1 else ""
        out[item_id] = {
            "boxes": [r.label for r in rows],
            "predicted": [[r.class_id, *r.box] for r in rows],
            "scores": [r.score for r in rows],
            "ious": [r.own for r in rows],
            "inside": [0] * len(rows),
            "covers": [bool(r.apart & NEIGHBOUR) for r in rows],
            "level": [r.level for r in rows],
            "off": [r.off for r in rows],
            "who": [[n for n in range(len(asked.opinions)) if r.who >> n & 1] for r in rows],
            "apart": [reasons(r.apart) for r in rows],
            "names": [o.name for o in asked.opinions],
            "note": f"{LEVEL_NAMES[rows[0].level]} · {rows[0].off:.0%} 어긋남" + more,
        }
    return out


def swaps(db: Session, asked: Asked, members: dict[int, int], classes: Iterable[int] = ()) -> dict[int, list[BoxFit]]:
    """Of images as they are labelled in these revisions (image → revision): the labels that count, each with the box to
    take (``tidy``). Looked at first where nobody has. Writes."""
    held: set[tuple[int, int]] = set()
    items = list(members)
    for start in range(0, len(items), checks.CHUNK):
        some = items[start : start + checks.CHUNK]
        seen = select(BoxFitImage.item_id, BoxFitImage.revision_id)
        held |= {(i, r) for i, r in db.execute(seen.where(BoxFitImage.look == asked.look, BoxFitImage.item_id.in_(some)))}
    fresh = [m for m in members.items() if m not in held]
    for start in range(0, len(fresh), CHUNK):
        _look(db, asked, fresh[start : start + CHUNK])
    return found_of(db, asked, members, items, classes)


def doubt(row: BoxFit, asked: Asked) -> float:
    """How doubtful taking the reference is, for the ones to look at first: fewer kinds agree, they agree less, the box
    changes more, the least sure of them is less sure."""
    return round((SURE - row.level) * 4 + row.spread / asked.rule["fit_same"] + min(1.0, row.off / 0.3) + 1 - row.score, 4)


# ---- upkeep -------------------------------------------------------------------------------------------------------


def _drop(db: Session, looks: list[int]) -> None:
    for table, column in ((BoxFit, BoxFit.look), (BoxFitImage, BoxFitImage.look), (BoxFitLook, BoxFitLook.id)):
        db.execute(delete(table).where(column.in_(looks)))


def forget(db: Session, ids: Any) -> None:
    """What was found with these evaluations or runs (ids, or a select of them) is of no use any more."""
    checks.forget(db, ids)
    looks = db.scalars(select(BoxFitLook)).all()
    if not looks:
        return
    gone = set(ids if isinstance(ids, list | tuple | set) else db.scalars(ids))
    if old := [look.id for look in looks if gone & set(look.opinions or [])]:
        _drop(db, old)


def start(db: Session) -> None:
    """At the Hub's start: what an older way of looking kept, and what is of evaluations or runs that are gone."""
    there = set(db.scalars(select(ModelJob.id))) | set(db.scalars(select(ModuleRun.id)))
    looks = db.scalars(select(BoxFitLook)).all()
    old = [k.id for k in looks if not k.key.startswith(f"{VERSION}:") or set(k.opinions or []) - there]
    if old:
        _drop(db, old)


def fill_runs(db: Session) -> bool:
    """The newest version of a dataset looked at ahead by its newest evaluation (the Hub's background loop, one dataset at
    a time), so 검수 opens with the counts there. Returns whether there was something to do."""
    evaluated = select(ModelJob.release_id).where(ModelJob.kind == "eval", ModelJob.release_id.is_not(None))
    datasets = select(Release.dataset_id).where(Release.id.in_(evaluated), Release.deleted_at.is_(None)).distinct()
    for dataset_id in db.scalars(datasets).all():
        newest = select(Release).where(
            Release.dataset_id == dataset_id, Release.status == "ready", Release.deleted_at.is_(None)
        )
        release = db.scalars(newest.order_by(Release.created_at.desc()).limit(1)).first()
        if release is None or not offered(db, release):
            continue
        ri = aliased(ReleaseItem)
        for op in checks._offered(db, release):
            mine = select(ItemPrediction.item_id).join(ri, ri.item_id == ItemPrediction.item_id)
            if db.scalar(mine.where(ri.release_id == release.id, ItemPrediction.op_id == op.id).limit(1)) is None:
                continue
            asked = ask(db, release, op.id)
            if db.scalar(text(f"SELECT 1 {_TODO} LIMIT 1"), _todo(asked)):
                ready(db, asked, wait=True)
                return True
            break  # the newest evaluation of its images is what 검수 opens with
    return False
