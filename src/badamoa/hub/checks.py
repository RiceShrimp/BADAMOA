"""Finding labels that are likely wrong, from what models predicted when they were evaluated.

An evaluation records, for every image it measured, the model's predictions and how they compared with
the labels: found, missed (labels the model did not find) and extra (predictions no label backs). Many
mistakes on one image often mean its labels are wrong, so the dataset screen can list the images by them
and the item view can show the predictions over the labels and take one as a label.

Images are matched by their sha256: the evaluation exports them under that name. Predictions keep the
evaluated release's label space; an evaluation is offered on the versions of the same dataset that share it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from sqlalchemy import and_, case, delete, func, insert, not_, or_, select, update
from sqlalchemy.orm import Session, aliased

from badamoa.core import tasks as task_names

from . import memo
from .catalog_models import (
    CheckCurve,
    Dataset,
    Item,
    ItemPrediction,
    ItemRecheck,
    LabelRevision,
    QaDismissal,
    Release,
    ReleaseItem,
)
from .db import insert_new, iso, write_lock
from .models import HubSetting, Job
from .services import ServiceError
from .train_models import ModelJob, ModelVersion

log = logging.getLogger("badamoa.hub")

CHUNK = 2000


def ingest(db: Session, op: ModelJob, raw: bytes) -> int:
    """Store an evaluation's per-image predictions (``bm.log_predictions``). Returns how many images matched."""
    release = db.get(Release, op.release_id) if op.release_id else None
    if release is None:
        return 0
    try:
        images = json.loads(raw.decode("utf-8")).get("images") or []
    except (ValueError, UnicodeDecodeError, AttributeError):
        raise ServiceError(400, "예측 파일을 읽을 수 없습니다.") from None
    dataset = db.get(Dataset, release.dataset_id)
    job = db.get(Job, op.job_id) if op.job_id else None
    # The model numbers its classes 0..n-1; the release's label space may number them otherwise.
    class_ids = list((job.params or {}).get("class_ids") or []) if job else []

    def label_space_id(n: int) -> int | None:
        if not class_ids:
            return n
        return class_ids[n] if 0 <= n < len(class_ids) else None

    by_sha: dict[str, dict[str, Any]] = {}
    for entry in images:
        if isinstance(entry, dict) and isinstance(entry.get("image"), str):
            by_sha[entry["image"].lower()] = entry
    # Each upload replaces the predictions of the images it names: an evaluation of several splits uploads once per
    # split, and its images add up to one basis.
    shas = list(by_sha)
    matched = replaced = 0
    known = set(class_ids)
    curve = _curve_of(db, op.id)
    for start in range(0, len(shas), CHUNK):
        chunk = shas[start : start + CHUNK]
        items = db.execute(
            select(Item.id, Item.sha256, Item.width, Item.height).where(
                Item.project_id == dataset.project_id, Item.sha256.in_(chunk)
            )
        ).all()
        ids = [i for i, *_ in items]
        truths = _truths(db, release.id, ids)
        covers = _hidden(db, release.id, ids)
        replaced += db.execute(
            delete(ItemPrediction).where(ItemPrediction.op_id == op.id, ItemPrediction.item_id.in_(ids))
        ).rowcount
        rows = []
        for item_id, sha, width, height in items:
            entry = by_sha[sha]
            labels, scores = [], []
            for label, score in zip(entry.get("labels") or [], entry.get("scores") or [], strict=False):
                try:
                    cls = label_space_id(int(label[0]))
                    values = [float(v) for v in label[1:]]
                except (TypeError, ValueError, IndexError):
                    continue
                if cls is None:
                    continue
                labels.append([cls, *values])
                scores.append(round(float(score), 4))
            # counted here (FiftyOne's way, ``_pairing``), not as the template counted them
            paired = _pairing(labels, scores, truths.get(item_id, []), known, covers.get(item_id), (width, height))
            _tally(curve, paired)
            rows.append({"op_id": op.id, "item_id": item_id, **_stored(paired), "labels": labels, "scores": scores})
        if rows:
            db.execute(insert(ItemPrediction), rows)
            matched += len(rows)
    _SAME.clear()  # images more to hold against the labels of other versions (a split at a time)
    if replaced:  # images it had counted before: the curve again from all of them
        from . import fit  # noqa: PLC0415  (it reads this)

        fit.forget(db, [op.id])
        recount(db, op)
    else:
        _keep_curve(db, op.id, curve)
    return matched


def _offered(db: Session, release: Release, kinds: tuple[str, ...] = ("eval",)) -> list[ModelJob]:
    """Evaluations on this release or another version of its dataset with the same classes, newest first,
    by a model of the dataset's task: a Seg model's view of a Det dataset is no check of its labels.
    ``kinds``: also 오토라벨 runs (``prediction_runs``)."""
    siblings = select(Release.id).where(
        Release.dataset_id == release.dataset_id, Release.label_space_id == release.label_space_id
    )
    has_rows = select(ItemPrediction.op_id).where(ItemPrediction.op_id == ModelJob.id).exists()
    ops = db.scalars(
        select(ModelJob)
        .where(ModelJob.kind.in_(kinds), ModelJob.release_id.in_(siblings), has_rows)
        .order_by(ModelJob.created_at.desc())
    ).all()
    dataset = db.get(Dataset, release.dataset_id)
    task = (dataset.task if dataset else "") or "detect"
    models = {m.id: m for m in db.scalars(select(ModelVersion).where(ModelVersion.id.in_({op.model_id for op in ops})))}
    return [op for op in ops if op.model_id not in models or task_names.same(models[op.model_id].task or "detect", task)]


# What an evaluation finds (``judge``), judged like a rule check's finding
MISTAKES = ("extra", "missed", "reclass", "shifted")
FOUND = (*MISTAKES, "fit")  # ... and what several models together find (``fit``), kept apart from an evaluation's counts


def _iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ---- counting a model's view of the labels: FiftyOne's way (compute_mistakenness) ----------------------------

RULE_KEY = "qa.model"  # what the stored counts were made with (``recount_if_needed``)
# 1: FiftyOne's (0.89.0); 2: with the values that count at any threshold; 3: no size cut for a label the model
# did not find (0.95.0); 4: how near the nearest prediction came to each such label, any IoU (0.100.1); 5: IoU 0.01
# by default (0.103.0); 6: labels whose box is off (``shifted``) and how often the model is right (0.126.0). A new one
# counts again
RULE_VERSION = 6
# FiftyOne's 0.95; every label no prediction touches, however small (FiftyOne has no size cut either). ``min_area``
# is still taken from an older screen's query
# ``conf``: how sure the model must be of an object no label has (extra); ``reclass_conf``: of another class on a
# label (reclass), set apart on 검수 since 0.100.1
# ``missed_iou``: a label paired with no prediction counts as not found when none overlaps it by this much (0.01:
# the model put nothing near it; 0.95 would take about every unpaired label, as FiftyOne flags them)
# ``box_iou``: a label and a prediction of one object that overlap less than this (``_eased_iou``): the box is off;
# ``box_inside``: 0 leaves out the pairs where one box lies nearly inside the other (often the whole object against
# its visible part: another way to draw, not a mistake); ``box_conf``: how sure the model must be of its box;
# ``class_iou``: how much a label and a prediction of another class must overlap to be of one object.
# All of them count from the value on (at least), and are asked for by the hundredth
DEFAULT_RULE = {
    "conf": 0.95,
    "reclass_conf": 0.95,
    "missed_iou": 0.01,
    "min_area": 0.0,
    "box_iou": 0.7,
    "box_inside": 1.0,
    "box_conf": 0.5,
    "class_iou": 0.95,
}
# 모델 박스가 더 맞는 라벨 (``fit``). ``fit_conf``: how sure one model must be when no other kind of model says the same;
# ``fit_same`` · ``fit_off``: how far a side may be from the middle one, as a share of the object's width or height, for
# opinions to agree and before a label is off; ``fit_levels``: the levels listed, e.g. "32" ("": by itself);
# ``fit_apart``: also what is set apart; ``others``: whose opinions beside the basis's ("": chosen by itself)
FIT_RULE = {
    "fit_conf": 0.9, "fit_same": 0.05, "fit_off": 0.06, "fit_levels": "", "fit_apart": False, "others": "",
}  # fmt: skip
MATCH_IOU = 0.5  # a prediction and a label are one object (FiftyOne's _DETECTION_IOU)
# Boxes that overlap less than that may still be one object, drawn off. Measured on labelled scenes of parked cars:
# boxes of cars side by side overlap up to about 0.4 of each other, so under it a prediction may as well be of the
# neighbour; one nearly inside the other is told from a neighbour much lower
SAME_IOU = 0.4
INSIDE_SHARE = 0.9  # so much of the smaller box in the other: one lies in the other
INSIDE_IOU = 0.2
TAKEN_IN = 0.5
BOX_CONF = 0.5  # under this the model's own boxes are loose: they say nothing of a label's box
# The surer the model is of its box, the likelier it is the label that is off. Of 5,500 such pairs held against a third
# model, the label was the wrong one in 15% at 0.5 to 0.6, 28% at 0.7 to 0.8, 49% at 0.8 to 0.9; how little the two
# overlap told nothing more (under IoU 0.7). So the surest come first, and it can be asked for: these steps
BOX_CONFS = (0.5, 0.6, 0.7, 0.8, 0.9)
# Another class on a label: the two must be one object, or a neighbour standing close is taken for it. Of 13,870 boxes a
# model was sure of and their labels, 98% overlap by 0.7, 90% by 0.8, 56% by 0.9, 22% by 0.95 (the default: few, and sure)
CLASS_IOUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
EASE_PX = 2.0  # each edge may be this many pixels off (a hand's or a model's wobble) ...
EASE_SHARE = 1 / 640  # ... or this much of the image's long side, when that is more
BOX_IOU_LEVELS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BOX_IOU_MAX = 0.95
MISSED_IOU_LEVELS = (0.01, 0.1, 0.3, 0.5, 0.7, 0.95)  # 물체가 없거나 아닐 수 있는 라벨: the counts beside the one chosen
# What 검수 shows the counts at besides the one chosen: how they change with the threshold
CONF_LEVELS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


def rule(
    conf: float | None = None,
    min_area: float | None = None,
    reclass_conf: float | None = None,
    missed_iou: float | None = None,
    box_iou: float | None = None,
    box_inside: bool | None = None,
    fit_conf: float | None = None,
    fit_same: float | None = None,
    fit_off: float | None = None,
    fit_levels: str = "",
    fit_apart: bool = False,
    others: str = "",
    box_conf: float | None = None,
    class_iou: float | None = None,
) -> dict[str, Any]:
    """How sure the model must be of an object no label has (``conf``) and of another class on a label
    (``reclass_conf``), and how big a label must be (``min_area``, a share of the image): FiftyOne's by default; a
    screen may ask for others (predictions are kept from 0.25 up)."""

    def sure(value: float | None, default: float) -> float:
        return default if value is None else round(min(0.99, max(0.25, float(value))), 2)

    def within(value: float | None, least: float, most: float, key: str) -> float:
        return DEFAULT_RULE[key] if value is None else round(min(most, max(least, float(value))), 2)

    picked = {
        "conf": sure(conf, DEFAULT_RULE["conf"]),
        "reclass_conf": sure(reclass_conf, DEFAULT_RULE["reclass_conf"]),
        "missed_iou": within(missed_iou, 0.01, 0.99, "missed_iou"),
        "min_area": DEFAULT_RULE["min_area"] if min_area is None else min(0.1, max(0.0, float(min_area))),
        "box_iou": within(box_iou, 0.1, BOX_IOU_MAX, "box_iou"),
        "box_inside": 0.0 if box_inside is False else 1.0,
        "box_conf": within(box_conf, BOX_CONF, 0.99, "box_conf"),
        "class_iou": within(class_iou, MATCH_IOU, 0.99, "class_iou"),
        "fit_conf": FIT_RULE["fit_conf"] if fit_conf is None else min(0.99, max(0.5, float(fit_conf))),
        "fit_same": FIT_RULE["fit_same"] if fit_same is None else min(0.1, max(0.01, float(fit_same))),
        "fit_off": FIT_RULE["fit_off"] if fit_off is None else min(0.3, max(0.04, float(fit_off))),
        "fit_levels": "".join(n for n in "321" if n in str(fit_levels or "")),
        "fit_apart": bool(fit_apart),
        "others": str(others or ""),
    }
    return picked


HIDDEN_SHARE = 0.5  # a prediction at least this much inside a place to hide is not judged


def _in_hidden(box: list[float], hidden: list[list[float]]) -> bool:
    """A prediction where the labels say something is that nobody could tell: no mistake of the labels."""
    if len(box) < 5:
        return False
    x1, y1, x2, y2 = box[1] - box[3] / 2, box[2] - box[4] / 2, box[1] + box[3] / 2, box[2] + box[4] / 2
    area = max(box[3] * box[4], 1e-12)
    for _, cx, cy, w, h in (place[:5] for place in hidden):
        across = max(0.0, min(x2, cx + w / 2) - max(x1, cx - w / 2))
        if across * max(0.0, min(y2, cy + h / 2) - max(y1, cy - h / 2)) >= HIDDEN_SHARE * area:
            return True
    return False


def _ease(size: tuple[int, int] | None) -> tuple[float, float]:
    """How far an edge may be off without a word, as shares of the image's width and height."""
    w, h = size or (0, 0)
    if not w or not h:
        return EASE_SHARE, EASE_SHARE
    px = max(EASE_PX, max(w, h) * EASE_SHARE)
    return px / w, px / h


def _eased_iou(a: list[float], b: list[float], ease: tuple[float, float]) -> float:
    """IoU with each edge's first pixels of difference forgiven. Plain IoU asks far more of a small object than of a
    big one: two pixels off is 0.6 on a 16-pixel box and nothing on a large one."""
    edges = []
    for at, size, slack in ((0, 2, ease[0]), (1, 3, ease[1])):
        for side in (-0.5, 0.5):
            there = b[at] + side * b[size]
            off = a[at] + side * a[size] - there
            edges.append(there + max(0.0, abs(off) - slack) * (1 if off > 0 else -1))
    x0, x1, y0, y1 = edges
    return _iou([(x0 + x1) / 2, (y0 + y1) / 2, max(0.0, x1 - x0), max(0.0, y1 - y0)], b)


def _inside(a: list[float], b: list[float]) -> int:
    """1: the prediction ``a`` lies nearly inside the label ``b`` (the model drew only what can be seen, say);
    2: the label inside the prediction; 0: neither."""
    across = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    down = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    if across <= 0 or down <= 0:
        return 0
    mine, theirs = a[2] * a[3], b[2] * b[3]
    if across * down < INSIDE_SHARE * min(mine, theirs):
        return 0
    return 1 if mine <= theirs else 2


def _takes_in(a: list[float], j: int, truth: list[list[float]]) -> bool:
    """The prediction ``a`` of label ``j`` takes in another labelled object as well: at least half more of it than the
    label itself has over it. Two objects side by side that the model saw as one: its box is no better than the
    label's."""

    def share(box: list[float], other: list[float]) -> float:
        across = min(box[0] + box[2] / 2, other[0] + other[2] / 2) - max(box[0] - box[2] / 2, other[0] - other[2] / 2)
        down = min(box[1] + box[3] / 2, other[1] + other[3] / 2) - max(box[1] - box[3] / 2, other[1] - other[3] / 2)
        return max(0.0, across) * max(0.0, down) / max(other[2] * other[3], 1e-12)

    own = truth[j][1:5]
    others = (t[1:5] for k, t in enumerate(truth) if k != j and len(t) >= 5)
    return any(share(a, other) - share(own, other) >= TAKEN_IN for other in others)


def _same_objects(
    predicted: list[list[float]],
    truth: list[list[float]],
    loose: list[int],
    left: list[int],
    ease: tuple[float, float],
) -> list[tuple[int, int]]:
    """Predictions and labels paired with none (IoU under 0.5) that are one object all the same, its box drawn off:
    of one class, overlapping enough (``SAME_IOU``, or one inside the other) and each other's nearest — a prediction
    nearer another label, or a label nearer another prediction, is of the neighbour."""
    near = []
    for i in loose:
        for j in left:
            if int(predicted[i][0]) != int(truth[j][0]):
                continue
            a, b = predicted[i][1:5], truth[j][1:5]
            raw = _iou(a, b)
            if raw <= 0:
                continue
            eased = _eased_iou(a, b, ease)
            if eased >= SAME_IOU or (eased >= INSIDE_IOU and _inside(a, b)):
                near.append((raw, i, j))
    out, gone_i, gone_j = [], set(), set()
    for raw, i, j in sorted(near, reverse=True):
        if i in gone_i or j in gone_j:
            continue
        a, b = predicted[i][1:5], truth[j][1:5]
        if any(k != j and len(t) >= 5 and _iou(a, t[1:5]) > raw for k, t in enumerate(truth)):
            continue
        if any(k != i and _iou(p[1:5], b) > raw for k, p in enumerate(predicted)):
            continue
        if any(k != j and len(t) >= 5 and _inside(a, t[1:5]) == 2 for k, t in enumerate(truth)):
            continue  # one prediction around several labelled objects: it says nothing of this one's box
        out.append((i, j))
        gone_i.add(i)
        gone_j.add(j)
    return out


def _pairing(
    predicted: list[list[float]],
    scores: list[float],
    truth: list[list[float]],
    known: set[int] | None = None,
    hidden: list[list[float]] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, list[Any]]:
    """An image's predictions against its labels before any threshold, FiftyOne's way: each prediction is paired
    with the label its box overlaps most (IoU 0.5, whatever the classes, the surest prediction first).
    ``found``: labels paired with their class; ``extra``: (prediction, score) paired with none; ``reclass``:
    (label, score, how far their boxes overlap) paired with another class; ``missed``: (label, its share of the image)
    no prediction even touches (IoU under 0.1). ``known``: the classes the model learned, a label of another is not its
    to judge.
    ``hidden``: the image's places to hide; a prediction there that no label backs is not counted.
    ``shifted``: (label, prediction, how far they overlap, which lies in the other, how sure the model is) of one
    object whose boxes differ, the model sure enough of it (``BOX_CONF``): pairs, and what was left over on both sides
    but is one object (``_same_objects``) — that is then neither ``extra`` nor ``missed``. ``size``: the image's, in pixels.
    ``joined``: (prediction, label) of the latter; ``pairs``: of every pair, whatever its classes and however near the
    boxes. ``scored``: (score, right) of every prediction judged, for how often
    the model is right (``precision``): one whose box is that far from the label's is not; ``labels``: the
    labels it could find.
    Classification (no box): the class it gives against the image's own."""
    out: dict[str, list[Any]] = {"found": [], "extra": [], "reclass": [], "missed": [], "shifted": [], "scored": []}
    out["joined"], out["pairs"] = [], []
    mine = [j for j, b in enumerate(truth) if b and (not known or int(b[0]) in known)]
    out["labels"] = mine
    score = [scores[i] if i < len(scores) else 0.0 for i in range(len(predicted))]
    if any(len(b) < 5 for b in [*predicted, *(truth[j] for j in mine)]):
        if predicted and mine:
            top = max(range(len(predicted)), key=lambda i: score[i])
            held = [j for j in mine if int(truth[j][0]) == int(predicted[top][0])]
            if held:
                out["found"] = held[:1]
            else:
                out["reclass"] = [(mine[0], score[top], 1.0)]
            out["scored"] = [(score[top], bool(held))]
        return out
    left = list(mine)
    ease = _ease(size)

    def compare(i: int, j: int) -> None:
        """The boxes of one object: kept when they differ, unless it is somewhere nobody could tell."""
        if score[i] < BOX_CONF or (hidden and (_in_hidden(predicted[i], hidden) or _in_hidden(truth[j], hidden))):
            return
        a, b = predicted[i][1:5], truth[j][1:5]
        if (overlap := _eased_iou(a, b, ease)) < BOX_IOU_MAX:
            out["shifted"].append((j, i, round(overlap, 4), _inside(a, b), score[i]))

    for i in sorted(range(len(predicted)), key=lambda i: -score[i]):
        best, at = MATCH_IOU, None
        for j in left:
            if (overlap := _iou(predicted[i][1:5], truth[j][1:5])) >= best:
                best, at = overlap, j
        if at is None:
            if hidden and _in_hidden(predicted[i], hidden):
                continue
            out["extra"].append((i, score[i]))
            continue
        left.remove(at)
        out["pairs"].append((i, at))
        right = int(predicted[i][0]) == int(truth[at][0])
        out["scored"].append((score[i], right))
        if right:
            out["found"].append(at)
            compare(i, at)
        else:
            out["reclass"].append((at, score[i], best))
    if left and out["extra"]:
        out["joined"] = _same_objects(predicted, truth, [i for i, _ in out["extra"]], left, ease)
        for i, j in out["joined"]:
            left.remove(j)
            out["pairs"].append((i, j))
            compare(i, j)
        joined = {i for i, _ in out["joined"]}
        out["extra"] = [(i, s) for i, s in out["extra"] if i not in joined]
    out["scored"] += [(score[i], False) for i, _ in [*out["extra"], *out["joined"]]]
    for j in left:  # labels paired with none: how near the nearest prediction came (IoU, any class)
        box = truth[j]
        near = max((_iou(p[1:5], box[1:5]) for p in predicted if len(p) >= 5), default=0.0)
        out["missed"].append((j, box[3] * box[4], near))
    return out


def judge(
    predicted: list[list[float]],
    scores: list[float],
    truth: list[list[float]],
    counting: dict[str, Any] | None = None,
    known: set[int] | None = None,
    hidden: list[list[float]] | None = None,
    size: tuple[int, int] | None = None,
) -> dict[str, list[Any]]:
    """An image's mistakes as FiftyOne counts them (``_pairing``), at a threshold:
    ``extra``    a prediction paired with no label, the model at least ``conf`` sure of it: a label may be missing;
    ``reclass``  a pair whose classes differ, the model at least ``reclass_conf`` sure of its own and their boxes one
                 object's (they overlap at least ``class_iou``): the label's class may be wrong;
    ``missed``   a label no prediction even touches, big enough to see (``min_area`` of the image): it may be
                 spurious (FiftyOne flags every unpaired label; most are objects too small for the model);
    ``shifted``  a label and a prediction of one object whose boxes overlap less than ``box_iou``, the model at least
                 ``box_conf`` sure of its own, the surest first: the label's box may be off;
    ``found``    pairs of the same class.
    Indices: ``extra`` into the predictions, the rest into the labels (``pairs``: of each shifted label, the
    prediction, their overlap and which box lies in the other)."""
    counting = counting or DEFAULT_RULE
    conf, min_area = counting["conf"], counting["min_area"]
    reclass_conf = counting.get("reclass_conf", conf)
    missed_iou = counting.get("missed_iou", DEFAULT_RULE["missed_iou"])
    class_iou = counting.get("class_iou", DEFAULT_RULE["class_iou"])
    paired = _pairing(predicted, scores, truth, known, hidden, size)
    off = sorted((row for row in paired["shifted"] if _is_off(row, counting)), key=lambda row: (-row[4], row[2]))
    return {
        "found": paired["found"],
        "extra": [i for i, s in paired["extra"] if s >= conf],
        "reclass": [
            j for j, s, over in paired["reclass"] if s >= reclass_conf and _hundredths(over) >= _hundredths(class_iou)
        ],
        "missed": [j for j, area, near in paired["missed"] if area >= min_area and near < missed_iou],
        "shifted": [j for j, *_ in off],
        "pairs": [(i, overlap, inside) for _, i, overlap, inside, _ in off],
    }


def _is_off(row: tuple[int, int, float, int, float], counting: dict[str, Any]) -> bool:
    _, _, overlap, inside, sure = row
    return (
        _hundredths(overlap) < _hundredths(counting.get("box_iou", DEFAULT_RULE["box_iou"]))
        and sure >= counting.get("box_conf", BOX_CONF)
        and (not inside or bool(counting.get("box_inside", 1.0)))
    )


# ---- a value for every setting: a character a hundredth ------------------------------------------------------

FROM, MANY = 50, 50  # 0.50 to 0.99
FEW = 5  # hundredths a character starts from: less is as good as that
NONE_NEAR = "~"  # of an overlap: none that is off (after every character that says one)
NONE_SURE = "!"  # of how sure: not at all (before every other)


def _hundredths(value: float) -> int:
    return int(value * 100 + 1e-6)


def _letter(hundredths: int) -> str:
    """One printable character for 0.05 to 0.96, in order: SQL compares them."""
    return chr(34 + min(96, max(FEW, hundredths)) - FEW)


def _sure_letter(hundredths: int) -> str:
    """The same for how sure a model is, of 0.10 to 1.00."""
    return chr(34 + min(100, max(10, hundredths)) - 10)


def _curves(paired: dict[str, list[Any]]) -> dict[str, str]:
    """What a row keeps so that any setting is one query: for the model at least so sure of its box, the least a label
    overlaps it (apart, those one of which lies in the other); for a prediction of another class that overlaps the label
    at least so much, how sure the model is at most."""
    off = [(_hundredths(sure), _hundredths(over), bool(inside)) for *_, over, inside, sure in paired["shifted"]]
    other = [(_hundredths(over), _hundredths(sure)) for _, sure, over in paired["reclass"]]
    steps = range(FROM, FROM + MANY)
    out = {}
    for name, within in (("box_near_by", False), ("box_inside_by", True)):
        mine = [(sure, over) for sure, over, inside in off if inside == within and sure >= FROM]
        least = [min((over for sure, over in mine if sure >= at), default=None) for at in steps] if mine else []
        out[name] = "".join(NONE_NEAR if n is None else _letter(n) for n in least)
    most = [max((sure for over, sure in other if over >= at), default=None) for at in steps] if other else []
    out["class_by"] = "".join(NONE_SURE if n is None else _sure_letter(n) for n in most)
    return out


def _at(column: str, value: float) -> Any:
    """SQL: the character of a stored curve at this setting ("" when it keeps none)."""
    return func.substr(now(column), _hundredths(value) - FROM + 1, 1)


def _stored(paired: dict[str, list[Any]]) -> dict[str, Any]:
    """What a row keeps: the counts at FiftyOne's settings (sorting, boards) and the values any threshold counts by."""
    conf, min_area = DEFAULT_RULE["conf"], DEFAULT_RULE["min_area"]
    counts = {
        "found": len(paired["found"]),
        "extra": sum(1 for _, s in paired["extra"] if s >= conf),
        "reclass": sum(
            1
            for _, s, over in paired["reclass"]
            if s >= DEFAULT_RULE["reclass_conf"] and _hundredths(over) >= _hundredths(DEFAULT_RULE["class_iou"])
        ),
        "missed": sum(1 for _, area, near in paired["missed"] if area >= min_area and near < DEFAULT_RULE["missed_iou"]),
        "shifted": sum(1 for row in paired["shifted"] if _is_off(row, DEFAULT_RULE)),
    }
    return {
        **counts,
        "wrong": counts["extra"] + counts["missed"] + counts["reclass"] + counts["shifted"],
        "extra_top": max((s for _, s in paired["extra"]), default=0.0),
        "reclass_top": max((s for _, s, _ in paired["reclass"]), default=0.0),
        "missed_area": max(
            (area for _, area, near in paired["missed"] if near < DEFAULT_RULE["missed_iou"]), default=0.0
        ),
        # the least any unpaired label was overlapped (1: none unpaired): under a threshold, the image has one
        "missed_near": min((near for *_, near in paired["missed"]), default=1.0),
        # the least a label's box overlapped the prediction of its object (1: none off), apart those one in the other
        **{
            name: min((over for *_, over, inside, _ in paired["shifted"] if bool(inside) == within), default=1.0)
            for name, within in (("box_near", False), ("box_inside", True))
        },
        **_curves(paired),
    }


# SQL: an evaluation's findings on an image's labels as they are in the version looked at, when those are not the labels
# it was evaluated with. Joined (outer) wherever ``now`` is read, beside ``ItemPrediction`` and ``ReleaseItem``
SINCE = and_(
    ItemRecheck.op_id == ItemPrediction.op_id,
    ItemRecheck.item_id == ItemPrediction.item_id,
    ItemRecheck.revision_id == ReleaseItem.revision_id,
)


def now(name: str) -> Any:
    """SQL: a stored count or value (``Compared``) for the labels of the version looked at (needs ``SINCE``)."""
    return func.coalesce(getattr(ItemRecheck, name), getattr(ItemPrediction, name))


def found_on(release_id: str, op_id: str, condition: Any) -> Any:
    """SQL: the version's images (ids) an evaluation's findings are so on (``over``, ``now``)."""
    return (
        select(ItemPrediction.item_id)
        .join(ReleaseItem, and_(ReleaseItem.release_id == release_id, ReleaseItem.item_id == ItemPrediction.item_id))
        .outerjoin(ItemRecheck, SINCE)
        .where(ItemPrediction.op_id == op_id, condition)
    )


def _off(which: str, counting: dict[str, Any]) -> Any:
    """SQL: a label's box is off at these settings (``box_near``, or ``box_inside``: one lies in the other)."""
    limit, sure = counting.get("box_iou", DEFAULT_RULE["box_iou"]), counting.get("box_conf", BOX_CONF)
    if sure <= BOX_CONF:
        return now(which) < limit - 1e-6
    at = _at(f"{which}_by", sure)
    return and_(func.coalesce(at, "") != "", at < _letter(_hundredths(limit)))


def over(kind: str, counting: dict[str, Any]) -> Any:
    """SQL: an image an evaluation found ``kind`` on, at these thresholds (needs ``SINCE``)."""
    if kind == "extra":
        return now("extra_top") >= counting["conf"]
    if kind == "reclass":
        least, sure = counting.get("class_iou", DEFAULT_RULE["class_iou"]), counting.get("reclass_conf", counting["conf"])
        if least <= MATCH_IOU:
            return now("reclass_top") >= sure
        return _at("class_by", least) >= _sure_letter(_hundredths(sure))
    if kind == "shifted":
        near = _off("box_near", counting)
        return or_(near, _off("box_inside", counting)) if counting.get("box_inside", 1.0) else near
    near = now("missed_near") < counting.get("missed_iou", DEFAULT_RULE["missed_iou"])
    if counting.get("min_area"):  # a size cut an older screen asks for
        return and_(near, now("missed_area") >= counting["min_area"])
    return near


def only_inside(counting: dict[str, Any]) -> Any:
    """SQL: an image whose boxes that are off at this threshold all lie one in the other."""
    return and_(not_(func.coalesce(_off("box_near", counting), False)), _off("box_inside", counting))


def order_of(kind: str, counting: dict[str, Any] | None = None) -> list[Any]:
    """SQL: the surest (or, for labels nothing touches, the biggest) first, as FiftyOne sorts by mistakenness; for boxes
    that are off by how sure the model is of its own, by tenths, and of those alike the farthest off."""
    if kind != "shifted":
        return [now({"extra": "extra_top", "reclass": "reclass_top"}.get(kind, "missed_area")).desc()]
    counting = counting or DEFAULT_RULE
    whole = bool(counting.get("box_inside", 1.0))
    steps, farthest = [], []
    for n, sure in reversed(list(enumerate(BOX_CONFS))):
        found = over(kind, {**counting, "box_conf": max(sure, counting.get("box_conf", BOX_CONF))})
        near, inside = (func.coalesce(func.nullif(_at(f"{w}_by", sure), ""), NONE_NEAR) for w in ("box_near", "box_inside"))
        steps.append((found, n + 1))
        farthest.append((found, case((near < inside, near), else_=inside) if whole else near))
    near, inside = now("box_near"), now("box_inside")  # (until an older evaluation is filled in: by these alone)
    least = case((near < inside, near), else_=inside) if whole else near
    return [case(*steps, else_=0).desc(), case(*farthest, else_=NONE_NEAR), least]


def levels(kind: str) -> tuple[float, ...]:
    return {"missed": MISSED_IOU_LEVELS, "shifted": BOX_IOU_LEVELS}.get(kind, CONF_LEVELS)


def at_level(kind: str, counting: dict[str, Any], value: float) -> dict[str, float]:
    """``counting`` with ``kind``'s own threshold at ``value`` (the counts at each level beside the chosen one)."""
    key = {"extra": "conf", "reclass": "reclass_conf", "missed": "missed_iou", "shifted": "box_iou"}[kind]
    return {**counting, key: value, "min_area": 0.0}


def _truths(db: Session, release_id: str, item_ids: list[int]) -> dict[int, list[list[float]]]:
    """Each image's labels in a version."""
    out: dict[int, list[list[float]]] = {}
    for start in range(0, len(item_ids), CHUNK):
        rows = db.execute(
            select(ReleaseItem.item_id, LabelRevision.boxes)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(ReleaseItem.release_id == release_id, ReleaseItem.item_id.in_(item_ids[start : start + CHUNK]))
        )
        out.update({item_id: boxes or [] for item_id, boxes in rows})
    return out


def _hidden(db: Session, release_id: str, item_ids: list[int]) -> dict[int, list[list[float]]]:
    """The places to hide of those images of a version that have some."""
    out: dict[int, list[list[float]]] = {}
    for start in range(0, len(item_ids), CHUNK):
        rows = db.execute(
            select(ReleaseItem.item_id, LabelRevision.hidden)
            .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
            .where(
                ReleaseItem.release_id == release_id,
                ReleaseItem.item_id.in_(item_ids[start : start + CHUNK]),
                LabelRevision.hidden_count > 0,
            )
        )
        out.update({item_id: places or [] for item_id, places in rows})
    return out


def _known(db: Session, op: ModelJob) -> set[int]:
    job = db.get(Job, op.job_id) if op.job_id else None
    return {int(c) for c in ((job.params or {}).get("class_ids") or [])} if job is not None else set()


def _sizes(db: Session, item_ids: list[int]) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    for start in range(0, len(item_ids), CHUNK):
        rows = db.execute(select(Item.id, Item.width, Item.height).where(Item.id.in_(item_ids[start : start + CHUNK])))
        out.update({item_id: (width or 0, height or 0) for item_id, width, height in rows})
    return out


def recount(db: Session, op: ModelJob) -> int:
    """An evaluation's stored values, made again from its predictions and the evaluated version's labels: a few
    thousand images at a time, so a big one is never all in memory."""
    known, curve = _known(db, op), _empty_curve()
    total, last = 0, 0
    while True:
        rows = db.execute(
            select(ItemPrediction.item_id, ItemPrediction.labels, ItemPrediction.scores)
            .where(ItemPrediction.op_id == op.id, ItemPrediction.item_id > last)
            .order_by(ItemPrediction.item_id)
            .limit(CHUNK)
        ).all()
        if not rows:
            break
        ids = [item_id for item_id, *_ in rows]
        truths, covers = _truths(db, op.release_id or "", ids), _hidden(db, op.release_id or "", ids)
        sizes = _sizes(db, ids)
        changed = []
        for item_id, labels, scores in rows:
            paired = _pairing(
                labels or [], scores or [], truths.get(item_id, []), known, covers.get(item_id), sizes.get(item_id)
            )
            _tally(curve, paired)
            changed.append({"op_id": op.id, "item_id": item_id, **_stored(paired)})
        db.execute(update(ItemPrediction), changed)
        total, last = total + len(rows), ids[-1]
    _keep_curve(db, op.id, curve)
    return total


_FILLING: dict[str, dict[str, Any]] = {}  # dataset → how far, in this process
_FILL_LOCK = threading.Lock()
AT_ONCE = 3000  # so few images are counted while one waits


MARK = "by_hundredths"  # on an evaluation's curve: its values are there for every setting (``Compared.box_near_by`` …)


def _uncounted(db: Session, release: Release) -> list[str]:
    """The version's evaluations from before 0.135.0: some of the values are not there yet."""
    ops = [op.id for op in _offered(db, release)]
    curves = {c.op_id: c.data or {} for c in db.scalars(select(CheckCurve).where(CheckCurve.op_id.in_(ops)))}
    old = [op for op in ops if not curves.get(op, {}).get(MARK)]
    return [op for op in old if db.scalar(select(ItemPrediction.item_id).where(ItemPrediction.op_id == op).limit(1))]


def _to_fill(op_id: str) -> Any:
    """SQL: the images of such an evaluation to work out again: a box off, or another class, anywhere on them."""
    mine = ItemPrediction
    return and_(mine.op_id == op_id, or_(mine.box_near < 1, mine.box_inside < 1, mine.reclass_top > 0))


_SAME: set[tuple[str, str]] = set()  # (version, evaluation): nothing left to hold against the version's labels


def _changed(release: Release, op: ModelJob) -> Any:
    """SQL: the version's images whose labels are not those of the version evaluated, nor held against its predictions
    yet: (image, revision)."""
    was = aliased(ReleaseItem)
    return (
        select(ItemPrediction.item_id, ReleaseItem.revision_id)
        .join(ReleaseItem, and_(ReleaseItem.release_id == release.id, ReleaseItem.item_id == ItemPrediction.item_id))
        .outerjoin(was, and_(was.release_id == op.release_id, was.item_id == ItemPrediction.item_id))
        .outerjoin(ItemRecheck, SINCE)
        .where(
            ItemPrediction.op_id == op.id,
            ItemRecheck.item_id.is_(None),
            or_(was.revision_id.is_(None), was.revision_id != ReleaseItem.revision_id),
        )
    )


def _relabelled(db: Session, release: Release, only: str = "") -> list[tuple[ModelJob, int]]:
    """The version's evaluations (or the one) with images of such labels, and how many."""
    out = []
    for op in _offered(db, release):
        if op.release_id == release.id or (only and op.id != only) or (release.id, op.id) in _SAME:
            continue
        images = db.scalar(select(func.count()).select_from(_changed(release, op).subquery())) or 0
        if images:
            out.append((op, images))
        elif release.status == "ready":  # its labels do not change any more
            _SAME.add((release.id, op.id))
    return out


def forget(db: Session, ops: Any) -> None:
    """These evaluations' predictions (ids, or a select of them) are gone or replaced."""
    db.execute(delete(ItemRecheck).where(ItemRecheck.op_id.in_(ops)))
    _SAME.clear()


def tidy(db: Session) -> None:
    """At the Hub's start: what is of evaluations, or of labels, that are gone."""
    db.execute(
        delete(ItemRecheck).where(
            or_(
                ItemRecheck.op_id.not_in(select(ModelJob.id)),
                ItemRecheck.revision_id.not_in(select(LabelRevision.id)),
                ItemRecheck.class_by.is_(None),  # from before there was that: worked out again when looked at
            )
        )
    )


def _hold(db: Session, release: Release, op_id: str, state: dict[str, Any]) -> None:
    """An evaluation's predictions against the labels changed since, a chunk at a time."""
    op, last = db.get(ModelJob, op_id), 0
    if op is None:
        return
    known, query = _known(db, op), _changed(release, op).order_by(ItemPrediction.item_id).limit(CHUNK)
    while rows := db.execute(query.where(ItemPrediction.item_id > last)).all():
        ids, revisions = [i for i, _ in rows], [r for _, r in rows]
        labels = {
            r: (boxes or [], hidden or [])
            for r, boxes, hidden in db.execute(
                select(LabelRevision.id, LabelRevision.boxes, LabelRevision.hidden).where(LabelRevision.id.in_(revisions))
            )
        }
        drawn = {
            i: (boxes or [], scores or [])
            for i, boxes, scores in db.execute(
                select(ItemPrediction.item_id, ItemPrediction.labels, ItemPrediction.scores).where(
                    ItemPrediction.op_id == op_id, ItemPrediction.item_id.in_(ids)
                )
            )
        }
        sizes, found = _sizes(db, ids), []
        for i, r in rows:
            if r not in labels or i not in drawn:
                continue
            paired = _pairing(*drawn[i], labels[r][0], known, labels[r][1], sizes.get(i))
            found.append({"op_id": op_id, "item_id": i, "revision_id": r, **_stored(paired)})
        db.commit()  # (nothing is held while it is worked out)
        write_lock(db)
        if db.scalar(select(ModelJob.id).where(ModelJob.id == op_id)) is None:  # deleted meanwhile
            return db.commit()
        insert_new(db, ItemRecheck, found, ["op_id", "item_id", "revision_id"])
        db.commit()
        last = ids[-1]
        state["done"] += len(rows)
        time.sleep(0.01)


def _fill(db: Session, op_id: str, state: dict[str, Any]) -> None:
    """An evaluation's newer values from its predictions, a chunk at a time: the others get at the database."""
    op, last = db.get(ModelJob, op_id), 0
    if op is None:
        return
    known, wanted = _known(db, op), _to_fill(op_id)
    write_lock(db)  # the others: known without looking
    nothing = update(ItemPrediction).where(ItemPrediction.op_id == op_id, not_(wanted))
    db.execute(nothing.values(box_near_by="", box_inside_by="", class_by=""))
    db.commit()
    while True:
        rows = db.execute(
            select(ItemPrediction.item_id, ItemPrediction.labels, ItemPrediction.scores)
            .where(wanted, ItemPrediction.item_id > last)
            .order_by(ItemPrediction.item_id)
            .limit(CHUNK)
        ).all()
        if not rows:
            break
        ids = [i for i, *_ in rows]
        truths, covers = _truths(db, op.release_id or "", ids), _hidden(db, op.release_id or "", ids)
        sizes, changed = _sizes(db, ids), []
        for i, labels, scores in rows:
            paired = _pairing(labels or [], scores or [], truths.get(i, []), known, covers.get(i), sizes.get(i))
            changed.append({"op_id": op_id, "item_id": i, **_stored(paired)})
        db.commit()  # (nothing is held while it is worked out)
        write_lock(db)
        db.execute(update(ItemPrediction), changed)
        db.commit()
        last = ids[-1]
        state["done"] += len(rows)
        time.sleep(0.01)
    write_lock(db)
    curve = db.get(CheckCurve, op_id)
    if curve is None:
        recount(db, op)
    else:
        curve.data = {**curve.data, MARK: True}
    db.commit()


def ready(db: Session, release: Release, wait: bool = False, only: str = "") -> dict[str, int] | None:
    """What the version's evaluations found is counted for its labels as they are: None. Labels changed since an
    evaluation (fixed in the work in progress, say) are held against its predictions, so that a finding fixed leaves
    the lists by itself; older evaluations are filled in with what newer thresholds need (``MARK``).
    A few images are done at once; many in the background, and how far that is (``done`` of ``total``); ``wait``: only
    then come back. ``only``: the labels for this evaluation. Commits."""
    key = release.dataset_id
    while True:
        old, changed = _uncounted(db, release), _relabelled(db, release, only)
        if not old and not changed:
            return None
        count = select(func.count()).select_from(ItemPrediction)
        total = sum(db.scalar(count.where(_to_fill(op))) or 0 for op in old) + sum(n for _, n in changed)
        with _FILL_LOCK:
            going = _FILLING.get(key)
            if going is None:
                state = _FILLING[key] = {"done": 0, "total": total, "over": threading.Event()}
                break
        if not wait and going["total"] > AT_ONCE:
            return {"done": going["done"], "total": going["total"]}
        db.commit()
        going["over"].wait()
    ops, release_id = [op.id for op, _ in changed], release.id

    def work(own: Session) -> None:
        try:
            for op_id in old:
                _fill(own, op_id, state)
            here = own.get(Release, release_id)
            for op_id in ops if here is not None else ():
                _hold(own, here, op_id, state)
        finally:
            with _FILL_LOCK:
                _FILLING.pop(key, None)
            state["over"].set()

    if wait or total <= AT_ONCE:
        work(db)
        return None

    def behind(bind: Any) -> None:
        try:
            with Session(bind, expire_on_commit=False) as own:
                work(own)
        except Exception:
            log.exception("검수: 모델이 본 것을 지금 라벨에 맞춰 세다가 멈췄습니다")

    threading.Thread(target=behind, args=(db.get_bind(),), name="qa-boxes", daemon=True).start()
    return {"done": 0, "total": total}


def recount_all(db: Session) -> int:
    """Every evaluation counted again; marked done with the way it was counted."""
    total = 0
    db.execute(delete(ItemRecheck))  # held against the labels again when they are looked at
    _SAME.clear()
    for op in db.scalars(select(ModelJob).where(ModelJob.kind == "eval", ModelJob.release_id.is_not(None))):
        if db.scalar(select(ItemPrediction.item_id).where(ItemPrediction.op_id == op.id).limit(1)) is not None:
            total += recount(db, op)
    row = db.get(HubSetting, RULE_KEY)
    if row is None:
        row = HubSetting(key=RULE_KEY, value={})
        db.add(row)
    row.value = {"counted": {"version": RULE_VERSION}}
    db.flush()
    return total


def recount_if_needed(db: Session) -> int:
    """At the Hub's start: stored counts made another way (before 0.89.0, or without the threshold values), again."""
    row = db.get(HubSetting, RULE_KEY)
    counted = ((row.value or {}) if row is not None else {}).get("counted") or {}
    if counted == {"version": RULE_VERSION}:
        return 0
    total = recount_all(db)
    log.info("검수: 모델 검사 %d장을 FiftyOne 방식으로 다시 셌습니다", total)
    return total


def page_counts(
    db: Session, release: Release, op_id: str, item_ids: list[int], counting: dict[str, Any]
) -> dict[int, dict[str, int]]:
    """For a page of images: an evaluation's findings at these thresholds against this version's labels."""
    op = db.get(ModelJob, op_id)
    if op is None or not item_ids:
        return {}
    truths, known = _truths(db, release.id, item_ids), _known(db, op)
    covers, sizes = _hidden(db, release.id, item_ids), _sizes(db, item_ids)
    out = {}
    for row in db.scalars(select(ItemPrediction).where(ItemPrediction.op_id == op.id, ItemPrediction.item_id.in_(item_ids))):
        truth = truths.get(row.item_id, [])
        found = judge(
            row.labels or [], row.scores or [], truth, counting, known, covers.get(row.item_id), sizes.get(row.item_id)
        )
        out[row.item_id] = {kind: len(found[kind]) for kind in ("found", *MISTAKES)}
    return out


def flagged(
    db: Session, release: Release, op_id: str, mistake: str, item_ids: list[int], counting: dict[str, Any] | None = None
) -> dict[int, dict[str, Any]]:
    """For a page of images: the labels an evaluation's ``mistake`` (missed or reclass) is on, against this
    version's labels, and what the model said of them — 검수 frames them as it frames a rule check's. For
    ``extra`` (objects no label has) the model's own boxes instead: ``predicted`` with their ``scores``, the surest
    first, which 검수 frames and numbers the same way (and can take as labels). For ``shifted`` both: each label with
    the prediction of its object (``predicted``, in the labels' order), their overlap (``ious``) and which lies in the
    other (``inside``: 1 the prediction in the label, 2 the label in the prediction); ``covers``: the prediction takes in
    another labelled object too, no box to put in the label's place."""
    if mistake not in MISTAKES or not item_ids:
        return {}
    from .catalog_models import LabelSpace

    op = db.get(ModelJob, op_id)
    if op is None:
        return {}
    space = db.get(LabelSpace, release.label_space_id)
    names = {int(c["id"]): str(c["name"]) for c in (space.classes if space else [])}
    truths, covers = _truths(db, release.id, item_ids), _hidden(db, release.id, item_ids)
    counting, known, sizes = counting or rule(), _known(db, op), _sizes(db, item_ids)
    out: dict[int, dict[str, Any]] = {}
    for row in db.scalars(select(ItemPrediction).where(ItemPrediction.op_id == op.id, ItemPrediction.item_id.in_(item_ids))):
        truth = truths.get(row.item_id, [])
        found = judge(
            row.labels or [], row.scores or [], truth, counting, known, covers.get(row.item_id), sizes.get(row.item_id)
        )
        boxes = found[mistake]
        if not boxes:
            continue
        if mistake == "extra":  # the predictions: no label is there, and the model is sure of each
            scores = row.scores or []
            picks = sorted(boxes, key=lambda i: -(scores[i] if i < len(scores) else 0.0))
            predicted = [list(row.labels[i]) for i in picks]
            sure = [round(float(scores[i]), 4) if i < len(scores) else 0.0 for i in picks]
            note = " · ".join(f"{names.get(int(b[0]), b[0])} {v:.2f}" for b, v in zip(predicted, sure, strict=True))
            out[row.item_id] = {"boxes": [], "predicted": predicted, "scores": sure, "note": note}
            continue
        if mistake == "shifted":
            scores, pairs = row.scores or [], found["pairs"]
            covering = [_takes_in(row.labels[i][1:5], j, truth) for j, (i, *_) in zip(boxes, pairs, strict=True)]
            out[row.item_id] = {
                "boxes": boxes,
                "predicted": [list(row.labels[i]) for i, *_ in pairs],
                "scores": [round(float(scores[i]), 4) if i < len(scores) else 0.0 for i, *_ in pairs],
                "ious": [overlap for _, overlap, _ in pairs],
                "inside": [inside for *_, inside in pairs],
                "covers": covering,
                "note": _off_note(
                    [
                        (o, 3 if c else inside, scores[i] if i < len(scores) else 0.0)
                        for (i, o, inside), c in zip(pairs, covering, strict=True)
                    ]
                ),
            }
            continue
        if mistake == "reclass":  # what the model is sure each one is
            said = []
            for j in boxes:
                theirs = max(
                    (
                        (s, int(p[0]))
                        for p, s in zip(row.labels or [], row.scores or [], strict=False)
                        if len(p) < 5 or _iou(p[1:5], truth[j][1:5]) >= counting.get("class_iou", MATCH_IOU) - 1e-9
                    ),
                    default=None,
                )
                if theirs is not None:
                    label, model = names.get(int(truth[j][0]), truth[j][0]), names.get(theirs[1], theirs[1])
                    said.append(f"{label} → 모델 {model} {theirs[0]:.2f}")
            note = " · ".join(said)
        else:
            note = "모델이 찾지 못한 라벨"
        out[row.item_id] = {"boxes": boxes, "note": note}
    return out


def _off_note(pairs: list[tuple[float, int, float]]) -> str:
    """The boxes that are off, the surest of the model's first, in a few words: how sure it is, how far they overlap,
    and those one in the other."""
    words = {0: "", 1: "(모델 박스가 라벨 안)", 2: "(라벨이 모델 박스 안)", 3: "(모델 박스가 옆 물체까지)"}
    said = [f"신뢰도 {sure:.2f} IoU {overlap:.2f}{words[inside]}" for overlap, inside, sure in pairs[:3]]
    return " · ".join(said) + (f" 외 {len(pairs) - 3}" if len(pairs) > 3 else "")


def mistakes_of_classes(
    db: Session, release: Release, op_id: str, mistake: str, classes: set[int], counting: dict[str, Any] | None = None
) -> set[int]:
    """The images an evaluation found ``mistake`` (extra, missed or reclass) on for one of ``classes``: its
    predictions against each image's labels in this release (``judge``)."""
    from .catalog_models import LabelRevision, ReleaseItem

    counting = counting or rule()
    rows = db.execute(
        select(ItemPrediction.item_id, ItemPrediction.labels, ItemPrediction.scores, ReleaseItem.revision_id)
        .join(ReleaseItem, and_(ReleaseItem.release_id == release.id, ReleaseItem.item_id == ItemPrediction.item_id))
        .outerjoin(ItemRecheck, SINCE)
        .where(ItemPrediction.op_id == op_id, over(mistake, counting))
    ).all()
    revisions: dict[str, list[list[float]]] = {}
    ids = list({rid for *_, rid in rows if rid})
    for start in range(0, len(ids), 500):
        found = db.execute(
            select(LabelRevision.id, LabelRevision.boxes).where(LabelRevision.id.in_(ids[start : start + 500]))
        )
        revisions.update({rid: boxes or [] for rid, boxes in found})
    op = db.get(ModelJob, op_id)
    known = _known(db, op) if op is not None else set()
    covers = _hidden(db, release.id, [item_id for item_id, *_ in rows])
    sizes = _sizes(db, [item_id for item_id, *_ in rows])
    picked = set()
    for item_id, labels, scores, revision_id in rows:
        truth = revisions.get(revision_id, [])
        # labels of classes it never learned: not its to judge
        found = judge(labels or [], scores or [], truth, counting, known, covers.get(item_id), sizes.get(item_id))
        if mistake == "extra":
            of = {int((labels or [])[i][0]) for i in found["extra"]}
        else:  # the label's class (and, when it is another, the one the model gives it)
            of = {int(truth[j][0]) for j in found[mistake]}
            if mistake == "reclass":
                of |= {
                    int(p[0])
                    for p in labels or []
                    for j in found["reclass"]
                    if len(p) < 5 or _iou(p[1:5], truth[j][1:5]) >= MATCH_IOU
                }
        if classes & of:
            picked.add(item_id)
    return picked


# ---- how often a model is right: which threshold suits it -----------------------------------------------------
# A score of 0.95 means another thing to every model: one is right 98% of the time from 0.5 up and hardly ever says
# 0.95. What each evaluation counted against the labels says which value fits (``precision``); the defaults stay.

BINS = 100
TARGETS = (0.98, 0.95, 0.9)  # how often right: the first a model reaches while it still finds enough
ENOUGH = (0.5, 0.2)  # ... of the labels: half, or failing that a fifth
FEWEST = 30  # fewer predictions than this say nothing
JUST_OVER = 10  # hundredths: what lies just over a threshold is what lowering it adds, the least sure of it
SPARSE = 0.9  # even the surest predictions match a label less often than this: labels are likely missing


def _empty_curve() -> dict[str, Any]:
    return {"right": [0] * BINS, "all": [0] * BINS, "labels": 0, MARK: True}


def _tally(curve: dict[str, Any], paired: dict[str, list[Any]]) -> None:
    """One image's predictions into the evaluation's: by score, how many, and how many a label of the class backs."""
    for score, right in paired["scored"]:
        at = min(BINS - 1, max(0, int(score * BINS + 1e-6)))
        curve["all"][at] += 1
        curve["right"][at] += right
    curve["labels"] += len(paired.get("labels") or [])


def _curve_of(db: Session, op_id: str) -> dict[str, Any]:
    row = db.get(CheckCurve, op_id)
    if row is None or not row.data:
        return _empty_curve()
    kept = {"right": list(row.data["right"]), "all": list(row.data["all"]), "labels": row.data["labels"]}
    return {**kept, **({MARK: True} if row.data.get(MARK) else {})}


def _keep_curve(db: Session, op_id: str, curve: dict[str, Any]) -> None:
    row = db.get(CheckCurve, op_id)
    if row is None:
        db.add(CheckCurve(op_id=op_id, data=curve))
    else:
        row.data = curve
    db.flush()


def recommend(curve: dict[str, Any]) -> dict[str, Any]:
    """From an evaluation's counts: ``points`` ([threshold, how often its predictions from there up are right, the
    share of the labels they find, how often those just over it are right (None: too few)]) and ``best``, the
    threshold that suits the model: the lowest at which it is right 98% of the time (95, 90 failing that) while it
    finds enough. Against labels with objects left out, or boxes far off, a right prediction counts as
    wrong, so what comes out is the least the model can be: when even its surest ones match too seldom (``sparse``),
    ``best`` is where it is about as good as it gets."""
    points, right, every = [], 0, 0
    for at in range(BINS - 1, 24, -1):  # predictions are kept from 0.25 up
        right, every = right + curve["right"][at], every + curve["all"][at]
        if every >= FEWEST and curve["labels"]:
            just = curve["all"][at : at + JUST_OVER]
            near = round(sum(curve["right"][at : at + JUST_OVER]) / sum(just), 4) if sum(just) >= FEWEST else None
            points.append([at / BINS, round(right / every, 4), round(right / curve["labels"], 4), near])
    points.reverse()
    out: dict[str, Any] = {"labels": curve["labels"], "predictions": every, "points": points, "best": None}
    if not points:
        return out

    def at(n: int) -> dict[str, float]:
        """The point as an answer: up to where the next predictions are (0.5, not 0.31, when none lies between)."""
        while n + 1 < len(points) and points[n + 1][1:3] == points[n][1:3]:
            n += 1
        return dict(zip(("conf", "precision", "recall"), points[n][:3], strict=True))

    top = max(p[1] for p in points)
    out["sparse"] = top < SPARSE
    for enough in ENOUGH:
        for target in TARGETS:
            for n, (_, precision, recall, _) in enumerate(points):
                if precision >= target and recall >= enough:
                    out["best"] = at(n)
                    return out
    fair = [p for p in points if p[2] >= min(ENOUGH)] or points
    reached = max(p[1] for p in fair)
    if reached >= 0.5:  # right less than every other time: no threshold suits it
        out["best"] = at(next(n for n, p in enumerate(points) if p in fair and p[1] >= reached - 0.02))
    return out


def precision(db: Session, op_id: str) -> dict[str, Any]:
    return recommend(_curve_of(db, op_id))


def let_be(check: Any, item_id: Any, revision_id: Any) -> Any:
    """SQL: someone found this image's labels (this revision of them) right for this check ("문제 없음")."""
    return (
        select(QaDismissal.item_id)
        .where(QaDismissal.item_id == item_id, QaDismissal.check == check, QaDismissal.revision_id == revision_id)
        .exists()
    )


# ---- predictions over the dataset: every model run that predicted its images ------------------------------

PREDICTING = ("eval", "autolabel")


def prediction_runs(db: Session, release: Release) -> list[ModelJob]:
    """Evaluations and 오토라벨 runs whose predictions belong to this version's images (same dataset, same classes,
    a model of its task), newest first."""
    return _offered(db, release, PREDICTING)


def run_ref(db: Session, op: ModelJob, sets: dict[str, str] | None = None) -> dict[str, Any]:
    """A model run as the screens tell it apart: which model, evaluation or 오토라벨, of what, when."""
    params = op.params or {}
    ref: dict[str, Any] = {
        "op_id": op.id,
        "kind": op.kind,  # eval | autolabel
        "model": model_ref(db.get(ModelVersion, op.model_id)),
        "created_at": iso(op.created_at),
    }
    if op.kind == "eval":
        ref["split"] = params.get("split", "")
    else:
        set_id = str(params.get("set_id") or "")
        ref["set"] = {"id": set_id, "name": (sets or {}).get(set_id, "")} if set_id else None
        ref["keep"] = params.get("keep")
    return ref


def _set_names(db: Session, ops: list[ModelJob]) -> dict[str, str]:
    from .catalog_models import LabelSet

    ids = {str((op.params or {}).get("set_id") or "") for op in ops if op.kind == "autolabel"} - {""}
    return dict(db.execute(select(LabelSet.id, LabelSet.name).where(LabelSet.id.in_(ids))).all()) if ids else {}


def release_prediction_runs(db: Session, release: Release) -> list[dict[str, Any]]:
    """The runs whose predictions can be laid over this version's images, with how many images each predicted."""
    ops = prediction_runs(db, release)
    sets = _set_names(db, ops)
    counts = dict(
        db.execute(
            select(ItemPrediction.op_id, func.count())
            .where(ItemPrediction.op_id.in_([op.id for op in ops]))
            .group_by(ItemPrediction.op_id)
        ).all()
    )
    return [{**run_ref(db, op, sets), "images": counts.get(op.id, 0)} for op in ops]


def _labelled_already(
    predicted: list[list[float]],
    scores: list[float],
    truth: list[list[float]],
    known: set[int],
    size: tuple[int, int] | None,
) -> list[tuple[int, int]]:
    """Predictions paired with no label (IoU 0.5) that are of labelled objects all the same: one whose box is far off
    the label's, or one box around several labelled objects of its class. Taken as labels, they would be second ones."""
    paired = _pairing(predicted, scores, truth, known, None, size)
    out = list(paired["joined"])
    for i, _ in paired["extra"]:
        if len(predicted[i]) < 5:
            continue
        box, cls = predicted[i][1:5], int(predicted[i][0])
        within = [j for j, t in enumerate(truth) if len(t) >= 5 and int(t[0]) == cls and _inside(box, t[1:5]) == 2]
        if len(within) > 1:
            out.append((i, max(within, key=lambda j: _iou(box, truth[j][1:5]))))
    return out


def item_prediction_runs(db: Session, release: Release, item_id: int) -> list[dict[str, Any]]:
    """Every run that predicted this image, newest first, each with what it predicted (in the version's label form).
    ``same``: (prediction, label) where the label is there, however little the boxes overlap: no object without one.
    ``pairs``: (prediction, label, 1 when the prediction takes in a neighbour too) of one object each, with no threshold:
    the box a label can take from the model (모델 박스로)."""
    ops = prediction_runs(db, release)
    rows = {
        row.op_id: row
        for row in db.scalars(
            select(ItemPrediction).where(ItemPrediction.item_id == item_id, ItemPrediction.op_id.in_([op.id for op in ops]))
        )
    }
    sets = _set_names(db, [op for op in ops if op.id in rows])
    truth, size = _truths(db, release.id, [item_id]).get(item_id, []), _sizes(db, [item_id]).get(item_id)
    out = []
    for op in ops:
        row = rows.get(op.id)
        if row is None:
            continue
        run = {**run_ref(db, op, sets), "labels": row.labels or [], "scores": row.scores or []}
        known = _known(db, op)
        run["same"] = _labelled_already(run["labels"], run["scores"], truth, known, size)
        run["pairs"] = [
            (i, j, int(_takes_in(run["labels"][i][1:5], j, truth)))
            for i, j in _pairing(run["labels"], run["scores"], truth, known, None, size)["pairs"]
        ]
        if op.kind == "eval":
            run.update(found=row.found, missed=row.missed, extra=row.extra, reclass=row.reclass, shifted=row.shifted)
        out.append(run)
    return out


def page_predictions(db: Session, release: Release, op_id: str, item_ids: list[int], limit: int) -> dict[int, dict]:
    """One run's predictions for a page of images (the grid lays them over the thumbnails)."""
    if op_id not in {op.id for op in prediction_runs(db, release)}:
        raise ServiceError(404, "이 버전의 이미지에 겹쳐 볼 수 있는 예측이 아닙니다.")
    rows = db.scalars(select(ItemPrediction).where(ItemPrediction.op_id == op_id, ItemPrediction.item_id.in_(item_ids)))
    return {r.item_id: {"labels": (r.labels or [])[:limit], "scores": (r.scores or [])[:limit]} for r in rows}


def model_ref(model: ModelVersion | None) -> dict[str, Any] | None:
    """The model an evaluation is by, as the 검수 screen names it."""
    if model is None:
        return None
    aliases = list(model.aliases or ([model.alias] if model.alias else []))
    return {"id": model.id, "name": model.name, "version": model.version, "task": model.task or "detect", "aliases": aliases}


def release_checks(db: Session, release: Release) -> list[dict[str, Any]]:
    """The evaluations that can sort this release's images by likely wrong labels."""
    out = []
    for op in _offered(db, release):
        mine = (ItemPrediction.op_id == op.id, ReleaseItem.release_id == release.id)
        base = (
            select(func.count())
            .select_from(ItemPrediction)
            .join(ReleaseItem, ReleaseItem.item_id == ItemPrediction.item_id)
            .outerjoin(ItemRecheck, SINCE)
        )
        images = db.scalar(base.where(*mine)) or 0
        if not images:
            continue
        wrong = db.scalar(base.where(*mine, now("wrong") > 0)) or 0
        model = db.get(ModelVersion, op.model_id)
        evaluated = db.get(Release, op.release_id)
        out.append(
            {
                "id": op.id,
                "model": model_ref(model),
                "release": {"id": evaluated.id, "version": evaluated.version} if evaluated else None,
                "split": (op.params or {}).get("split", ""),
                "created_at": iso(op.created_at),
                "images": images,
                "wrong": wrong,
            }
        )
    return out


def labels_stamp(db: Session, release: Release) -> tuple[Any, ...]:
    """What the numbers of a version's labels change with (``memo``): the labels themselves (a finished version's never
    do), its classes, and what someone judged right (kept by image and labels, so of any dataset)."""
    labels: tuple[Any, ...] = ()
    if release.status != "ready":
        of = select(func.count(), func.sum(ReleaseItem.revision_id)).where(ReleaseItem.release_id == release.id)
        labels = tuple(db.execute(of).one())
    judged = db.execute(select(func.count(), func.max(QaDismissal.created_at)).select_from(QaDismissal)).one()
    return (release.label_space_id, labels, tuple(judged))


def _found_now(db: Session, release: Release, op_id: str) -> dict[str, int]:
    """The version's images an evaluation measured, and by kind those it finds something on that nobody judged right."""
    rows = [
        func.sum(case((and_(now(kind) > 0, ~let_be(kind, ItemPrediction.item_id, ReleaseItem.revision_id)), 1), else_=0))
        for kind in MISTAKES
    ]
    images, *found = db.execute(
        select(func.count(), *rows)
        .select_from(ItemPrediction)
        .join(ReleaseItem, ReleaseItem.item_id == ItemPrediction.item_id)
        .outerjoin(ItemRecheck, SINCE)
        .where(ItemPrediction.op_id == op_id, ReleaseItem.release_id == release.id)
    ).one()
    return {"images": images, **{kind: int(n or 0) for kind, n in zip(MISTAKES, found, strict=True)}}


def newest(db: Session, release: Release) -> dict[str, Any] | None:
    """The newest evaluation that measured this release's images: how many it found objects no label
    has on (``extra``) and labels it did not find on (``missed``)."""
    labels = None
    for op in _offered(db, release):
        labels = labels or labels_stamp(db, release)
        rows = [
            db.scalar(select(func.count()).select_from(table).where(table.op_id == op.id))
            for table in (ItemPrediction, ItemRecheck)
        ]
        curve = db.get(CheckCurve, op.id)  # (predictions sent again: as many of them, others)
        stamp = (labels, rows, json.dumps(curve.data, sort_keys=True) if curve is not None else "")
        found = memo.kept(("newest", release.id, op.id), stamp, lambda op=op: _found_now(db, release, op.id))
        if not found["images"]:
            continue
        model = db.get(ModelVersion, op.model_id)
        return {"id": op.id, "model": model_ref(model), "created_at": iso(op.created_at), **found}
    return None


def pending(db: Session, release: Release) -> list[dict[str, Any]]:
    """Evaluations of this dataset's versions still waiting or running: their view comes when they end."""
    siblings = select(Release.id).where(
        Release.dataset_id == release.dataset_id, Release.label_space_id == release.label_space_id
    )
    rows = db.execute(
        select(ModelJob, Job.status)
        .join(Job, Job.id == ModelJob.job_id)
        .where(ModelJob.kind == "eval", ModelJob.release_id.in_(siblings), Job.status.in_(("queued", "running")))
        .order_by(ModelJob.created_at.desc())
    ).all()
    return [
        {
            "id": op.id,
            "job_id": op.job_id,
            "status": status,
            "split": (op.params or {}).get("split", ""),
            "model": model_ref(db.get(ModelVersion, op.model_id)),
            "created_at": iso(op.created_at),
        }
        for op, status in rows
    ]


HISTORY = 30  # the model checks 검수 lists for a dataset


def history(db: Session, settings: Any, release: Release, limit: int = HISTORY) -> list[dict[str, Any]]:
    """검수's record of the model checks on this dataset's versions (those with the same classes), newest first.
    Like a training's, each stays after it ends: how it went and where, how long, who started it, the images it had
    sent to that server first, and why it failed — the Jobs screen shows it only briefly. The log is the job's."""
    from . import modelops, services
    from .models import User

    siblings = select(Release.id).where(
        Release.dataset_id == release.dataset_id, Release.label_space_id == release.label_space_id
    )
    ops = db.scalars(
        select(ModelJob)
        .where(ModelJob.kind == "eval", ModelJob.release_id.in_(siblings))
        .order_by(ModelJob.created_at.desc())
        .limit(limit)
    ).all()
    names = services.node_name_map(db)
    users = {
        u.id: u.username for u in db.scalars(select(User).where(User.id.in_({op.created_by for op in ops if op.created_by})))
    }
    basis = {op.id for op in _offered(db, release)}  # usable as 검수's model basis (it kept per-image predictions)
    out = []
    for op in ops:
        view = modelops.op_view(db, settings, op, names)
        job = db.get(Job, op.job_id) if op.job_id else None
        sent = None
        after = (job.requirements or {}).get("after") if job else None
        before = db.get(Job, after) if after else None
        if before is not None and before.type == "data.sync":  # the images went to that server first
            shown = services.job_view(db, settings, before, names)
            sent = {
                "job_id": before.id,
                "status": shown["status"],
                "error": shown["error"],
                "node_name": shown["node_name"] or names.get(before.target_node_id or "", ""),
                "duration_s": shown["duration_s"],
            }
        out.append(
            {
                "id": op.id,
                "job_id": op.job_id,
                "status": view["status"],
                "error": view["error"],
                "wait_reason": view["wait_reason"],
                "node_name": view["node_name"] or (names.get(job.target_node_id or "", "") if job else ""),
                "duration_s": view["duration_s"],
                "created_at": view["created_at"],
                "finished_at": iso(job.finished_at) if job else None,
                "log_count": job.log_count if job else 0,
                "by": users.get(op.created_by or "", ""),
                "model": model_ref(db.get(ModelVersion, op.model_id)),
                "release": view["release"],
                "splits": [str(s) for s in (op.params or {}).get("splits") or [(op.params or {}).get("split") or "val"]],
                "code": view["code"],
                "images": view["predicted"],
                "basis": op.id in basis,
                "sent": sent,
            }
        )
    return out


def check_of(db: Session, release: Release, op_id: str) -> ModelJob:
    op = db.get(ModelJob, op_id)
    if op is None or op.kind != "eval" or op not in _offered(db, release):
        raise ServiceError(404, "이 버전에 쓸 수 있는 평가가 아닙니다.")
    return op


def item_predictions(db: Session, release: Release, item_id: int, op_id: str) -> dict[str, Any]:
    op = check_of(db, release, op_id)
    row = db.get(ItemPrediction, (op.id, item_id))
    model = db.get(ModelVersion, op.model_id)
    return {
        "op_id": op.id,
        "model": model_ref(model),
        "split": (op.params or {}).get("split", ""),
        "evaluated": row is not None,
        "labels": row.labels if row else [],
        "scores": row.scores if row else [],
        "found": row.found if row else 0,
        "missed": row.missed if row else 0,
        "extra": row.extra if row else 0,
        "reclass": row.reclass if row else 0,
        "shifted": row.shifted if row else 0,
    }
