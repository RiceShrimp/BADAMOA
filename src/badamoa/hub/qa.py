"""Label checks (검수): images whose labels are probably missing (미라벨) or wrong (오라벨).

Two kinds of signal:

- Rules on the labels alone, no model needed: an image nobody labelled, the same object boxed twice,
  one object boxed with two classes, a box too small to be anything, a box covering the whole image, a
  class that appears only once or twice (often a slip of the class list).
- What a trained model predicted when it was evaluated (``checks``): objects it found that no label
  has (likely missing), and labels it did not find (likely wrong).

Rule results are kept per release with a fingerprint of its labels, and worked out again when the
labels change (the work in progress, as people fix things).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import Counter
from typing import Any

from sqlalchemy import and_, case, delete, func, insert, select, text
from sqlalchemy.orm import Session

from . import catalog, checks, memo
from .catalog_models import (
    ItemPrediction,
    ItemRecheck,
    LabelSpace,
    QaDismissal,
    QaResult,
    QaRun,
    QaScore,
    Release,
    ReleaseItem,
    RevisionClass,
)
from .db import iso, utcnow, write_lock
from .models import User
from .services import ServiceError, audit

# What each check finds, grouped as the screen shows them.
CHECKS: dict[str, dict[str, str]] = {
    "unlabelled": {"group": "missing", "title": "라벨 안 한 이미지", "hint": "아무도 라벨하지 않은 이미지(아직 안 함)"},
    "duplicate": {"group": "boxes", "title": "같은 물체에 박스 둘", "hint": "같은 클래스 박스가 거의 겹침(IoU 0.95 이상)"},
    "class_overlap": {
        "group": "wrong",
        "title": "한 물체에 클래스 둘",
        "hint": "다른 클래스 박스가 거의 겹침(IoU 0.95 이상): 둘 중 하나가 틀렸을 수 있음",
    },
    "rare_class": {
        "group": "wrong",
        "title": "드문 클래스",
        "hint": "데이터셋 전체에 두 번 이하로 나오는 클래스: 잘못 고른 클래스일 수 있음",
    },
    "tiny": {"group": "boxes", "title": "아주 작은 박스", "hint": "가로나 세로가 3픽셀 미만"},
    "huge": {"group": "boxes", "title": "이미지를 거의 덮는 박스", "hint": "이미지 넓이의 98% 이상"},
}
RARE = 2
CHUNK = 2000
STEP = 5000  # rows written before others get their turn
WRITING = "writing:"  # in place of a run's fingerprint while its results are being written
RULES = "4"  # bumped when what the checks find or how they word it changes: results are worked out again

# The box checks a threshold decides. ``QaResult`` keeps what they find at ``DEFAULTS`` (boards, labeling sets,
# the review record); ``QaScore`` keeps each image's value from the ``LOOSE`` bound up, so 검수 counts at any
# threshold it asks for (within ``BOUNDS``) and shows the counts at ``LEVELS`` beside.
DEFAULTS: dict[str, float] = {"duplicate": 0.95, "class_overlap": 0.95, "tiny": 3, "huge": 0.98}
LOOSE: dict[str, float] = {"duplicate": 0.5, "class_overlap": 0.5, "tiny": 16, "huge": 0.8}
BOUNDS: dict[str, tuple[float, float]] = {
    "duplicate": (0.5, 0.99),
    "class_overlap": (0.5, 0.99),
    "tiny": (1, 16),
    "huge": (0.8, 0.999),
}
LEVELS: dict[str, tuple[float, ...]] = {
    "duplicate": (0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99),
    "class_overlap": (0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99),
    "tiny": (1, 2, 3, 5, 8, 12, 16),
    "huge": (0.8, 0.85, 0.9, 0.95, 0.98, 0.99),
}


# a box check's image and its labels in the release
_SCORED_ITEM = and_(ReleaseItem.release_id == QaScore.release_id, ReleaseItem.item_id == QaScore.item_id)


def limits(text: str = "") -> dict[str, float]:
    """The box checks' thresholds a screen asks for (``duplicate:0.9,tiny:5``), the defaults for the rest."""
    out = dict(DEFAULTS)
    for part in (text or "").split(","):
        check, _, value = part.partition(":")
        if check.strip() in DEFAULTS:
            try:
                low, high = BOUNDS[check.strip()]
                out[check.strip()] = min(high, max(low, float(value)))
            except ValueError:
                continue
    return out


def passes(check: str, value: float, limit: float) -> bool:
    """A label's value counts at this threshold: shorter than it (tiny), at or over it (the others)."""
    return value < limit if check == "tiny" else value >= limit


def _within(check: str, limit: float) -> Any:
    return QaScore.score < limit if check == "tiny" else QaScore.score >= limit


def hint_of(check: str, limit: float) -> str:
    """What a check finds, worded with its threshold."""
    if check == "duplicate":
        return f"같은 클래스 박스가 거의 겹침(IoU {limit:g} 이상)"
    if check == "class_overlap":
        return f"다른 클래스 박스가 거의 겹침(IoU {limit:g} 이상): 둘 중 하나가 틀렸을 수 있음"
    if check == "tiny":
        return f"가로나 세로가 {limit:g}픽셀 미만"
    if check == "huge":
        return f"이미지 넓이의 {limit * 100:g}% 이상"
    return CHECKS[check]["hint"]


def _iou(a: list[float], b: list[float]) -> float:
    _, ax, ay, aw, ah = a[:5]
    _, bx, by, bw, bh = b[:5]
    w = min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2)
    h = min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (aw * ah + bw * bh - w * h)


def _overlapping(geometric: list[tuple[int, list[float]]], at: float = 0.5) -> list[tuple[int, int, float]]:
    """Pairs of boxes (their label indices, in label order, and their IoU) that overlap by ``at`` (IoU) or more.

    The boxes are swept along x: once a box starts right of another's right edge, no later one can overlap it. And
    an IoU of ``at`` needs the smaller area to be at least ``at`` of the larger (the IoU is at most their ratio), so
    most pairs are passed over before any IoU. Comparing every pair took 34 s for 684,049 images."""
    if len(geometric) < 2:
        return []
    spans = sorted(
        (b[1] - b[3] / 2, b[1] + b[3] / 2, b[2] - b[4] / 2, b[2] + b[4] / 2, b[3] * b[4], i) for i, b in geometric
    )
    found = []
    for n, (x0, x1, y0, y1, area, i) in enumerate(spans):
        for u0, u1, v0, v1, other, j in spans[n + 1 :]:
            if u0 >= x1:
                break
            small, big = (area, other) if area <= other else (other, area)
            if big <= 0 or small < at * big:
                continue
            w = min(x1, u1) - max(x0, u0)
            h = min(y1, v1) - max(y0, v0)
            if w <= 0 or h <= 0:
                continue
            inter = w * h
            if (iou := inter / (area + other - inter)) >= at:
                found.append((*((i, j) if i < j else (j, i)), round(iou, 4)))
    return sorted(found)


def _measure(boxes: list[list[float]], width: int, height: int, task: str) -> dict[str, dict[int, tuple[float, int]]]:
    """Each box check's value per label from its loose bound up: {check: {label index: (value, partner or -1)}} — the
    shortest side in pixels (tiny), the share of the image (huge), the most it overlaps a box of its class
    (duplicate) or of another (class_overlap), and with which."""
    out: dict[str, dict[int, tuple[float, int]]] = {check: {} for check in DEFAULTS}
    if task == "classify":
        return out
    geometric = [(i, b) for i, b in enumerate(boxes) if len(b) >= 5]
    for i, b in geometric:
        side = min(b[3] * width, b[4] * height)
        if side < LOOSE["tiny"]:
            out["tiny"][i] = (round(side, 2), -1)
        if (share := b[3] * b[4]) >= LOOSE["huge"]:
            out["huge"][i] = (round(share, 4), -1)
    for i, j, iou in _overlapping(geometric, min(LOOSE["duplicate"], LOOSE["class_overlap"])):
        kind = "duplicate" if int(boxes[i][0]) == int(boxes[j][0]) else "class_overlap"
        for one, two in ((i, j), (j, i)):
            if one not in out[kind] or iou > out[kind][one][0]:
                out[kind][one] = (iou, two)
    return out


def _fingerprint(db: Session, release: Release) -> str:
    def read() -> tuple[int, int]:
        rows = select(func.count(), func.coalesce(func.sum(ReleaseItem.revision_id), 0))
        return tuple(db.execute(rows.where(ReleaseItem.release_id == release.id)).one())

    # a finished version's labels do not change: read once (a project's list asks for every version's)
    ready = release.status == "ready" and release.digest
    count, total = memo.kept(("labels", release.id), release.digest, read) if ready else read()
    return hashlib.sha1(f"{count}:{total}:{release.label_space_id}:{RULES}".encode()).hexdigest()


def _flags(
    boxes: list[list[float]],
    width: int,
    height: int,
    rare: set[int],
    task: str,
    names: dict[int, str] | None = None,
    measured: dict[str, dict[int, tuple[float, int]]] | None = None,
    at: dict[str, float] | None = None,
) -> dict[str, tuple[list[int], str]]:
    """The checks one image fails: {check: (label indices, note)}, the box checks at ``at`` (the defaults). The
    note names the classes involved ("car 2개", "person ↔ bicycle 겹침"), so a list of images says which labels
    to look at."""
    names = names or {}
    at = at or DEFAULTS
    measured = measured if measured is not None else _measure(boxes, width, height, task)

    def name(i: int) -> str:
        return str(names.get(int(boxes[i][0]), int(boxes[i][0])))

    def named(indices: list[int]) -> str:
        counts: dict[str, int] = {}
        for i in indices:
            counts[name(i)] = counts.get(name(i), 0) + 1
        return ", ".join(f"{n} {c}개" for n, c in counts.items())

    out: dict[str, tuple[list[int], str]] = {}
    for check in DEFAULTS:
        hit = sorted(i for i, (value, _) in measured[check].items() if passes(check, value, at[check]))
        if not hit:
            continue
        if check == "class_overlap":
            pairs = dict.fromkeys(" ↔ ".join(sorted((name(i), name(measured[check][i][1])))) for i in hit)
            out[check] = (hit, f"{' · '.join(pairs)} 겹침")
        else:
            out[check] = (hit, f"{named(hit)} 겹침" if check == "duplicate" else named(hit))
    odd = [i for i, b in enumerate(boxes) if b and int(b[0]) in rare]
    if odd:
        out["rare_class"] = (odd, ", ".join(dict.fromkeys(name(i) for i in odd)))
    return out


# How far the checks of a version got while they run (this process; 검수 shows it while it waits):
# {release id: {"step": prepare | read | write, "done", "total", "since"}}
_RUNNING: dict[str, dict[str, Any]] = {}
_RUNNING_LOCK = threading.Lock()


def progress(release_id: str) -> dict[str, Any]:
    """How far the checks of a version got: {"running": False} when none run, else the step (prepare: looking at
    the labels; read: reading and judging them, ``done`` of ``total`` images; write: keeping the results) and the
    seconds since the checks began."""
    with _RUNNING_LOCK:
        now = _RUNNING.get(release_id)
        if now is None:
            return {"running": False}
        return {
            "running": True,
            "step": now["step"],
            "done": now["done"],
            "total": now["total"],
            "seconds": round(time.monotonic() - now["since"], 1),
        }


def run(db: Session, release: Release) -> QaRun:
    """Run the rule checks on the release's labels (again only when they changed); how far they got is told by
    ``progress`` meanwhile. The same version being checked already (the Hub's background loop, another request)
    is waited for, and its result read, rather than checked twice at once."""
    release_id, waited = release.id, False
    while True:
        with _RUNNING_LOCK:
            other = _RUNNING.get(release_id)
            if other is None:
                mine = {"step": "prepare", "done": 0, "total": 0, "since": time.monotonic(), "over": threading.Event()}
                _RUNNING[release_id] = mine
                break
        other["over"].wait()
        waited = True
    try:
        if waited and not db.in_nested_transaction():
            db.commit()  # what this session reads from here on includes what the other one kept
        return _run(db, release, mine)
    finally:
        with _RUNNING_LOCK:
            if _RUNNING.get(release_id) is mine:
                del _RUNNING[release_id]
        mine["over"].set()


def _run(db: Session, release: Release, mine: dict[str, Any]) -> QaRun:
    fingerprint = _fingerprint(db, release)
    done = db.get(QaRun, release.id, populate_existing=True)
    if done is not None and done.fingerprint == fingerprint:
        return done
    task = catalog.release_task(db, release)
    space = db.get(LabelSpace, release.label_space_id)
    names = {int(c["id"]): c["name"] for c in (space.classes if space else [])}
    # how often each class occurs: the per-class counts every label record keeps (no label read for it)
    per_class = dict(
        db.execute(
            select(RevisionClass.class_id, func.sum(RevisionClass.count))
            .join(ReleaseItem, ReleaseItem.revision_id == RevisionClass.revision_id)
            .where(ReleaseItem.release_id == release.id)
            .group_by(RevisionClass.class_id)
        ).all()
    )
    rare = {int(cid) for cid, n in per_class.items() if (n or 0) <= RARE}
    if len(per_class) < 3:  # a dataset of one or two classes has no "rare" one
        rare = set()

    # Everything is read and judged first, and only then written: the database's write lock is held for the
    # writing alone (deleting the old results first held it for the whole check, 55 s on 684,049 images, and
    # every other write of the Hub waited and failed: "database is locked").
    counts = Counter()
    # images nobody labelled: no labels to read
    waiting = db.scalars(
        select(ReleaseItem.item_id).where(ReleaseItem.release_id == release.id, ReleaseItem.state == "unlabelled")
    ).all()
    counts["unlabelled"] = len(waiting)
    flagged: list[dict[str, Any]] = []
    scored: list[dict[str, Any]] = []  # the box checks' values, for 검수's thresholds
    # the images with labels, in order of their number, each label record read once as text and parsed here
    # (faster than SQLAlchemy turning each into a Python value); images without labels fail no check
    labelled = (ReleaseItem.release_id == release.id, ReleaseItem.box_count > 0, ReleaseItem.state != "unlabelled")
    mine["total"] = db.scalar(select(func.count()).select_from(ReleaseItem).where(*labelled)) or 0
    mine["step"] = "read"
    last = 0
    while True:
        rows = db.execute(
            text(
                "SELECT ri.item_id, lr.boxes, i.width, i.height FROM release_items ri "
                "JOIN label_revisions lr ON lr.id = ri.revision_id JOIN items i ON i.id = ri.item_id "
                "WHERE ri.release_id = :release AND ri.box_count > 0 AND ri.state != 'unlabelled' AND ri.item_id > :last "
                "ORDER BY ri.item_id LIMIT :chunk"
            ),
            {"release": release.id, "last": last, "chunk": CHUNK * 5},
        ).all()
        if not rows:
            break
        for item_id, raw, width, height in rows:
            boxes = json.loads(raw) if isinstance(raw, str) else raw
            measured = _measure(boxes or [], width or 1, height or 1, task)
            for check, (indices, note) in _flags(boxes or [], width or 1, height or 1, rare, task, names, measured).items():
                row = {"release_id": release.id, "check": check, "item_id": item_id, "boxes": indices, "note": note[:255]}
                flagged.append(row)
                counts[check] += 1
            for check, per_label in measured.items():
                if per_label:
                    values = [value for value, _ in per_label.values()]
                    scored.append(
                        {
                            "release_id": release.id,
                            "check": check,
                            "item_id": item_id,
                            "score": min(values) if check == "tiny" else max(values),
                            "labels": [[i, value, partner] for i, (value, partner) in sorted(per_label.items())],
                        }
                    )
        last = rows[-1][0]
        mine["done"] += len(rows)
    mine["step"] = "write"
    waited = [{"release_id": release.id, "check": "unlabelled", "item_id": i, "boxes": [], "note": ""} for i in waiting]
    kept = {check: counts[check] for check in CHECKS}
    return _write(db, release.id, fingerprint, kept, {QaScore: scored, QaResult: waited + flagged})


def _write(
    db: Session, release_id: str, fingerprint: str, counts: dict[str, int], rows: dict[Any, list[dict[str, Any]]]
) -> QaRun:
    """Keep what a run found, a step at a time: on several hundred thousand images with something to say of each,
    one transaction kept every other write of the Hub waiting until it failed ("database is locked"). Until the last
    step the run is marked as being written (``WRITING``): nobody takes it for done, and one a Hub that stopped left
    half-written is made again.

    One writer at a time: what another run of this version kept meanwhile (a request ending after its own check,
    another Hub process) is read again here, and kept as it is when it was made from the same labels. Inside a
    savepoint (a pipeline's confirm) it is all one step."""
    mine, in_steps = f"{WRITING}{uuid.uuid4().hex}", not db.in_nested_transaction()

    def look() -> QaRun | None:
        write_lock(db)
        found = select(QaRun).where(QaRun.release_id == release_id).execution_options(populate_existing=True)
        return db.execute(found).scalar_one_or_none()

    done = look()
    if done is not None and done.fingerprint == fingerprint:
        return done
    if done is None:
        done = QaRun(release_id=release_id)
        db.add(done)
    done.fingerprint, done.counts = mine, {}
    db.flush()

    def step() -> bool:
        """The database is given up for a moment. False: another run took this version over."""
        if in_steps:
            db.commit()
            time.sleep(0.02)  # whoever waits for it gets it
            now = look()
            return now is not None and now.fingerprint == mine
        return True

    for table, found in rows.items():
        db.execute(delete(table).where(table.release_id == release_id, table.check.not_in(list(CHECKS))))  # older rules'
        for check in CHECKS:
            while True:
                held = select(table.item_id).where(table.release_id == release_id, table.check == check)
                last = db.scalar(held.order_by(table.item_id).offset(STEP - 1).limit(1))
                old = delete(table).where(table.release_id == release_id, table.check == check)
                gone = db.execute(old if last is None else old.where(table.item_id <= last)).rowcount
                if gone and not step():
                    return _taken_over(db, release_id)
                if last is None:
                    break
        for start in range(0, len(found), STEP):
            db.execute(insert(table), found[start : start + STEP])
            if not step():
                return _taken_over(db, release_id)
    done = look()
    done.fingerprint, done.counts, done.computed_at = fingerprint, counts, utcnow()
    db.flush()
    if in_steps:
        db.commit()  # before the others waiting for it are told (``run``): they checked it all again otherwise
    return done


def _taken_over(db: Session, release_id: str) -> QaRun:
    """Another run writes this version's checks now: its result, once it is there."""
    db.rollback()
    release = db.get(Release, release_id)
    for _ in range(600):
        done = db.scalar(select(QaRun).where(QaRun.release_id == release_id).execution_options(populate_existing=True))
        db.rollback()  # (the next look sees what was written since)
        if done is not None and not done.fingerprint.startswith(WRITING):
            return done
        time.sleep(0.5)
    name = release.version if release else "이"
    raise ServiceError(503, f"{name} 버전의 검수가 아직 끝나지 않았습니다. 잠시 뒤에 다시 여세요.")


def _in_release(release_id: str, within: Any = None) -> Any:
    """QaResult rows with the release's own labels of the image (whose revision a judgement is kept for). ``within``: a
    condition on the images (이번 오토라벨만)."""
    query = (
        select(QaResult)
        .join(ReleaseItem, and_(ReleaseItem.release_id == QaResult.release_id, ReleaseItem.item_id == QaResult.item_id))
        .where(QaResult.release_id == release_id)
    )
    return query if within is None else query.where(within)


def check_counts(db: Session, release_id: str, within: Any = None) -> dict[str, tuple[int, int]]:
    """Per check: (images still flagged, images someone let be)."""
    judged = checks.let_be(QaResult.check, QaResult.item_id, ReleaseItem.revision_id)
    rows = db.execute(
        _in_release(release_id, within)
        .with_only_columns(QaResult.check, func.count(), func.sum(case((judged, 1), else_=0)))
        .group_by(QaResult.check)
    ).all()
    return {check: (total - (gone or 0), gone or 0) for check, total, gone in rows}


def _scored_counts(db: Session, release_id: str, at: dict[str, float], within: Any = None) -> dict[str, dict[str, Any]]:
    """The box checks at these thresholds: images still flagged, images let be, and the count at each level."""
    out = {}
    here = [] if within is None else [within]
    for check, limit in at.items():
        judged = checks.let_be(check, QaScore.item_id, ReleaseItem.revision_id)
        base = (
            select(QaScore.item_id)
            .join(ReleaseItem, _SCORED_ITEM)
            .where(QaScore.release_id == release_id, QaScore.check == check, *here)
        )
        flagged = base.where(_within(check, limit))
        steps = LEVELS[check]
        row = db.execute(
            select(*[func.coalesce(func.sum(case((_within(check, v), 1), else_=0)), 0) for v in steps])
            .select_from(QaScore)
            .join(ReleaseItem, _SCORED_ITEM)
            .where(QaScore.release_id == release_id, QaScore.check == check, ~judged, *here)
        ).one()
        out[check] = {
            "images": db.scalar(select(func.count()).select_from(flagged.where(~judged).subquery())) or 0,
            "let_be": db.scalar(select(func.count()).select_from(flagged.where(judged).subquery())) or 0,
            "limit": limit,
            "default": DEFAULTS[check],
            "hint": hint_of(check, limit),
            "levels": [[v, int(n or 0)] for v, n in zip(steps, row, strict=True)],
        }
    return out


def _model_counts(db: Session, release_id: str, op_id: str, counting: dict[str, float]) -> dict[str, Any]:
    """The model checks of an evaluation: per kind, the images still flagged, those let be, and the count at each
    level. Read over every image once for all of them, and once more over the few images let be, taken off."""
    wanted: list[tuple[str, Any]] = []  # (kind, condition), a kind's own threshold first and its levels after
    for kind in checks.MISTAKES:
        wanted.append((kind, checks.over(kind, counting)))
        wanted += [(kind, checks.over(kind, checks.at_level(kind, counting, v))) for v in checks.levels(kind)]
    inside = len(wanted)
    wanted.append(("shifted", checks.only_inside(counting)))  # its boxes all one in the other: often no mistake
    # the same check by how sure the model must be, at the overlap asked for
    wanted += [("shifted", checks.over("shifted", {**counting, "box_conf": c})) for c in checks.BOX_CONFS]
    # another class, by how far the two boxes must overlap, at the confidence asked for
    wanted += [("reclass", checks.over("reclass", {**counting, "class_iou": n})) for n in checks.CLASS_IOUS]
    base = (
        select(*[func.coalesce(func.sum(case((cond, 1), else_=0)), 0) for _, cond in wanted])
        .select_from(ItemPrediction)
        .join(ReleaseItem, ReleaseItem.item_id == ItemPrediction.item_id)
        .outerjoin(ItemRecheck, checks.SINCE)
        .where(ItemPrediction.op_id == op_id, ReleaseItem.release_id == release_id)
    )
    every = [int(n) for n in db.execute(base).one()]
    kept = [0] * len(wanted)
    for kind in checks.MISTAKES:
        same = and_(
            QaDismissal.item_id == ReleaseItem.item_id,
            QaDismissal.revision_id == ReleaseItem.revision_id,
            QaDismissal.check == kind,
        )
        judged = db.execute(base.join(QaDismissal, same)).one()
        kept = [int(n) if of == kind else was for n, was, (of, _) in zip(judged, kept, wanted, strict=True)]
    left = [n - gone for n, gone in zip(every, kept, strict=True)]
    found: dict[str, Any] = {"levels": {}, "shifted_inside": left[inside]}
    more = inside + 1 + len(checks.BOX_CONFS)
    found["box_confs"] = [[c, n] for c, n in zip(checks.BOX_CONFS, left[inside + 1 : more], strict=True)]
    found["class_ious"] = [[o, n] for o, n in zip(checks.CLASS_IOUS, left[more:], strict=True)]
    at = 0
    for kind in checks.MISTAKES:
        steps = checks.levels(kind)
        found[kind], found[f"{kind}_let_be"] = left[at], kept[at]
        found["levels"][kind] = [[v, n] for v, n in zip(steps, left[at + 1 : at + 1 + len(steps)], strict=True)]
        at += 1 + len(steps)
    return found


def summary(
    db: Session, release: Release, counting: dict[str, float] | None = None, at: dict[str, float] | None = None,
    basis: str = "", least: dict[str, float] | None = None, only_run: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """The checks of a release: how many images each found (and how many were let be), and the evaluations that
    can add the model's view: counted at ``counting`` (FiftyOne's thresholds unless asked for others), and at each of
    ``checks.levels`` beside, so the screen shows how the counts move with the threshold.

    ``runs``: the 오토라벨 runs that can be the basis instead (``findings.bases``). ``basis``: one of them: ``run`` is
    then what it found (at ``least``: how doubtful, by check), and ``only_run`` counts the rule checks on its images
    only. While its many images are first held against these labels ``run["judging"]`` says how far that is."""
    counting = counting or checks.rule()
    at = at or dict(DEFAULTS)
    done = run(db, release)
    from . import drafts, findings  # noqa: PLC0415  (they read the checks)

    found_run, within = None, None
    if basis:
        run_ = findings.basis(db, release, basis)
        judging = findings.ready(db, release, run_)
        found_run = {**findings.counts(db, release, run_, least), "kind": run_.kind, "judging": judging}
        within = findings.touched(run_.id) if only_run else None
    counts = check_counts(db, release.id, within)
    scored = _scored_counts(db, release.id, at, within)  # the box checks at the thresholds asked for
    draft = release if release.status == "draft" else None
    filling = checks.ready(db, release)  # what the evaluations found, on the labels as they are now
    evaluations = []
    for check in checks.release_checks(db, release):
        found = _model_counts(db, release.id, check["id"], counting)
        evaluations.append({**check, **found, "precision": checks.precision(db, check["id"])})
    return {
        "release_id": release.id,
        "computed_at": iso(done.computed_at),
        "checks": [
            {
                "id": cid,
                **meta,
                "images": counts.get(cid, (0, 0))[0],
                "let_be": counts.get(cid, (0, 0))[1],
                **scored.get(cid, {}),  # a box check: at the threshold asked for, with its levels
            }
            for cid, meta in CHECKS.items()
        ],
        "evaluations": evaluations,
        "pending": checks.pending(db, release),  # evaluations still going: the model's view comes when they end
        # the thresholds counted at, and FiftyOne's
        "rule": {**{k: counting[k] for k in checks.DEFAULT_RULE}, "defaults": checks.DEFAULT_RULE},
        "filling": filling,  # still being worked out: how far
        "runs": findings.bases(db, release),
        "run": found_run,
        # the work in progress itself: how many images it changed, and those with something put in that nobody saw
        "draft": {"edited": drafts.edited_count(db, draft), "left": findings.left(db, draft)["images"]} if draft else None,
    }


def _revision_boxes(db: Session, revision_ids: set[str]) -> dict[str, list[list[float]]]:
    from .catalog_models import LabelRevision

    found: dict[str, list[list[float]]] = {}
    ids = list(revision_ids)
    for start in range(0, len(ids), 500):
        rows = db.execute(
            select(LabelRevision.id, LabelRevision.boxes).where(LabelRevision.id.in_(ids[start : start + 500]))
        )
        found.update({rid: boxes or [] for rid, boxes in rows})
    return found


def scored_items(release_id: str, check: str, limit: float) -> Any:
    """SQL: the images a box check finds at this threshold."""
    return select(QaScore.item_id).where(QaScore.release_id == release_id, QaScore.check == check, _within(check, limit))


def _at_limit(labels: list[list[float]], check: str, limit: float) -> list[int]:
    return sorted(int(i) for i, value, _ in labels if passes(check, value, limit))


def of_classes(
    db: Session, release_id: str, check: str, classes: set[int], at: dict[str, float] | None = None
) -> dict[int, list[int]]:
    """The images a rule check flagged for a label of one of ``classes``, each with those labels (indices). An
    image flagged with no label (nobody labelled it) has no class, so it is never one of them. A box check at the
    threshold in ``at``."""
    if check in DEFAULTS:
        limit = (at or DEFAULTS)[check]
        rows = [
            (item_id, _at_limit(labels or [], check, limit), revision_id)
            for item_id, labels, revision_id in db.execute(
                select(QaScore.item_id, QaScore.labels, ReleaseItem.revision_id)
                .join(ReleaseItem, _SCORED_ITEM)
                .where(QaScore.release_id == release_id, QaScore.check == check, _within(check, limit))
            )
        ]
    else:
        rows = db.execute(
            select(QaResult.item_id, QaResult.boxes, ReleaseItem.revision_id)
            .join(ReleaseItem, and_(ReleaseItem.release_id == QaResult.release_id, ReleaseItem.item_id == QaResult.item_id))
            .where(QaResult.release_id == release_id, QaResult.check == check)
        ).all()
    revisions = _revision_boxes(db, {rid for _, _, rid in rows if rid})
    found: dict[int, list[int]] = {}
    for item_id, flagged_boxes, revision_id in rows:
        boxes = revisions.get(revision_id, [])
        mine = [i for i in flagged_boxes or [] if 0 <= i < len(boxes) and boxes[i] and int(boxes[i][0]) in classes]
        if mine:
            found[item_id] = mine
    return found


def flagged(
    db: Session, release_id: str, check: str, item_ids: list[int], at: dict[str, float] | None = None
) -> dict[int, dict[str, Any]]:
    """For a page of images: which labels the check flagged and its note (a box check at the threshold in ``at``, told
    as ``limit``: a screen that fixes labels judges them again as they change)."""
    if not item_ids:
        return {}
    limit = {"limit": (at or DEFAULTS)[check]} if check in DEFAULTS else {}
    if check in DEFAULTS and at is not None and at[check] != DEFAULTS[check]:
        release = db.get(Release, release_id)
        space = db.get(LabelSpace, release.label_space_id) if release else None
        names = {int(c["id"]): c["name"] for c in (space.classes if space else [])}
        rows = db.execute(
            select(QaScore.item_id, QaScore.labels, ReleaseItem.revision_id)
            .join(ReleaseItem, _SCORED_ITEM)
            .where(QaScore.release_id == release_id, QaScore.check == check, QaScore.item_id.in_(item_ids))
        ).all()
        revisions = _revision_boxes(db, {rid for *_, rid in rows if rid})
        out = {}
        for item_id, labels, revision_id in rows:
            boxes = revisions.get(revision_id, [])
            measured = {c: {} for c in DEFAULTS}
            measured[check] = {int(i): (value, int(partner)) for i, value, partner in labels or []}
            found = _flags(boxes, 1, 1, set(), "detect", names, measured, at).get(check)
            if found:
                out[item_id] = {"check": check, "boxes": found[0], "note": found[1][:255], **limit}
        return out
    rows = db.scalars(
        select(QaResult).where(QaResult.release_id == release_id, QaResult.check == check, QaResult.item_id.in_(item_ids))
    )
    return {r.item_id: {"check": check, "boxes": r.boxes, "note": r.note, **limit} for r in rows}


def is_fresh(db: Session, release: Release) -> bool:
    """The rule checks have run on the release's labels as they are now."""
    done = db.get(QaRun, release.id)
    return done is not None and done.fingerprint == _fingerprint(db, release)


def groups(db: Session, release_id: str) -> dict[str, int]:
    """Images the rule checks flag, by group (an image flagged twice counts once), and in all; what someone
    let be ("문제 없음") is left out."""
    distinct = (
        _in_release(release_id)
        .with_only_columns(func.count(func.distinct(QaResult.item_id)))
        .where(~checks.let_be(QaResult.check, QaResult.item_id, ReleaseItem.revision_id))
    )
    out = {}
    for group in ("missing", "wrong", "boxes"):
        ids = [cid for cid, meta in CHECKS.items() if meta["group"] == group]
        out[group] = db.scalar(distinct.where(QaResult.check.in_(ids))) or 0
    out["any"] = db.scalar(distinct) or 0
    return out


def judgements(db: Session, release_id: str, check: str, item_ids: list[int]) -> dict[int, dict[str, Any]]:
    """For a page of images: the "문제 없음" kept for this check on the release's labels of each."""
    if not item_ids:
        return {}
    rows = db.execute(
        select(QaDismissal, User.username)
        .join(
            ReleaseItem,
            and_(ReleaseItem.item_id == QaDismissal.item_id, ReleaseItem.revision_id == QaDismissal.revision_id),
        )
        .outerjoin(User, User.id == QaDismissal.created_by)
        .where(ReleaseItem.release_id == release_id, QaDismissal.check == check, QaDismissal.item_id.in_(item_ids))
    ).all()
    return {d.item_id: {"note": d.note, "by": name, "at": iso(d.created_at)} for d, name in rows}


def let_be(
    db: Session,
    user: User,
    release: Release,
    item_id: int,
    check: str,
    note: str = "",
    undo: bool = False,
    revision_id: int | None = None,
) -> dict:
    """Judge what a check flagged on this image right ("문제 없음"), or take that back. Kept for the image's labels
    as they are in this release: the next version keeps it while the labels stay the same. ``revision_id``: the labels
    looked at, when they are those of the dataset's work in progress (the image was fixed there): kept for them too,
    or the work in progress would ask again."""
    from .drafts import draft_of  # noqa: PLC0415  (it reads the checks)
    from .findings import CHECKS as BY_RUNS  # noqa: PLC0415  (it reads the checks)

    if check not in CHECKS and check not in BY_RUNS and check not in checks.FOUND:
        raise ServiceError(400, "그런 검사가 없습니다.")
    member = db.get(ReleaseItem, (release.id, item_id))
    if member is None:
        raise ServiceError(404, "이 버전에 없는 이미지입니다.")
    of = [member.revision_id]
    if revision_id is not None and revision_id != member.revision_id:
        draft = draft_of(db, release.dataset_id)
        fixed = db.get(ReleaseItem, (draft.id, item_id)) if draft else None
        if fixed is not None and fixed.revision_id == revision_id:  # else: fixed again since, by someone else
            of.append(revision_id)
    kept = [db.get(QaDismissal, (item_id, check, r)) for r in of]
    if undo:
        for found in filter(None, kept):
            db.delete(found)
        if any(kept):
            audit(db, user.id, "ui", "qa.undo", release.id, item=item_id, check=check)
        db.flush()
        return {"item_id": item_id, "check": check, "let_be": None}
    for revision, found in zip(of, kept, strict=True):
        if found is None:
            found = QaDismissal(item_id=item_id, check=check, revision_id=revision, dataset_id=release.dataset_id)
            db.add(found)
        found.note = note.strip()[:255]
        found.created_by, found.created_at = user.id, utcnow()
    audit(db, user.id, "ui", "qa.let_be", release.id, item=item_id, check=check)
    db.flush()
    judged = {"note": found.note, "by": user.username, "at": iso(found.created_at)}
    return {"item_id": item_id, "check": check, "let_be": judged}


def fill_runs(db: Session, limit: int = 1) -> int:
    """Label checks of finished versions run ahead (the Hub's background loop, one at a time): the 검수 tab of even
    a large version then opens at once. A finished version never changes; one checked under older rules is checked
    again when it is opened."""
    from .catalog_models import Release as Version

    half = QaRun.fingerprint.startswith(WRITING)  # left so by a Hub that stopped
    waiting = db.scalars(
        select(Version)
        .where(Version.status == "ready", Version.deleted_at.is_(None))
        .where(~select(QaRun.release_id).where(QaRun.release_id == Version.id, ~half).exists())
        .order_by(Version.created_at.desc())
        .limit(limit)
    ).all()
    for release in waiting:
        run(db, release)
        db.commit()
    return len(waiting)
