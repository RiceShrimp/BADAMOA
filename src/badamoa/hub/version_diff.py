"""What changed from one version to another, in one way for every screen that says it: the work in progress against its
base, a version against the one before it, any two versions side by side.

Labels are paired by overlap (``label_diff``): added, removed, moved, given another class. Classes are matched by name,
so the same labels written under another list of classes are no change, a renamed class shows as one class for another
and a dropped one as labels removed.

Versions do not change, so what was worked out for two of them is kept (``VersionDiff``), with a row for each image
whose labels changed (``VersionDiffItem``): the list of those images is then a look-up. For a work in progress it is
worked out each time."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any, NamedTuple

from sqlalchemy import and_, delete, func, insert, select
from sqlalchemy.orm import Session, aliased

from . import label_diff
from .catalog_models import LabelRevision, LabelSpace, Release, ReleaseItem, VersionDiff, VersionDiffItem
from .db import insert_new, write_lock
from .models import User
from .services import ServiceError

KINDS = ("added", "removed", "moved", "reclassed")
# and of whole images: only in the later one, only in the earlier one, in both but in another split
IMAGES = ("in", "out", "split")
LOST = 1_000_000  # a class of the earlier version the later one has not: its number there, past any of its own


class Pair(NamedTuple):
    """An image in both whose label records differ: the earlier labels in the later version's class numbers."""

    item: int
    before: list[list[float]]
    after: list[list[float]]
    hidden_before: list[list[float]]
    hidden_after: list[list[float]]
    states: tuple[str, str]
    by: str | None


def _numbers(db: Session, before: Release, after: Release) -> tuple[dict[int, int] | None, dict[int, str]]:
    """The earlier version's class numbers in the later one's (None: the same), and what each number is called."""
    old, new = db.get(LabelSpace, before.label_space_id), db.get(LabelSpace, after.label_space_id)
    names = {int(c["id"]): str(c["name"]) for c in (new.classes if new else [])}
    if old is None or before.label_space_id == after.label_space_id:
        return None, names
    ids = {name: number for number, name in reversed(names.items())}
    mapping = {int(c["id"]): ids.get(str(c["name"]), LOST + int(c["id"])) for c in old.classes}
    names |= {LOST + int(c["id"]): str(c["name"]) for c in old.classes if str(c["name"]) not in ids}
    return (None if all(a == b for a, b in mapping.items()) else mapping), names


def _renumber(labels: list[list[float]], mapping: dict[int, int] | None) -> list[list[float]]:
    if mapping is None:
        return labels
    return [[mapping.get(int(b[0]), int(b[0])), *b[1:]] for b in labels]


def pairs(db: Session, before: Release, after: Release, item_ids: list[int] | None = None) -> Iterator[Pair]:
    mapping, _ = _numbers(db, before, after)
    a, b = aliased(ReleaseItem), aliased(ReleaseItem)
    ra, rb = aliased(LabelRevision), aliased(LabelRevision)
    query = (
        select(a.item_id, rb.boxes, ra.boxes, rb.hidden, ra.hidden, b.state, a.state, ra.created_by)
        .join(b, and_(b.item_id == a.item_id, b.release_id == before.id))
        .join(ra, ra.id == a.revision_id)
        .join(rb, rb.id == b.revision_id)
        .where(a.release_id == after.id, a.revision_id != b.revision_id)
    )
    if item_ids is not None:
        query = query.where(a.item_id.in_(item_ids))
    for item, was, now, hid, hides, state, state_now, by in db.execute(query.execution_options(yield_per=2000)):
        yield Pair(
            item, _renumber(was or [], mapping), now or [], _places(hid, mapping), hides or [], (state, state_now), by
        )


def _places(hidden: list[list[float]] | None, mapping: dict[int, int] | None) -> list[list[float]]:
    """Places to hide in the later version's numbers; one of a class that is gone is of no class there (-1)."""
    if not hidden or mapping is None:
        return hidden or []
    return [[-1 if (n := mapping.get(int(p[0]), int(p[0]))) >= LOST else n, *p[1:]] for p in hidden]


def of_pair(pair: Pair) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """What changed in one image: its labels, and its places to hide that came or went."""
    same = pair.before == pair.after
    found = {kind: [] for kind in KINDS} if same else label_diff.diff(pair.before, pair.after)
    if not (pair.hidden_before or pair.hidden_after):
        return found, {"added": 0, "removed": 0}
    return found, label_diff.places(pair.hidden_before, pair.hidden_after)


def counts(pair: Pair) -> dict[str, int]:
    """For a thumbnail: how many labels of each kind, and places to hide when any came or went."""
    found, places = of_pair(pair)
    both = places["added"] + places["removed"]
    return {**label_diff.counts(found), **({"hidden": both} if both else {})}


def _both(before: Release, after: Release) -> tuple[Any, Any]:
    mine, theirs = aliased(ReleaseItem), aliased(ReleaseItem)
    return mine, theirs


def _only(one: Release, other: Release) -> Any:
    """The images of ``one`` that are not in ``other`` (SQL)."""
    mine, theirs = _both(other, one)
    there = select(theirs.item_id).where(theirs.release_id == other.id, theirs.item_id == mine.item_id).exists()
    return select(mine.item_id).where(mine.release_id == one.id, ~there)


def _resplit(before: Release, after: Release) -> Any:
    mine, theirs = _both(before, after)
    joined = select(mine.item_id).join(theirs, and_(theirs.item_id == mine.item_id, theirs.release_id == before.id))
    return joined.where(mine.release_id == after.id, mine.split != theirs.split)


def work_out(db: Session, before: Release, after: Release) -> tuple[dict[str, Any], list[dict[str, int]], int]:
    """What changed, a row for each image whose labels did, and how many label records differ in all."""
    _, names = _numbers(db, before, after)
    boxes, images, states, reclassed, editors = Counter(), Counter(), Counter(), Counter(), Counter()
    hiding = {"added": 0, "removed": 0, "images": 0}
    rows, records, changed = [], 0, 0
    for pair in pairs(db, before, after):
        records += 1
        found, places = of_pair(pair)
        both = places["added"] + places["removed"]
        if both:
            hiding = {"images": hiding["images"] + 1, **{k: hiding[k] + places[k] for k in ("added", "removed")}}
        for kind in KINDS:
            boxes[kind] += len(found[kind])
            images[kind] += 1 if found[kind] else 0
        for i, j in found["reclassed"]:
            old, new = int(pair.before[i][0]), int(pair.after[j][0])
            reclassed[(names.get(old, str(old)), names.get(new, str(new)))] += 1
        other = pair.states[0] != pair.states[1]
        if other:
            states[pair.states] += 1
        if pair.by:
            editors[pair.by] += 1
        if both or other or any(found.values()):
            changed += 1
            rows.append({"item_id": pair.item, **{k: len(found[k]) for k in KINDS}, "hidden": both})
    people = dict(db.execute(select(User.id, User.username).where(User.id.in_(list(editors)))).all()) if editors else {}

    def many(query: Any) -> int:
        return db.scalar(select(func.count()).select_from(query.subquery())) or 0

    old, new = db.get(LabelSpace, before.label_space_id), db.get(LabelSpace, after.label_space_id)
    was, now = [str(c["name"]) for c in (old.classes if old else [])], [str(c["name"]) for c in (new.classes if new else [])]
    return (
        {
            "images": changed,
            "boxes": {kind: boxes[kind] for kind in KINDS},
            "images_by_kind": {kind: images[kind] for kind in KINDS},
            "hidden": hiding,  # places to hide that came and went, and on how many images
            "class_changes": [{"from": a, "to": b, "count": n} for (a, b), n in reclassed.most_common(20)],
            "states": [{"from": a, "to": b, "count": n} for (a, b), n in states.most_common()],
            "editors": [{"name": people.get(uid, "?"), "images": n} for uid, n in editors.most_common()],
            # images only in the later one, only in the earlier one, and in another split
            "items": {
                "in": many(_only(after, before)),
                "out": many(_only(before, after)),
                "split": many(_resplit(before, after)),
            },
            "classes": {"added": [n for n in now if n not in was], "removed": [n for n in was if n not in now]},
        },
        rows,
        records,
    )


# ---- kept for two versions ---------------------------------------------------------------------------------------


def _key(before: Release, after: Release) -> str:
    return f"{before.digest}:{after.digest}"


def _fixed(release: Release) -> bool:
    """It does not change any more, and says what it is."""
    return release.status == "ready" and bool(release.digest)


def kept(db: Session, before: Release, after: Release) -> dict[str, Any] | None:
    row = db.get(VersionDiff, (before.id, after.id))
    return row.data if row is not None and row.key == _key(before, after) else None


def between(db: Session, before: Release, after: Release) -> dict[str, Any]:
    """What changed from one to the other; of two versions, kept from now on. Commits what it keeps."""
    if not (_fixed(before) and _fixed(after)):
        return work_out(db, before, after)[0]
    if (data := kept(db, before, after)) is not None:
        return data
    data, rows, _ = work_out(db, before, after)
    pair = {"before_id": before.id, "after_id": after.id}
    alone = not db.in_nested_transaction()
    write_lock(db)
    for table in (VersionDiffItem, VersionDiff):
        db.execute(delete(table).where(table.before_id == before.id, table.after_id == after.id))
    for start in range(0, len(rows), 5000):
        db.execute(insert(VersionDiffItem), [{**pair, **row} for row in rows[start : start + 5000]])
    insert_new(db, VersionDiff, [{**pair, "key": _key(before, after), "data": data}], ["before_id", "after_id"])
    if alone:
        db.commit()
    return data


def picked(db: Session, release: Release, versus: Release, kind: str) -> Any:
    """The images of ``release`` that changed this way against ``versus`` (SQL, or a list of ids), whichever of the two
    is the later: "" any label · added · removed · moved · reclassed · hidden · in or out (images the other one has
    not) · split."""
    if kind in ("in", "out"):
        return _only(release, versus)
    if kind == "split":
        return _resplit(versus, release)
    if kind not in ("", "hidden", *KINDS):
        raise ServiceError(400, f"changed는 {', '.join((*KINDS, 'hidden', *IMAGES))} 중 하나여야 합니다.")
    if not (_fixed(versus) and _fixed(release)):
        rows = work_out(db, versus, release)[1]
        return [row["item_id"] for row in rows if not kind or row[kind]]
    between(db, versus, release)
    found = select(VersionDiffItem.item_id).where(
        VersionDiffItem.before_id == versus.id, VersionDiffItem.after_id == release.id
    )
    return found.where(getattr(VersionDiffItem, kind) > 0) if kind else found


def of_items(db: Session, before: Release, after: Release, item_ids: list[int]) -> dict[int, dict[str, int]]:
    """For a page of images: how many of each one's labels changed, by kind."""
    return {pair.item: counts(pair) for pair in pairs(db, before, after, item_ids)} if item_ids else {}


def of_item(db: Session, before: Release, after: Release, item_id: int) -> dict[str, Any] | None:
    """For the image view: the earlier labels as the later version would write them, to lay beside its own. None when
    the image is not in the earlier version."""
    there = db.get(ReleaseItem, (before.id, item_id))
    old = db.get(LabelRevision, there.revision_id) if there is not None else None
    if old is None:
        return None
    mapping, names = _numbers(db, before, after)
    boxes = _renumber(old.boxes or [], mapping)
    gone = sorted({int(b[0]) for b in boxes if int(b[0]) >= LOST})
    return {
        "release_id": before.id,
        "version": before.version,
        "revision_id": old.id,
        "rev": old.rev,
        "state": there.state,
        "split": there.split,
        "boxes": boxes,
        "hidden": _places(old.hidden, mapping),
        "gone_classes": [{"id": n, "name": names.get(n, str(n))} for n in gone],  # this version has not
    }
