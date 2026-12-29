"""What is known of images besides their labels (``core.image_info``): their camera, site, when they were taken and
where their labels came from. It comes with an imported folder (``apply``, chunk by chunk) or is put onto a version
registered before from a file (``put_on``); it is the images', so every version of the project that holds them has it.
"""

from __future__ import annotations

import posixpath
import time
from collections import Counter
from datetime import datetime
from typing import Any

from sqlalchemy import bindparam, func, select, update
from sqlalchemy.orm import Session

from badamoa.core import image_info

from . import services
from .catalog_models import Item, LabelRevision, Release, ReleaseItem, StorageLocation
from .db import write_lock
from .models import User
from .services import ServiceError

STEP = 2000  # images written before others get the database
BATCH = 5000  # read at once
MAX_BYTES = 256 * 1024**2


def _changes(info: dict[str, Any], item: Any) -> tuple[dict[str, Any], bool]:
    """What of a row is new for the image (an ``Item`` or a row of its columns), as its columns take it; and whether
    its camera was left alone: an image taken from a video keeps the video's name, or its pictures would fall apart."""
    out: dict[str, Any] = {}
    film = item.frame_ms is not None and "frame_ms" not in info
    kept = False
    for name in ("camera", "site", "frame_ms"):
        if name not in info or info[name] == getattr(item, name):
            continue
        if name == "camera" and film:
            kept = True
            continue
        out[name] = info[name]
    if "taken_at" in info:
        taken = datetime.fromisoformat(info["taken_at"]) if info["taken_at"] else None
        if taken != item.taken_at:
            out["taken_at"] = taken
    return out, kept


def columns(info: dict[str, Any] | None) -> dict[str, Any]:
    """A new image's columns from what the folder's list says of it."""
    info = info or {}
    taken = info.get("taken_at")
    return {
        **{k: info[k] for k in ("camera", "site", "frame_ms") if k in info},
        **({"taken_at": datetime.fromisoformat(taken)} if taken else {}),
    }


def apply(item: Item, info: dict[str, Any] | None) -> bool:
    """Of an image there already, what the folder's list says of it. Returns whether its camera was left alone."""
    if not info:
        return False
    new, kept = _changes(info, item)
    for name, value in new.items():
        setattr(item, name, value)
    return kept


# ---- onto a version registered before -----------------------------------------------------------------


def _rows(db: Session, release_id: str, *what: Any):
    query = (
        select(*what)
        .select_from(ReleaseItem)
        .join(Item, Item.id == ReleaseItem.item_id)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
        .where(ReleaseItem.release_id == release_id)
        .order_by(ReleaseItem.item_id)
        .execution_options(yield_per=BATCH)
    )
    return db.execute(query)


class _Finder:
    """Which row of a list an image has: by its hash or number, by its path (in its folder or in full), else by its
    file name when only one image of the version and one row have it."""

    def __init__(self, db: Session, release_id: str, listed: image_info.Listed) -> None:
        self.roots = {loc.id: image_info.plain(loc.root).rstrip("/") for loc in db.scalars(select(StorageLocation))}
        self.by_sha: dict[str, int] = {}
        self.by_id: dict[int, int] = {}
        self.by_path: dict[str, int] = {}
        self.over: list[int] = []  # rows a later one with the same name takes the place of
        for n, row in enumerate(listed.rows):  # listed twice: the later row counts
            for index, key in ((self.by_sha, row.sha256), (self.by_id, row.item_id), (self.by_path, row.file)):
                if key:
                    if key in index:
                        self.over.append(index[key])
                    index[key] = n
                    break
        # rows named by hash or number may name a path too: that of another version's file, of no use here
        self.found: set[int] = set()
        # rows an image has besides the one that counts for it: listed twice, not listed in vain
        again = list(self.over)
        found_names: Counter[str] = Counter()
        for r in _rows(db, release_id, Item.id, Item.sha256, Item.rel_path, Item.location_id):
            if ns := self._all(r):
                self.found.add(ns[0])
                again += ns[1:]
                found_names[posixpath.basename(r.rel_path)] += 1
        self.again = {n for n in again if n not in self.found}
        rows = Counter(posixpath.basename(path) for path, n in self.by_path.items() if n not in self.found)
        self.by_name = {
            posixpath.basename(path): n for path, n in self.by_path.items() if n not in self.found and n not in self.again
        }
        self.named: Counter[str] = Counter()
        for r in _rows(db, release_id, Item.id, Item.sha256, Item.rel_path, Item.location_id):
            name = posixpath.basename(r.rel_path)
            if name in self.by_name and self._exact(r) is None:
                self.named[name] += 1
        self.several = [name for name in self.by_name if self.named[name] and (self.named[name] > 1 or rows[name] > 1)]
        for name in self.several:
            del self.by_name[name]
        for name, n in self.by_name.items():  # the name alone of an image listed by its path (or hash) too
            if "/" not in listed.rows[n].file and not self.named[name] and found_names[name] == 1:
                self.again.add(n)

    @property
    def twice(self) -> int:
        return len(self.again)

    def _all(self, r: Any) -> list[int]:
        """The rows that name this image for sure, the one that counts first."""
        root = self.roots.get(r.location_id or "")
        found = [
            index[key]
            for index, key in (
                (self.by_sha, r.sha256),
                (self.by_id, r.id),
                (self.by_path, r.rel_path),
                (self.by_path, f"{root}/{r.rel_path}"),
            )
            if index and key in index
        ]
        return list(dict.fromkeys(found))

    def _exact(self, r: Any) -> int | None:
        return next(iter(self._all(r)), None)

    def of(self, r: Any) -> int | None:
        n = self._exact(r)
        if n is None and (n := self.by_name.get(posixpath.basename(r.rel_path))) is not None:
            self.found.add(n)
        return n


def put_on(db: Session, user: User, release_id: str, data: bytes, dry_run: bool = False, via: str = "api") -> dict[str, Any]:
    """Put a list (``image_info.csv`` / ``.json``) onto the images of a version. ``dry_run``: only what it would do.

    Returns what did not fit (``image_info.told``) with ``changed``: images something is new for, and how many got
    each field."""
    from . import catalog  # noqa: PLC0415  (it uses this module too)

    release = catalog.get_release(db, release_id)
    if release.status == "building":
        raise ServiceError(409, "아직 등록 중인 버전입니다. 끝난 뒤에 넣으세요.")
    try:
        listed = image_info.parse(data)
    except image_info.BadList as e:
        raise ServiceError(400, f"이미지 정보 목록을 읽지 못했습니다. {e}") from e
    finder = _Finder(db, release.id, listed)
    images, films, changed = 0, 0, 0
    fields: Counter[str] = Counter()
    items: list[tuple[int, dict[str, Any]]] = []
    labels: dict[int, str] = {}
    what = (
        Item.id, Item.sha256, Item.rel_path, Item.location_id, Item.camera, Item.site, Item.taken_at, Item.frame_ms,
        LabelRevision.id.label("revision_id"), LabelRevision.origin,
    )  # fmt: skip
    for r in _rows(db, release.id, *what):
        if (n := finder.of(r)) is None:
            continue
        images += 1
        info = listed.rows[n].info
        new, kept = _changes(info, r)
        films += kept
        if new:
            items.append((r.id, new))
            fields.update(list(new))
        if "label_source" in info and info["label_source"] != (r.origin or ""):
            labels[r.revision_id] = info["label_source"]
            fields["label_source"] += 1
            new = {**new, "label_source": ""}
        changed += bool(new)
    several = set(finder.several)
    unmatched = [
        row.called
        for n, row in enumerate(listed.rows)
        if n not in finder.found and n not in finder.again and posixpath.basename(row.file) not in several
    ]
    said = image_info.told(listed, images=images, unmatched=unmatched, several=finder.several, twice=finder.twice)
    result = {**said, **({"films": films} if films else {}), "fields": dict(fields)}
    result["words"] = image_info.in_words(result)
    result["changed"] = changed
    if dry_run or not (items or labels):
        return result
    _write_items(db, items)
    _write_origins(db, labels)
    refresh(db, [i for i, _ in items], release)
    services.audit(db, user.id, via, "release.info", release.id, images=len(items), labels=len(labels))
    return result


def _write_items(db: Session, items: list[tuple[int, dict[str, Any]]]) -> None:
    table = Item.__table__
    kinds: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for item_id, new in items:
        kinds.setdefault(tuple(sorted(new)), []).append({"at": item_id, **{f"new_{k}": v for k, v in new.items()}})
    for names, rows in kinds.items():
        change = update(table).where(table.c.id == bindparam("at")).values({n: bindparam(f"new_{n}") for n in names})
        for start in range(0, len(rows), STEP):
            _step(db, change, rows[start : start + STEP])


def _write_origins(db: Session, labels: dict[int, str]) -> None:
    table = LabelRevision.__table__
    change = update(table).where(table.c.id == bindparam("at")).values(origin=bindparam("said"))
    rows = [{"at": revision_id, "said": said} for revision_id, said in labels.items()]
    for start in range(0, len(rows), STEP):
        _step(db, change, rows[start : start + STEP])


def _step(db: Session, change: Any, rows: list[dict[str, Any]]) -> None:
    """A few thousand rows at a time: held in one go, some hundred thousand keep the Hub's other writes waiting."""
    write_lock(db)
    db.connection().execute(change, rows)
    db.commit()
    time.sleep(0.01)


# ---- what versions say of it ----------------------------------------------------------------------------


def of_release(db: Session, release_id: str) -> dict[str, Any]:
    """The cameras and sites a version's images have, and where their labels came from, for its statistics."""
    out: dict[str, Any] = {}
    for name in ("site", "camera"):
        column = getattr(Item, name)
        values = db.scalars(
            select(column)
            .join(ReleaseItem, ReleaseItem.item_id == Item.id)
            .where(ReleaseItem.release_id == release_id)
            .distinct()
        )
        out[f"{name}s"] = sorted(v for v in values if v)
    origins = db.execute(
        select(LabelRevision.origin, func.count())
        .join(ReleaseItem, ReleaseItem.revision_id == LabelRevision.id)
        .where(ReleaseItem.release_id == release_id, LabelRevision.origin != "")
        .group_by(LabelRevision.origin)
    ).all()
    if origins:
        out["label_sources"] = {name: count for name, count in sorted(origins)}
    return out


def refresh(db: Session, item_ids: list[int], release: Release) -> None:
    """The statistics of every version that holds these images (and of ``release``) say their cameras again."""
    holding = {release.id}
    for start in range(0, len(item_ids), 900):
        part = item_ids[start : start + 900]
        holding.update(db.scalars(select(ReleaseItem.release_id).where(ReleaseItem.item_id.in_(part)).distinct()))
    for release_id in holding:
        held = db.get(Release, release_id)
        if held is None or held.status == "building":
            continue
        stats = {k: v for k, v in (held.stats or {}).items() if k != "label_sources"}
        held.stats = {**stats, **of_release(db, release_id)}
        db.commit()


def cameras(db: Session, release_id: str) -> list[dict[str, Any]]:
    """A version's cameras with how many images each has ("" those of none known), for picking some of many."""
    rows = db.execute(
        select(Item.camera, func.count(Item.id), func.min(Item.site))
        .join(ReleaseItem, ReleaseItem.item_id == Item.id)
        .where(ReleaseItem.release_id == release_id)
        .group_by(Item.camera)
        .order_by(Item.camera)
    )
    return [{"name": name, "images": count, "site": site or ""} for name, count, site in rows]
