"""Dividing a version's images into train · val · test, in one way wherever it is done: 버전으로 확정, 새 버전, the API,
MCP and a pipeline's 버전 확정.

By a ratio, by hand, or both: the ratio deals the images out, what was chosen by hand stays as chosen. Either goes image
by image or by the groups the images really have — the video or camera they are from, their site, their folder. A group
is never cut in two: frames of one video are nearly alike, and with some in train and some in val the score says nothing.

How the ratio is kept (``deal``). An image has its place by a hash of its content (a group by its name), and a split
takes the first ones up to its number, so 120 images at 80/10/10 are 96/12/12 — not what a coin thrown for each comes to
(105/6/9 it was). What was divided before stays where it is: only as many move as the ratio asks for, the last taken
first. So an image keeps its side when more come in. Groups cannot always meet a ratio: then the real shares are said.

What a version was divided by is kept with it (``Release.division``), and an image that comes in later without a split
goes where it was before, or where its group is (``inherited``)."""

from __future__ import annotations

import hashlib
import posixpath
from collections import Counter
from functools import lru_cache
from typing import Any, NamedTuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .catalog_models import Dataset, Item, Release, ReleaseItem
from .services import ServiceError

SPLITS = ("train", "val", "test")
BY = ("camera", "site", "folder")
WORDS = {"camera": "카메라", "site": "사이트", "folder": "폴더"}
LISTED = 1000  # groups sent to a screen; the ratio deals with all of them
STEP = 5000


class Member(NamedTuple):
    """An image as it is in the version, before anything is divided."""

    split: str
    labelled: bool


class Wanted(NamedTuple):
    ratios: tuple[tuple[str, float], ...]  # shares adding up to 1; empty: only what is chosen by hand
    by: str | None  # a group of ``BY``, "" image by image, None: by video where the images are from videos
    groups: dict[str, str]  # chosen by hand: group → split ("" leaves it undivided)
    keep: bool  # images that have a split stay in it whatever the ratio: only the rest is dealt out


def ratios_of(split: Any) -> tuple[tuple[str, float], ...]:
    if not split:
        return ()
    try:
        values = [(name, float(split.get(name) or 0)) for name in SPLITS]
    except (AttributeError, TypeError, ValueError) as e:
        raise ServiceError(400, "split 비율은 숫자여야 합니다.") from e
    total = sum(v for _, v in values)
    if any(v < 0 for _, v in values) or not 0 < total < float("inf"):
        raise ServiceError(400, "split 비율은 0 이상이고, 합이 0보다 커야 합니다.")
    return tuple((name, v / total) for name, v in values if v > 0)


def clean(wanted: dict[str, Any] | None) -> Wanted | None:
    """``{"ratios": {"train": 80, …}, "by": "camera" | "site" | "folder" | "", "groups": {name: split}, "keep": bool}``,
    each of them optional; None and {} divide nothing."""
    if not wanted:
        return None
    if not isinstance(wanted, dict) or set(wanted) - {"ratios", "by", "groups", "keep"}:
        raise ServiceError(400, "나누는 방법은 ratios · by · groups · keep으로 적습니다.")
    by = wanted.get("by")
    if by not in (None, "", *BY):
        raise ServiceError(400, "split을 묶는 기준은 site, camera 또는 folder입니다.")
    groups = wanted.get("groups") or {}
    if not isinstance(groups, dict) or not set(groups.values()) <= {*SPLITS, ""}:
        raise ServiceError(400, "groups는 {묶음 이름: train · val · test 또는 빈 글자}입니다.")
    if groups and by == "":
        raise ServiceError(400, "묶음을 직접 고르려면 무엇으로 묶는지(by)를 적으세요.")
    ratios = ratios_of(wanted.get("ratios"))
    if not ratios and not groups:
        return None
    return Wanted(ratios, by, {str(k): v for k, v in groups.items()}, bool(wanted.get("keep")))


# ---- dealing out ---------------------------------------------------------------------------------


def _place(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


def targets(ratios: tuple[tuple[str, float], ...], images: int) -> dict[str, int]:
    """How many images each split is to have: whole numbers that add up, one at least while there are enough."""
    exact = {name: share * images for name, share in ratios}
    out = {name: int(value + 1e-9) for name, value in exact.items()}
    for name in sorted(exact, key=lambda n: (out[n] - exact[n], SPLITS.index(n)))[: images - sum(out.values())]:
        out[name] += 1
    if images >= len(out):
        for name in [n for n, count in out.items() if not count]:
            out[max(out, key=lambda n: out[n])] -= 1
            out[name] = 1
    return out


def deal(
    units: dict[str, int],
    ratios: tuple[tuple[str, float], ...],
    fixed: dict[str, str] | None = None,
    before: dict[str, str] | None = None,
) -> dict[str, str]:
    """A split for every unit (an image, or a group and how many images it has). ``fixed`` ones are where they are
    said to be. Those of ``before`` stay where they are as long as the ratio has room for them there."""
    fixed = {k: v for k, v in (fixed or {}).items() if k in units}
    out = dict(fixed)
    names = [name for name, _ in ratios]
    goal = targets(ratios, sum(units.values()))
    have = Counter()
    for key, split in fixed.items():
        have[split] += units[key]
    order = sorted((k for k in units if k not in fixed), key=_place)
    stay: dict[str, list[str]] = {}
    for key in order:
        if (split := (before or {}).get(key)) in names:
            stay.setdefault(split, []).append(key)
    for split, keys in stay.items():
        have[split] += sum(units[k] for k in keys)
        kept = set(keys)
        for key in reversed(keys):  # the last ones first, and never past the number asked for
            if have[split] - units[key] < goal[split]:
                continue
            kept.discard(key)
            have[split] -= units[key]
        out.update(dict.fromkeys(kept, split))
    free = [k for k in order if k not in out]
    main = max(ratios, key=lambda r: (r[1], -SPLITS.index(r[0])))[0]
    others = [n for n in SPLITS if n in names and n != main]  # val before test: a training needs that one first
    for split in others:
        for key in free:
            if 0 < units[key] <= goal[split] - have[split]:
                out[key] = split
                have[split] += units[key]
        free = [k for k in free if k not in out]
        short = goal[split] - have[split]
        # no group fits any more: one a little too big, when that comes nearer (the main split is not left with none)
        if short > 0 and (len(free) > 1 or (free and have[main])):
            nearest = min(free, key=lambda k: abs(units[k] - short))
            if abs(units[nearest] - short) < short or not have[split]:
                out[nearest] = split
                have[split] += units[nearest]
                free.remove(nearest)
    out.update(dict.fromkeys(free, main))
    for split in others:  # few and uneven groups: one left with none gets the smallest of a split with several
        if have[split] or not goal[split]:
            continue
        spare = [k for k in order if k in out and out[k] != split and k not in (before or {})]
        several = Counter(out[k] for k in spare)
        if spare := [k for k in spare if several[out[k]] > 1]:
            key = min(spare, key=lambda k: units[k])
            have[out[key]] -= units[key]
            have[split] += units[key]
            out[key] = split
    return out


# ---- a version's groups ------------------------------------------------------------------------------


def group_of(by: str, camera: str, site: str, rel_path: str) -> str:
    """The group an image is in ("": none is known). One straight in the dataset's folder is in "."."""
    if by == "folder":
        return posixpath.dirname(rel_path or "") or "."
    return (camera if by == "camera" else site) or ""


def _items(db: Session, ids: list[int]) -> dict[int, tuple[str, str, str, str]]:
    """image → its hash, camera (or video), site and path."""
    found = {}
    for start in range(0, len(ids), STEP):
        chunk = select(Item.id, Item.sha256, Item.camera, Item.site, Item.rel_path)
        for item_id, *said in db.execute(chunk.where(Item.id.in_(ids[start : start + STEP]))):
            found[item_id] = tuple(said)
    return found


class Outcome(NamedTuple):
    splits: dict[int, str]
    view: dict[str, Any]
    record: dict[str, Any]  # kept with the version (``Release.division``)


def work_out(
    db: Session, project_id: str, members: dict[int, Member], wanted: Wanted | None, *,
    films: bool = False, last: dict[str, Any] | None = None, groups: bool = True, look: str | None = None,
) -> Outcome:  # fmt: skip
    """Where every image goes and what to say of it. ``wanted`` None: as they are, with the groups there are to pick
    from (by ``look``, when one of those is asked for). ``films``: the images are from videos. ``last``: what the
    version they come from was divided by.
    ``groups``: list them (a screen does, a pipeline need not)."""
    items = _items(db, list(members))
    kinds = _kinds(items, films)
    by = wanted.by if wanted is not None else look
    if by is None:
        first = (last or {}).get("by")
        offered = [kind["by"] for kind in kinds]
        by = first if first in ("", *offered) and first is not None else ("camera" if films else "")
        if wanted is None and not by and offered:
            by = offered[0]
        if wanted is not None and wanted.groups and not by:
            by = offered[0] if offered else "folder"
    held: dict[str, list[int]] = {}
    alone: list[int] = []  # of no known group: each goes by itself
    for i, (_, camera, site, path) in items.items():
        name = group_of(by, camera, site, path) if by else ""
        if name:
            held.setdefault(name, []).append(i)
        else:
            alone.append(i)
    splits = {i: m.split for i, m in members.items()}
    unknown = []
    if wanted is not None:
        unknown = [name for name in wanted.groups if name not in held]
        for name, split in wanted.groups.items():
            splits.update(dict.fromkeys(held.get(name, ()), split))
        if wanted.ratios:
            splits = _by_ratio(members, items, held, alone, by, wanted, last)
    return Outcome(
        splits,
        {
            **_view(db, project_id, members, splits, held, alone, kinds, by, wanted, films, unknown, groups),
            "last": {k: last[k] for k in ("by", "ratios", "left") if k in last} if last else {},
        },
        {
            "by": by,
            **({"ratios": {n: round(s * 100, 4) for n, s in wanted.ratios}} if wanted is not None and wanted.ratios else {}),
            **({"hand": len(wanted.groups) - len(unknown)} if wanted is not None and wanted.groups else {}),
        }
        if wanted is not None
        else {},
    )


def _by_ratio(
    members: dict[int, Member], items: dict[int, tuple[str, str, str, str]], held: dict[str, list[int]],
    alone: list[int], by: str, wanted: Wanted, last: dict[str, Any] | None,
) -> dict[int, str]:  # fmt: skip
    """The ratio over all of the images, hand-picked groups and (``keep``) divided images counted in it."""
    # a ratio over again moves as few as it must, of images divided this way before; a folder's own splits are no such
    again = last is not None and bool(last.get("ratios") or last.get("hand")) and (last.get("by") or "") == by
    units: dict[str, int] = {}
    fixed: dict[str, str] = {}
    before: dict[str, str] = {}
    of: dict[str, list[int]] = {}

    def unit(key: str, images: list[int], split: str | None, sure: bool) -> None:
        units[key], of[key] = len(images), images
        if split is not None and sure:
            fixed[key] = split
        elif split:
            before[key] = split

    for i in alone:
        now = members[i].split
        unit(f"i:{items[i][0]}", [i], now if now in SPLITS else None, wanted.keep)
    for name, images in held.items():
        if name in wanted.groups:
            unit(f"g:{name}", images, wanted.groups[name], True)
            continue
        seen = Counter(members[i].split for i in images if members[i].split in SPLITS)
        if wanted.keep and len(seen) > 1:  # cut in two before this: those stay, the new ones go with the most of them
            most = max(seen, key=lambda s: (seen[s], s))
            for split in seen:
                rest = [i for i in images if members[i].split == split or (split == most and not members[i].split)]
                unit(f"g:{name}:{split}", rest, split, True)
            continue
        now = next(iter(seen)) if len(seen) == 1 else None
        unit(f"g:{name}", images, now, wanted.keep)
    dealt = deal(units, wanted.ratios, fixed, before if again else None)
    return {i: dealt[key] for key, images in of.items() for i in images}


def _kinds(items: dict[int, tuple[str, str, str, str]], films: bool) -> list[dict[str, Any]]:
    """What the images can be grouped by: whatever tells them into several groups, not each into one of its own. The
    folders of pictures taken from videos are where the node keeps them, a video each: nothing anyone chose."""
    out = []
    for by in BY[:2] if films else BY:
        count = Counter(group_of(by, camera, site, path) for _, camera, site, path in items.values())
        count.pop("", None)
        if 0 < len(count) < sum(count.values()) and (by != "folder" or len(count) > 1):
            out.append({"by": by, "groups": len(count), "images": sum(count.values())})
    return out


def _view(
    db: Session, project_id: str, members: dict[int, Member], splits: dict[int, str], held: dict[str, list[int]],
    alone: list[int], kinds: list[dict[str, Any]], by: str, wanted: Wanted | None, films: bool, unknown: list[str],
    groups: bool,
) -> dict[str, Any]:  # fmt: skip
    counts = Counter(splits.values())
    images = len(members)
    asked = {name: round(share * 100, 1) for name, share in wanted.ratios} if wanted is not None else {}
    real = {name: round(counts[name] * 100 / images, 1) if images else 0 for name in SPLITS}
    word = "영상" if by == "camera" and films else WORDS.get(by, "이미지")
    to_train = [i for i, split in splits.items() if split == "train" and members[i].split != "train"]
    held_out = _held_out(db, project_id, members, to_train) if wanted is not None else None
    notes = []
    if asked and any(abs(real[name] - asked.get(name, 0)) >= 1 for name in SPLITS):
        said = "/".join(f"{asked.get(n, 0):g}" for n in SPLITS)
        got = "/".join(f"{real[n]:g}" for n in SPLITS)
        why = f"{word}째로 넣느라" if by else "이미 나뉜 이미지가 있어" if wanted.keep else "이미지가 적어"
        notes.append(f"{said}으로 골랐지만 {why} 실제로는 {got}%입니다.")
    if asked and by and len(held) == 1 and not alone and len(asked) > 1:
        notes = [f"묶을 {word}: 하나뿐이라 모두 {next(iter(counts))}에 들어갑니다. 나누려면 이미지마다 나누기를 고르세요."]
    if unknown:
        some = ", ".join(unknown[:3]) + (f" 외 {len(unknown) - 3:,}개" if len(unknown) > 3 else "")
        notes.append(f"이 버전에 없어 넘어간 {word}: {some}")
    rows = []
    if groups and by:
        for name in sorted(held)[:LISTED]:
            mine = held[name]
            to = Counter(splits[i] for i in mine)
            rows.append(
                {
                    "name": name,
                    "images": len(mine),
                    "labelled": sum(members[i].labelled for i in mine),
                    "now": dict(Counter(members[i].split for i in mine)),
                    "to": next(iter(to)) if len(to) == 1 else "mixed",
                }
            )
    return {
        "by": by,
        "films": films,
        "kinds": kinds,  # what they can be grouped by: camera (a video, with ``films``) · site · folder
        "images": images,
        "undivided": sum(not m.split for m in members.values()),
        "splits": {name: counts[name] for name in (*SPLITS, "") if counts[name]},
        "shares": real,
        "asked": asked,
        "moved": sum(bool(members[i].split) and split != members[i].split for i, split in splits.items()),
        "held_out": held_out,  # images that measured something, now to be trained on
        "groups": rows,
        "group_count": len(held),
        "ungrouped": len(alone) if by else 0,
        "notes": notes,
    }


@lru_cache(maxsize=8)
def _measuring(_: str, releases: tuple[str, ...], read: Any) -> dict[str, frozenset[int]]:
    """Of each of these versions, the images in val or test. Versions do not change, so it is read once."""
    return {release: read(release) for release in releases}


class _Reader:
    """Reads for ``_measuring`` without being part of what is asked."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def __hash__(self) -> int:
        return 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Reader)

    def __call__(self, release: str) -> frozenset[int]:
        rows = select(ReleaseItem.item_id).where(ReleaseItem.release_id == release, ReleaseItem.split.in_(("val", "test")))
        return frozenset(self.db.scalars(rows))


def _held_out(db: Session, project_id: str, members: dict[int, Member], to_train: list[int]) -> dict[str, Any] | None:
    """Images about to be trained on that were kept for measuring, here or in any version of the project."""
    if not to_train:
        return None
    going = set(to_train)
    here = {i for i in going if members[i].split in ("val", "test")}
    ready = db.execute(
        select(Release.id, Release.version, Release.digest, Dataset.name)
        .join(Dataset, Dataset.id == Release.dataset_id)
        .where(Dataset.project_id == project_id, Release.status == "ready", Release.deleted_at.is_(None))
        .order_by(Release.created_at.desc())
    ).all()
    found, where = set(here), []
    if ready:
        key = "|".join(f"{r.id}:{r.digest}" for r in ready)
        measuring = _measuring(key, tuple(r.id for r in ready), _Reader(db))
        for r in ready:
            if both := going & measuring[r.id]:
                where.append({"release": r.id, "dataset": r.name, "version": r.version, "images": len(both)})
                found |= both
    return {"images": len(found), "here": len(here), "where": where[:5], "versions": len(where)} if found else None


# ---- images that come in later ------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _sides(_: str, by: str, read: Any) -> dict[str, str]:
    return read(by)


class _Sides(_Reader):
    def __init__(self, db: Session, release: str) -> None:
        super().__init__(db)
        self.release = release

    def __call__(self, by: str) -> dict[str, str]:
        """Each group of a version that is all on one side: which."""
        column = {"camera": Item.camera, "site": Item.site, "folder": Item.rel_path}[by]
        rows = (
            select(column, ReleaseItem.split)
            .join(Item, Item.id == ReleaseItem.item_id)
            .where(ReleaseItem.release_id == self.release, ReleaseItem.split != "")
        )
        found: dict[str, set[str]] = {}
        for value, split in self.db.execute(rows.distinct()):
            name = group_of(by, value, value, value)
            if name:
                found.setdefault(name, set()).add(split)
        return {name: next(iter(sides)) for name, sides in found.items() if len(sides) == 1}


def inherited(db: Session, base: Release | None, incoming: dict[int, tuple[str, str, str]]) -> dict[int, str]:
    """For images that come with no split of their own (image → camera, site, path): the split the version before has
    them in, else that of the group it was divided by. An image of a new group stays undivided, to be asked about."""
    if base is None or not incoming:
        return {}
    ids = list(incoming)
    out = {}
    for start in range(0, len(ids), STEP):
        rows = select(ReleaseItem.item_id, ReleaseItem.split).where(
            ReleaseItem.release_id == base.id, ReleaseItem.item_id.in_(ids[start : start + STEP]), ReleaseItem.split != ""
        )
        out.update(dict(db.execute(rows).all()))
    by = (base.division or {}).get("by")
    if by in BY:
        sides = _sides(f"{base.id}:{base.digest}", by, _Sides(db, base.id))
        for i, (camera, site, path) in incoming.items():
            if i not in out and (split := sides.get(group_of(by, camera, site, path))):
                out[i] = split
    return out


def members_of(db: Session, release_id: str) -> dict[int, Member]:
    rows = select(ReleaseItem.item_id, ReleaseItem.split, ReleaseItem.state).where(ReleaseItem.release_id == release_id)
    return {i: Member(split or "", state == "labelled") for i, split, state in db.execute(rows)}


def of_release(db: Session, release: Release, wanted: dict[str, Any] | None, groups: bool = True) -> Outcome:
    """A whole version (or work in progress) divided: what it would come to; nothing is changed."""
    from . import catalog  # noqa: PLC0415  (it divides new versions)

    dataset = db.get(Dataset, release.dataset_id)
    return work_out(
        db, dataset.project_id, members_of(db, release.id), clean(wanted),
        films=bool(catalog.from_videos(release)), last=release.division or {}, groups=groups,
        look=(wanted or {}).get("by"),
    )  # fmt: skip


def count(db: Session, release_id: str) -> tuple[int, int]:
    """Images, and how many of them have no split."""
    rows = select(ReleaseItem.split, func.count()).where(ReleaseItem.release_id == release_id).group_by(ReleaseItem.split)
    found = dict(db.execute(rows).all())
    return sum(found.values()), found.get("", 0)
