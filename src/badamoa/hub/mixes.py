"""학습 데이터 고르기: a version put together from several datasets by a rule — which of their versions, how many images
of each (a number or a share of what there is), picked at random or evenly over cameras, sites, folders or label
sources — instead of whole (``catalog.new_release`` changes or merges whole versions). The rule is kept with the version
(``Release.recipe``) with what came of it, and is applied again once the labels were fixed or images came in: on each
dataset's newest version, unless a version was named.

The same images are picked every time. Their order is a hash of the seed and the image's content, so labels changing
does not move them, and images joining a dataset take the place of few. Picked evenly over groups (``pick`` of the
rule: ``PICKS``), a group's images are taken in that order too, one from each before a second from any. A rule that says
nothing of it was made when there was only one way, evenly over cameras, and is still applied that way.

What a source holds back for measuring stays out of training: images in val or test of any source's version are never
picked for train, whichever dataset they are in.

Labels go one way: what is fixed in the datasets the images come from comes into the next version (or, without one, into
the work in progress: ``origins``). People also fix labels where they see them, in the version they trained on, and some of
that is meant for this training only. Those fixes are kept beside every version of the mix (``MixFix``) and go into each
next one; into the work in progress of the dataset they belong to only when asked for (``edits``). An image whose labels
were changed there as well is told of and left as each has it, until someone says which (``overlaps``).
"""

from __future__ import annotations

import hashlib
import math
import posixpath
from collections import Counter
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Text, and_, cast, func, insert, literal, or_, select
from sqlalchemy.orm import Session, aliased

from badamoa.core import tasks as task_names

from . import catalog, services
from .catalog_models import Dataset, Item, LabelRevision, LabelSpace, MixFix, Release, ReleaseItem, StorageLocation
from .config import HubSettings
from .db import iso
from .models import Node, User
from .services import ServiceError

MAX_SOURCES = 200
SPLITS = ("train", "val", "test")
FILTERS = ("split", "state", "class_id", "site", "camera", "label_source", "q", "hidden")
# what is taken of a source unless said otherwise: its split → the version's ("": of no split, for training).
# Its test images are for measuring: left out, and said.
TAKES = {"train": "train", "val": "val", "": ""}
# how the images of a source are picked: any of them, or evenly over the groups they are in
PICKS = ("random", "camera", "site", "folder", "label_source")
GROUP_WORDS = {"camera": "카메라", "site": "사이트", "folder": "폴더", "label_source": "라벨 출처"}
LIMITS = ("images", "share", "per_group", "per_camera")
# image, hash, camera, label revision, state, labels, where it is kept, the group it is picked by
Row = tuple[int, str, str, int, str, int, str, str]
SAMPLED = 12  # picked images shown before a version is made
# Labels fixed in the mix itself: into the datasets they belong to, and the new version · only the new version · neither
EDITS = ("sources", "keep", "drop")
# … of an image that dataset changed as well: the mix's in the new version only · the dataset's · the mix's in both
OVERLAPS = ("here", "sources", "put")


CANNOT = (
    "이 데이터셋에서 라벨을 고친 {:,}장은 클래스 목록이 원래 데이터셋과 달라 함께 쓸 수 없습니다. "
    "원래 데이터셋에도 같은 클래스를 더해 버전으로 확정한 뒤 다시 하거나, 고친 라벨을 쓰지 않고 만드세요."
)


# ---- the rule --------------------------------------------------------------------------------------


def _count(value: Any, what: str) -> int | None:
    if value is None or value == "" or value == 0:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = -1
    if isinstance(value, bool) or number < 0:
        raise ServiceError(400, f"{what}은 1 이상의 숫자로 적거나 비워 두세요(제한 없음).")
    return number or None


def _share(value: Any) -> float | None:
    """A share of what there is, as kept; all of it is no limit."""
    if value is None or value == "":
        return None
    try:
        share = -1.0 if isinstance(value, bool) else round(float(value), 6)
    except (TypeError, ValueError):
        share = -1.0
    if not 0 < share <= 1:
        raise ServiceError(400, "뽑을 비율(share)은 0보다 크고 1 이하여야 합니다 (30%는 0.3).")
    return share if share < 1 else None


def _limit(split: str, limit: Any, by: str | None) -> dict[str, Any]:
    """What is taken at most of a split: so many images or a share of them, and so many of one group."""
    if split not in SPLITS or not isinstance(limit, dict):
        raise ServiceError(400, "limits는 {split: {images 또는 share, per_group}}입니다 (train · val · test).")
    if unknown := set(limit) - set(LIMITS):
        raise ServiceError(400, f"모르는 한도입니다: {', '.join(sorted(unknown))}. 쓸 수 있는 것: {', '.join(LIMITS)}")
    kept = {
        "images": _count(limit.get("images"), "최대 이미지 수"),
        "share": _share(limit.get("share")),
        "per_group": _count(limit.get("per_group"), "묶음마다 최대 이미지 수"),
        "per_camera": _count(limit.get("per_camera"), "카메라마다 최대 이미지 수"),
    }
    if kept["images"] and kept["share"]:
        raise ServiceError(400, "장수(images)와 비율(share)은 하나만 적으세요.")
    if kept["per_group"] and kept["per_camera"]:
        raise ServiceError(400, "per_group과 per_camera는 하나만 적으세요.")
    if by == "random" and (kept["per_group"] or kept["per_camera"]):
        raise ServiceError(400, "묶음마다 최대는 골고루 뽑을 때만 쓸 수 있습니다. pick에 묶음을 적으세요.")
    if by not in (None, "random", "camera") and kept["per_camera"]:
        raise ServiceError(400, "카메라가 아닌 묶음으로 뽑을 때는 per_camera 대신 per_group을 쓰세요.")
    return {k: v for k, v in kept.items() if v}


def clean(recipe: dict[str, Any]) -> dict[str, Any]:
    """The rule as kept: every setting in its place, nothing that is not known."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("sources"), list) or not recipe["sources"]:
        raise ServiceError(400, "학습 데이터로 쓸 데이터셋을 하나 이상 고르세요.")
    if len(recipe["sources"]) > MAX_SOURCES:
        raise ServiceError(400, f"데이터셋은 {MAX_SOURCES}개까지 고를 수 있습니다.")
    try:
        seed = int(recipe.get("seed") or 0)
    except (TypeError, ValueError):
        raise ServiceError(400, "시드는 숫자여야 합니다.") from None
    out: dict[str, Any] = {"seed": seed, "sources": []}
    seen: set[tuple[str, str]] = set()
    for source in recipe["sources"]:
        if not isinstance(source, dict) or not source.get("dataset"):
            raise ServiceError(400, "sources마다 데이터셋(dataset)이 있어야 합니다.")
        one: dict[str, Any] = {"dataset": str(source["dataset"]), "release": str(source.get("release") or "")}
        if stray := set(source) & set(LIMITS):  # it would be left out unsaid, and everything taken
            raise ServiceError(400, f"{', '.join(sorted(stray))}은(는) limits 안에 적으세요 (예: limits.train).")
        by = source.get("pick") or None
        if by is not None and by not in PICKS:
            raise ServiceError(400, f"pick은 {', '.join(PICKS)} 중 하나입니다.")
        if by:
            one["pick"] = by
        wanted = {k: v for k, v in (source.get("filter") or {}).items() if v not in (None, "", [])}
        if unknown := set(wanted) - set(FILTERS):
            raise ServiceError(400, f"모르는 거르기입니다: {', '.join(sorted(unknown))}")
        if wanted:
            one["filter"] = wanted
        takes = source.get("takes")
        if takes is not None:
            if not isinstance(takes, dict) or not set(takes) <= {*SPLITS, ""} or not set(takes.values()) <= {*SPLITS, ""}:
                raise ServiceError(400, "takes는 {가져올 split: 넣을 split}입니다 (train · val · test, 없으면 빈 글자).")
            if not takes:
                raise ServiceError(400, "데이터셋마다 가져올 split을 하나 이상 고르세요.")
            if {k: v for k, v in sorted(takes.items())} != {k: v for k, v in sorted(TAKES.items())}:
                one["takes"] = takes
        limits = {}
        for split, limit in (source.get("limits") or {}).items():
            if kept := _limit(split, limit, by):
                limits[split] = kept
        if limits:
            one["limits"] = limits
        share = source.get("background")
        if share is not None and share != "":
            try:
                share = round(float(share), 4)
            except (TypeError, ValueError):
                share = -1.0
            if not 0 <= share <= 1:
                raise ServiceError(400, "배경의 비율은 0에서 1 사이여야 합니다.")
            if share < 1:
                one["background"] = share
        if (one["dataset"], str(one.get("filter"))) in seen:
            raise ServiceError(400, "같은 데이터셋이 같은 거르기로 두 번 있습니다.")
        seen.add((one["dataset"], str(one.get("filter"))))
        out["sources"].append(one)
    return out


# ---- picking ---------------------------------------------------------------------------------------------


def _order(seed: int, sha256: str) -> bytes:
    return hashlib.blake2b(f"{seed}:{sha256}".encode(), digest_size=8).digest()


def _ranked(rows: list[Row]) -> list[tuple[int, Row]]:
    """Each image (in the order they are picked in) with how many of its camera come before it."""
    before: Counter[str] = Counter()
    out = []
    for row in rows:
        out.append((before[row[2]], row))
        before[row[2]] += 1
    return out


def _capped(rows: list[Row], per_camera: int | None, already: Counter[str]) -> list[Row]:
    """The first ``per_camera`` of each camera, less those of it there ``already``. Images of no known camera: all."""
    if not per_camera:
        return rows
    return [row for rank, row in _ranked(rows) if not row[2] or rank + already[row[2]] < per_camera]


def _evenly(rows: list[Row], images: int) -> list[Row]:
    """The first ``images``, one of each camera before a second of any."""
    if len(rows) <= images:
        return rows
    return [row for _, row in sorted(_ranked(rows), key=lambda x: x[0])[:images]]  # (a stable sort: ties by hash)


def pick(
    rows: list[Row],
    seed: int,
    images: int | None = None,
    per_camera: int | None = None,
    background: float | None = None,
    already: Counter[str] | None = None,
) -> list[Row]:
    """At most ``images`` of these, at most ``per_camera`` of one camera (``already``: how many of it the version has),
    evenly over the cameras; at most the share ``background`` of what is picked with nothing in them. Images of no
    known camera are not held to ``per_camera``."""
    rows = sorted(rows, key=lambda r: _order(seed, r[1]))
    already = already or Counter()
    most = images or len(rows)
    got = _evenly(_capped(rows, per_camera, already), most)
    if background is None:
        return got
    empty = [row for row in got if row[4] == "background"]
    allowed = math.floor(background * len(got) + 1e-9)
    if len(empty) <= allowed:
        return got
    # Too many with nothing in them: fewer of those, and labelled ones in the room they leave (under every limit)
    empties = _capped([row for row in rows if row[4] == "background"], per_camera, already)
    labelled = [row for row in rows if row[4] != "background"]
    while True:
        some = _evenly(empties, allowed)
        room = already + Counter(row[2] for row in some)
        full = _evenly(_capped(labelled, per_camera, room), most - len(some))
        fits = math.floor(background * (len(full) + len(some)) + 1e-9)
        if len(some) <= fits:
            return full + some
        allowed = fits


def _group_column(by: str) -> Any:
    """What tells the group an image is in, of the images of a version."""
    if by == "label_source":
        return select(LabelRevision.origin).where(LabelRevision.id == ReleaseItem.revision_id).scalar_subquery()
    return {"camera": Item.camera, "site": Item.site, "folder": Item.rel_path}.get(by, literal(""))


def _group(by: str, value: str | None) -> str:
    """Its group ("" none known). An image straight in the dataset's folder is in a group too."""
    return posixpath.dirname(value or "") or "." if by == "folder" else value or ""


def _newest(db: Session, dataset_id: str) -> Release | None:
    from . import drafts  # noqa: PLC0415  (it loads the catalog)

    return drafts.latest_ready(db, dataset_id)


def newest_mixed(db: Session, dataset_id: str, but: str = "") -> Release | None:
    """The dataset's newest version (``but`` this one) picked by a rule, or gone on from one that was (``join_in``)."""
    ready = select(Release).where(
        Release.dataset_id == dataset_id, Release.status == "ready", Release.deleted_at.is_(None)
    )
    return next((r for r in db.scalars(ready.order_by(Release.created_at.desc())) if r.recipe and r.id != but), None)


@dataclass
class _Fix:
    """Labels of an image changed in the mix, and how they stand to the dataset the image belongs to."""

    item_id: int
    revision_id: int
    was_id: int  # the dataset's labels they were changed from
    state: str
    box_count: int
    dataset: int | None  # which of the rule's (its place in the list)
    # put: to go into it · waiting: in its work in progress already · overlap: changed there as well since ·
    # blocked: its work in progress cannot take them now · kept: nothing to put in (it has no such image now, or has
    # them in a newer version than the one the rule names) · cannot: other classes
    status: str


class _Mix:
    """A rule applied to the versions there are now: which images, and what to tell of it. ``target``: the dataset it
    goes into, whose own fixes (``MixFix``) come along as ``edits`` and ``overlaps`` say (one without any: those of
    ``based_on``). ``only_fixes``: how those stand, and nothing picked."""

    def __init__(
        self,
        db: Session,
        project_id: str,
        recipe: dict[str, Any],
        target: Dataset | None = None,
        edits: str = "keep",
        overlaps: str = "here",
        only_fixes: bool = False,
        based_on: Dataset | None = None,
    ) -> None:
        if edits not in EDITS:
            raise ServiceError(400, f"edits는 {', '.join(EDITS)} 중 하나입니다.")
        if overlaps not in OVERLAPS:
            raise ServiceError(400, f"overlaps는 {', '.join(OVERLAPS)} 중 하나입니다.")
        self.db, self.recipe, self.edits, self.overlaps = db, recipe, edits, overlaps
        self.releases: list[Release] = []
        self.datasets: list[Dataset] = []
        self.said: list[dict[str, Any]] = []
        self.chosen: dict[int, tuple[str, Row]] = {}
        self.shown: list[list[int]] = []  # some of each source's picked images, to look at
        # each source's images its rule lets through (with their split there), and how many it does not
        self.found: list[tuple[list[tuple[Row, str]], Counter[str]]] = []
        # an image's labels are those of the first dataset of the rule that has it: (which, revision, state, labels)
        self.labels: dict[int, tuple[int, int, str, int]] = {}
        self.fixes: list[_Fix] = []
        self.blocked: dict[int, str] = {}  # datasets that cannot take fixes now, and why
        self.before = newest_mixed(db, target.id) if target is not None else None
        if self.before is None and based_on is not None:
            self.before = newest_mixed(db, based_on.id)  # the rule of that one, into another dataset
        for source in recipe["sources"]:
            self._find(project_id, source)
        self._agree()
        self._look()
        self._settle()
        if not only_fixes:
            self._pick()

    def _find(self, project_id: str, source: dict[str, Any]) -> None:
        dataset = self.db.get(Dataset, source["dataset"])
        if dataset is None or dataset.project_id != project_id:
            raise ServiceError(404, "고른 데이터셋이 이 프로젝트에 없습니다. 지웠거나 다른 프로젝트로 옮겼습니다.")
        if source["release"]:
            release = catalog.get_release(self.db, source["release"])
            if release.dataset_id != dataset.id:
                raise ServiceError(400, f"그 버전은 {dataset.name}의 것이 아닙니다.")
            catalog.require_ready(release)
        else:
            release = _newest(self.db, dataset.id)
            if release is None:
                raise ServiceError(400, f"{dataset.name}에는 끝난 버전이 없습니다.")
        self.datasets.append(dataset)
        self.releases.append(release)

    def _agree(self) -> None:
        """One task and one list of classes, or their labels cannot stand in one version."""
        first, its = self.releases[0], self.datasets[0]
        self.task = catalog.dataset_task(its)
        self.space = self.db.get(LabelSpace, first.label_space_id)
        for release, dataset in zip(self.releases[1:], self.datasets[1:], strict=True):
            if not task_names.same(catalog.dataset_task(dataset), self.task):
                raise ServiceError(400, f"태스크가 다른 데이터셋은 함께 쓸 수 없습니다: {its.name} · {dataset.name}")
            if release.label_space_id != first.label_space_id:
                names = [
                    ", ".join(c["name"] for c in self.db.get(LabelSpace, r.label_space_id).classes[:5]) or "없음"
                    for r in (first, release)
                ]
                raise ServiceError(
                    400,
                    f"클래스 목록이 다른 데이터셋은 함께 쓸 수 없습니다: {its.name}({names[0]}) · "
                    f"{dataset.name}({names[1]}). 새 버전에서 클래스 이름과 순서를 맞춘 뒤 쓰세요.",
                )

    def _held_back(self) -> set[int]:
        """Images some source's version has in val or test."""
        ids = list(dict.fromkeys(r.id for r in self.releases))
        query = select(ReleaseItem.item_id).where(ReleaseItem.release_id.in_(ids), ReleaseItem.split.in_(("val", "test")))
        return set(self.db.scalars(query))

    def _look(self) -> None:
        """Every source's images its rule lets through, and the labels each image has."""
        for n, (source, release) in enumerate(zip(self.recipe["sources"], self.releases, strict=True)):
            takes = source.get("takes", TAKES)
            by = source.get("pick", "camera")
            query = catalog.matching(release.id, source.get("filter") or {}).with_only_columns(
                ReleaseItem.item_id, Item.sha256, Item.camera, ReleaseItem.revision_id, ReleaseItem.state,
                ReleaseItem.box_count, Item.location_id, _group_column(by), ReleaseItem.split, maintain_column_froms=True,
            )  # fmt: skip
            left: Counter[str] = Counter()
            rows: list[tuple[Row, str]] = []
            for *row, split in self.db.execute(query.execution_options(yield_per=5000)):
                if split not in takes:
                    left[f"split_{split or 'none'}"] += 1
                elif row[4] == "unlabelled":
                    left["unlabelled"] += 1
                else:
                    row[7] = _group(by, row[7])
                    rows.append((tuple(row), split))
                    self.labels.setdefault(row[0], (n, row[3], row[4], row[5]))
            self.found.append((rows, left))

    # ---- labels fixed in the mix itself

    def _settle(self) -> None:
        """How the labels fixed in the mix stand to the datasets now, and which of them the new version takes."""
        if self.before is None:
            return
        query = select(MixFix.item_id, MixFix.revision_id, MixFix.was_id).where(MixFix.release_id == self.before.id)
        fixes = self.db.execute(query.order_by(MixFix.item_id)).all()
        if not fixes:
            return
        there, confirmed = self._there()
        ids = {i for row in fixes for i in row[1:]} | {r for rows in there.values() for r in rows.values()}
        ids |= {self.labels[i][1] for i, _, _ in fixes if i in self.labels}
        known = self._revisions(ids)
        good = {s for s in {k[3] for k in known.values()} if self._fits(s)}

        def same(one: int | None, other: int | None) -> bool:
            if one is None or other is None:
                return False
            return one == other or (one in known and other in known and known[one][0] == known[other][0])

        for item_id, mine, was in fixes:
            if mine not in known:
                continue  # its labels are gone from the image's history
            home = self.labels.get(item_id)
            now = home[1] if home else None  # in the version the rule takes
            place = home[0] if home else next((n for n in there if item_id in there[n]), None)
            in_work = there.get(self._first(place), {}).get(item_id) if place is not None else None
            is_version = self._first(place) in confirmed if place is not None else False
            _, state, count, space = known[mine]
            if same(now, mine) or (now is None and is_version and same(in_work, mine)):
                continue  # the dataset has them by now
            if space not in good:
                status = "cannot"
            elif in_work is None or (is_version and same(in_work, mine)):
                status = "kept"
            elif same(in_work, mine):
                status = "waiting"
            elif not same(in_work, was) or (now is not None and not same(now, was)):
                status = "overlap"
            else:
                status = "blocked" if self._first(place) in self.blocked else "put"
            self.fixes.append(_Fix(item_id, mine, was, state, count, place, status))
        for fix in self.taken_along():
            if fix.item_id in self.labels:
                place = self.labels[fix.item_id][0]
                self.labels[fix.item_id] = (place, fix.revision_id, fix.state, fix.box_count)

    def _first(self, n: int) -> int:
        """A dataset may be in the rule twice (by two filters): the first place it has."""
        return next(i for i, dataset in enumerate(self.datasets) if dataset.id == self.datasets[n].id)

    def _there(self) -> tuple[dict[int, dict[int, int]], set[int]]:
        """Of each dataset, the labels the fixed images have in it now: in its work in progress, else its newest
        version (those datasets are told apart). Notes those whose work in progress cannot be changed now."""
        from . import drafts  # noqa: PLC0415

        out: dict[int, dict[int, int]] = {}
        confirmed: set[int] = set()
        for n, dataset in enumerate(self.datasets):
            newest = _newest(self.db, dataset.id)
            if self._first(n) != n or newest is None:
                continue
            draft = drafts.draft_of(self.db, dataset.id)
            if draft is None:
                confirmed.add(n)
            if why := drafts.edit_place(self.db, newest)[1]:
                self.blocked[n] = why
            query = (
                select(ReleaseItem.item_id, ReleaseItem.revision_id)
                .join(MixFix, and_(MixFix.item_id == ReleaseItem.item_id, MixFix.release_id == self.before.id))
                .where(ReleaseItem.release_id == (draft or newest).id)
            )
            out[n] = dict(self.db.execute(query).all())
        return out, confirmed

    def _revisions(self, ids: set[int]) -> dict[int, tuple[str, str, int, str]]:
        """Of label revisions: what they say (its digest), state, labels, list of classes."""
        out = {}
        wanted = list(ids)
        columns = (LabelRevision.digest, LabelRevision.state, LabelRevision.box_count, LabelRevision.label_space_id)
        for start in range(0, len(wanted), 5000):
            query = select(LabelRevision.id, *columns).where(LabelRevision.id.in_(wanted[start : start + 5000]))
            out.update({row[0]: tuple(row[1:]) for row in self.db.execute(query)})
        return out

    def _fits(self, space_id: str) -> bool:
        from . import drafts  # noqa: PLC0415

        return space_id == self.space.id or drafts._continues(self.space, self.db.get(LabelSpace, space_id))

    def taken_along(self) -> list[_Fix]:
        """The fixes the new version has (and those of images it does not pick, remembered for the next)."""
        if self.edits == "drop":
            return []
        out = {"cannot"} | ({"overlap"} if self.overlaps == "sources" else set())
        return [f for f in self.fixes if f.status not in out]

    def to_put(self) -> list[_Fix]:
        """The fixes that go into the datasets' work in progress."""
        if self.edits != "sources":
            return []
        over = self.overlaps == "put"
        return [
            f for f in self.fixes
            if f.status == "put" or (over and f.status == "overlap" and self._first(f.dataset) not in self.blocked)
        ]  # fmt: skip

    def put(self, user: User, via: str) -> list[dict[str, Any]]:
        """Put them there. Returns the works in progress they are in."""
        from . import drafts  # noqa: PLC0415

        by_dataset: dict[int, dict[int, tuple[int, str, int]]] = {}
        for f in self.to_put():
            by_dataset.setdefault(self._first(f.dataset), {})[f.item_id] = (f.revision_id, f.state, f.box_count)
        out = []
        for n, labels in sorted(by_dataset.items()):
            draft = drafts.take_in(self.db, user, self.datasets[n].id, labels, via=via)
            dataset = self.datasets[n]
            out.append({"dataset": dataset.id, "name": dataset.name, "images": len(labels), "draft": draft.id})
        return out

    def fixes_said(self, making: bool = True) -> dict[str, Any] | None:
        """What there is of labels fixed in the mix and what becomes of them, with ``words`` for people. ``making``: a
        version is made (else they are only put into the datasets)."""
        if not self.fixes:
            return None
        count = Counter(f.status for f in self.fixes)
        going = Counter(self._first(f.dataset) for f in self.to_put())
        overlap = [f.item_id for f in self.fixes if f.status == "overlap"]
        names = dict(self.db.execute(select(Item.id, Item.file_name).where(Item.id.in_(overlap[:5]))).all())
        out: dict[str, Any] = {
            "release": self.before.id,
            "version": self.before.version,
            "images": len(self.fixes),
            **{k: count[k] for k in ("put", "waiting", "overlap", "blocked", "kept", "cannot")},
            "going": sum(going.values()),
            "datasets": [{"name": self.datasets[n].name, "images": c} for n, c in sorted(going.items())],
            "overlap_examples": list(names.values()),
            "left_out": sum(f.item_id not in self.chosen for f in self.taken_along()) if making else 0,
        }
        out["words"] = self._words(out, making)
        return out

    def _words(self, said: dict[str, Any], making: bool) -> list[str]:
        n = lambda key: f"{said[key]:,}장"  # noqa: E731
        if said["cannot"] and self.edits != "drop":
            return [CANNOT.format(said["cannot"])]
        if self.edits == "drop":
            left = f"고친 라벨은 {said['version']}에 남습니다."
            return [f"고친 라벨 {n('images')}을 쓰지 않고 원래 데이터셋의 라벨로 만듭니다. {left}"]
        out = []
        if self.edits == "keep":
            out.append("고친 라벨을 새 버전에 그대로 쓰고, 원래 데이터셋에는 넣지 않습니다.")
        elif said["going"]:
            where = " · ".join(f"{d['name']} {d['images']:,}장" for d in said["datasets"])
            then = "거기서 버전으로 확정하면 그 데이터셋의 라벨이 됩니다."
            out.append(f"고친 라벨을 원래 데이터셋의 작업 중에 넣습니다: {where}. {then}")
        if self.edits == "sources":
            if said["waiting"]:
                then = "거기서 버전으로 확정하면 그 데이터셋의 라벨이 됩니다."
                out.append(f"{n('waiting')}은 이미 원래 데이터셋의 작업 중에 있습니다. {then}")
            if said["blocked"]:
                why = " / ".join(f"{self.datasets[i].name}: {why}" for i, why in self.blocked.items())
                out.append(f"{n('blocked')}은 지금 원래 데이터셋에 넣을 수 없어 이 데이터셋에만 둡니다. {why}")
            if said["kept"]:
                why = "원래 데이터셋의 최신 버전에 이미 있거나 거기 없는 이미지라 더 넣지 않습니다"
                out.append(f"{n('kept')}은 {why}. 새 버전에는 고친 라벨을 씁니다.")
        if said["overlap"]:
            some = f" 예: {', '.join(said['overlap_examples'])}." if said["overlap_examples"] else ""
            then = {
                "here": " 새 버전에는 여기서 고친 라벨을 쓰고, 원래 데이터셋의 라벨은 그대로 둡니다." if making
                else " 어느 쪽도 바꾸지 않습니다.",
                "sources": " 원래 데이터셋의 라벨을 씁니다." if making else " 어느 쪽도 바꾸지 않습니다.",
                "put": " 여기서 고친 라벨을 쓰고, 원래 데이터셋의 작업 중에도 넣습니다."
                if self.edits == "sources" else " 새 버전에는 여기서 고친 라벨을 씁니다.",
            }[self.overlaps]  # fmt: skip
            out.append(f"{n('overlap')}은 원래 데이터셋에서도 그 뒤에 라벨이 바뀌어 겹칩니다.{some}{then}")
            stuck = said["overlap"] + said["put"] - said["going"]
            if self.overlaps == "put" and self.edits == "sources" and stuck > 0:
                why = " / ".join(f"{self.datasets[i].name}: {why}" for i, why in self.blocked.items())
                out.append(f"그 가운데 {stuck:,}장은 지금 원래 데이터셋에 넣을 수 없습니다. {why}")
        if said["left_out"]:
            then = "고친 라벨은 다음에도 기억합니다."
            out.append(f"고친 이미지 {n('left_out')}은 이번에 고르지 않아 새 버전에 없습니다. {then}")
        return out

    # ---- picking

    def _pick(self) -> None:
        held = self._held_back()
        seed = self.recipe["seed"]
        earlier: set[int] = set()
        for n, (source, release, dataset) in enumerate(
            zip(self.recipe["sources"], self.releases, self.datasets, strict=True)
        ):
            takes = source.get("takes", TAKES)
            found, left = self.found[n]
            pools: dict[str, list[Row]] = {}
            # a camera of images a dataset before this one has too is the same camera: one limit for it
            shared = {row[2] for row, _ in found if row[2] and row[0] in earlier}
            for row, split in found:
                _, revision, state, count = self.labels[row[0]]
                if state == "unlabelled":
                    left["unlabelled"] += 1
                elif row[0] in self.chosen:
                    left["elsewhere"] += 1  # the same image, picked from a dataset before this one
                elif takes[split] in ("train", "") and split not in ("val", "test") and row[0] in held:
                    left["held_back"] += 1  # measured with somewhere: never trained on
                else:
                    pools.setdefault(takes[split], []).append((*row[:3], revision, state, count, *row[6:]))
            earlier.update(row[0] for row, _ in found)
            taken: dict[str, int] = {}
            empty = 0  # of those for training, with nothing to find in them
            cameras: set[str] = set()
            nowhere = 0
            by = source.get("pick", "camera")
            known = {row[7] for rows in pools.values() for row in rows} - {""}
            groups_taken: set[str] = set()
            shown: list[int] = []
            asked: dict[str, int] = {}  # more than could be taken: how many
            # images of no split are for training: one limit for both
            groups = [("train", ("train", "")), ("val", ("val",)), ("test", ("test",))]
            for limit_of, splits in groups:
                rows = [row for split in splits for row in pools.get(split, [])]
                if not rows:
                    continue
                where = {row[0]: split for split in splits for row in pools.get(split, [])}
                limit = (source.get("limits") or {}).get(limit_of) or {}
                share = source.get("background") if limit_of == "train" else None
                already = Counter(r[2] for split, r in self.chosen.values() if split in splits and r[2] in shared)
                images = limit.get("images")
                if part := limit.get("share"):
                    images = max(1, math.floor(part * len(rows) + 0.5))
                most_of_one = limit.get("per_group") or limit.get("per_camera")
                if by == "camera":
                    got = pick(rows, seed, images, most_of_one, share, already)
                else:  # by the group in the place of the camera
                    whole = {row[0]: row for row in rows}
                    grouped = [(*row[:2], row[7], *row[3:]) for row in rows]
                    got = [whole[row[0]] for row in pick(grouped, seed, images, most_of_one, share)]
                left["limit"] += len(rows) - len(got)
                if images and len(got) < images:
                    asked[limit_of] = images
                for row in got:
                    self.chosen[row[0]] = (where[row[0]], row)
                    taken[where[row[0]]] = taken.get(where[row[0]], 0) + 1
                    cameras.add(row[2])
                    groups_taken.add(row[7])
                if limit_of == "train":
                    empty = sum(row[4] == "background" for row in got)
                if limit_of == "train" or not shown:
                    shown = [row[0] for row in got[:SAMPLED]]
                if most_of_one:
                    nowhere += sum(not row[7] for row in got)
            self.shown.append(shown)
            films = ((release.stats or {}).get("frames") or {}).get("videos") or 0
            pool = {split: len(rows) for split, rows in pools.items()}
            self.said.append(
                {
                    "dataset": dataset.id,
                    "name": dataset.name,
                    "release": release.id,
                    "version": release.version,
                    "newest": not source["release"],
                    "from": pool,
                    "taken": taken,
                    "background": empty,
                    "cameras": len(cameras - {""}),
                    # its "cameras" are the videos the images were taken from
                    **({"films": True} if films and films >= len((release.stats or {}).get("cameras") or []) else {}),
                    # how they were picked (of images in no group known: at random) and over how many groups
                    "pick": by if known else "random",
                    **({"groups": len(groups_taken - {""})} if known else {}),
                    # not held to the limit of a camera (or group), being of none known
                    **({"no_camera" if by == "camera" else "no_group": nowhere} if nowhere else {}),
                    **({"asked": asked} if asked else {}),
                    "left": {k: v for k, v in left.items() if v},
                }
            )

    def outcome(self) -> dict[str, Any]:
        splits: Counter[str] = Counter()
        states: Counter[str] = Counter()
        boxes = 0
        for split, row in self.chosen.values():
            splits[split] += 1
            states[row[4]] += 1
            boxes += row[5]
        counts = {"items": len(self.chosen), "boxes": boxes, "splits": dict(splits), "states": dict(states)}
        train = [row for split, row in self.chosen.values() if split in ("train", "")]
        background = {"images": sum(row[4] == "background" for row in train), "of": len(train)}
        return {**counts, "background": background, "sources": self.said}

    def sample(self, settings: HubSettings) -> list[dict[str, Any]]:
        """A few of the picked images with their thumbnails, some of every source."""
        ids = [i for shown in self.shown for i in shown]
        items: dict[int, Item] = {}
        for start in range(0, len(ids), 900):
            found = select(Item).where(Item.id.in_(ids[start : start + 900]), Item.thumb_key.is_not(None))
            items.update({item.id: item for item in self.db.scalars(found)})
        lines = [
            [(said["name"], items[i]) for i in shown if i in items]
            for said, shown in zip(self.said, self.shown, strict=True)
        ]
        turns = [line[n] for n in range(SAMPLED) for line in lines if n < len(line)]
        return [
            {
                "id": item.id,
                "dataset": name,
                "file_name": item.file_name,
                "thumb_url": catalog.media_url(settings, "thumb", item.thumb_key),
            }
            for name, item in turns[:SAMPLED]
        ]

    def warn(self, project_id: str) -> list[str]:
        """What to know before a version is made of it."""
        out = []
        train = [i for i, (split, _) in self.chosen.items() if split in ("train", "")]
        if self.chosen and not train:
            out.append("train에 들어가는 이미지가 없어 이 버전으로는 학습할 수 없습니다.")
        places = {row[6] for _, row in self.chosen.values() if row[6]}
        on = select(Node.name).join(StorageLocation, StorageLocation.node_id == Node.id)
        names = sorted(set(self.db.scalars(on.where(StorageLocation.id.in_(places)))))
        if len(names) > 1:
            where = ", ".join(names)
            out.append(f"이미지가 여러 서버({where})에 있어 학습할 수 없습니다. 한 서버에 있는 데이터셋으로 만드세요.")
        tested = self._tested_elsewhere(project_id, set(train))
        out += [f"train의 {n:,}장은 {name}의 {split}에도 있습니다. 그것으로 평가하면 점수가 실제보다 높게 나옵니다."
                for name, split, n in tested]  # fmt: skip
        out += [f"{name}의 {version}에서 고친 라벨 {n:,}장은 아직 원래 데이터셋에 없어, 새 버전에는 고치기 전의 라벨이 "
                f"들어갑니다. 쓰려면 먼저 {name}에서 '원래 데이터셋에 넣기만'을 하고 원래 데이터셋을 버전으로 확정하세요."
                for name, version, n in self._fixed_elsewhere(project_id)]  # fmt: skip
        return out

    def _fixed_elsewhere(self, project_id: str) -> list[tuple[str, str, int]]:
        """Other datasets picked by a rule in which labels taken here were fixed since: only the versions of the same
        dataset take such fixes along."""
        out = []
        mine = {d.id for d in self.datasets} | ({self.before.dataset_id} if self.before is not None else set())
        others = select(Dataset).where(Dataset.project_id == project_id, Dataset.id.not_in(mine)).order_by(Dataset.name)
        for dataset in self.db.scalars(others).all():
            if (mixed := newest_mixed(self.db, dataset.id)) is None:
                continue
            query = select(MixFix.item_id, MixFix.was_id).where(MixFix.release_id == mixed.id)
            taken = [(self.chosen[i][1][3], was) for i, was in self.db.execute(query) if i in self.chosen]
            known = self._revisions({r for pair in taken for r in pair if r is not None})
            old = sum(now == was or (was in known and known[now][0] == known[was][0]) for now, was in taken)
            if old:
                out.append((dataset.name, mixed.version, old))
        return out

    def left_behind(self, origin: Dataset | None) -> list[str]:
        """What was changed in versions picked before and cannot come along."""
        out = []
        if self.before is not None and self.before.label_space_id != self.space.id:
            out.append(
                f"{self.before.version}의 클래스 목록이 원래 데이터셋과 다릅니다. "
                "거기서 바꾼 클래스 이름은 새 버전에 이어지지 않습니다."
            )
        other = newest_mixed(self.db, origin.id) if origin is not None else None
        if other is not None and self.before is not None and other.dataset_id != self.before.dataset_id:
            held = select(func.count()).select_from(MixFix).where(MixFix.release_id == other.id)
            if fixed := self.db.scalar(held):
                where = f"{origin.name}에서 고친 라벨 {fixed:,}장"
                out.append(f"{where}은 이 데이터셋에 이어지지 않습니다. 거기서 먼저 원래 데이터셋에 넣으세요.")
        return out

    def _tested_elsewhere(self, project_id: str, train: set[int]) -> list[tuple[str, str, int]]:
        """Datasets not in the rule whose newest version measures with images this trains on."""
        used = {d.id for d in self.datasets}
        out = []
        others = select(Dataset).where(Dataset.project_id == project_id, Dataset.id.not_in(used)).order_by(Dataset.name)
        for dataset in self.db.scalars(others).all():
            release = _newest(self.db, dataset.id)
            if release is None or release.recipe:  # (another mix has the same images of course)
                continue
            splits = (release.stats or {}).get("splits") or {}
            for split in ("val", "test"):
                if not (splits.get(split) or {}).get("items"):
                    continue
                rows = select(ReleaseItem.item_id).where(ReleaseItem.release_id == release.id, ReleaseItem.split == split)
                if both := len(train.intersection(self.db.scalars(rows))):
                    out.append((dataset.name, split, both))
        return out

    def against(self, before: Release) -> dict[str, Any]:
        """How it differs from a version made before: images that came and went, and those labelled otherwise."""
        rows = select(ReleaseItem.item_id, ReleaseItem.revision_id).where(ReleaseItem.release_id == before.id)
        was = dict(self.db.execute(rows.execution_options(yield_per=5000)).all())
        both = was.keys() & self.chosen.keys()
        return {
            "release": before.id,
            "version": before.version,
            "added": len(self.chosen) - len(both),
            "removed": len(was) - len(both),
            "relabelled": sum(was[i] != self.chosen[i][1][3] for i in both),
        }


def _told(sources: list[dict[str, Any]], said_of: list[dict[str, Any]]) -> list[str]:
    """Where fewer images could be taken than the rule asks for, or not in the way it asks."""
    out = []
    for source, said in zip(sources, said_of, strict=False):
        by = source.get("pick")
        if by not in (None, "random") and said.get("pick") == "random" and sum(said["from"].values()):
            out.append(f"{said['name']}: 이미지에 {GROUP_WORDS[by]} 정보가 없어 무작위로 뽑습니다.")
        if not (asked := (said.get("asked") or {}).get("train")):
            continue
        there, taken = (sum(said[k].get(split, 0) for split in ("train", "")) for k in ("from", "taken"))
        if there < asked:
            why = f"뽑을 수 있는 이미지가 {there:,}장이라"
        else:
            why = "묶음마다 최대나 배경 비율에 걸려"
        share = ((source.get("limits") or {}).get("train") or {}).get("share")
        wanted = f"{share * 100:g}%({asked:,}장)를" if share else f"{asked:,}장을"
        out.append(f"{said['name']}: train {wanted} 적었지만 {why} {taken:,}장만 뽑습니다.")
    return out


# ---- versions made by a rule ----------------------------------------------------------------------------


def make(
    db: Session,
    user: User,
    project_id: str,
    recipe: dict[str, Any],
    *,
    dataset: str = "",
    version: str = "",
    note: str = "",
    edits: str = "keep",
    overlaps: str = "here",
    based_on: str = "",
    dry_run: bool = False,
    via: str = "api",
    settings: HubSettings | None = None,
) -> dict[str, Any]:
    """Apply a rule: a new version of ``dataset`` (made when there is none), or with ``dry_run`` what it would be
    (with ``settings``, some of its images to look at too). Fewer images than asked for are told of in ``notes``.

    ``edits``: labels fixed in the versions of ``dataset`` there are — ``keep``: in the new version only; ``sources``: in
    the new version, and put into the work in progress of the datasets they belong to; ``drop``: left out.
    ``overlaps``: of images whose labels that dataset changed as well — ``here``: the fix, in the new version only;
    ``sources``: that dataset's; ``put``: the fix, in both. What nobody chose loses nothing (the defaults).
    ``based_on``: the version whose rule this was: labels fixed there come along into a dataset of another name."""
    catalog.get_project(db, project_id)
    recipe = clean(recipe)
    name, version = dataset.strip(), version.strip()
    target = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name)) if name else None
    origin = db.get(Dataset, catalog.get_release(db, based_on).dataset_id) if based_on else None
    mix = _Mix(db, project_id, recipe, target, edits, overlaps, based_on=origin)
    out = mix.outcome()
    if capped := _told(recipe["sources"], mix.said):
        out |= {"capped": capped, "notes": capped}  # (a screen that says it in its own place knows them by ``capped``)
    if target is not None and target.id in {d.id for d in mix.datasets}:
        raise ServiceError(400, f"{name}은 이미지를 고르는 데이터셋입니다. 담을 데이터셋의 이름을 다르게 적으세요.")
    before = _newest(db, target.id) if target is not None else None
    if before is not None:
        out["against"] = mix.against(before)
    fixed = mix.fixes_said()
    if fixed:
        out["edits"] = fixed
    if dry_run:
        if settings is not None:
            out["sample"] = mix.sample(settings)
        notes = [*(capped or []), *mix.warn(project_id), *mix.left_behind(origin), *unconfirmed(db, target)]
        return {**out, "notes": notes}
    if not mix.chosen:
        raise ServiceError(400, "규칙에 맞는 이미지가 없어 버전을 만들 수 없습니다.")
    if not name:
        raise ServiceError(400, "담을 데이터셋의 이름을 적으세요.")
    if fixed and fixed["cannot"] and edits != "drop":
        raise ServiceError(409, CANNOT.format(fixed["cannot"]))
    catalog.free_place(db, project_id, name, version, mix.task)
    said = " · ".join(f"{s['name']} {s['version']} {sum(s['taken'].values()):,}장" for s in mix.said[:20])
    release = catalog.put_together(
        db, user, project_id=project_id, name=name, version=version, task=mix.task, space=mix.space,
        base_id=before.id if before is not None else mix.releases[0].id,
        note=note.strip() or f"고른 것: {said}{' …' if len(mix.said) > 20 else ''}",
        rows=[(i, split, row[3], row[4], row[5]) for i, (split, row) in sorted(mix.chosen.items())],
        recipe={**recipe, "made": {"sources": mix.said, **({"against": out["against"]} if before is not None else {})}},
    )  # fmt: skip
    rows = [
        {"release_id": release.id, "item_id": f.item_id, "revision_id": f.revision_id, "was_id": f.was_id}
        for f in mix.taken_along()
    ]
    for start in range(0, len(rows), 5000):
        db.execute(insert(MixFix), rows[start : start + 5000])
    if fixed:
        fixed["put_into"] = mix.put(user, via)
    sources = [r.id for r in mix.releases]
    services.audit(
        db, user.id, via, "release.mix", release.id, name=name, version=version, sources=sources, items=len(mix.chosen),
        **({"fixes": len(rows)} if rows else {}),
    )  # fmt: skip
    return {**out, "release_id": release.id, "dataset": name, "version": version}


def unconfirmed(db: Session, target: Dataset | None) -> list[str]:
    """Labels fixed in the mix that no version there is has (in its work in progress, in the trash): said, since a new
    version has not got them."""
    from . import drafts  # noqa: PLC0415

    if target is None:
        return []
    out = []
    draft = drafts.draft_of(db, target.id)
    if edited := drafts.edited_count(db, draft) if draft is not None else 0:
        out.append(
            f"{target.name}의 작업 중에 아직 확정하지 않은 고친 이미지 {edited:,}장이 있습니다. "
            "새 버전에는 들어가지 않고 작업 중에 그대로 남습니다. 함께 넣으려면 먼저 버전으로 확정하세요."
        )
    newest = newest_mixed(db, target.id)
    thrown = (
        select(Release.version, func.count(MixFix.item_id))
        .join(MixFix, MixFix.release_id == Release.id)
        .where(Release.dataset_id == target.id, Release.deleted_at.is_not(None))
        .group_by(Release.id)
        .order_by(Release.created_at.desc())
    )
    if newest is not None:  # (that one has those of the versions before it)
        thrown = thrown.where(Release.created_at > newest.created_at)
    for version, fixed in db.execute(thrown.limit(1)):
        out.append(
            f"휴지통에 있는 {version}에서 고친 라벨 {fixed:,}장은 새 버전에 들어가지 않습니다. "
            "쓰려면 먼저 휴지통에서 꺼내세요."
        )
    return out


def put_back(
    db: Session, user: User, release_id: str, *, overlaps: str = "here", dry_run: bool = False, via: str = "api"
) -> dict[str, Any]:
    """Put the labels fixed in this dataset's versions into the datasets they belong to, making no version."""
    release = catalog.get_release(db, release_id)
    target = db.get(Dataset, release.dataset_id)
    newest = newest_mixed(db, target.id)
    if newest is None:
        raise ServiceError(400, "규칙으로 만든 버전이 아닙니다.")
    mix = _Mix(db, target.project_id, rule_of(newest), target, "sources", overlaps, only_fixes=True)
    said = mix.fixes_said(making=False) or {"images": 0, "going": 0, "words": []}
    if not dry_run:
        said["put_into"] = mix.put(user, via)
    return said


def rule_of(release: Release) -> dict[str, Any]:
    """The rule a version was made by, as ``make`` takes it."""
    if not release.recipe:
        raise ServiceError(400, "규칙으로 만든 버전이 아닙니다.")
    return {k: v for k, v in release.recipe.items() if k not in ("made", "from")}


def again(
    db: Session,
    user: User,
    release_id: str,
    *,
    version: str = "",
    note: str = "",
    edits: str = "keep",
    overlaps: str = "here",
    dry_run: bool = False,
    via: str = "api",
) -> dict[str, Any]:
    """The same rule on the versions there are now, as the next version of the same dataset (``make``)."""
    release = catalog.get_release(db, release_id)
    dataset = db.get(Dataset, release.dataset_id)
    return make(
        db, user, dataset.project_id, rule_of(release), dataset=dataset.name,
        version=version.strip() or catalog.next_version(db, dataset.id), note=note, edits=edits, overlaps=overlaps,
        dry_run=dry_run, via=via,
    )  # fmt: skip


# ---- several versions picked for a training ----------------------------------------------------------------

TOGETHER = "합친 학습 데이터"  # the dataset such versions go into


def _place_together(db: Session, project_id: str, releases: list[Release]) -> str:
    """The dataset they go into: one per task and list of classes (the second with a number), none of the sources."""
    task, space = db.get(Dataset, releases[0].dataset_id).task, releases[0].label_space_id
    sources = {r.dataset_id for r in releases}
    for number in range(1, MAX_SOURCES):
        name = TOGETHER if number == 1 else f"{TOGETHER} {number}"
        found = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name))
        if found is None:
            return name
        newest = _newest(db, found.id)
        same = newest is not None and newest.label_space_id == space and task_names.same(found.task, task)
        if same and found.id not in sources:
            return name
    raise ServiceError(409, f"{TOGETHER}을 만들 자리가 없습니다. 쓰지 않는 것을 지우세요.")


def together(
    db: Session,
    user: User,
    project_id: str,
    picks: list[dict[str, Any]],
    *,
    seed: Any = 0,
    dry_run: bool = False,
    via: str = "ui",
    settings: HubSettings | None = None,
) -> dict[str, Any]:
    """The versions someone picked to train on at once as the one version a training takes: by a rule like any other
    (``make``), each at the version picked. A pick is ``{"release": id}`` with what a rule says of a dataset (``limits``,
    ``pick``, ``background``, ``filter``, ``takes``); ``images``, ``share`` and ``per_group`` beside it are those of its
    train. Picked before in the same way, that version is used again (``again``) and none is made. A single one, whole,
    is itself."""
    catalog.get_project(db, project_id)
    if not picks:
        raise ServiceError(400, "학습할 데이터셋을 하나 이상 고르세요.")
    releases, sources = [], []
    for chosen in picks:
        chosen = chosen or {}
        release = catalog.get_release(db, str(chosen.get("release") or ""))
        catalog.require_ready(release)
        dataset = db.get(Dataset, release.dataset_id)
        if dataset.project_id != project_id:
            raise ServiceError(400, f"{dataset.name}은(는) 이 프로젝트의 데이터셋이 아닙니다.")
        releases.append(release)
        rule = {k: chosen[k] for k in ("filter", "takes", "limits", "background", "pick") if chosen.get(k) is not None}
        short = {k: chosen[k] for k in LIMITS if chosen.get(k) is not None}
        if short:
            limits = rule.get("limits") or {}
            rule["limits"] = {**limits, "train": {**(limits.get("train") or {}), **short}}
        sources.append((dataset.name, {**rule, "dataset": dataset.id, "release": release.id}))
    # by name: whatever order they were picked in, it is the same version
    recipe = clean({"seed": seed, "sources": [source for _, source in sorted(sources, key=lambda one: one[0])]})
    drawn = [one for one in recipe["sources"] if "limits" in one or "background" in one]
    for one in recipe["sources"]:
        if one not in drawn:
            one.pop("pick", None)  # all of it, however it is picked …
    if not drawn:
        recipe["seed"] = 0  # … and whatever the seed
    if len(sources) == 1 and set(recipe["sources"][0]) == {"dataset", "release"}:
        return {"release_id": releases[0].id, "again": True, "items": None, "sources": [], "notes": []}
    name = _place_together(db, project_id, releases)
    target = db.scalar(select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name))
    if target is not None:
        ready = select(Release).where(
            Release.dataset_id == target.id, Release.status == "ready", Release.deleted_at.is_(None)
        )
        for made in db.scalars(ready.order_by(Release.created_at.desc())):
            if made.recipe and not made.recipe.get("from") and rule_of(made) == recipe:
                said = (made.recipe.get("made") or {}).get("sources") or []
                out = {
                    "release_id": made.id, "again": True, "dataset": name, "version": made.version, "sources": said,
                    "items": db.scalar(select(func.count()).where(ReleaseItem.release_id == made.id)),
                    "splits": {split: v["items"] for split, v in ((made.stats or {}).get("splits") or {}).items()},
                    "notes": _told(recipe["sources"], said),
                }  # fmt: skip
                if dry_run and settings is not None:
                    out["sample"] = _Mix(db, project_id, recipe).sample(settings)
                return {**out, **({"capped": out["notes"]} if out["notes"] else {})}
    version = catalog.next_version(db, target.id) if target is not None else "v1"
    made = make(
        db, user, project_id, recipe, dataset=name, version=version, dry_run=dry_run, via=via, settings=settings
    )
    return {"again": False, **made}


# ---- what there is to pick from ------------------------------------------------------------------------------


def offered(db: Session, project_id: str) -> list[dict[str, Any]]:
    """For choosing: of every dataset with a finished version, how many images each of those has to pick from
    (``splits``, of images someone looked at), and whether the newest has none but images of other datasets (``copy``):
    one put together from them, which would add nothing beside them."""
    catalog.get_project(db, project_id)
    out, newest = [], []
    for dataset in db.scalars(select(Dataset).where(Dataset.project_id == project_id).order_by(Dataset.name)):
        ready = select(Release).where(
            Release.dataset_id == dataset.id, Release.status == "ready", Release.deleted_at.is_(None)
        )
        releases = list(db.scalars(ready.order_by(Release.created_at.desc())))
        if not releases:
            continue
        said = [{"id": r.id, "splits": usable(db, r)} for r in releases]
        out.append({"dataset": dataset.id, "copy": False, "releases": said})
        newest.append((dataset, releases[0], out[-1]))
    alike: dict[tuple[str, str], list[tuple[Dataset, Release, dict[str, Any]]]] = {}
    for one in newest:
        alike.setdefault(((catalog.dataset_task(one[0]) or "").lower(), one[1].label_space_id), []).append(one)
    for group in alike.values():
        # the ones made last are looked at first: of two with the same images, the later one is the copy
        left = sorted(group, key=lambda one: (bool(one[1].recipe), one[0].created_at, one[0].id))
        for one in reversed(list(left)):
            others = [other[1].id for other in left if other is not one]
            if others and _nothing_new(db, one[1].id, others):
                one[2]["copy"] = True
                left.remove(one)
    return out


def usable(db: Session, release: Release) -> dict[str, int]:
    stats = release.stats or {}
    if not (stats.get("states") or {}).get("unlabelled"):
        return {split: said["items"] for split, said in (stats.get("splits") or {}).items() if said.get("items")}
    rows = (
        select(ReleaseItem.split, func.count())
        .where(ReleaseItem.release_id == release.id, ReleaseItem.state != "unlabelled")
        .group_by(ReleaseItem.split)
    )
    return dict(db.execute(rows).all())


def _nothing_new(db: Session, release_id: str, others: list[str]) -> bool:
    mine, theirs = aliased(ReleaseItem), aliased(ReleaseItem)
    there = select(theirs.item_id).where(theirs.item_id == mine.item_id, theirs.release_id.in_(others)).exists()
    held = select(mine.item_id).where(mine.release_id == release_id)
    return db.scalar(held.limit(1)) is not None and db.scalar(held.where(~there).limit(1)) is None


def groups(db: Session, release_id: str) -> dict[str, Any]:
    """The groups a version's images for training can be picked evenly over, with how many there are of each: not those
    with a single one, nor where every image is its own. ``films``: its cameras are the videos the images are from."""
    release = catalog.get_release(db, release_id)
    query = (
        select(ReleaseItem.split, Item.camera, Item.site, Item.rel_path, LabelRevision.origin)
        .select_from(ReleaseItem)
        .join(Item, Item.id == ReleaseItem.item_id)
        .join(LabelRevision, LabelRevision.id == ReleaseItem.revision_id)
        .where(ReleaseItem.release_id == release.id, ReleaseItem.state != "unlabelled")
    )
    if any(usable(db, release).get(split) for split in ("train", "")):
        query = query.where(ReleaseItem.split.in_(("train", "")))
    images = 0
    found: dict[str, Counter[str]] = {by: Counter() for by in PICKS[1:]}
    for _, *values in db.execute(query.execution_options(yield_per=5000)):
        images += 1
        for by, value in zip(found, values, strict=True):
            if group := _group(by, value):
                found[by][group] += 1
    films = ((release.stats or {}).get("frames") or {}).get("videos") or 0
    return {
        "images": images,
        "films": bool(films) and films >= len((release.stats or {}).get("cameras") or []),
        "groups": [
            {"by": by, "groups": len(count), "images": sum(count.values())}
            for by, count in found.items()
            if 1 < len(count) < sum(count.values())
        ],
    }


# ---- versions made of one of those ------------------------------------------------------------------------


def carried(base: Release | None) -> dict[str, Any]:
    """The rule a version made from ``base`` (its labels fixed, some of its images) goes on with: whose it was is
    kept in ``from``."""
    if base is None or not base.recipe:
        return {}
    return {**base.recipe, "from": base.recipe.get("from") or {"release": base.id, "version": base.version}}


def note_fixes(db: Session, base: Release | None, release: Release, by_hand: bool = True) -> None:
    """Remember the labels ``release`` has otherwise than ``base``, the version it goes on from, with those ``base``
    had already (``MixFix``). ``by_hand``: an image back at its dataset's labels was put back by someone; else it only
    comes from before the fix (a folder downloaded earlier, a run on an older version), which stays remembered."""
    if base is None or not base.recipe:
        return
    mine, theirs, fix = aliased(ReleaseItem), aliased(ReleaseItem), aliased(MixFix)
    was = func.coalesce(fix.was_id, theirs.revision_id)
    changed = (
        select(literal(release.id), mine.item_id, mine.revision_id, was)
        .join(theirs, and_(theirs.item_id == mine.item_id, theirs.release_id == base.id))
        .outerjoin(fix, and_(fix.item_id == mine.item_id, fix.release_id == base.id))
        .where(mine.release_id == release.id, mine.revision_id != theirs.revision_id, mine.state != "unlabelled")
    )
    if not by_hand:
        changed = changed.where(mine.revision_id != was)
        if release.label_space_id != base.label_space_id and _alike(db, release, base):
            # the same labels written again for a longer list of classes are no fix
            now, before = aliased(LabelRevision), aliased(LabelRevision)
            text = lambda column: cast(column, Text)  # noqa: E731
            changed = (
                changed.join(now, now.id == mine.revision_id)
                .join(before, before.id == theirs.revision_id)
                .where(or_(
                    now.state != before.state, text(now.boxes) != text(before.boxes), text(now.hidden) != text(before.hidden)
                ))
            )  # fmt: skip
    _remember(db, base, release, except_for=changed.with_only_columns(mine.item_id))
    # labels a dataset of the rule has (or had) for the image came from there (``origins.take``): no fix of this one
    of_rule = [source["dataset"] for source in base.recipe["sources"]]
    theirs_too = select(ReleaseItem.item_id).join(Release, Release.id == ReleaseItem.release_id)
    theirs_too = theirs_too.where(
        ReleaseItem.item_id == mine.item_id, ReleaseItem.revision_id == mine.revision_id,
        Release.dataset_id.in_(of_rule), Release.status == "ready",
    ).exists()  # fmt: skip
    db.execute(insert(MixFix).from_select(FIX_COLUMNS, changed.where(mine.revision_id != was, ~theirs_too)))


FIX_COLUMNS = ["release_id", "item_id", "revision_id", "was_id"]


def _remember(db: Session, known: Release, release: Release, except_for: Any) -> None:
    """The fixes ``known`` has, for ``release`` as well."""
    fix = aliased(MixFix)
    rows = select(literal(release.id), fix.item_id, fix.revision_id, fix.was_id)
    rows = rows.where(fix.release_id == known.id, fix.item_id.not_in(except_for))
    db.execute(insert(MixFix).from_select(FIX_COLUMNS, rows))


def _alike(db: Session, one: Release, other: Release) -> bool:
    """The class numbers of the one mean the same in the other, which may have more (or fewer) of them."""
    from . import drafts  # noqa: PLC0415

    a, b = db.get(LabelSpace, one.label_space_id), db.get(LabelSpace, other.label_space_id)
    return drafts._continues(a, b) or drafts._continues(b, a)


def join_in(db: Session, release: Release, renamed: bool = False) -> None:
    """A version that comes into a dataset picked by a rule any other way than a fix confirmed there (a module's
    results, an import, one put together from others) goes on with the rule, and its labels are fixes like any: what is
    fixed in it later is not lost when the rule is applied again. ``renamed``: its classes were renamed on purpose,
    which is no fix of any image. Nothing happens in any other dataset."""
    db.flush()
    base = newest_mixed(db, release.dataset_id, but=release.id)
    if base is None:
        return
    release.recipe = carried(base)
    if renamed:
        _remember(db, base, release, except_for=select(MixFix.item_id).where(MixFix.release_id == release.id))
    else:
        note_fixes(db, base, release, by_hand=False)
    db.flush()


def catch_up(db: Session, release: Release, since: Any = None) -> None:
    """A version that was not to be seen while newer ones were made (in the trash ``since`` then, or still being
    imported): the newest one learns of the fixes in it, or applying the rule again would leave them out unsaid."""
    if not release.recipe:
        return
    db.flush()
    newest = newest_mixed(db, release.dataset_id)
    if newest is None or newest.id == release.id or (since is not None and newest.created_at <= since):
        return
    _remember(db, release, newest, except_for=select(MixFix.item_id).where(MixFix.release_id == newest.id))


def home_of(db: Session, release: Release, item_id: int) -> dict[str, str] | None:
    """For an image open in a version picked by a rule: the dataset it belongs to, where a fix of its labels goes when
    the rule is applied again (none named: no dataset of the rule has it any more). None for any other version."""
    if not release.recipe:
        return None
    wanted = list(dict.fromkeys(source["dataset"] for source in release.recipe["sources"]))
    having = select(Release.dataset_id).join(ReleaseItem, ReleaseItem.release_id == Release.id)
    having = having.where(
        ReleaseItem.item_id == item_id,
        Release.dataset_id.in_(wanted),
        Release.status == "ready",
        Release.deleted_at.is_(None),
    )
    has = set(db.scalars(having))
    dataset = next((db.get(Dataset, i) for i in wanted if i in has), None)
    return {"id": dataset.id, "name": dataset.name} if dataset is not None else {"id": "", "name": ""}


def view(db: Session, release: Release) -> dict[str, Any] | None:
    """For a version's screen: its rule, what was taken of each dataset, and which of them have a newer version."""
    if not release.recipe:
        return None
    made = release.recipe.get("made") or {}
    project = db.get(Dataset, release.dataset_id).project_id
    sources = []
    for rule, said in zip(release.recipe["sources"], made.get("sources") or [], strict=False):
        dataset = db.get(Dataset, rule["dataset"])
        if dataset is not None and dataset.project_id != project:
            dataset = None  # one of the two was moved to another project: as good as gone for the rule
        newest = _newest(db, dataset.id) if dataset is not None else None
        newer = newest is not None and not rule["release"] and newest.id != said["release"]
        now = {"id": newest.id, "version": newest.version, "created_at": iso(newest.created_at)} if newer else None
        sources.append(
            {
                **said,
                "rule": rule,
                "gone": dataset is None or newest is None,
                "newer": now,
            }
        )
    origin = release.recipe.get("from")
    if origin:  # not the rule's own: fixed (or picked from) since
        first = db.get(Release, origin["release"])
        origin = {**origin, **({"version": first.version} if first is not None else {}), "gone": first is None}
    return {
        "seed": release.recipe.get("seed", 0),
        "sources": sources,
        "against": made.get("against") if not origin else None,
        "from": origin,
        "fixed": db.scalar(select(func.count()).select_from(MixFix).where(MixFix.release_id == release.id)) or 0,
    }

