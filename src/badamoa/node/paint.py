"""Places to hide (``LabelRevision.hidden``): painted grey in a copy of the image, for trainings and evaluations.

A place holds something nobody could tell for sure: left visible it would be learned as background, so the code sees
grey there. The registered image, and a copy received from another server, are only ever read.

What is painted, place by place, and all of it together: the place, except where a label's box lies over it. A label
of another class that holds 90% of the place by itself (the car, for a plate on it) does not count for that place; one
of the same class, or one that only partly overlaps it, does. An image of which more than half gets painted is left out.

The painted copies are kept (``cache/painted``) by the image's content and what was painted, so the next training on
the same labels links them; other labels or places give another copy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageOps

GREY = (124, 116, 104)  # the mean colour of ImageNet's pictures: what most backbones take for "nothing"
MAX_SHARE = 0.5  # an image of which more would be grey is left out
WITHIN = 0.9  # a place this much inside a label of another class is a part of that object
QUALITY = 95
RULES = 1  # goes up when the same places would be painted otherwise: older copies are then made again
WORKERS = min(8, os.cpu_count() or 1)
AT_ONCE = 256  # images painted ahead of the one being written
EXIF_ORIENTATION = 0x0112


@dataclass
class Painted:
    """What became of an image with places to hide: ``path`` the copy to use (None: the image itself, every place
    lies under labels), or ``why`` it is left out (``over_half`` | ``unreadable``)."""

    path: Path | None = None
    why: str = ""
    size: tuple[int, int] = (0, 0)  # as shown (a photo stored on its side, upright)


def _edges(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """A stored box (centre and size, 0..1) in pixels, to a hundredth: without that nearly every box drawn on whole
    pixels would grow by one. A box kept to five places only (an imported or hand-drawn one) is off by more on a wide
    image: an edge as close to a whole pixel as that is taken for it."""
    off = 7.5e-6 if all(round(v, 5) == v for v in box[:4]) else 0.0  # half a step of the centre, a quarter of the size

    def near(value: float, size: int) -> float:
        whole = round(value)
        return float(whole) if abs(value - whole) <= off * size + 1e-9 else round(value, 2)

    cx, cy, w, h = box[:4]
    return (
        near((cx - w / 2) * width, width),
        near((cy - h / 2) * height, height),
        near((cx + w / 2) * width, width),
        near((cy + h / 2) * height, height),
    )


def _cut(edges: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int] | None:
    """The whole pixels a box touches, inside the image."""
    x1, y1 = max(0, math.floor(edges[0])), max(0, math.floor(edges[1]))
    x2, y2 = min(width, math.ceil(edges[2])), min(height, math.ceil(edges[3]))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def mask_of(
    width: int,
    height: int,
    hidden: list[tuple[Any, tuple[float, float, float, float]]],
    labels: list[tuple[Any, tuple[float, float, float, float]]],
) -> Image.Image:
    """What to paint (255) of an image: places and labels as (class, x1, y1, x2, y2 in pixels)."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    def fill(target: ImageDraw.ImageDraw, edges: tuple[float, float, float, float], value: int) -> None:
        cut = _cut(edges, width, height)
        if cut:
            target.rectangle((cut[0], cut[1], cut[2] - 1, cut[3] - 1), fill=value)

    for _, place in hidden:
        fill(draw, place, 255)
    for _, box in labels:
        fill(draw, box, 0)
    for cls, place in hidden:
        area = max((place[2] - place[0]) * (place[3] - place[1]), 1e-9)

        def within(box: tuple[float, float, float, float], place: Any = place, area: float = area) -> float:
            across = max(0.0, min(box[2], place[2]) - max(box[0], place[0]))
            return across * max(0.0, min(box[3], place[3]) - max(box[1], place[1])) / area

        if not any(other != cls and within(box) >= WITHIN for other, box in labels):
            continue
        part = Image.new("L", (width, height), 0)
        on_part = ImageDraw.Draw(part)
        fill(on_part, place, 255)
        for other, box in labels:  # a label of its own class, or one it only touches, still stays visible
            if other == cls or within(box) < WITHIN:
                fill(on_part, box, 0)
        mask = ImageChops.lighter(mask, part)
    return mask


def _shown_size(image: Image.Image) -> tuple[int, int]:
    turned = image.getexif().get(EXIF_ORIENTATION) in (5, 6, 7, 8)
    return (image.height, image.width) if turned else (image.width, image.height)


def _rgb(image: Image.Image) -> Image.Image:
    """The picture upright, in the colours a training reads (a 16-bit one brought to 8 bits, not cut off)."""
    image = ImageOps.exif_transpose(image) or image
    if image.mode.startswith("I"):
        image = image.convert("I").point(lambda v: v / 256).convert("L")
    return image.convert("RGB")


def _key(hidden: list[list[float]], labels: list[list[float]]) -> str:
    said = json.dumps([RULES, sorted(hidden), sorted([b[0], *b[1:5]] for b in labels)], separators=(",", ":"))
    return hashlib.sha256(said.encode()).hexdigest()[:20]


def painted(source: Path, sha256: str, hidden: list[list[float]], labels: list[list[float]], kept: Path) -> Painted:
    """The painted copy of an image: the one kept from before, else made now. ``hidden`` and ``labels`` as stored:
    ``[class, cx, cy, w, h, …]`` (class -1: a place of no class)."""
    labels = [b for b in labels if len(b) >= 5]
    try:
        with Image.open(source) as image:
            width, height = _shown_size(image)
            mask = mask_of(
                width,
                height,
                [(int(b[0]), _edges(b[1:5], width, height)) for b in hidden],
                [(int(b[0]), _edges(b[1:5], width, height)) for b in labels],
            )
            grey = mask.histogram()[255]
            if not grey:
                return Painted(size=(width, height))
            if grey > MAX_SHARE * width * height:
                return Painted(why="over_half", size=(width, height))
            target = kept / sha256[:2] / f"{sha256}-{_key(hidden, labels)}.jpg"
            try:
                if target.stat().st_size > 0:
                    os.utime(target)  # used now: the oldest unused ones go first
                    return Painted(target, size=(width, height))
            except OSError:
                pass
            copy = _rgb(image)
        copy.paste(GREY, (0, 0, width, height), mask)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}.part")
        copy.save(partial, "JPEG", quality=QUALITY, subsampling=0)
        partial.replace(target)
        return Painted(target, size=(width, height))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        print(f"칠하지 못해 뺀 이미지: {source} ({e})", flush=True)
        return Painted(why="unreadable")


def each(
    items: Iterable[Any], work: Callable[[Any], Painted | None], log: Callable[[int], None] | None = None
) -> Iterator[tuple[Any, Painted | None]]:
    """Each item with what ``work`` made of it, in order, a few hundred ahead on several threads (Pillow lets go of
    the interpreter while it reads and writes pictures). ``work`` returns None for an item with nothing to paint."""
    stream = iter(items)
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while batch := list(islice(stream, AT_ONCE)):
            for item, result in zip(batch, pool.map(work, batch), strict=True):
                if result is not None:
                    done += 1
                    if log is not None and done % 1000 == 0:
                        log(done)
                yield item, result


# ---- the copies kept ---------------------------------------------------------------------------------


def usage(folders: Iterable[Path]) -> tuple[int, int]:
    """Bytes and files of the painted copies kept."""
    size = count = 0
    for path in _copies(folders):
        try:
            size, count = size + path.stat().st_size, count + 1
        except OSError:
            pass
    return size, count


def _copies(folders: Iterable[Path]) -> Iterator[Path]:
    for folder in folders:
        for current, _, names in os.walk(folder):
            yield from (Path(current) / name for name in names)


def forget(folders: Iterable[Path], shas: set[str]) -> int:
    """The copies of images whose own copy left this server go with it."""
    gone = 0
    for folder in folders:
        for sha in shas:
            for path in (folder / sha[:2]).glob(f"{sha}-*.jpg"):
                try:
                    path.unlink()
                    gone += 1
                except OSError:
                    pass
    return gone


def sweep(folders: Iterable[Path], days: int, now: float | None = None) -> tuple[int, int]:
    """Remove copies no training used for ``days`` days (0: every one). A training under way has its own link."""
    now = time.time() if now is None else now
    cutoff = now - days * 86400
    removed = freed = 0
    for path in _copies(folders):
        try:
            stat = path.stat()
            if stat.st_mtime >= (now - 86400 if path.suffix == ".part" else cutoff if days else now + 1):
                continue
            path.unlink()
        except OSError:
            continue
        removed, freed = removed + 1, freed + stat.st_size
    return removed, freed
