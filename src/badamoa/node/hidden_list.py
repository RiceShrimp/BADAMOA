"""``hidden.json``: the places to hide that come with a folder of labels, in the form a download writes it
(``exporter.write_archive``)::

    {"images": {"images/train/a.jpg": [{"class": "car", "box": [cx, cy, w, h]}, {"class": null, "box": […]}]}}

An image goes by its path in the folder (or by its file name alone, when only one image has it), a class by its name
(null: nobody could say), a box by its centre and size as shares of the image as people see it. The list is the
folder's whole word: an image it does not name has nothing to hide. What does not fit is counted and told with
examples, never dropped quietly; a file that cannot be read at all stops the import, for the images would go in as if
nothing were hidden.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NAME = "hidden.json"
EXAMPLES = 5
MIN_SIDE = 0.0005  # thinner than this (as a share of the image) is no place: as the Hub has it (``drafts``)

Place = list[Any]  # [class name or None, cx, cy, w, h]


class BadList(RuntimeError):
    """The file is there but is no such list."""


@dataclass
class Listed:
    places: dict[str, list[Place]]  # path in the folder → its places
    bad: int = 0  # places that are not written as they should be
    bad_examples: list[str] = field(default_factory=list)


def _wrong(place: Any) -> str:
    """Why this is no place to hide, or ""."""
    if not isinstance(place, dict) or not isinstance(place.get("box"), list) or len(place["box"]) != 4:
        return "class와 box [cx, cy, w, h]가 있어야 합니다"
    box = place["box"]
    if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in box):
        return "box에 숫자가 아닌 값이 있습니다"
    if place.get("class") is not None and not isinstance(place["class"], str):
        return "class는 이름(글자)이나 null이어야 합니다"
    if any(not -1e-4 <= v <= 1.0001 for v in box):
        return "box가 0~1 밖입니다 (이미지 크기에 대한 비율이어야 함)"
    cx, cy, w, h = box
    if min(1, cx + w / 2) - max(0, cx - w / 2) < MIN_SIDE or min(1, cy + h / 2) - max(0, cy - h / 2) < MIN_SIDE:
        return "넓이가 없습니다"
    return ""


def read(root: Path) -> Listed | None:
    """The folder's list, or None when it has none."""
    path = root / NAME
    if not path.is_file():
        return None
    hint = "고친 뒤 다시 가져오세요. 가릴 곳 없이 가져오려면 이 파일을 폴더 밖으로 옮기세요."
    try:
        said = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise BadList(f"{NAME}을 읽지 못했습니다 ({e}). {hint}") from e
    images = said.get("images") if isinstance(said, dict) else None
    if not isinstance(images, dict):
        form = '{"images": {"이미지 경로": [{"class", "box"}, …]}}'
        raise BadList(f"{NAME}의 형식이 다릅니다. {form}이어야 합니다. {hint}")
    out = Listed(places={})

    def bad(name: str, why: str, count: int = 1) -> None:
        out.bad += count
        if len(out.bad_examples) < EXAMPLES:
            out.bad_examples.append(f"{name}: {why}")

    for raw, places in images.items():
        name = _plain(raw)
        if not isinstance(places, list):
            bad(name, "가릴 곳의 목록이 아닙니다")
            continue
        good = []
        for place in places:
            why = _wrong(place)
            if why:
                bad(name, why)
            else:
                good.append([place.get("class"), *(round(float(v), 6) for v in place["box"])])
        if good:
            out.places.setdefault(name, []).extend(good)
    return out


def _plain(name: str) -> str:
    name = name.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    return name


def give(listed: Listed, entries: Iterable[Any], names: Callable[[Any], list[str]]) -> dict[str, Any]:
    """Put each listed place with its image (``entry.hidden``). ``names``: the paths an image may be listed by.
    Returns what the import tells of the list: how much of it was used, and what did not fit."""
    left = dict(listed.places)
    alone = {name for name in left if "/" not in name}  # listed by the file name only
    by_name: dict[str, list[Any]] = {}
    images = places = 0
    for entry in entries:
        found = [left.pop(name) for name in dict.fromkeys(names(entry)) if name in left]
        if found:
            entry.hidden = [place for one in found for place in one]
            images, places = images + 1, places + len(entry.hidden)
        elif entry.path.name in alone:
            by_name.setdefault(entry.path.name, []).append(entry)
    for name, those in by_name.items():
        if len(those) == 1 and name in left:
            those[0].hidden = left.pop(name)
            images, places = images + 1, places + len(those[0].hidden)
    return {
        "images": images,
        "places": places,
        "unmatched": len(left),  # images it lists that the folder does not have
        "unmatched_places": sum(len(p) for p in left.values()),
        "unmatched_examples": list(left)[:EXAMPLES],
        "bad": listed.bad,
        "bad_examples": listed.bad_examples,
    }


def survey(folder: Path) -> dict[str, Any] | None:
    """For the import window: how much the folder's list holds, or what is wrong with it."""
    try:
        listed = read(folder)
    except BadList as e:
        return {"error": str(e)}
    if listed is None:
        return None
    return {"images": len(listed.places), "places": sum(len(p) for p in listed.places.values()), "bad": listed.bad}
