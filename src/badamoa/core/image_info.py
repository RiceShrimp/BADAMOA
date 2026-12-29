"""``image_info.csv`` (or ``.json``): what is known of each image besides its labels, one row an image::

    file,camera,site,taken_at,label_source,frame_ms
    images/train/a.jpg,gate-1,north,2026-05-01 13:20:00,checked by hand,

It comes with a folder to import (at its top), goes out with a download, and is put onto a version registered before.
Made by hand in a spreadsheet as often as not, so the header may be in Korean, the separator a comma, a semicolon or a
tab, the text UTF-8 or a Korean Excel's cp949, and a time in any of the ways people write one. An empty cell says
nothing (what is known stays); a lone ``-`` says there is none.

- ``file``: the image's path in the folder (or on its server), or its file name alone when only one image has it. A
  version's downloaded list of images has ``sha256`` and ``item_id`` too; either names an image as well.
- ``camera``, ``site``: any text. ``taken_at``: a wall clock's time where the image was taken.
- ``label_source``: where the image's labels come from, in the words of whoever made them.
- ``frame_ms``: the image is from a video (``camera`` is then the video): when in it, in milliseconds.

What does not fit is counted and told with examples. A file that cannot be read at all is an error (``BadList``).
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

CSV, JSON = "image_info.csv", "image_info.json"
NAMES = (CSV, JSON)
FIELDS = ("camera", "site", "taken_at", "label_source", "frame_ms")
COLUMNS = ("file", *FIELDS)
EXAMPLES = 5
LONGEST = {"camera": 1024, "site": 64, "label_source": 255}
NONE = "-"  # a cell that says there is none (an empty one says nothing)

# how people call the columns
WORDS = {
    "file": ("file", "path", "image", "파일", "이미지", "경로"),
    "file_name": ("file_name", "filename", "name", "파일 이름", "파일이름", "파일명"),
    "sha256": ("sha256",),
    "item_id": ("item_id", "이미지 번호"),
    "camera": ("camera", "camera_id", "cam", "카메라", "영상"),
    "site": ("site", "사이트", "장소"),
    "taken_at": ("taken_at", "taken", "captured_at", "datetime", "찍은 때", "촬영 시각", "촬영시각", "촬영 일시"),
    "label_source": ("label_source", "라벨 출처", "라벨출처"),
    "frame_ms": ("frame_ms",),
}
# columns of a version's downloaded list (``item_lists``) and of a download's files.csv: known, nothing to take from
# (its ``path`` is the file)
KNOWN = {"dataset", "version", "split", "server", "state", "boxes", "classes", "width", "height", "registered_path",
         "rank", "score"}  # fmt: skip


# for a folder that cannot be changed: the import's ``skip_info``
WITHOUT = "폴더를 고칠 수 없으면 '이미지 정보 목록은 빼고 가져오기'를 고르세요."


class BadList(RuntimeError):
    """The file is there but is no such list."""


@dataclass
class Row:
    file: str = ""
    sha256: str = ""
    item_id: int = 0
    info: dict[str, Any] = field(default_factory=dict)  # field → value ("" for none); a field not said is not in it

    @property
    def called(self) -> str:
        return self.file or self.sha256[:12] or str(self.item_id)


@dataclass
class Listed:
    rows: list[Row] = field(default_factory=list)
    bad: int = 0  # rows, or cells of them, not written as they should be
    bad_examples: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)  # columns that say nothing we know
    empty: int = 0  # rows that name an image and say nothing of it

    def wrong(self, where: str, why: str) -> None:
        self.bad += 1
        if len(self.bad_examples) < EXAMPLES:
            self.bad_examples.append(f"{where}: {why}")


def plain(name: str) -> str:
    name = name.strip().replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    return name


_TIME = re.compile(
    r"^(\d{4})\s*[-./:년]\s*(\d{1,2})\s*[-./:월]\s*(\d{1,2})\s*[.일]?"
    r"(?:[T\s]+(오전|오후|AM|PM|am|pm)?\s*(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,]\d+)?)?\s*(AM|PM|am|pm)?)?"
    r"\s*(?:Z|[+-]\d{2}:?\d{2})?$"
)


def moment(text: str) -> datetime:
    """A time as people write it: 2026-05-01 13:20:00, 2026.5.1 13:20, 2026:05:01 13:20:00 (a camera's EXIF),
    2026-05-01T13:20:00+09:00 (the clock's own time counts), 2026-05-01 오후 1:20. Raises ``ValueError``."""
    found = _TIME.match(text.strip())
    if not found:
        raise ValueError(text)
    year, month, day, before, hour, minute, second, after = found.groups()
    hours = int(hour or 0)
    half = (before or after or "").upper()
    if half:
        if not 1 <= hours <= 12:
            raise ValueError(text)
        hours = hours % 12 + (12 if half in ("오후", "PM") else 0)
    return datetime(int(year), int(month), int(day), hours, int(minute or 0), int(second or 0))


def _value(name: str, text: str) -> Any:
    """A cell's value. Raises ``ValueError`` with what is wrong."""
    if text == NONE:
        return None if name in ("taken_at", "frame_ms") else ""
    if name == "taken_at":
        try:
            return moment(text).isoformat()
        except ValueError:
            raise ValueError(f"찍은 때를 읽을 수 없습니다 ({text[:40]}). 2026-05-01 13:20:00처럼 적으세요") from None
    if name == "frame_ms":
        try:
            value = int(float(text))
        except (ValueError, OverflowError):
            value = -1
        if value < 0:
            raise ValueError(f"frame_ms는 0 이상의 숫자(밀리초)입니다 ({text[:40]})")
        return value
    if len(text) > LONGEST[name]:
        raise ValueError(f"{name}은 {LONGEST[name]}자까지입니다")
    return text


def _text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise BadList("글자를 읽을 수 없습니다. 엑셀에서 'CSV UTF-8(쉼표로 분리)'로 저장하세요.")


def _known(header: str) -> str:
    low = " ".join(header.strip().lower().split())
    return next((name for name, words in WORDS.items() if low in words), "")


def _take(listed: Listed, where: str, cells: dict[str, str]) -> None:
    row = Row(file=plain(cells.get("file") or cells.get("file_name") or ""), sha256=cells.get("sha256", "").strip().lower())
    if (number := cells.get("item_id", "").strip()).isdigit():
        row.item_id = int(number)
    if not (row.file or row.sha256 or row.item_id):
        if any(v.strip() for v in cells.values()):
            listed.wrong(where, "어느 이미지인지 없습니다 (file)")
        return
    for name in FIELDS:
        text = cells.get(name, "").strip()
        if not text:
            continue
        try:
            row.info[name] = _value(name, text)
        except ValueError as e:
            listed.wrong(f"{where} {row.called}", str(e))
    if row.info:
        listed.rows.append(row)
    else:
        listed.empty += 1


def _from_csv(text: str) -> Listed:
    first = text.lstrip("\r\n").split("\n", 1)[0]
    comma = max(",;\t", key=first.count)
    reader = csv.reader(io.StringIO(text), delimiter=comma)
    header = next((row for row in reader if any(c.strip() for c in row)), None)
    if header is None:
        raise BadList("비어 있습니다.")
    names = [_known(h) for h in header]
    if not {"file", "file_name", "sha256", "item_id"} & set(names):
        raise BadList(f"첫 줄에 file 열이 없습니다. 첫 줄은 열 이름이어야 합니다: {', '.join(COLUMNS)}")
    if not set(FIELDS) & set(names):
        raise BadList(f"첫 줄에 넣을 정보의 열이 없습니다. 쓰는 열: {', '.join(FIELDS)}")
    listed = Listed()
    strange = [h.strip() for h, name in zip(header, names, strict=True) if not name and h.strip()]
    listed.unknown = [h for h in strange if h.lower() not in KNOWN]
    try:
        for row in reader:
            _take(listed, f"{reader.line_num}번째 줄", {n: v for n, v in zip(names, row, strict=False) if n})
    except csv.Error as e:
        raise BadList(f"{reader.line_num}번째 줄에서 멈췄습니다: {e}") from e
    return listed


def _from_json(text: str) -> Listed:
    form = '{"images": {"이미지 경로": {"camera": …, "site": …}}}'
    try:
        said = json.loads(text)
    except ValueError as e:
        raise BadList(f"JSON으로 읽지 못했습니다 ({e}).") from e
    images = said.get("images") if isinstance(said, dict) else None
    if not isinstance(images, dict):
        raise BadList(f"형식이 다릅니다. {form}이어야 합니다.")
    listed, unknown = Listed(), {}
    for name, info in images.items():
        if not isinstance(info, dict):
            listed.wrong(str(name), "정보가 { }가 아닙니다")
            continue
        cells = {"file": str(name)}
        for key, value in info.items():
            known = _known(str(key))
            if known not in FIELDS:
                unknown[str(key)] = True
            elif value is None:
                cells[known] = NONE  # said to have none
            elif isinstance(value, str | int | float) and not isinstance(value, bool):
                cells[known] = str(value)
            else:
                listed.wrong(str(name), f"{key}가 글자나 숫자가 아닙니다")
        _take(listed, "", cells)
    listed.unknown = list(unknown)
    return listed


def parse(data: bytes) -> Listed:
    """A list from a file's content, CSV or JSON (told by how it begins). Raises ``BadList``."""
    text = _text(data)
    listed = _from_json(text) if text.lstrip()[:1] == "{" else _from_csv(text)
    if not listed.rows and not listed.bad:
        raise BadList("이미지에 대해 적힌 것이 없습니다.")
    return listed


def read(root: Path) -> Listed | None:
    """The folder's list, or None when it has none."""
    found = [root / name for name in NAMES if (root / name).is_file()]
    if not found:
        return None
    if len(found) > 1:
        raise BadList(f"{CSV}와 {JSON}이 함께 있습니다. 하나만 남기고 다시 가져오세요. {WITHOUT}")
    try:
        return parse(found[0].read_bytes())
    except (OSError, BadList) as e:
        why = f"{found[0].name}: {str(e).rstrip('. ')}."
        raise BadList(f"{why} 고친 뒤 다시 가져오세요. {WITHOUT}") from e


def give(listed: Listed, entries: Iterable[Any], names: Callable[[Any], list[str]]) -> dict[str, Any]:
    """Put each row with its image (``entry.info``). ``names``: the paths an image may be listed by. Returns what the
    import tells of the list: how much of it was used, and what did not fit."""
    by_path: dict[str, Row] = {}
    twice = 0
    for row in listed.rows:
        if row.file:
            twice += row.file in by_path
            by_path[row.file] = row  # listed twice: the later row counts
    left = dict(by_path)
    ways: dict[str, int] = {}  # of images listed by path: how many have each file name
    alone = {name for name in left if "/" not in name}  # listed by the file name only
    by_name: dict[str, list[Any]] = {}
    images = 0
    for entry in entries:
        listed_as = [name for name in dict.fromkeys(names(entry)) if name in left]
        if listed_as:
            entry.info, images = left.pop(listed_as[0]).info, images + 1
            for name in listed_as[1:]:  # the same image by another way of writing its path
                del left[name]
                twice += 1
            if entry.path.name in alone:
                ways[entry.path.name] = ways.get(entry.path.name, 0) + 1
        elif entry.path.name in alone:
            by_name.setdefault(entry.path.name, []).append(entry)
    several = []
    for name, count in ways.items():  # by its path and by its name alone: the path counts
        if name in left and count == 1 and name not in by_name:
            del left[name]
            twice += 1
    for name, those in by_name.items():
        if name not in left:
            continue
        if len(those) == 1:
            those[0].info, images = left.pop(name).info, images + 1
        else:
            several.append(name)
            left.pop(name)
    nameless = [row.called for row in listed.rows if not row.file]  # by hash or number: a version's, not a folder's
    return told(listed, images=images, unmatched=[*left, *nameless], several=several, twice=twice)


def told(listed: Listed, *, images: int, unmatched: list[str], several: list[str], twice: int = 0) -> dict[str, Any]:
    """What to say of a list once its rows have found their images. ``several``: file names more than one image has."""
    said = {
        "images": images,
        "rows": len(listed.rows),
        "unmatched": len(unmatched),
        "unmatched_examples": unmatched[:EXAMPLES],
        "several": len(several),
        "several_examples": several[:EXAMPLES],
        "twice": twice,
        "bad": listed.bad,
        "bad_examples": listed.bad_examples,
        "unknown": [u[:64] for u in listed.unknown[:20]],
    }
    return {k: v for k, v in said.items() if v or k in ("images", "rows")}


def in_words(said: dict[str, Any]) -> list[str]:
    """What did not fit, a line each."""
    some = lambda key: f" 예: {', '.join(said[key])}" if said.get(key) else ""  # noqa: E731
    out = []
    if n := said.get("unmatched"):
        out.append(f"맞는 이미지가 없는 {n:,}줄은 넣지 못했습니다.{some('unmatched_examples')}")
    if n := said.get("several"):
        what = f"파일 이름만 적혔는데 같은 이름의 이미지가 여럿인 {n:,}줄은 넣지 못했습니다. 폴더까지 적으세요."
        out.append(what + some("several_examples"))
    if n := said.get("twice"):
        out.append(f"같은 이미지가 두 번 적힌 {n:,}줄은 뒤의 것을 썼습니다.")
    if n := said.get("bad"):
        out.append(f"읽지 못한 값 {n:,}개는 넣지 못했습니다.{some('bad_examples')}")
    if n := said.get("films"):
        out.append(f"영상에서 뽑은 이미지 {n:,}장의 카메라는 그 영상의 이름이라 그대로 두었습니다.")
    if said.get("unknown"):
        out.append(f"모르는 열은 쓰지 않았습니다: {', '.join(said['unknown'])}")
    return out


def survey(folder: Path) -> dict[str, Any] | None:
    """For the import window: how much the folder's list holds, or what is wrong with it."""
    try:
        listed = read(folder)
    except BadList as e:
        return {"error": str(e)}
    if listed is None:
        return None
    fields = {name for row in listed.rows for name in row.info}
    return {"images": len(listed.rows), "fields": [f for f in FIELDS if f in fields], "bad": listed.bad}


def write(rows: Iterable[tuple[str, dict[str, Any]]]) -> str:
    """The list of a download as CSV text: (path, info) each, only the columns something is known for ("" for none)."""
    kept = [(path, {k: v for k, v in info.items() if v not in (None, "")}) for path, info in rows]
    columns = [f for f in FIELDS if any(f in info for _, info in kept)]
    if not columns:
        return ""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["file", *columns])
    writer.writerows([path, *(info.get(c, "") for c in columns)] for path, info in kept if info)
    return out.getvalue()
