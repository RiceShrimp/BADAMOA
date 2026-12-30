"""What an import has to tell: labels nobody could read, class numbers the folder's list does not have, images that
could not be opened, folders named twice … The node counts them (``Notes``), the Hub keeps them with the version and
both say them in the same words.

Counts are few whatever the folder's size. The files themselves may be hundreds of thousands: the node writes them to
a file of its own as it finds them and sends them a page at a time, and the Hub keeps a row each."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from collections.abc import Iterator
from typing import Any

# What a file listed is, as the downloaded list says it
KINDS = {
    "unread": "라벨 파일을 읽지 못함",
    "lines": "라벨 일부를 읽지 못함",
    "class": "목록에 없는 클래스 번호",
    "broken": "열 수 없는 이미지",
    "missing": "폴더에 없는 이미지",
    "list": "읽지 못한 라벨 목록",
    "outside": "클래스 폴더 밖의 이미지",
}
PAGE = 1000  # files sent to the Hub at once
MOST_NUMBERS = 200  # different class numbers counted one by one (more than this and the file is no label file)


class Notes:
    """The files an import tells of, on disk once there are many, and how many of each kind."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.numbers: Counter[int] = Counter()  # class numbers that are not in the list: how many labels each
        self.said: dict[str, Any] = {}  # whatever is not of one file
        self._file = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024, mode="w+", encoding="utf-8")

    def add(self, kind: str, file: str, detail: str = "") -> None:
        self.counts[kind] += 1
        self._file.write(json.dumps([kind, file[:1024], detail[:300]]) + "\n")

    def number(self, cls: int, labels: int = 1) -> None:
        if cls in self.numbers or len(self.numbers) < MOST_NUMBERS:
            self.numbers[cls] += labels

    def pages(self) -> Iterator[list[list[str]]]:
        self._file.seek(0)
        page: list[list[str]] = []
        for line in self._file:
            page.append(json.loads(line))
            if len(page) >= PAGE:
                yield page
                page = []
        if page:
            yield page

    def summary(self) -> dict[str, Any]:
        """Everything but the files: sent when the import begins."""
        return {
            **{kind: n for kind, n in self.counts.items() if n},
            **({"numbers": [[n, self.numbers[n]] for n in sorted(self.numbers)]} if self.numbers else {}),
            **self.said,
        }


def _numbers(told: dict[str, Any]) -> str:
    """6 (라벨 3개), 9 (라벨 1개) 외 2개"""
    rows = told.get("numbers") or []
    shown = ", ".join(f"{n}번(라벨 {count:,}개)" for n, count in rows[:5])
    return shown + (f" 외 {len(rows) - 5:,}개" if len(rows) > 5 else "")


def _made(names: list[str], count: int) -> str:
    return names[0] if count == 1 else f"{names[0]} ~ {names[-1]}"


def lines(told: dict[str, Any]) -> list[dict[str, Any]]:
    """What came of the folder that a person should know, a sentence each: [{"kind", "text"}], the gravest first."""
    out: list[dict[str, Any]] = []

    def say(kind: str, text: str) -> None:
        out.append({"kind": kind, "text": text})

    if n := told.get("unread"):
        other = told.get("other") or {}
        why = ""
        if other:
            suffixes = " · ".join(sorted(other))
            why = f" 그중 {sum(other.values()):,}장은 라벨이 {suffixes} 파일입니다. YOLO(.txt)나 COCO로 바꿔 가져오세요."
        rest = n - int(told.get("carried_unread") or 0)
        but = f" (앞 버전의 라벨을 이어받은 {n - rest:,}장 빼고)" if rest != n else ""
        say("unread", f"라벨을 읽지 못한 이미지 {n:,}장은 배경이 아니라 '아직 안 함'으로 넣었습니다{but}.{why}")
    if n := told.get("lines"):
        bad = int(told.get("bad") or 0)
        say("lines", f"라벨 일부를 읽지 못한 이미지 {n:,}장은 읽은 라벨만 넣었습니다 (못 읽은 라벨 {bad:,}개).")
    if told.get("numbers"):
        made = told.get("made")
        what = f"클래스 목록에 없는 번호가 있습니다: {_numbers(told)}."
        if made:
            what += f" 라벨을 잃지 않도록 {_made(made['names'], made['count'])} 클래스를 더해 넣었습니다."
            what += " 잘못된 번호라면 새 버전에서 그 클래스를 빼거나 이름을 바꾸세요."
        else:
            what += " 이 라벨은 넣지 않았습니다."
        say("class", what)
    elif made := told.get("made"):  # no list at all
        say("class", f"폴더에 클래스 이름이 없어 {_made(made['names'], made['count'])}(으)로 넣었습니다.")
    if silent := told.get("unnamed"):
        what = ", ".join(f"{n}번" for n in silent)
        say("class", f"data.yaml에 이름이 없는 클래스 번호({what})는 class_번호로 두었습니다.")
    if n := told.get("list"):
        say("list", f"라벨 목록(.json) {n:,}개를 제대로 읽지 못했습니다.")
    for same in told.get("same") or []:
        names = ("과 " if len(same["splits"]) == 2 else " · ").join(same["splits"])
        say(
            "split",
            f"data.yaml에서 {names}의 폴더가 같습니다({same['folder']}). 이미지를 {same['into']}에 한 번만 넣었습니다."
            " 나누려면 새 버전에서 split을 다시 나누세요.",
        )
    for inner in told.get("inside") or []:
        split, outer = inner["split"], inner["of"]
        say("split", f"data.yaml의 {split} 폴더가 {outer} 폴더 안에 있어, 그 이미지는 {split}에만 넣었습니다.")
    if n := told.get("both"):
        say("split", f"여러 split의 라벨 목록에 함께 있는 이미지 {n:,}장은 먼저 나온 split에만 넣었습니다.")
    if gone := told.get("gone"):
        what = " · ".join(f"{split}({path})" for split, path in gone)
        say("split", f"data.yaml에 적힌 {what} 폴더를 찾지 못해 넣지 못했습니다.")
    if n := told.get("broken"):
        say("broken", f"열 수 없는 이미지 {n:,}개는 넣지 않았습니다.")
    if n := told.get("missing"):
        say("missing", f"라벨 목록에 있지만 폴더에 없는 이미지 {n:,}장은 넣지 못했습니다.")
    if n := told.get("outside"):
        say("outside", f"클래스 폴더 밖에 있는 이미지 {n:,}장은 클래스를 알 수 없어 넣지 않았습니다.")
    if n := told.get("twice"):
        say("twice", f"내용이 같은 이미지 {n:,}장은 한 번만 넣었습니다.")
    if n := told.get("carried"):
        also = f" (그중 배경 {told['carried_background']:,}장)" if told.get("carried_background") else ""
        say("carried", f"폴더에 읽을 라벨이 없는 이미지 {n:,}장은 앞 버전의 라벨을 이어받았습니다{also}.")
    if told.get("not_told"):
        say(
            "not_told",
            f"서버의 MOA({told['not_told']})가 읽지 못한 라벨이나 라벨 파일이 없는 이미지를 알려 주지 못합니다."
            " 서버의 MOA를 업데이트하고 다시 가져오면 나옵니다.",
        )
    return out
