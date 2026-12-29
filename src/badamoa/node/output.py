"""What a template's or a module's code says while it runs, read from its standard output.

A line is an ordinary one, for the log, or carries an event: a mark (``@@badamoa ``, ``@@module ``) and a JSON object.
The mark is looked for anywhere in the line: a progress bar leaves its line without an end, and what is written next
lands right behind it. An event that cannot be read is said in the log, never dropped without a word: a metric or a
result is missing then, and whoever looks for it has to know why.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

EVENT_PREFIX = "@@badamoa "
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # colours and cursor moves; the job log is plain text
PROGRESS = re.compile(r"\d+%\s*[━─╸]|\dit/s|s/it")  # one redraw of a progress bar
PROGRESS_EVERY_S = 5.0
BROKEN_SHOWN = 5  # so many are said one by one, the rest as a number at the end
_JSON = json.JSONDecoder()


def show(line: str) -> None:
    print(line, flush=True)


class Output:
    """Reads the lines a process prints: ``events()`` gives what it reports, everything else goes to ``show``. A bar
    redraws many times a second: the log keeps one state every few seconds (``bars=False``: none)."""

    def __init__(self, prefix: str = EVENT_PREFIX, show: Callable[[str], None] = show, bars: bool = True) -> None:
        self._prefix, self._show, self._bars = prefix, show, bars
        self._last_bar = float("-inf")
        self.broken = 0  # events that could not be read

    def events(self, stream: Iterable[str]) -> Iterator[dict[str, Any]]:
        for raw in stream:
            yield from self.line(raw)
        if self.broken > BROKEN_SHOWN:
            self._show(f"읽지 못한 기록이 모두 {self.broken}개입니다. 그만큼 지표나 파일이 빠졌을 수 있습니다.")

    def line(self, raw: str) -> Iterator[dict[str, Any]]:
        rest = ANSI.sub("", raw).rstrip()
        while True:
            at = self._mark(rest)
            if at < 0:
                self._log(rest)
                return
            self._log(rest[:at].rstrip())
            body = rest[at + len(self._prefix) :].lstrip()
            try:
                event, end = _JSON.raw_decode(body)
            except ValueError:
                event, end = None, len(body)
                again = self._mark(body)  # cut off by another event: that one may be whole
                if again >= 0:
                    end = again
            if isinstance(event, dict):
                yield event
            else:
                self._not_read(body[:end])
            rest = body[end:]
            if not rest.strip():
                return

    def _mark(self, text: str) -> int:
        """Where an event begins. In the middle of a line only a mark with an object behind it is one: the words may
        as well be somebody's sentence, and that stays in the log as it is."""
        mark = self._prefix.rstrip()
        at = text.find(mark)
        while at > 0 and not text[at + len(mark) :].lstrip().startswith("{"):
            at = text.find(mark, at + 1)
        return at if at < 0 or text[at + len(mark) : at + len(mark) + 1] in ("", " ") else -1

    def _log(self, line: str) -> None:
        if not line.strip():
            return
        if PROGRESS.search(line) and "100%" not in line:
            if not self._bars or time.monotonic() - self._last_bar < PROGRESS_EVERY_S:
                return
            self._last_bar = time.monotonic()
        self._show(line)

    def _not_read(self, body: str) -> None:
        self.broken += 1
        if self.broken <= BROKEN_SHOWN:
            self._show(f"코드가 보낸 기록 하나를 읽지 못해 건너뜁니다 (내용이 깨짐): {body[:200]}")
