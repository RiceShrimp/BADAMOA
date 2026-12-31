"""Numbers worked out from many rows, kept in this process for as long as what they come from has not changed.

A first screen shows every dataset at a glance, and most of them are as they were a minute ago. ``stamp`` says so: a few
small values, quick to read, that differ once anything the number depends on does. It is read from the database (never a
flag someone has to remember to set), before the number is: a change in between only means it is worked out once more."""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Any

MOST = 2000  # numbers kept; the oldest go first

_kept: dict[Hashable, tuple[Any, Any]] = {}
_lock = threading.Lock()


def kept(key: Hashable, stamp: Any, work: Callable[[], Any]) -> Any:
    """``work()``'s answer, or the one kept under ``key`` when the stamp is the same (None is no answer: asked again).
    Not to be changed by the caller."""
    with _lock:
        found = _kept.get(key)
    if found is not None and found[0] == stamp:
        return found[1]
    answer = work()
    if answer is None:
        return None
    with _lock:
        _kept.pop(key, None)
        _kept[key] = (stamp, answer)
        while len(_kept) > MOST:
            _kept.pop(next(iter(_kept)))
    return answer


def clear() -> None:
    with _lock:
        _kept.clear()
