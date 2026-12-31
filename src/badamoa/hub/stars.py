"""Datasets a person starred (즐겨찾기): theirs alone, kept with the rest of what they arranged (``User.orders``), and the
first of their project wherever its datasets are listed or picked from."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from .models import User

KEY = "datasets.starred"


def of(user: User | None) -> list[str]:
    return list((user.orders or {}).get(KEY) or []) if user is not None else []


def first(user: User | None, rows: Iterable[Any], id_of: Callable[[Any], str]) -> list[Any]:
    """``rows`` with those of starred datasets before the others, each part in the order it came in."""
    starred = set(of(user))
    return sorted(rows, key=lambda row: id_of(row) not in starred)
