"""The web part is built on Windows and macOS too, where RunFound.tsx and runFindings.ts are one and the same module."""

from collections import defaultdict
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1] / "web" / "src"


def test_no_two_modules_differ_only_in_upper_and_lower_case():
    names = defaultdict(set)
    for path in SOURCES.rglob("*"):
        if path.suffix in {".ts", ".tsx"}:
            module = path.relative_to(SOURCES).with_suffix("").as_posix()
            names[module.lower()].add(module)
    assert names
    assert [sorted(same) for same in names.values() if len(same) > 1] == []
