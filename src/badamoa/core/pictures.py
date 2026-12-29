"""What the Hub and a node both know about reading pictures for 추론."""

from __future__ import annotations

from typing import Any

MAX_PIXELS = 178_000_000  # the most Pillow (and so the templates reading with it) opens without refusing


def eight_bits(picture: Any) -> Any:
    """A 16-bit (32-bit, float) picture as grey from 0 to 255: by 256 as image libraries do, or by its own range."""
    if not (picture.mode.startswith("I") or picture.mode == "F"):
        return picture
    top = picture.getextrema()[1]
    scale = 1 / 256 if 255 < top <= 65535 else (255 / top if top > 65535 else (255.0 if top <= 1 else 1.0))
    return picture.convert("F").point(lambda v: v * scale).convert("L")
