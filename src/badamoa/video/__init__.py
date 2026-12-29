"""Pictures taken from videos: what the Hub and a node both have to know (the settings, the library).

The node looks through a folder of videos and takes pictures from them (``badamoa.node.video``) with the script beside
this file (``extract.py``), run in an environment of its own. What comes out is a dataset version of images nobody
has labelled yet, like any other folder of images.

The library is ``opencv-python-headless``. Against PyAV (``av``): its wheels carry FFmpeg under the LGPL, PyAV's carry
one built with x264 and x265 (GPL); both read H.264, H.265, MJPEG, VP9, AV1, MPEG-2, WMV and Dahua's .dav on Linux and
Windows; OpenCV turns a rotated video upright and writes the JPEG itself. One exact version, so that every server makes
the same picture, byte for byte, from the same video.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

SUFFIXES = (
    ".mp4", ".avi", ".mkv", ".mov", ".m4v", ".ts", ".mpg", ".mpeg", ".wmv", ".webm", ".flv", ".dav",
)  # fmt: skip
SCRIPT = Path(__file__).with_name("extract.py")
ENVIRONMENT: dict[str, Any] = {
    "kind": "auto",
    "requirements": ["opencv-python-headless==5.1.0.95"],
    "python": "3.12",
    "torch": False,
}
SINCE = (0, 124, 0)  # nodes from here on take pictures from videos
QUALITY = 95  # of the JPEG
# every: seconds between looks · skip_same: leave out a picture nearly the same as the last one taken ·
# max_frames: at most this many from one video, spread over the whole of it (0: no limit) ·
# start, end: the part of each video to look at, in seconds (end 0: to its end)
DEFAULTS: dict[str, Any] = {"every": 2.0, "skip_same": True, "max_frames": 200, "start": 0.0, "end": 0.0}


def seconds(value: Any) -> float:
    """A time as given: seconds, or "1:23" / "1:02:03". Raises ``ValueError``."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, str) and ":" in value:
        total = 0.0
        parts = value.strip().split(":")
        if len(parts) > 3 or not all(p.strip() for p in parts):
            raise ValueError(value)
        for part in parts:
            total = total * 60 + float(part)
    else:
        total = float(value)
    if not math.isfinite(total) or total < 0:
        raise ValueError(value)
    return round(total, 3)


def clock(value: float) -> str:
    """83.4 → "1:23", 3723 → "1:02:03"."""
    whole = max(0, int(value))
    hours, minutes, secs = whole // 3600, whole // 60 % 60, whole % 60
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def clean(settings: dict[str, Any] | None) -> dict[str, Any]:
    """The settings with the defaults for what is left out. Raises ``ValueError`` with what to say."""
    given = {k: v for k, v in (settings or {}).items() if v is not None}
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"영상 설정에 없는 이름입니다: {', '.join(sorted(unknown))}")
    out = {**DEFAULTS, **given}
    try:
        out["every"] = round(float(out["every"]), 3)
    except (TypeError, ValueError):
        raise ValueError("몇 초마다 뽑을지는 숫자로 적으세요.") from None
    if not 0.04 <= out["every"] <= 86_400:  # (false for NaN too)
        raise ValueError("몇 초마다 뽑을지는 0.04초에서 하루(86400초) 사이여야 합니다.")
    try:
        out["max_frames"] = int(out["max_frames"])
    except (TypeError, ValueError, OverflowError):
        raise ValueError("영상 하나에서 최대 몇 장인지는 숫자로 적으세요 (0 = 제한 없음).") from None
    if not 0 <= out["max_frames"] <= 1_000_000:
        raise ValueError("영상 하나에서 최대 몇 장인지는 0(제한 없음)에서 1,000,000 사이여야 합니다.")
    out["skip_same"] = bool(out["skip_same"])
    for name, what in (("start", "시작"), ("end", "끝")):
        try:
            out[name] = seconds(out[name])
        except (TypeError, ValueError):
            raise ValueError(f"{what} 시각은 초(90)나 분:초(1:30)로 적으세요.") from None
    if out["end"] and out["end"] <= out["start"]:
        raise ValueError("끝 시각은 시작 시각보다 뒤여야 합니다.")
    return out


def looks(length: float, settings: dict[str, Any]) -> int:
    """The most pictures a video of that length gives: one at the start of the part, then one every ``every`` s."""
    end = min(length, settings["end"]) if settings["end"] else length
    if end <= settings["start"]:
        return 0
    count = int((end - settings["start"]) / settings["every"] - 1e-6) + 1
    return min(count, settings["max_frames"]) if settings["max_frames"] else count
