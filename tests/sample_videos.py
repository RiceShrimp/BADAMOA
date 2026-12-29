"""Small videos for the tests, drawn here (nothing is kept in the repository): run in the video environment, which
has OpenCV, or with PyAV when H.264 / H.265 are wanted.

    python sample_videos.py cv <folder>    MJPEG, MPEG-4 and VP9; a rotated one; very short, cut short and broken ones
    python sample_videos.py av <folder>    H.264 and H.265 as cameras write them

Each has a sky, a ground and a box that moves, stands still for the seconds in ``STILL`` and moves on.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

STILL = (4.0, 8.0)
FPS = 10


def picture(t: float, width: int, height: int, tint: int = 0) -> np.ndarray:
    moved = t if t < STILL[0] else STILL[0] if t < STILL[1] else t - (STILL[1] - STILL[0])
    image = np.full((height, width, 3), (60, 90 + tint, 60), np.uint8)
    image[: height // 4] = (200, 60, 30)  # the sky: at the top once a rotated video stands upright
    x = int(moved * 12) % (width - 40)
    image[height // 2 : height // 2 + 30, x : x + 40] = (240, 240, 240)
    return image


def upright(path: Path) -> None:
    """Say in an mp4's own words (the track header's matrix) that it is to be shown turned by 90 degrees."""
    data = bytearray(path.read_bytes())
    at = data.index(b"tkhd") + 4
    matrix = at + (4 + 20 if data[at] == 0 else 4 + 32) + 16
    one = 1 << 16
    data[matrix : matrix + 36] = struct.pack(">9i", 0, one, 0, -one, 0, 0, 0, 0, 1 << 30)
    path.write_bytes(data)


def with_cv(folder: Path) -> None:
    import cv2

    def make(name: str, codec: str, seconds: float, size=(160, 120), tint=0, turned=False) -> Path:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        width, height = size
        shown = (height, width) if turned else (width, height)
        plain = folder / f"making{path.suffix}"  # OpenCV writes to a plain name on every system
        out = cv2.VideoWriter(str(plain), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*codec), FPS, (width, height))
        assert out.isOpened(), codec
        for i in range(int(seconds * FPS)):
            image = picture(i / FPS, *shown, tint)
            out.write(cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE) if turned else image)
        out.release()
        plain.replace(path)
        return path

    make("도로 (입구).avi", "MJPG", 12)
    make("yard/gate.mp4", "mp4v", 10, tint=40)
    make("tall.webm", "VP90", 6, size=(120, 160), tint=80)
    upright(make("turned.mp4", "mp4v", 6, tint=100, turned=True))
    make("short.avi", "MJPG", 0.1, tint=120)
    whole = make("cut.avi", "MJPG", 20, tint=140).read_bytes()
    (folder / "cut.avi").write_bytes(whole[: len(whole) // 2])
    (folder / "broken.mp4").write_bytes(b"this is no video" * 200)
    (folder / "empty.mkv").write_bytes(b"")


def with_av(folder: Path) -> None:
    import av

    for name, codec in (("camera264.mp4", "libx264"), ("camera265.mkv", "libx265"), ("camera264.ts", "libx264")):
        container = av.open(str(folder / name), "w")
        stream = container.add_stream(codec, rate=FPS)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 160, 120, "yuv420p"
        for i in range(10 * FPS):
            image = picture(i / FPS, 160, 120, tint=len(name) + (codec == "libx265") * 30)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, "bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()


if __name__ == "__main__":
    {"cv": with_cv, "av": with_av}[sys.argv[1]](Path(sys.argv[2]))
