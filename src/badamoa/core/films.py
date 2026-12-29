"""Whether a file is a video with pictures in it, by its outer structure alone: the Hub has no video library, and an
upload that cannot be one should be refused while the person is still there, not when a server tries to play it.

Only what is certain is said: a file with a structure this does not know passes, and so does one whose pictures turn
out broken (the server that reads it says so then).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

NOT_A_VIDEO = "영상으로 읽을 수 없는 파일입니다. 파일이 깨지지 않았는지 확인하세요."
CUT_SHORT = "끝까지 저장되지 않은 영상입니다(영상의 목록이 없음). 원본을 다시 복사하거나 다시 저장해 올리세요."
SOUND_ONLY = "소리만 있고 화면이 없는 파일입니다."
HEAD = 1 << 20
ATOMS = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot", b"moof", b"styp", b"sidx", b"uuid", b"udta"}
ASF = bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c")
ASF_VIDEO = bytes.fromhex("c0ef19bc4d5bcf11a8fd00805f5c442b")
ASF_AUDIO = bytes.fromhex("409e69f84d5bcf11a8fd00805f5c442b")


def problem(path: Path) -> str:
    """Why the file cannot be looked at as a video, in words for people; "" when nothing speaks against it."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(HEAD)
        if head[4:8] in ATOMS:
            return _mp4(f, size)
        if head[:4] == b"\x1aE\xdf\xa3":  # Matroska, WebM
            return _matroska(head)
        if head[:4] == b"RIFF" and head[8:11] == b"AVI":
            return "" if b"strhvids" in _packed(head) or b"strh" not in head else SOUND_ONLY
        if head[:3] == b"FLV":
            return "" if len(head) < 5 or head[4] & 1 or not head[4] & 4 else SOUND_ONLY
        if head[:16] == ASF:  # wmv
            return SOUND_ONLY if ASF_AUDIO in head and ASF_VIDEO not in head else ""
        if head[:4] == b"RIFF" or head[:3] == b"ID3" or head[:4] in (b"OggS", b"fLaC") and b"theora" not in head[:4096]:
            return SOUND_ONLY
    streams = (b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3", b"DHAV", b"DAHUA", b"\x00\x00\x00\x01", b"IMKH")
    if any(mark in head for mark in streams) or _transport(head):  # MPEG, camera recorders' own, bare H.264 / H.265
        return ""
    return NOT_A_VIDEO


def _packed(head: bytes) -> bytes:
    """An AVI's stream headers as "strh" + kind, the length between them left out."""
    out, at = b"", head.find(b"strh")
    while at >= 0:
        out += b"strh" + head[at + 8 : at + 12]
        at = head.find(b"strh", at + 4)
    return out


def _transport(head: bytes) -> bool:
    """MPEG transport stream: 0x47 at the start of every packet of 188 bytes (192 with a camera's time in front)."""
    for packet in (188, 192, 204):
        for start in range(min(packet, len(head))):
            marks = head[start : start + packet * 8 : packet]
            if len(marks) == 8 and marks == b"\x47" * 8:
                return True
    return False


def _boxes(f: BinaryIO, at: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """An mp4's boxes between two places: name, where its content begins and ends."""
    while at + 8 <= end:
        f.seek(at)
        head = f.read(16)
        size, name, content = int.from_bytes(head[:4], "big"), head[4:8], at + 8
        if size == 1 and len(head) == 16:
            size, content = int.from_bytes(head[8:16], "big"), at + 16
        elif size == 0:
            size = end - at
        if size < content - at:
            return
        yield name, content, min(at + size, end)
        at += size


def _mp4(f: BinaryIO, size: int) -> str:
    moov = next(((a, b) for name, a, b in _boxes(f, 0, size) if name == b"moov"), None)
    if moov is None:
        return CUT_SHORT
    kinds = []
    for name, a, b in _boxes(f, *moov):
        if name != b"trak":
            continue
        for inner, c, d in _boxes(f, a, b):
            if inner != b"mdia":
                continue
            for part, e, _ in _boxes(f, c, d):
                if part == b"hdlr":
                    f.seek(e + 8)
                    kinds.append(f.read(4))
    if kinds and b"vide" not in kinds:
        return SOUND_ONLY if b"soun" in kinds else NOT_A_VIDEO
    return "" if kinds else NOT_A_VIDEO


def _matroska(head: bytes) -> str:
    """The kind of each track is one byte after its mark (0x83 0x81): 1 pictures, 2 sound. Only the track list is
    looked through, for the same bytes may stand anywhere in the pictures."""
    at = head.find(b"\x16\x54\xae\x6b")
    if at < 0:
        return ""
    end = head.find(b"\x1f\x43\xb6\x75", at)  # the first cluster: the pictures begin
    tracks = head[at : end if end > 0 else None]
    kinds = {tracks[i + 2] for i in range(len(tracks) - 2) if tracks[i : i + 2] == b"\x83\x81"}
    return SOUND_ONLY if 2 in kinds and 1 not in kinds else ""
