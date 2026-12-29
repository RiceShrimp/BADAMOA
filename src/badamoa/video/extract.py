"""Take pictures from a video. Run by the node in the video environment (OpenCV), never imported:

    python extract.py probe  <list.json>     how long each video is, its size, how big a picture of it gets
    python extract.py frames <config.json>   the pictures of one video

Each says what it found as JSON lines. A video is read from its beginning to its end, never jumped through: jumping
lands beside the asked time in many files, and the same video must give the same pictures every time.
"""

import json
import os
import shutil
import sys
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")  # a camera's file that begins mid-picture says thousands of lines
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CANNOT_OPEN = "영상을 열 수 없습니다. 파일이 깨졌거나 지원하지 않는 코덱입니다."
NO_PICTURE = "읽을 수 있는 화면이 없습니다. 파일이 깨졌거나 지원하지 않는 코덱입니다."
SMALL = 160  # the longer side of the small grey picture two looks are compared by
DIFFERS = 18  # grey levels (of 255) from which a spot counts as changed
CHANGED = 0.003  # the share of the picture that has to change: a clock ticking in a corner is less, a car is more


SAYING = threading.Lock()


def say(**what):
    """One line for the node. Several threads speak (``watch.py`` writes its copy beside reading): ``print`` puts out a
    line and its end one after the other, so two at once ran into each other, and a line nobody can read is lost."""
    line = json.dumps(what, ensure_ascii=False) + "\n"
    with SAYING:
        sys.stdout.write(line)
        sys.stdout.flush()


def open_video(path, threads=0, scratch=None):
    """The opened video and a file to remove afterwards. None when it cannot be opened."""
    options = [cv2.CAP_PROP_N_THREADS, threads] if threads else []
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, options)
    if cap.isOpened():
        return cap, None
    cap.release()
    if os.name != "nt" or path.isascii() or not scratch:
        return None, None
    # Windows, a name outside ASCII that did not open: once more under a plain name (a link, else a copy)
    plain = os.path.join(scratch, "input" + os.path.splitext(path)[1])
    try:
        os.link(path, plain)
    except OSError:
        shutil.copyfile(path, plain)
    cap = cv2.VideoCapture(plain, cv2.CAP_FFMPEG, options)
    if cap.isOpened():
        return cap, plain
    cap.release()
    os.remove(plain)
    return None, None


def rate(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if 0 < fps < 1000 else 25.0


def length(cap):
    """Seconds, as the file says; 0 when it does not."""
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return round(count / rate(cap), 3) if 0 < count < 1e9 else 0.0


def jpeg(image, quality):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("이미지를 만들지 못했습니다.")
    return data.tobytes()


def probe(config):
    for path in config["videos"]:
        cap, _ = open_video(path, 2)
        if cap is None:
            say(path=path, error=CANNOT_OPEN)
            continue
        image = None
        for _ in range(3):  # the first picture that can be read
            ok, image = cap.read()
            if ok and image is not None:
                break
            image = None
        if image is None:
            say(path=path, error=NO_PICTURE)
        else:
            height, width = image.shape[:2]
            say(path=path, seconds=length(cap), width=width, height=height, picture=len(jpeg(image, config["quality"])))
        cap.release()


def small(image):
    height, width = image.shape[:2]
    scale = SMALL / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (3, 3), 0).astype(np.float32)


def same(a, b):
    """Nearly the same picture, but for the light changing over the whole of it."""
    if a.shape != b.shape:
        return False
    d = a - b
    return float((np.abs(d - np.median(d)) > DIFFERS).mean()) < CHANGED


def spread(entries, most):
    """``most`` of them, evenly over the whole list."""
    if not most or len(entries) <= most:
        return entries
    if most == 1:
        return [entries[len(entries) // 2]]
    picked = sorted({round(k * (len(entries) - 1) / (most - 1)) for k in range(most)})
    return [entries[i] for i in picked]


def frames(config):
    out, stem = config["out"], config["stem"]
    every, most, start, end = config["every"], config["max_frames"], config["start"], config["end"]
    making = os.path.join(out, f".making-{os.getpid()}")
    os.makedirs(making, exist_ok=True)
    held = None
    try:
        cap, held = open_video(config["video"], config.get("threads") or 0, making)
        if cap is None:
            say(error=CANNOT_OPEN)
            return
        fps, expected = rate(cap), length(cap)
        # Kept as they come: [number, ms, file, is it new]. With a limit, of a long video only every 2nd, 4th … are
        # held once there are 4 times too many, so the disk never holds much more than the limit.
        held_back, number, stride = [], 0, 1
        last, now, looked, alike, step, told = None, -1.0, 0, 0, -1, time.monotonic()
        read = 0
        while cap.grab():
            read += 1
            at = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if at <= now:  # no time in the file for this one: the next after the last
                at = now + 1 / fps if now >= 0 else 0.0
            now = at
            if time.monotonic() - told >= 1:
                told = time.monotonic()
                until = min(end or expected, expected) if expected else end
                say(at=round(now, 1), of=round(until, 1), kept=len(held_back))
            if end and now > end + 1e-6:
                break
            if now + 1e-6 < start:
                continue
            due = int((now - start) / every + 1e-6)
            if due <= step:
                continue
            step = due
            ok, image = cap.retrieve()
            if not ok or image is None:
                continue
            looked += 1
            if config["skip_same"]:
                shape = small(image)
                if last is not None and same(shape, last):
                    alike += 1
                    continue
                last = shape
            if number % stride == 0:
                ms = int(round(now * 1000))
                clock = f"{ms // 3600000:02d}-{ms // 60000 % 60:02d}-{ms // 1000 % 60:02d}.{ms % 1000:03d}"
                name = f"{stem}_{clock}.jpg"
                new = not os.path.isfile(os.path.join(out, name))  # taken before with other settings: the same picture
                if new:
                    with open(os.path.join(making, name), "wb") as f:
                        f.write(jpeg(image, config["quality"]))
                held_back.append([number, ms, name, new])
            number += 1
            if most and len(held_back) > 4 * most:
                stride *= 2
                for entry in held_back:
                    if entry[0] % stride and entry[3]:
                        os.remove(os.path.join(making, entry[2]))
                held_back = [e for e in held_back if e[0] % stride == 0]
        cap.release()
        if not read:
            say(error=NO_PICTURE)
            return
        if not looked:
            if start and now < start:
                say(error="", late=True, seconds=round(max(now, expected), 3))
            else:
                say(error=NO_PICTURE)
            return
        taken = []
        for _, ms, name, new in spread(held_back, most):
            path = os.path.join(out, name)
            if new:
                os.replace(os.path.join(making, name), path)
            taken.append([name, ms, os.path.getsize(path)])
        # a file cut short: the pictures before the break are good
        short = expected and not end and now < expected * 0.9 - 2
        say(
            done=True, frames=taken, seconds=round(max(now, 0) if short or not expected else expected, 3), looked=looked,
            same=alike, left=number - len(taken), read_to=round(now, 3) if short else 0,
        )  # fmt: skip
    finally:
        if held:
            try:
                os.remove(held)
            except OSError:
                pass
        shutil.rmtree(making, ignore_errors=True)


if __name__ == "__main__":
    if hasattr(os, "nice"):
        try:
            os.nice(5)  # a training on this server goes first
        except OSError:
            pass
    with open(sys.argv[2], encoding="utf-8") as f:
        given = json.load(f)
    {"probe": probe, "frames": frames}[sys.argv[1]](given)
