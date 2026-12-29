"""Hand a video's frames to a model and make the copy of it the 추론 screen plays. Run by the node in the video
environment (OpenCV), never imported:

    python watch.py watch <config.json>   the frames for the model, and the copy to play, as it is read
    python watch.py draw  <config.json>   the video with what was found drawn on it, to download

A video is read once, from its beginning to its end (see ``extract.py``: jumping lands beside the asked time). Of the
frames a model looks at ("samples", numbered from 0) each has its real time, however uneven the file's are.

The copy is played in browsers whatever the original's codec (H.265, .dav …): VP8 in WebM, which this OpenCV writes
and every current browser plays, in parts of ``SEGMENT_S`` seconds so that what is done can be watched while the rest
is under way. It ticks evenly: tick j shows the last sample whose time is not after it. Which sample that is goes with
the part, so the screen draws the boxes of the very picture it shows, never of its neighbour.
"""

import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from extract import CANNOT_OPEN, NO_PICTURE, length, open_video, rate, say  # noqa: E402

SEGMENT_S = 2.0  # one part of the copy
MAX_TICK = 30  # pictures a second of the copy at most (every frame is still looked at)
SIDE = 1280  # the copy's longer side at most
AHEAD = 3  # batches made before the model has taken them


def shown_tick(fps, every):
    """How many pictures a second the copy has: the video's, or enough to show the samples close to their time."""
    if every:
        return max(1, int(round(min(max(every * 2, 10), max(fps, 10), MAX_TICK))))
    times = 1 if fps >= 20 else int(20 // fps) + 1  # few on average may be many at once (uneven times): room for those
    return max(1, int(round(min(fps * times, MAX_TICK))))


def samples(cap, every, stop):
    """(time, picture) of the frames looked at: all, or ``every`` a second (the first frame at or after each)."""
    fps, now, step = rate(cap), -1.0, -1
    while not stop() and cap.grab():
        at = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if at <= now:  # no time in the file for this one: the next after the last
            at = now + 1 / fps if now >= 0 else 0.0
        now = at
        if every:
            due = int(now * every + 1e-6)
            if due <= step:
                continue
            step = due
        ok, image = cap.retrieve()
        if ok and image is not None:
            yield now, image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def even(image, side):
    """The picture no longer than ``side``, with even sides (the codec's colours are in pairs of pixels)."""
    height, width = image.shape[:2]
    scale = min(1.0, side / max(width, height))
    w, h = max(2, int(round(width * scale / 2)) * 2), max(2, int(round(height * scale / 2)) * 2)
    return image if (w, h) == (width, height) else cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


class Copy:
    """The parts of the copy, each written whole by one of a few threads (a part is a file of its own)."""

    def __init__(self, out, tick, threads):
        self.out, self.tick, self.size = out, tick, max(1, int(round(SEGMENT_S * tick)))
        self.pool = ThreadPoolExecutor(threads)
        self.waiting = threading.Semaphore(threads * 2)  # pictures of so many parts are held at once
        self.current, self.at, self.before, self.failed = [], 0, None, []

    def add(self, now, n, image):
        """Sample ``n`` is shown from ``now`` on: until then its predecessor was."""
        if self.before is not None:
            while (self.at + 0.5) / self.tick < now:
                self._put()
        self.before = (n, image)

    def end(self, until):
        """The last sample stays to the end."""
        if self.before is not None:
            while self.at / self.tick < until or not self.at:
                self._put()
        self._flush()
        self.pool.shutdown(wait=True)

    def _put(self):
        self.current.append(self.before)
        self.at += 1
        if len(self.current) >= self.size:
            self._flush()

    def _flush(self):
        if not self.current:
            return
        rows, self.current = self.current, []
        number = (self.at - 1) // self.size
        self.waiting.acquire()
        self.pool.submit(self._write, number, rows)

    def _write(self, number, rows):
        try:
            path = os.path.join(self.out, f"{number:06d}.webm")
            height, width = rows[0][1].shape[:2]
            code = cv2.VideoWriter_fourcc(*"VP80")
            writer = cv2.VideoWriter(path, cv2.CAP_FFMPEG, code, float(self.tick), (width, height))
            if not writer.isOpened():
                raise RuntimeError("VP8 영상을 쓰지 못했습니다.")
            for _, image in rows:
                writer.write(image)
            writer.release()
            say(event="part", number=number, file=path, samples=[n for n, _ in rows])
        except Exception as e:  # noqa: BLE001 - the answers still come; only this part cannot be played
            say(event="part", number=number, error=str(e)[:200])
        finally:
            self.waiting.release()


def bmp(path, image):
    ok, data = cv2.imencode(".bmp", image)  # as it was read: nothing is lost on the way to the model
    if not ok:
        raise RuntimeError("화면을 저장하지 못했습니다.")
    with open(path, "wb") as f:
        f.write(data.tobytes())


def watch(config):
    """Batches of frames for the model (``batch`` events; a line on standard input for each one taken), the parts of
    the copy (``part``), and how long it all was (``end``). "stop" on standard input ends it early."""
    out, every, batch = config["out"], float(config["every"]), int(config["batch"])
    room, stopped = threading.Semaphore(AHEAD), threading.Event()

    def listen():
        for line in sys.stdin:
            if line.strip() == "stop":
                break
            room.release()
        stopped.set()
        room.release()

    threading.Thread(target=listen, daemon=True).start()
    cap, _ = open_video(config["video"], int(config.get("threads") or 0), out)
    if cap is None:
        say(event="error", error=CANNOT_OPEN)
        return
    fps, expected = rate(cap), length(cap)
    tick = shown_tick(fps, every)
    copy = Copy(out, tick, max(1, int(config.get("writers") or 2))) if config["copy"] else None
    n, held, opened, last = 0, [], False, 0.0

    def hand_over():
        nonlocal held
        if held and not stopped.is_set():
            room.acquire()
            say(event="batch", frames=held)
        held = []

    for now, image in samples(cap, every, stopped.is_set):
        if not opened:
            opened = True
            height, width = image.shape[:2]
            total = int(round(expected * (every or fps))) if expected else 0
            say(event="open", width=width, height=height, duration=expected, fps=round(fps, 3), tick=tick,
                segment=SEGMENT_S, total=total)  # fmt: skip
        path = os.path.join(out, f"f{n}.bmp")
        bmp(path, image)
        held.append([n, round(now, 4), path])
        if copy is not None:
            copy.add(now, n, even(image, SIDE))
        n, last = n + 1, now
        if len(held) >= batch:
            hand_over()
        if stopped.is_set():
            break
    hand_over()
    cap.release()
    if not n:
        say(event="error", error=NO_PICTURE)
        return
    # as long as the file says, unless it was stopped or is cut short: then to the last frame there was
    whole = last + 1 / fps
    until = whole if stopped.is_set() or not expected or whole < expected * 0.9 - 2 else max(expected, whole)
    if copy is not None:
        copy.end(until)
    say(event="end", duration=round(until, 3), frames=n, stopped=stopped.is_set())


# ---- the video to download --------------------------------------------------------------------------


def draw(config):
    """The video again with the boxes on it, at its own size: what the screen shows (its confidence, classes, tags).

    ``tags``: a folder with the names and scores as pictures of white on black text (``name-<class>.png``,
    ``score-<0..100>.png``): this environment has no fonts, the node's own Python has."""
    rows = {}
    with open(config["rows"], encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row[0]] = row[2:]
    cap, _ = open_video(config["video"], int(config.get("threads") or 0), config["out"])
    if cap is None:
        say(event="error", error=CANNOT_OPEN)
        return
    every, fps, expected = float(config["every"]), rate(cap), length(cap)
    tick = shown_tick(fps, every) if every else max(1, min(60, int(round(fps))))
    path = os.path.join(config["out"], f"drawn.{'mp4' if config['format'] == 'mp4' else 'webm'}")
    code = cv2.VideoWriter_fourcc(*("mp4v" if config["format"] == "mp4" else "VP80"))
    last_sample = max(rows, default=-1)
    writer, at, before, n, told, whole = None, 0, None, 0, time.monotonic(), 0.0
    words = {}
    made = queue.Queue(maxsize=8)

    def write():
        while (image := made.get()) is not None:
            writer.write(image)

    pen = None
    for now, image in samples(cap, every, lambda: False):
        if n > last_sample:
            break  # stopped there: the rest was not looked at
        if writer is None:
            image = even(image, config["side"])
            height, width = image.shape[:2]
            writer = cv2.VideoWriter(path, cv2.CAP_FFMPEG, code, float(tick), (width, height))
            if not writer.isOpened():
                say(event="error", error="영상을 쓰지 못했습니다.")
                return
            pen = threading.Thread(target=write, daemon=True)
            pen.start()
        if before is not None:
            while (at + 0.5) / tick < now:
                made.put(before)
                at += 1
        before = _drawn(even(image, config["side"]), rows.get(n), config, words)
        n, whole = n + 1, now + 1 / fps
        if time.monotonic() - told > 1:
            told = time.monotonic()
            say(event="progress", done=round(now, 1), total=round(expected, 1))
    if writer is None:
        say(event="error", error=NO_PICTURE)
        return
    while at / tick < whole:
        made.put(before)
        at += 1
    made.put(None)
    pen.join()
    writer.release()
    say(event="end", file=path, duration=round(whole, 3), frames=n)


def _word(config, words, name):
    """A piece of text as the node wrote it: how white each pixel is."""
    if name not in words:
        file = os.path.join(config["tags"], f"{name}.png")
        data = np.fromfile(file, dtype=np.uint8) if os.path.isfile(file) else None
        words[name] = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data is not None else None
    return words[name]


def _drawn(image, row, config, words):
    if not row:
        return image
    height, width = image.shape[:2]
    line = max(2, max(width, height) // 500)
    names, colours, off = config["classes"], config["colours"], set(config["off"])
    found = [
        (label, score)
        for label, score in zip(row[0], row[1], strict=False)
        if (1 if score is None else score) >= config["conf"] and _name(names, label[0]) not in off
    ]
    tags, image = [], image.copy()
    for label, score in reversed(found):
        rgb = colours[label[0] % len(colours)] if colours else [47, 123, 255]
        colour = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        x0, y0 = (label[1] - label[3] / 2) * width, (label[2] - label[4] / 2) * height
        x1, y1 = (label[1] + label[3] / 2) * width, (label[2] + label[4] / 2) * height
        if config["task"] == "segment" and len(label) >= 11:
            points = np.array(label[5:], dtype=np.float64).reshape(-1, 2) * [width, height]
        else:
            points = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        points = np.rint(points).astype(np.int32)
        if config["fill"]:
            left, top = np.maximum(points.min(0), 0)
            right, low = np.minimum(points.max(0) + 1, [width, height])
            if right > left and low > top:
                part = image[top:low, left:right]
                over = part.copy()
                cv2.fillPoly(over, [points - [left, top]], colour)
                image[top:low, left:right] = cv2.addWeighted(over, 0.25, part, 0.75, 0)
        cv2.polylines(image, [points], True, colour, line, cv2.LINE_AA)
        if config["task"] == "pose":
            for x, y, seen in np.array(label[5 : 5 + (len(label) - 5) // 3 * 3]).reshape(-1, 3):
                if seen:
                    cv2.circle(image, (int(x * width), int(y * height)), line * 2, colour, -1, cv2.LINE_AA)
        if config["tag"] != "none":
            parts = [_word(config, words, f"name-{label[0]}")]
            if config["tag"] == "both" and score is not None:
                parts.append(_word(config, words, f"score-{round(score * 100)}"))
            tags.append((x0, y0, [p for p in parts if p is not None], colour))
    for x, y, parts, colour in tags:  # over every box, as on the screen
        if parts:
            _write(image, x, y, np.hstack(parts), colour)
    return image


def _write(image, x, y, text, colour):
    """A tag above the box's corner (inside it when there is no room): its text on the class's colour."""
    height, width = image.shape[:2]
    tall, wide = text.shape
    x = int(max(0, min(x, width - wide)))
    y = int(y - tall if y >= tall else max(0, y))
    place = image[y : y + tall, x : x + wide]
    if not place.size:
        return
    blue, green, red = colour
    ink = (31, 22, 16) if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 150 else (255, 255, 255)
    share = text[: place.shape[0], : place.shape[1], None].astype(np.float32) / 255
    place[:] = np.rint(np.array(colour) * (1 - share) + np.array(ink) * share).astype(np.uint8)


def _name(names, number):
    return names[number] if 0 <= number < len(names) else f"#{number}"


if __name__ == "__main__":
    with open(sys.argv[2], encoding="utf-8") as f:
        {"watch": watch, "draw": draw}[sys.argv[1]](json.load(f))
