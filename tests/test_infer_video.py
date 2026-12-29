"""추론 with videos: every frame reaches the model with its own time, the copy that is played says which frame each of
its pictures is, and a video can be downloaded with what was found drawn on it. (Reading videos needs OpenCV: see
``test_video.py``; the model is the built-in ``dummy``.)
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest
from test_infer import CPU, film, follow, look, until, upload
from test_training import _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)
from test_video import drawn, films, reads_video  # noqa: F401 (fixtures)

from badamoa.node import serving_video

# Every frame carries its number as eight black or white blocks; the copy is read back the same way.
NUMBERED = """
import sys, cv2, numpy as np
def write(path, count, fps):
    out = cv2.VideoWriter(path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 64))
    for n in range(count):
        image = np.zeros((64, 320, 3), np.uint8)
        for bit in range(8):
            image[:, bit * 40:bit * 40 + 40] = 255 if n >> bit & 1 else 0
        out.write(image)
    out.release()
def read(path):
    cap, found = cv2.VideoCapture(path), []
    while True:
        ok, image = cap.read()
        if not ok:
            return found
        found.append(int(sum((image[32, bit * 40 + 20].mean() > 127) << bit for bit in range(8))))
if sys.argv[1] == "write":
    write(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
else:
    print([read(p) for p in sys.argv[2:]])
"""


def _watch(python: Path, video: Path, folder: Path, every: float = 0, stop_after: int = 0) -> dict:
    config = {"video": str(video), "out": str(folder), "every": every, "batch": 8, "copy": True, "writers": 2}
    reader = serving_video.Reader(python, "watch", config, folder)
    frames, parts, said, batches = [], {}, {}, 0
    try:
        while True:
            data = reader.next(lambda: None)
            kind = data.pop("event")
            if kind == "open":
                said["open"] = data
            elif kind == "batch":
                for n, now, path in data["frames"]:
                    assert Path(path).stat().st_size > 1000
                    Path(path).unlink()
                    frames.append((n, now))
                batches += 1
                reader.tell("stop" if stop_after and batches >= stop_after else "next")
            elif kind == "part":
                parts[data["number"]] = data
            else:
                return {**said, "end": data, "frames": frames, "parts": [parts[n] for n in sorted(parts)]}
    finally:
        reader.close()


@pytest.fixture
def numbered(reads_video, tmp_path):  # noqa: F811
    script = tmp_path / "numbered.py"
    script.write_text(NUMBERED, encoding="utf-8")

    def run(*args) -> str:
        done = subprocess.run([str(reads_video), str(script), *map(str, args)], capture_output=True, text=True, check=True)
        return done.stdout

    return run


@pytest.mark.parametrize(("fps", "every", "tick"), [(25, 0, 25), (10, 0, 30), (60, 0, 30), (25, 5, 10)])
def test_each_picture_of_the_copy_is_the_frame_it_says(reads_video, numbered, tmp_path, fps, every, tick):  # noqa: F811
    video = tmp_path / "numbered.avi"
    numbered("write", video, 130, fps)
    found = _watch(reads_video, video, tmp_path / "out", every)
    assert found["open"]["tick"] == tick and (found["open"]["width"], found["open"]["height"]) == (320, 64)
    step = fps // every if every else 1
    assert [n for n, _ in found["frames"]] == list(range(-(-130 // step)))
    assert all(abs(now - n * step / fps) < 0.002 for n, now in found["frames"])  # its own time
    assert found["end"]["duration"] == pytest.approx(130 / fps, abs=0.05) and not found["end"]["stopped"]

    read = json.loads(numbered("read", *(p["file"] for p in found["parts"])))
    told = [p["samples"] for p in found["parts"]]
    assert [len(r) for r in read] == [len(t) for t in told] and all(len(t) == tick * 2 for t in told[:-1])
    assert read == [[n * step for n in part] for part in told]  # the very frame, in every picture
    flat = [n for part in told for n in part]
    late = [abs(at / tick - n * step / fps) for at, n in enumerate(flat) if every == 0 and fps <= tick]
    assert not late or max(late) <= 1 / fps + 0.001  # and at its time


def test_reading_stops_when_told(reads_video, numbered, tmp_path):  # noqa: F811
    video = tmp_path / "numbered.avi"
    numbered("write", video, 200, 25)
    found = _watch(reads_video, video, tmp_path / "out", stop_after=2)
    assert found["end"]["stopped"] and 16 <= len(found["frames"]) <= 56


def test_a_video_is_looked_at_and_downloaded_with_the_boxes(hub, release, films):  # noqa: F811
    _train(hub, release)
    what = hub.get("/api/infer/models").json()[0]["what"]
    movie = upload(hub, (films / "yard" / "gate.mp4").read_bytes(), "정문.mp4").json()
    view = look(hub, what, [{"kind": "upload", "id": movie["id"]}])
    task = view["tasks"][0]
    assert task["state"] == "done", (task, _logs(hub, view["models"][0]["session"]["job_id"]))
    video = task["result"]["video"]
    assert video["frames"] == video["total"] == 100 and video["whole"] and video["duration"] == 10 and video["parts"] == 5
    rows = hub.get(f"/api/infer/tasks/{task['id']}/rows/0").json()
    assert [r[1] for r in rows[:3]] == [0, 0.1, 0.2] and rows[7][3] == [0.9, 0.06]
    part = hub.get(f"/api/infer/tasks/{task['id']}/parts/4")
    assert part.content[:4] == b"\x1aE\xdf\xa3" and part.headers["X-Samples"].startswith("80x")

    for kind in ("webm", "mp4"):
        shown = {"conf": 0.5, "off": [], "tag": "both", "fill": True, "colours": [[230, 40, 40]] * 3, "format": kind}
        assert hub.post(f"/api/infer/tasks/{task['id']}/drawn", json=shown).status_code == 200
        ready = until(lambda: (d := hub.get(f"/api/infer/tasks/{task['id']}/drawn").json())["state"] != "making" and d, 60)
        assert ready["state"] == "ready" and ready["format"] == kind, ready
        assert hub.get(f"/media/infer/drawn/{task['id']}").status_code == 403
        hub.post("/api/infer/ticket")
        file = hub.get(f"/media/infer/drawn/{task['id']}")
        hub.cookies.clear()
        assert file.status_code == 200 and len(file.content) == ready["bytes"] > 2000

    # a broken one says so, and the model stays on
    bad = upload(hub, film(), "깨짐.mp4").json()
    failed = look(hub, what, [{"kind": "upload", "id": bad["id"]}])
    assert failed["tasks"][0]["state"] == "failed" and "영상을 열 수 없습니다" in failed["tasks"][0]["error"]
    assert failed["models"][0]["session"]["state"] == "ready"


def test_the_original_video_of_a_datasets_images(hub, release, films):  # noqa: F811
    _train(hub, release)
    what = hub.get("/api/infer/models").json()[0]["what"]
    body = {"node_id": hub.node_id, "path": str(films / "yard"), "dataset": "마당", "version": "v1", "format": "video"}
    job = hub.post(f"/api/projects/{release['project_id']}/imports", json=body)
    assert job.status_code == 200, job.text
    done = _wait(hub, job.json()["id"])
    assert done["status"] == "succeeded", _logs(hub, done["id"])
    version = done["result"]["release_id"]
    listed = hub.get(f"/api/infer/releases/{version}/videos").json()
    assert [v["path"] for v in listed["videos"]] == ["gate.mp4"] and listed["cameras"][0]["video"]
    ids = hub.post("/api/infer/pick", json={"release_id": version, "n": 200, "camera": "gate.mp4"}).json()["ids"]
    assert len(ids) == listed["videos"][0]["images"]

    asked = [{"kind": "source", "release": version, "path": "gate.mp4"}]
    view = look(hub, what, asked, every=2)
    video = view["tasks"][0]["result"]["video"]
    assert view["tasks"][0]["state"] == "done" and video["frames"] == 20 and view["inputs"][0]["name"] == "gate.mp4"
    other = {"models": [{"what": what}], "inputs": [{**asked[0], "path": "../../etc/passwd"}], "options": CPU}
    assert hub.post("/api/infer/looks", json=other).status_code == 404

    (films / "yard" / "gate.mp4").unlink()  # it is not where it was
    gone = {"models": [{"what": what}], "inputs": asked, "options": {**CPU, "every": 1}}
    lost = follow(hub, hub.post("/api/infer/looks", json=gone).json())
    assert lost["tasks"][0]["state"] == "failed" and "그 자리에 없습니다" in lost["tasks"][0]["error"]
    assert time.monotonic()
