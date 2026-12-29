"""Videos as a dataset: pictures taken from them become a version nobody has labelled yet, and everything after that
is what any version does.

The videos are drawn by ``sample_videos.py`` in the environment that reads them. It is built once, outside the
repository's files (``.badamoa/test-video``, as COCO128 is), where uv and the network are there; without them (or
with BADAMOA_VIDEO_PYTHON naming a Python with OpenCV) the tests that read videos are skipped (or use that one).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image
from test_training import _logs, _train, _wait, hub  # noqa: F401 (fixtures)

from badamoa import video as shared
from badamoa.node import envs, frames, importer, places, remover, video

HERE = Path(__file__).parent
ENV_HOME = HERE.parent / ".badamoa" / "test-video"


@pytest.fixture(scope="session")
def reads_video() -> Path:
    if os.environ.get(video.PYTHON):
        return envs.existing(os.environ[video.PYTHON])
    try:
        # (PyAV only to write H.264 and H.265 here: OpenCV's wheels read them and cannot write them)
        ENV_HOME.mkdir(parents=True, exist_ok=True)
        return envs.ensure(ENV_HOME, [*shared.ENVIRONMENT["requirements"], "av"], "3.12")
    except RuntimeError as e:
        pytest.skip(f"needs uv and the network once, to install what reads videos: {e}")


@pytest.fixture(scope="session")
def drawn(reads_video, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("drawn")
    subprocess.run([str(reads_video), str(HERE / "sample_videos.py"), "cv", str(folder)], check=True, capture_output=True)
    return folder


@pytest.fixture
def films(drawn, reads_video, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv(video.PYTHON, str(reads_video))
    return Path(shutil.copytree(drawn, tmp_path / "films"))


# ---- the settings -------------------------------------------------------------------------------------


def test_the_settings_and_what_they_come_to():
    assert shared.clean(None) == {"every": 2.0, "skip_same": True, "max_frames": 200, "start": 0.0, "end": 0.0}
    given = shared.clean({"every": "0.5", "max_frames": 0, "start": "1:30", "end": "1:02:03"})
    assert (given["every"], given["max_frames"], given["start"], given["end"]) == (0.5, 0, 90.0, 3723.0)
    for bad in ({"every": 0}, {"every": "many"}, {"every": float("nan")}, {"max_frames": -1}, {"start": "a:b"},
                {"start": 10, "end": 5}, {"evry": 2}):  # fmt: skip
        with pytest.raises(ValueError):
            shared.clean(bad)
    two = shared.clean(None)
    assert [shared.looks(s, two) for s in (0.1, 2, 2.1, 10, 3600)] == [1, 1, 2, 5, 200]
    assert shared.looks(3600, {**two, "max_frames": 0}) == 1800
    assert shared.looks(100, {**two, "start": 90.0}) == 5 and shared.looks(60, {**two, "start": 90.0}) == 0
    assert [shared.clock(s) for s in (5, 83.4, 3723)] == ["0:05", "1:23", "1:02:03"]


# ---- one video -----------------------------------------------------------------------------------------


def _take(python, path, out, **settings):
    film = video.Video(path=path, name=path.name, folder=out / path.stem, key="k", size=path.stat().st_size)
    return film, video.take(python, film, shared.clean(settings), 2, lambda *_: None)


def _times(found):
    return [ms for _, ms, _ in found["frames"]]


def test_pictures_are_taken_every_so_often_and_not_where_nothing_moves(films, reads_video, tmp_path):
    road = films / "도로 (입구).avi"  # 12 s, nothing moves from 4 to 8 s
    film, found = _take(reads_video, road, tmp_path / "a")
    assert _times(found) == [0, 2000, 4000, 10000] and found["same"] == 2 and found["seconds"] == 12
    names = [name for name, _, _ in found["frames"]]
    assert names[-1] == "도로_입구_00-00-10.000.jpg"
    with Image.open(film.folder / names[0]) as image:
        assert image.size == (160, 120) and image.format == "JPEG"
    # asked again: what was taken, without reading the video
    again = video.take(Path("/no/such/python"), film, shared.clean(None), 2, lambda *_: None)
    assert again["again"] and again["frames"] == found["frames"]

    _, every = _take(reads_video, road, tmp_path / "b", skip_same=False)
    assert _times(every) == [0, 2000, 4000, 6000, 8000, 10000]
    _, part = _take(reads_video, road, tmp_path / "c", skip_same=False, every=1, start=3, end=5)
    assert _times(part) == [3000, 4000, 5000]
    # at most so many, spread over the whole video; never more held on the way than a few times that
    _, few = _take(reads_video, road, tmp_path / "d", skip_same=False, every=0.1, max_frames=4)
    assert len(few["frames"]) == 4 and _times(few)[0] == 0 and _times(few)[-1] >= 10_000 and few["left"] == 116
    assert not list((tmp_path / "d").rglob(".making-*"))
    _, one = _take(reads_video, road, tmp_path / "e", skip_same=False, max_frames=1)
    assert len(one["frames"]) == 1
    _, late = _take(reads_video, road, tmp_path / "f", start="1:00")
    assert "0:12" in late["error"] and "1:00" in late["error"] and not (tmp_path / "f" / road.stem).exists()


def test_the_same_video_gives_the_same_bytes_under_any_settings(films, reads_video, tmp_path):
    road = films / "도로 (입구).avi"
    a, first = _take(reads_video, road, tmp_path / "a")
    b, second = _take(reads_video, road, tmp_path / "b")
    assert first["frames"] == second["frames"]
    for name, _, _ in first["frames"]:
        assert (a.folder / name).read_bytes() == (b.folder / name).read_bytes()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in a.folder.glob("*.jpg")}
    finer = video.take(reads_video, a, shared.clean({"every": 1, "skip_same": False}), 2, lambda *_: None)
    assert len(finer["frames"]) == 12
    for name, (content, written) in before.items():  # the pictures there already were not written again
        assert (a.folder / name).read_bytes() == content and (a.folder / name).stat().st_mtime_ns == written
    # one of them gone: taken again
    (a.folder / first["frames"][0][0]).unlink()
    assert video.taken_before(a, shared.clean(None)) is None
    assert video.take(reads_video, a, shared.clean(None), 2, lambda *_: None)["frames"] == first["frames"]


def test_turned_tall_short_cut_and_broken_videos(films, reads_video, tmp_path):
    film, found = _take(reads_video, films / "turned.mp4", tmp_path / "a")  # stored lying, shown standing
    with Image.open(film.folder / found["frames"][0][0]) as image:
        assert image.size == (120, 160)
        sky, ground = image.getpixel((60, 5)), image.getpixel((60, 150))
        assert sky[2] > 150 > sky[0] and ground[1] > 150  # upright: the sky at the top
    film, found = _take(reads_video, films / "tall.webm", tmp_path / "a")
    with Image.open(film.folder / found["frames"][0][0]) as image:
        assert image.size == (120, 160)
    _, found = _take(reads_video, films / "short.avi", tmp_path / "a")
    assert _times(found) == [0]
    for name in ("broken.mp4", "empty.mkv"):
        assert "열 수 없습니다" in _take(reads_video, films / name, tmp_path / "a")[1]["error"]
    _, found = _take(reads_video, films / "cut.avi", tmp_path / "a")  # half of it: what is before the cut is good
    assert _times(found) == [0, 2000, 4000, 10000]


def test_a_reader_that_dies_takes_only_its_video(films, tmp_path, monkeypatch):
    """The decoder crashing on one file (not an error it reports) leaves that one out with the reason."""
    fake = tmp_path / "python"
    fake.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "given = json.load(open(sys.argv[3], encoding='utf-8'))\n"
        "for path in given.get('videos', []):\n"
        "    if 'broken' in path: os.kill(os.getpid(), 9)\n"
        "    print(json.dumps({'path': path, 'seconds': 3, 'picture': 10}), flush=True)\n"
        "if 'video' in given: sys.exit('no such codec')\n"
    )
    fake.chmod(0o755)
    if os.name == "nt":  # a script is no program there: one line that hands it to this Python
        started, fake = fake, tmp_path / "python.cmd"
        fake.write_text(f'@"{sys.executable}" "{started}" %*\n', encoding="mbcs")
    found = video.find(films)
    video.measure(fake, found)
    assert [v.name for v in found if v.problem] == ["broken.mp4"]
    assert all(v.seconds == 3 for v in found if not v.problem) and len(found) == 8
    assert "no such codec" in _take(fake, films / "short.avi", tmp_path / "a")[1]["error"]


def test_lines_said_at_once_stay_whole(reads_video):
    """A line that ran into another one was lost, and eight frames of a video with it."""
    code = (
        "import sys, threading\nsys.path.insert(0, sys.argv[1])\nimport extract\n"
        "def many(who):\n    for n in range(400): extract.say(who=who, n=n, pad='x' * 300)\n"
        "threads = [threading.Thread(target=many, args=(k,)) for k in range(8)]\n"
        "[t.start() for t in threads]; [t.join() for t in threads]\n"
    )
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    folder = str(Path(video.shared.SCRIPT).parent)
    said = subprocess.run([str(reads_video), "-c", code, folder], capture_output=True, text=True, check=True, env=env).stdout
    lines = [json.loads(line) for line in said.splitlines()]
    assert sorted((x["who"], x["n"]) for x in lines) == [(k, n) for k in range(8) for n in range(400)]


def test_h264_and_h265(reads_video, tmp_path):
    if subprocess.run([str(reads_video), "-c", "import av"], capture_output=True).returncode != 0:
        pytest.skip("needs PyAV to write H.264 and H.265")
    films = tmp_path / "films"
    films.mkdir()
    subprocess.run([str(reads_video), str(HERE / "sample_videos.py"), "av", str(films)], check=True, capture_output=True)
    for path in sorted(films.iterdir()):
        assert _times(_take(reads_video, path, tmp_path / "out")[1]) == [0, 2000, 4000], path.name


# ---- a real Hub and node ----------------------------------------------------------------------------------


def _import(hub, project, films, version, dataset="cctv", ok=True, **body):  # noqa: F811
    asked = {"node_id": hub.node_id, "path": str(films), "dataset": dataset, "version": version, "format": "video", **body}
    resp = hub.post(f"/api/projects/{project}/imports", json=asked)
    if resp.status_code != 200:
        assert not ok, resp.text
        return resp.json()["detail"]
    job = _wait(hub, resp.json()["id"])
    assert (job["status"] == "succeeded") == ok, _logs(hub, job["id"])
    return job


def _items(hub, release_id, **params):  # noqa: F811
    listed = hub.get(f"/api/releases/{release_id}/items", params={"limit": 200, **params}).json()["items"]
    return {i["file_name"]: hub.get(f"/api/releases/{release_id}/items/{i['id']}").json() for i in listed}


def _boxes(item) -> list[list[float]]:
    return next(r for r in item["revisions"] if r["id"] == item["revision_id"])["boxes"]


def _label(hub, release_id, item):  # noqa: F811
    body = {"boxes": [[0, 0.5, 0.5, 0.2, 0.2]], "base_revision_id": item["revision_id"]}
    resp = hub.put(f"/api/releases/{release_id}/items/{item['id']}/labels", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _trained(hub, release_id):  # noqa: F811
    run, job = _train(hub, {"id": release_id})
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    return hub.get(f"/api/runs/{run['id']}").json()


def _frames(hub) -> list[Path]:  # noqa: F811
    return sorted((hub.node_home.parent / frames.FOLDER).rglob("*.jpg"))


def _settled(hub):  # noqa: F811
    """Until no clean-up of pictures waits or runs."""
    until = time.monotonic() + 60
    while time.monotonic() < until:
        jobs = [j for j in hub.get("/api/jobs", params={"limit": 50}).json() if j["type"] == "data.frames"]
        if all(j["status"] not in ("queued", "running") for j in jobs):
            assert all(j["status"] == "succeeded" for j in jobs), [_logs(hub, j["id"]) for j in jobs]
            return jobs
        time.sleep(0.2)
    raise AssertionError("the clean-up did not end")


def test_a_folder_of_videos_becomes_a_version_to_label(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "카메라"}).json()["id"]
    # ---- the import window: what is there, then how much it would come to
    seen = hub.get(f"/api/nodes/{hub.node_id}/videos", params={"path": str(films)}).json()
    assert (seen["videos"], seen["images"], seen["partial"]) == (8, 0, False)
    look = _wait(hub, hub.post(f"/api/nodes/{hub.node_id}/videos", json={"path": str(films)}).json()["id"])
    assert look["status"] == "succeeded", _logs(hub, look["id"])
    found = look["result"]
    assert (found["videos"], found["bad_count"], len(found["lengths"])) == (8, 2, 6)
    assert {b["name"] for b in found["bad"]} == {"broken.mp4", "empty.mkv"} and found["free"] > 0
    assert 50 < found["seconds"] < 60 and all(size > 500 for _, size in found["lengths"])

    # ---- the version: like any folder of images nobody has labelled
    listed = sorted(p.relative_to(films).as_posix() for p in films.rglob("*") if p.is_file())
    before = {p: (films / p).stat() for p in listed}
    job = _import(hub, project, films, "v1", classes=["car", "person"])
    release_id = job["result"]["release_id"]
    assert job["result"]["video"]["used"] == 6 and job["result"]["video"]["left_out"] == 2
    release = hub.get(f"/api/releases/{release_id}").json()
    stats = release["stats"]
    assert release["status"] == "ready" and release["task"] == "detect"
    assert [c["name"] for c in release["label_space"]["classes"]] == ["car", "person"]
    assert stats["states"] == {"labelled": 0, "background": 0, "unlabelled": stats["items"]}
    assert stats["frames"] == {"items": stats["items"], "videos": 6}
    assert stats["cameras"] == ["cut.avi", "short.avi", "tall.webm", "turned.mp4", "yard/gate.mp4", "도로 (입구).avi"]
    said = {v["name"]: v["reason"] for v in stats["video"]["skipped"]}
    assert set(said) == {"broken.mp4", "empty.mkv"} and "열 수 없습니다" in said["broken.mp4"]
    log = _logs(hub, job["id"])
    assert "뺀 영상: broken.mp4" in log and "거의 같은 화면" in log
    # every image says which video and when; the version is narrowed to one of them
    gate = _items(hub, release_id, camera="yard/gate.mp4")
    assert [(i["camera"], i["frame_ms"]) for i in gate.values()] == [("yard/gate.mp4", t) for t in (0, 2000, 4000)]
    # the videos are as they were, and the pictures are not among them nor in what goes with the node
    assert sorted(p.relative_to(films).as_posix() for p in films.rglob("*") if p.is_file()) == listed
    assert all((films / p).stat().st_mtime_ns == s.st_mtime_ns for p, s in before.items())
    assert len(_frames(hub)) == stats["items"] and not list(hub.node_home.rglob("*_00-00-*.jpg"))
    shown = hub.get(next(iter(gate.values()))["image_url"])
    assert shown.status_code == 200 and shown.content[:2] == b"\xff\xd8"
    listing = hub.get("/api/imports").json()[0]
    assert (listing["status"], listing["video"]["done"], listing["video"]["left_out"]) == ("done", 6, 2)


def test_only_videos_are_known_without_being_told_and_images_come_first(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "자동"}).json()["id"]
    job = _import(hub, project, films / "yard", "v1", dataset="yard", format="auto")
    assert job["result"]["format"] == "video" and job["result"]["items"] == 3
    Image.new("RGB", (32, 32)).save(films / "yard" / "a.jpg")
    seen = hub.get(f"/api/nodes/{hub.node_id}/videos", params={"path": str(films / "yard")}).json()
    assert (seen["videos"], seen["images"]) == (1, 1)
    job = _import(hub, project, films / "yard", "v1", dataset="pictures", format="auto")
    assert job["result"]["format"] == "yolo" and job["result"]["items"] == 1
    job = _import(hub, project, films / "yard", "v2", dataset="yard", format="video")
    assert job["result"]["items"] == 3
    # what they are to be labelled for is chosen: nothing in a video says it
    job = _import(hub, project, films / "yard", "v1", dataset="kinds", task="Cls", classes=["open", "shut"])
    assert hub.get(f"/api/releases/{job['result']['release_id']}").json()["task"] == "classify"
    assert "Kpt" in _import(hub, project, films / "yard", "v1", dataset="points", task="Kpt", ok=False)
    # refused before anything runs
    assert "0.04초" in _import(hub, project, films, "v9", ok=False, video={"every": 0})
    assert "뒤여야" in _import(hub, project, films, "v9", ok=False, video={"start": 9, "end": 3})
    assert "없는 이름" in _import(hub, project, films, "v9", ok=False, video={"evry": 3})
    (films / "none").mkdir()
    (films / "none" / "bad.mp4").write_bytes(b"x" * 100)
    job = _import(hub, project, films / "none", "v1", dataset="none", ok=False)
    assert "읽을 수 있는 영상이 없습니다" in _logs(hub, job["id"])
    assert [d["name"] for d in hub.get(f"/api/projects/{project}/datasets").json()] == ["kinds", "pictures", "yard"]


def test_once_more_with_a_new_video_keeps_images_and_labels(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "다시"}).json()["id"]
    late = films / "tall.webm"
    kept = late.read_bytes()
    late.unlink()
    v1 = _import(hub, project, films, "v1", classes=["car"])["result"]
    first = _items(hub, v1["release_id"])
    pictures = {p: p.stat().st_mtime_ns for p in _frames(hub)}
    draft = _label(hub, v1["release_id"], first["gate_00-00-02.000.jpg"])["release_id"]
    made = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()
    # dealt out by video, then the folder once more with one video more and one whose file was copied (another time)
    dealt = {"sources": [made["release_id"]], "version": "v3", "split": {"train": 50, "val": 50}}
    v3 = hub.post("/api/releases", json=dealt).json()
    split_of = {i["camera"]: i["split"] for i in _items(hub, v3["release_id"]).values()}
    late.write_bytes(kept)
    os.utime(films / "yard" / "gate.mp4", (1, 1))

    v4 = _import(hub, project, films, "v4")
    log = _logs(hub, v4["id"])
    assert "영상 5개는 같은 설정으로 뽑아 둔 것을 씁니다" in log
    now = _items(hub, v4["result"]["release_id"])
    assert set(now) - set(first) == {f"tall_00-00-0{s}.000.jpg" for s in (0, 2, 4)} and set(first) < set(now)
    assert all(now[name]["sha256"] == first[name]["sha256"] and now[name]["id"] == first[name]["id"] for name in first)
    assert all(p.stat().st_mtime_ns == t for p, t in pictures.items())  # none was written again
    stats = hub.get(f"/api/releases/{v4['result']['release_id']}").json()["stats"]
    assert stats["states"]["labelled"] == 1 and stats["states"]["unlabelled"] == len(now) - 1
    assert _boxes(now["gate_00-00-02.000.jpg"]) == [[0, 0.5, 0.5, 0.2, 0.2]]
    assert {i["camera"]: i["split"] for n, i in now.items() if n in first} == split_of  # and each video its split
    # other settings: what is new joins, the pictures taken before are the same images
    v5 = _import(hub, project, films, "v5", video={"every": 1})
    finer = _items(hub, v5["result"]["release_id"])
    assert set(now) < set(finer) and finer["gate_00-00-02.000.jpg"]["id"] == now["gate_00-00-02.000.jpg"]["id"]
    assert finer["gate_00-00-01.000.jpg"]["split"] == split_of["yard/gate.mp4"]
    # classes added since: labels follow by name
    v6 = _import(hub, project, films, "v6", classes=["bus", "car"])
    same = _items(hub, v6["result"]["release_id"])["gate_00-00-02.000.jpg"]
    assert [b[0] for b in _boxes(same)] == [1]


def test_a_video_changed_under_its_name_leaves_the_old_pictures(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "바뀜"}).json()["id"]
    yard = films / "yard"
    v1 = _import(hub, project, yard, "v1")["result"]["release_id"]
    before = {p: p.read_bytes() for p in _frames(hub)}
    shutil.copyfile(films / "tall.webm", yard / "tall.webm")
    (yard / "gate.mp4").write_bytes((films / "turned.mp4").read_bytes())
    shutil.copyfile(yard / "tall.webm", yard / "twice.webm")
    v2 = _import(hub, project, yard, "v2")["result"]
    assert all(p.read_bytes() == content for p, content in before.items())
    assert v2["items"] == 6 and [s["name"] for s in v2["video"]["skipped"]] == ["twice.webm"]
    assert "tall.webm" in v2["video"]["skipped"][0]["reason"]
    old, new = _items(hub, v1), _items(hub, v2["release_id"], camera="gate.mp4")
    assert not {i["sha256"] for i in old.values()} & {i["sha256"] for i in new.values()}
    assert all(hub.get(i["image_url"]).status_code == 200 for i in [*old.values(), *new.values()])


def test_a_training_validates_on_whole_videos(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "나누기"}).json()["id"]
    v1 = _import(hub, project, films, "v1", classes=["car"], video={"every": 1, "skip_same": False})["result"]["release_id"]
    items = _items(hub, v1)
    draft = ""
    for item in items.values():
        draft = _label(hub, v1, item)["release_id"]
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]
    check = hub.post("/api/runs/check", json={"release_id": v2, "template": "dummy", "gpus": 0}).json()
    assert any("통째로 떼어 검증에" in n for n in check["notes"]), check
    run = _trained(hub, v2)
    assert run["export"]["val_source"] == "video"
    counts = run["export"]["items"]
    assert counts["val"] and counts["train"] and counts["val"] + counts["train"] == len(items)
    # no video in both, as the node was told
    from badamoa.hub import frames as hub_frames
    from badamoa.hub.catalog_models import Release
    from badamoa.hub.db import Database

    with Database(f"sqlite:///{(hub.hub_home / 'hub.db').as_posix()}").session() as db:
        held = hub_frames.holdout(db, db.get(Release, v2), [], "exclude", 0.2)
        assert held["by"] == "video" and held["images"] == counts["val"]
        assert sum(i["camera"] in held["videos"] for i in items.values()) == counts["val"]
        wide = hub_frames.holdout(db, db.get(Release, v2), [], "exclude", 0.9)
        assert len(wide["videos"]) < 6  # one is always left to train on
        assert hub_frames.holdout(db, db.get(Release, v2), [], "exclude", 0) is None

    # a new version splits by video unless told otherwise, and every split asked for gets one
    def cameras(**body):
        made = hub.post("/api/releases", json={"sources": [v2], "split": {"train": 80, "val": 10, "test": 10}, **body})
        assert made.status_code == 200, made.text
        where: dict[str, set[str]] = {}
        for item in _items(hub, made.json()["release_id"]).values():
            where.setdefault(item["camera"], set()).add(item["split"])
        return made.json()["release_id"], where

    _, where = cameras(version="v3")
    assert all(len(s) == 1 for s in where.values()) and {s for v in where.values() for s in v} == {"train", "val", "test"}
    mixed, where = cameras(version="v4", group_by="")
    assert any(len(s) > 1 for s in where.values())
    notes = hub.post("/api/runs/check", json={"release_id": mixed, "template": "dummy", "gpus": 0}).json()["notes"]
    assert any("함께 있습니다" in n for n in notes)
    # one video only: its end, and it says so (12 looks; the still seconds are one image, byte for byte)
    only = {"sources": [v2], "version": "v5", "filter": {"camera": "도로 (입구).avi"}}
    one = hub.post("/api/releases", json=only).json()["release_id"]
    run = _trained(hub, one)
    assert run["export"]["val_source"] == "video-end" and run["export"]["items"] == {"train": 6, "val": 2, "test": 0}


@pytest.fixture
def slowly(films, monkeypatch):
    """A reader that takes a second more for each video, one after the other, so there is time to stop it."""
    slow = films.parent / "slow.py"
    slow.write_text(
        "import os, runpy, sys, time\nif sys.argv[2] == 'frames': time.sleep(1.2)\n"
        f"sys.argv = sys.argv[1:]\nrunpy.run_path({str(shared.SCRIPT)!r}, run_name='__main__')\n"
    )
    if os.name == "nt":
        wrapper = films.parent / "slowly.cmd"
        wrapper.write_text(f'@"{os.environ[video.PYTHON]}" "{slow}" %*\n', encoding="mbcs")
    else:
        wrapper = films.parent / "slowly"
        wrapper.write_text(f'#!/bin/sh\nexec "{os.environ[video.PYTHON]}" "{slow}" "$@"\n')
        wrapper.chmod(0o755)
    monkeypatch.setenv(video.PYTHON, str(wrapper))
    monkeypatch.setenv("BADAMOA_VIDEO_READERS", "1")


def test_paused_goes_on_and_stopped_leaves_nothing(hub, films, slowly):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "멈춤"}).json()["id"]

    def begin(version, **settings):
        body = {"node_id": hub.node_id, "path": str(films), "dataset": "cctv", "version": version, "format": "video"}
        body["video"] = settings
        job = hub.post(f"/api/projects/{project}/imports", json=body).json()["id"]
        until = time.monotonic() + 60
        while time.monotonic() < until:
            info = next(i for i in hub.get("/api/imports").json() if i["job_id"] == job)
            assert info["status"] in ("queued", "running"), _logs(hub, job)
            films_done = info["video"] or {"done": 0}
            if films_done["done"] >= 2:
                assert info["step"] == "video" and films_done["total"] == 6
                assert films_done["frames"] >= info["done"] > 0
                return job
            time.sleep(0.1)
        raise AssertionError(info)

    job = begin("v1")
    assert hub.post(f"/api/imports/{job}/pause").json()["kept"]
    assert _wait(hub, job)["status"] == "canceled"
    paused = next(i for i in hub.get("/api/imports").json() if i["job_id"] == job)
    assert paused["status"] == "paused" and paused["video"]["done"] >= 2
    held = paused["done"]
    again = _wait(hub, hub.post(f"/api/imports/{job}/resume").json()["job_id"])
    assert again["status"] == "succeeded", _logs(hub, again["id"])
    assert f"이미 등록된 {held}장은 건너뜁니다" in _logs(hub, again["id"])
    whole = again["result"]["items"]
    assert whole == len(_frames(hub)) == len(_items(hub, again["result"]["release_id"]))

    # ---- stopped: what it took goes, but not what another version points at (every other of its pictures)
    job = begin("v2", every=1)
    assert len(_frames(hub)) > whole
    hub.post(f"/api/jobs/{job}/cancel")
    assert _wait(hub, job)["status"] == "canceled"
    _settled(hub)
    assert len(_frames(hub)) == whole
    # and of a folder nothing else holds, what was taken goes
    other = films.parent / "other"
    shutil.copytree(films, other)
    films = other
    job = begin("v3")
    hub.post(f"/api/jobs/{job}/cancel")
    assert _wait(hub, job)["status"] == "canceled"
    assert _settled(hub)
    assert len(_frames(hub)) == whole and len(list((hub.node_home.parent / frames.FOLDER / "frames").iterdir())) == 1
    assert [d["releases"][0]["version"] for d in hub.get(f"/api/projects/{project}/datasets").json()] == ["v1"]


def test_one_of_two_imports_of_the_same_videos_stopped(hub, films, slowly):  # noqa: F811
    """What the stopped one had taken cannot go while the other fills the same folder: it goes once that one ends."""
    project = hub.post("/api/projects", json={"name": "겹침"}).json()["id"]

    def start(version, **settings):
        body = {"node_id": hub.node_id, "path": str(films), "dataset": version, "version": "v1", "format": "video"}
        return hub.post(f"/api/projects/{project}/imports", json={**body, "video": settings}).json()["id"]

    def left_over():
        from badamoa.hub.catalog_models import StorageLocation
        from badamoa.hub.db import Database

        with Database(f"sqlite:///{(hub.hub_home / 'hub.db').as_posix()}").session() as db:
            return [p.leftover for p in db.query(StorageLocation).filter(StorageLocation.source != "")]

    many = start("many", every=1, skip_same=False)
    until = time.monotonic() + 60
    while len(_frames(hub)) < 15 and time.monotonic() < until:
        time.sleep(0.1)
    few = start("few", every=5)
    hub.post(f"/api/jobs/{many}/cancel")
    assert _wait(hub, many)["status"] == "canceled"
    assert left_over() == [True] and len(_frames(hub)) >= 15  # noted, and nothing taken from under the other
    assert not [j for j in hub.get("/api/jobs", params={"limit": 50}).json() if j["type"] == "data.frames"]
    done = _wait(hub, few)
    assert done["status"] == "succeeded", _logs(hub, few)
    until = time.monotonic() + 20
    while left_over() != [False] and time.monotonic() < until:
        time.sleep(0.1)
    assert _settled(hub)
    kept = _items(hub, done["result"]["release_id"])
    assert {p.name for p in _frames(hub)} == set(kept) and len(kept) == len(_frames(hub)) == done["result"]["items"]
    assert all(hub.get(i["image_url"]).status_code == 200 for i in kept.values())


def test_a_download_says_to_split_by_video(hub, films):  # noqa: F811
    import io
    import zipfile

    project = hub.post("/api/projects", json={"name": "내려받기"}).json()["id"]
    v1 = _import(hub, project, films, "v1", classes=["car"], video={"max_frames": 2})["result"]["release_id"]
    draft = ""
    for item in _items(hub, v1).values():
        draft = _label(hub, v1, item)["release_id"]
    v2 = hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).json()["release_id"]

    def readme(release_id):
        job = hub.post(f"/api/releases/{release_id}/exports", json={"format": "yolo"}).json()
        assert _wait(hub, job.get("job_id") or job["id"])["status"] == "succeeded"
        made = hub.get(f"/api/releases/{release_id}/exports").json()[0]
        with zipfile.ZipFile(io.BytesIO(hub.get(made["download_url"]).content)) as bundle:
            return bundle.read("README.txt").decode()

    said = readme(v2)
    assert "split이 없던" in said and "영상 6개에서 뽑은 이미지" in said and "영상 단위로 나누세요" in said
    split = {"sources": [v2], "version": "v3", "split": {"train": 50, "val": 50}}
    assert "영상 단위로" not in readme(hub.post("/api/releases", json=split).json()["release_id"])


def test_no_clean_up_takes_the_pictures(hub, films, monkeypatch):  # noqa: F811
    """Everything that empties a node or the Hub, one after the other: the pictures are datasets' originals."""
    project = hub.post("/api/projects", json={"name": "보관"}).json()["id"]
    v1 = _import(hub, project, films, "v1")["result"]["release_id"]
    pictures = {p: p.read_bytes() for p in _frames(hub)}
    assert pictures

    def all_there():
        assert {p: p.read_bytes() for p in _frames(hub)} == pictures

    def frames_kind():
        until = time.monotonic() + 30
        while time.monotonic() < until:
            view = hub.get(f"/api/nodes/{hub.node_id}/storage").json()
            kind = next((k for k in view["kinds"] if k["kind"] == "frames" and k["items"]), None)
            if kind and not view["cleaning"]:
                return kind
            time.sleep(0.3)
        raise AssertionError(view)

    # the storage screen says what they are and does not offer to empty them
    kind = frames_kind()
    item = kind["items"][0]
    assert not kind["removable"] and item["source"] == str(films) and item["files"] == len(pictures)
    assert item["datasets"] == ["보관 / cctv"] and item["images"] == len(pictures) and item["bytes"] > 0
    clean = f"/api/nodes/{hub.node_id}/storage/clean"
    assert hub.post(clean, json={"kind": "frames", "all": True}).status_code == 400
    refused = hub.post(clean, json={"kind": "frames", "items": [item["id"]]})
    assert refused.status_code == 409 and "보관 / cctv의 원본 이미지" in refused.json()["detail"]
    for what in ("models", "templates", "template_data", "runs", "painted", "uv", "envs"):
        resp = hub.post(clean, json={"kind": what, "all": True})
        if resp.status_code == 200:
            _wait(hub, resp.json()["job_id"])
        all_there()
    # received copies checked and cleaned; work folders past their days; the Hub's own clean-up
    resp = hub.post(f"/api/nodes/{hub.node_id}/data/check", json={"clean": True})
    if resp.status_code == 200:
        _wait(hub, resp.json()["job_id"])
    from badamoa.node import workdirs

    workdirs.sweep(hub.node_home, 0, set())
    assert hub.post("/api/storage/cleanup", json={"apply": True}).status_code in (200, 404)
    places.move_old(places.Places(hub.node_home, hub.node_home.parent / "elsewhere"))
    all_there()
    # the node taken off its server
    gone: list[Path] = []
    monkeypatch.setattr(remover.updater, "layout", lambda: {"root": Path("/opt/badamoa")})
    monkeypatch.setattr(remover, "_linux", lambda root, home, targets: gone.extend(targets) or "")
    monkeypatch.setattr(remover, "_windows", lambda root, home, targets: gone.extend(targets) or "")
    remover.remove(hub.node_home)
    assert gone and not any(t == p or t in p.parents for p in pictures for t in gone)

    # ---- the trash: emptied without a word about them, they stay and no dataset owns them any more
    assert hub.delete(f"/api/releases/{v1}").status_code == 200
    listed = hub.get("/api/trash").json()["releases"][0]
    assert listed["frames"]["items"] == len(pictures)
    all_there()
    assert hub.post("/api/trash/empty", json={"releases": [v1]}).json()["frames"] == 0
    all_there()
    orphan = hub.get(f"/api/nodes/{hub.node_id}/storage").json()
    left = next(k for k in orphan["kinds"] if k["kind"] == "frames")["items"][0]
    assert left["images"] == 0 and left["datasets"] == []
    # imported again they are the same images, without a video being read
    again = _import(hub, project, films, "v1")
    assert "영상 6개는 같은 설정으로 뽑아 둔 것을 씁니다" in _logs(hub, again["id"])
    all_there()

    # ---- emptied with them, while another project has some of them: only what nobody points at goes
    other = hub.post("/api/projects", json={"name": "다른 곳"}).json()["id"]
    _import(hub, other, films, "v1", video={"max_frames": 1})
    kept = {i["rel_path"] for d in hub.get(f"/api/projects/{other}/datasets").json()
            for i in _items(hub, d["releases"][0]["id"]).values()}  # fmt: skip
    hub.delete(f"/api/releases/{again['result']['release_id']}")
    emptied = hub.post("/api/trash/empty", json={"releases": [again["result"]["release_id"]], "frames": True}).json()
    assert emptied["releases"] == 1 and emptied["frames"] == 1
    _settled(hub)
    folder = Path(item["id"])
    assert {p.relative_to(folder).as_posix() for p in _frames(hub)} == kept and 0 < len(kept) < len(pictures)
    assert all(hub.get(i["image_url"]).status_code == 200 for d in hub.get(f"/api/projects/{other}/datasets").json()
               for i in _items(hub, d["releases"][0]["id"]).values())  # fmt: skip
    # the last project with them goes, with them: nothing is left, and what was someone else's in there stays
    (folder / "메모.txt").write_text("사람이 둔 파일", encoding="utf-8")
    hub.delete(f"/api/projects/{other}")
    assert hub.get("/api/trash").json()["projects"][0]["frames"]["items"] == len(kept)
    hub.post("/api/trash/empty", json={"projects": [other], "frames": True})
    _settled(hub)
    assert not _frames(hub) and [p.name for p in folder.iterdir()] == ["badamoa-frames.json", "메모.txt"]


def test_an_admin_removes_what_no_dataset_points_at(hub, films):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "주인 없음"}).json()["id"]
    v1 = _import(hub, project, films / "yard", "v1")["result"]["release_id"]
    hub.delete(f"/api/releases/{v1}")
    hub.post("/api/trash/empty", json={})
    until = time.monotonic() + 30
    item = None
    while item is None and time.monotonic() < until:
        kinds = hub.get(f"/api/nodes/{hub.node_id}/storage").json()["kinds"]
        item = next((i for k in kinds if k["kind"] == "frames" for i in k["items"]), None)
        time.sleep(0.2)
    assert len(_frames(hub)) == 3
    resp = hub.post(f"/api/nodes/{hub.node_id}/storage/clean", json={"kind": "frames", "items": [item["id"]]})
    assert resp.status_code == 200, resp.text
    _settled(hub)
    assert not _frames(hub) and not Path(item["id"]).exists()


def test_no_room_is_said_before_a_picture_is_taken(films, tmp_path, monkeypatch):
    home = tmp_path / "node"
    home.mkdir()
    monkeypatch.setenv("BADAMOA_NODE_HOME", str(home))
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(video.shutil, "disk_usage", lambda p: usage._replace(free=video.KEEP_FREE + 1000))
    with pytest.raises(RuntimeError, match="공간이 모자랍니다: 많으면 .*장"):
        video.run(None, "", {"video": {}}, films, importer._quiet)
    assert not list(tmp_path.rglob("*_00-00-*.jpg"))


def test_where_the_pictures_go(tmp_path, hub):  # noqa: F811
    home = tmp_path / "n" / "node"
    home.mkdir(parents=True)
    assert frames.root(home) == (tmp_path / "n" / frames.FOLDER, "")  # beside the home, not in it
    assert "함께 지워짐" in frames.root(home, str(home / "data"))[1]
    source = tmp_path / "films"
    first = frames.folder_for(home, tmp_path / "one", source)
    assert json.loads((first / frames.MARKER).read_text(encoding="utf-8"))["source"] == str(source)
    # another folder set later: the same videos keep to where their pictures are
    assert frames.folder_for(home, tmp_path / "two", source) == first
    assert frames.folder_for(home, tmp_path / "two", tmp_path / "others").is_relative_to(tmp_path / "two")
    # the Hub's word on it
    node = f"/api/nodes/{hub.node_id}"
    assert hub.patch(node, json={"data_dir": "relative"}).status_code == 400
    assert hub.patch(node, json={"data_dir": "/data/badamoa-work/x", "work_dir": "/data/badamoa-work"}).status_code == 400
    assert hub.patch(node, json={"data_dir": str(tmp_path / "chosen"), "work_dir": ""}).json()["data_dir"]


def test_one_job_at_a_time_and_a_dead_ones_lock_counts_for_nothing(tmp_path):
    (tmp_path / frames.LOCK).write_text("999999999 1.0")
    os.utime(tmp_path / frames.LOCK, (1, 1))
    with frames.locked(tmp_path):
        assert frames._holder(tmp_path / frames.LOCK)
    assert not (tmp_path / frames.LOCK).exists()


def test_the_same_from_the_command_line_and_an_agent(hub, films):  # noqa: F811
    from typer.testing import CliRunner

    from badamoa.cli import app

    project = hub.post("/api/projects", json={"name": "명령"}).json()["id"]
    token = hub.post("/api/tokens", json={"name": "cli"}).json()["token"]
    where = ["--project", "명령", "--hub", str(hub.base_url), "--token", token]
    asked = ["dataset", "import", str(films / "yard"), "--dataset", "yard", "--every", "1", "--end", "0:03", *where]
    done = CliRunner().invoke(app, [*asked, "--no-skip-same", "--classes", "car, person"])
    assert done.exit_code == 0 and "이미지 4장" in done.output, done.output
    release = hub.get(f"/api/projects/{project}/datasets").json()[0]["releases"][0]
    assert sorted(i["frame_ms"] for i in _items(hub, release["id"]).values()) == [0, 1000, 2000, 3000]
    again = CliRunner().invoke(app, asked)
    assert again.exit_code == 1 and "이미 있습니다" in again.output

    from test_e2e import _rpc

    args = {"project_id": project, "node_id": hub.node_id, "path": str(films / "yard"), "dataset": "yard", "version": "v2",
            "format": "video", "video": {"every": 3}}  # fmt: skip
    said = _rpc(hub, "tools/call", {"name": "import_dataset", "arguments": args}, token).json()["result"]
    assert not said.get("isError"), said
    job = _wait(hub, said["structuredContent"]["id"])
    assert job["status"] == "succeeded" and job["result"]["items"] == 4, _logs(hub, job["id"])


def test_a_pipeline_imports_videos_with_the_same_settings(hub, films):  # noqa: F811
    from badamoa.hub import pipelines

    config = {"node_id": hub.node_id, "path": str(films), "format": "video", "video": {"every": "5"}}
    from badamoa.hub.db import Database

    with Database(f"sqlite:///{(hub.hub_home / 'hub.db').as_posix()}").session() as db:
        kept = pipelines._clean_import(db, None, config)
        assert kept["format"] == "video" and kept["video"]["every"] == 5 and kept["video"]["max_frames"] == 200
        with pytest.raises(pipelines.ServiceError, match="0.04초"):
            pipelines._clean_import(db, None, {**config, "video": {"every": -1}})
