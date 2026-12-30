"""추론: a model kept on by a real node, looks and their answers, who may see what, and when a model goes off.

The built-in ``dummy`` template serves without torch: a sure box (0.9) and an unsure one (0.06) on every image.
"""

from __future__ import annotations

import io
import time
from datetime import timedelta

import httpx
import pytest
from conftest import ADMIN
from PIL import Image
from sqlalchemy import select
from test_template_trials import _bundle
from test_training import _logs, _train, _wait, hub, release  # noqa: F401 (fixtures)
from test_transfer import two_nodes  # noqa: F401 (fixture)

from badamoa.core import templates as template_format
from badamoa.core.pictures import eight_bits
from badamoa.hub import infer
from badamoa.hub.db import Database, utcnow
from badamoa.hub.infer_models import InferLook, InferSession, InferTask, InferUpload
from badamoa.node import serving

CPU = {"device": "cpu"}  # the machine running the tests may have a GPU someone is using


def picture(size=(320, 200), mode="RGB", fmt="JPEG", colour=(90, 120, 60), **options) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, colour).save(out, fmt, **options)
    return out.getvalue()


def box(name: bytes, *inside: bytes) -> bytes:
    body = b"".join(inside)
    return (len(body) + 8).to_bytes(4, "big") + name + body


def film(kind: bytes = b"vide", whole: bool = True) -> bytes:
    """An mp4's structure without any pictures: enough for an upload, whose pictures only a server reads."""
    track = box(b"trak", box(b"mdia", box(b"hdlr", b"\0" * 8 + kind + b"\0" * 12)))
    return box(b"ftyp", b"isom" * 2) + box(b"mdat", b"\x11" * 900) + (box(b"moov", track) if whole else b"")


def upload(client, data: bytes, name: str, headers=None):
    return client.post("/api/infer/uploads", params={"name": name}, content=data, headers=headers)


def look(client, what: str, inputs: list, wait: float = 60, **options):
    body = {"models": [{"what": what}], "inputs": inputs, "options": {**CPU, **options}}
    resp = client.post("/api/infer/looks", json=body)
    assert resp.status_code == 200, resp.text
    return follow(client, resp.json(), wait)


def follow(client, view: dict, wait: float = 60) -> dict:
    end = time.monotonic() + wait
    while view["active"] and time.monotonic() < end:
        time.sleep(0.05)
        view = client.get(f"/api/infer/looks/{view['id']}").json()
    assert not view["active"], view["models"][0]["session"]
    return view


def until(ask, wait: float = 30):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        found = ask()
        if found:
            return found
        time.sleep(0.1)
    raise AssertionError("it did not happen in time")


def session_of(client, view: dict) -> dict:
    return client.get(f"/api/infer/looks/{view['id']}").json()["models"][0]["session"]


# ---- with a real node -----------------------------------------------------------------------------------


def test_a_model_is_loaded_once_and_answers_uploads_and_a_datasets_images(hub, release):  # noqa: F811
    _train(hub, release)
    model = next(m for m in hub.get("/api/infer/models").json())
    assert model["mode"] == "serve" and not model["why"]

    # ---- an upload with a Korean name: everything from 5% up comes at once
    up = upload(hub, picture(), "한글 이름 사진.jpg").json()
    assert (up["name"], up["width"], up["height"], up["kind"]) == ("한글 이름 사진.jpg", 320, 200, "image")
    first = look(hub, model["what"], [{"kind": "upload", "id": up["id"]}])
    task = first["tasks"][0]
    assert task["state"] == "done" and task["ms"] >= 0
    assert task["result"] == {"labels": [[0, 0.5, 0.5, 0.2, 0.2], [0, 0.3, 0.3, 0.1, 0.1]], "scores": [0.9, 0.06]}
    session = first["models"][0]["session"]
    assert session["state"] == "ready" and session["device"] == "cpu" and 290 <= session["left_s"] <= 300

    # ---- a dataset's images: read where they lie, with their labels; the same model, still on
    wanted = {"release_id": release["id"], "n": 3, "split": "train", "state": "labelled"}
    ids = hub.post("/api/infer/pick", json=wanted).json()
    assert len(set(ids["ids"])) == 3
    second = look(hub, model["what"], [{"kind": "item", "release": release["id"], "id": i} for i in ids["ids"]])
    assert [t["state"] for t in second["tasks"]] == ["done"] * 3
    assert second["models"][0]["session"]["id"] == session["id"]
    shown = second["inputs"][0]
    assert shown["truth"]["labels"] and shown["truth"]["classes"][0] == [0, "person"] and shown["split"] == "train"
    log = _logs(hub, session["job_id"])
    assert log.count("모델을 불러옵니다") == 1

    # ---- changed: only what was not answered is asked; one input's trouble leaves the model on
    wrong = upload(hub, picture((8, 8), fmt="BMP"), "작은.bmp").json()
    more = {"models": [{"what": model["what"]}], "options": CPU,
            "inputs": [{"kind": "upload", "id": up["id"]}, {"kind": "upload", "id": wrong["id"]}]}  # fmt: skip
    changed = follow(hub, hub.put(f"/api/infer/looks/{first['id']}", json=more).json())
    assert [t["id"] for t in changed["tasks"]][0] == task["id"] and len(changed["tasks"]) == 2
    after = hub.get(f"/api/infer/looks/{first['id']}?after={changed['changed']}").json()
    assert after["tasks"] == [] and "inputs" not in after

    # ---- 최근에 본 것, and turning it off: the job ends, nothing of it stays on the server
    recent = hub.get("/api/infer/looks").json()
    assert recent[0]["id"] == first["id"] and recent[0]["first"] == "한글 이름 사진.jpg" and recent[0]["count"] == 2
    assert hub.post(f"/api/infer/sessions/{session['id']}/off").status_code == 200
    job = _wait(hub, session["job_id"], 20)
    assert job["status"] in ("succeeded", "canceled"), job
    assert session_of(hub, first)["state"] == "closed" and "껐습니다" in session_of(hub, first)["why"]
    until(lambda: not (hub.node_home / "runs" / session["job_id"]).exists())

    # ---- looked at again: it is turned on anew
    third = look(hub, model["what"], [{"kind": "upload", "id": wrong["id"]}])
    assert third["models"][0]["session"]["id"] != session["id"]


def test_an_unused_model_goes_off_by_itself_and_a_dead_input_leaves_it_on(hub, release):  # noqa: F811
    _train(hub, release)
    what = hub.get("/api/infer/models").json()[0]["what"]
    assert hub.put("/api/infer/policy", json={"idle_s": 5}).json()["idle_s"] == 5
    assert hub.put("/api/infer/policy", json={"idle_s": 1}).status_code == 400
    up = upload(hub, picture(), "a.jpg").json()
    view = look(hub, what, [{"kind": "upload", "id": up["id"]}])
    session = view["models"][0]["session"]
    started = time.monotonic()
    until(lambda: session_of(hub, view)["state"] == "closed", 25)
    assert 3 < time.monotonic() - started < 15
    assert session_of(hub, view)["why"] == "5초 동안 쓰지 않아 껐습니다."
    assert _wait(hub, session["job_id"], 10)["status"] == "succeeded"


def test_a_kind_without_serve_is_asked_with_its_test_code(hub, release, tmp_path):  # noqa: F811
    folder = tmp_path / "plain"
    template_format.unpack(_bundle(tmp_path, name="plain"), folder)
    manifest = (folder / "badamoa.toml").read_text(encoding="utf-8").replace("autolabel = true\n", "")
    kept = [line for line in manifest.splitlines() if not line.startswith("serve =")]
    (folder / "badamoa.toml").write_text("\n".join(kept), encoding="utf-8")
    data = template_format.bundle(folder)
    sent = hub.post("/api/templates", content=data, headers={"Content-Type": "application/zip"})
    assert sent.status_code == 200, sent.text
    allowed = hub.post(f"/api/templates/{sent.json()['id']}/allow", json={"reason": "시험"})
    assert allowed.status_code == 200, allowed.text
    run = hub.post("/api/runs", json={"release_id": release["id"], "template": "plain", "gpus": 0}).json()
    assert _wait(hub, run["job_id"])["status"] == "succeeded", _logs(hub, run["job_id"])
    model = hub.get("/api/infer/models").json()[0]
    assert model["mode"] == "predict"
    up = upload(hub, picture(), "a.jpg").json()
    view = look(hub, model["what"], [{"kind": "upload", "id": up["id"]}])
    assert view["models"][0]["session"]["mode"] == "predict"
    assert view["tasks"][0]["state"] == "done", view["tasks"][0]


def test_images_are_read_where_they_lie_or_handed_over_one_by_one(two_nodes, tmp_path, monkeypatch):  # noqa: F811
    from sample_data import make_yolo

    client = two_nodes
    data, train = client.data.config.node_id, client.train.config.node_id
    project = client.post("/api/projects", json={"name": "두 서버"}).json()["id"]
    body = {"node_id": data, "path": str(make_yolo(tmp_path / "ds")), "dataset": "street", "version": "v1"}
    job = _wait(client, client.post(f"/api/projects/{project}/imports", json=body).json()["id"])
    version = {"id": job["result"]["release_id"]}
    client.node_id = data
    _train(client, version)
    what = client.get("/api/infer/models").json()[0]["what"]
    ids = client.post("/api/infer/pick", json={"release_id": version["id"], "n": 3}).json()["ids"]
    asked = [{"kind": "item", "release": version["id"], "id": i} for i in ids]
    near = look(client, what, asked)
    assert near["models"][0]["session"]["node"]["id"] == data  # chosen by itself: the images are there

    # on the other server: the Hub (which cannot read the folder either) has each one sent from where it lies
    monkeypatch.setattr("badamoa.hub.catalog.item_file", lambda db, item: None)
    far = look(client, what, asked, node=train)
    assert far["models"][0]["session"]["node"]["id"] == train
    assert [t["state"] for t in far["tasks"]] == ["done"] * 3, far["tasks"]
    assert not list((client.train.home / "cache").rglob("*.jpg"))  # no copy of the dataset is left there


def test_a_node_without_its_hub_lets_the_model_go(monkeypatch):
    """The Hub silent: the session ends by itself instead of holding a GPU for nobody."""
    monkeypatch.setattr(serving, "HUB_GONE_S", 0.5)
    with httpx.Client(base_url="http://127.0.0.1:9") as client:
        session = serving.Session(client, "/x")
        with pytest.raises(serving.Stop, match="답하지 않아"):
            session.call("next", {})


def test_a_session_ends_with_its_agent():
    class Gone:
        def is_running(self):
            return False

    with httpx.Client(base_url="http://127.0.0.1:9") as client:
        session = serving.Session(client, "/x")
        session._agent = Gone()
        with pytest.raises(serving.Stop, match="MOA 프로그램"):
            session.watch()


# ---- pictures ---------------------------------------------------------------------------------------------


def test_odd_pictures_reach_every_template_alike(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()

    def read(name: str, data: bytes, builtin: bool = True):
        path = tmp_path / name
        path.write_bytes(data)
        return path, serving.readable(path, folder, "t", builtin)

    plain, given = read("plain.jpg", picture())
    assert given == plain  # nothing is copied or changed
    turned = Image.Exif()
    turned[0x0112] = 6
    data = picture((300, 100), exif=turned)
    source, given = read("turned.jpg", data)
    assert given == source  # the built-in kinds turn it themselves
    _, given = read("turned2.jpg", data, builtin=False)
    with Image.open(given) as image:
        assert image.size == (100, 300) and image.mode == "RGB"  # a team's code gets it upright
    _, given = read("print.tif", picture(mode="CMYK", fmt="TIFF", colour=(0, 0, 0, 0)))
    with Image.open(given) as image:
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)
    deep = Image.new("I;16", (4, 4), 257 * 100)
    assert eight_bits(deep).getpixel((0, 0)) in (100, 101)
    named, given = read("wrong name.png", picture())  # a JPEG called .png: given under what it is
    assert given.suffix == ".jpg" and given.read_bytes() == named.read_bytes()
    with pytest.raises(ValueError, match="읽지 못했습니다"):
        read("cut.jpg", picture((800, 800))[:900])


def test_uploads_are_checked_shown_and_limited(client, admin):
    turned = Image.Exif()
    turned[0x0112] = 6
    up = upload(client, picture((300, 100), exif=turned), "a.jpg", admin).json()
    assert (up["width"], up["height"]) == (100, 300) and up["url"].endswith("/file")  # as seen; browsers turn it
    clear = upload(client, picture(mode="RGBA", fmt="PNG", colour=(10, 200, 30, 0)), "b.png", admin).json()
    assert clear["url"].endswith("/view")  # what the model sees behind the see-through parts
    assert client.post("/api/infer/ticket", headers=admin).status_code == 200
    seen = client.get(clear["url"])
    with Image.open(io.BytesIO(seen.content)) as image:
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (10, 200, 30)

    assert "읽을 수 없는" in upload(client, b"not a picture", "c.jpg", admin).json()["detail"]
    assert "빈 파일" in upload(client, b"", "d.jpg", admin).json()["detail"]
    client.put("/api/infer/policy", json={"image_mb": 1}, headers=admin)
    big = upload(client, b"x" * (1024 * 1024 + 1), "큰.jpg", admin)
    assert big.status_code == 413 and "1 MB까지" in big.json()["detail"]
    assert client.get("/api/infer/limits", headers=admin).json()["image_bytes"] == 1024**2
    assert client.get("/api/infer/limits").status_code == 401


def test_there_must_be_room(client, admin, monkeypatch):
    monkeypatch.setattr(infer, "KEEP_FREE", 10**18)
    full = upload(client, picture(), "a.jpg", admin)
    assert full.status_code == 507 and "공간이 모자랍니다" in full.json()["detail"]


# ---- who sees what ------------------------------------------------------------------------------------------


@pytest.fixture
def lee(client, admin) -> dict[str, str]:
    made = client.post("/api/users", json={"username": "lee", "password": "badamoa-lee-pw", "role": "member"}, headers=admin)
    assert made.status_code == 200, made.text
    token = client.post("/api/auth/login", json={"username": "lee", "password": "badamoa-lee-pw"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_an_upload_is_its_owners_alone(client, admin, lee):
    up = upload(client, picture(), "비밀.jpg", lee).json()
    address = up["file_url"]
    client.cookies.clear()
    assert client.get(address).status_code == 403  # the address alone opens nothing
    client.post("/api/infer/ticket", headers=admin)
    assert client.get(address).status_code == 404  # nor does being someone else, an admin too
    client.post("/api/infer/ticket", headers=lee)
    assert client.get(address).status_code == 200
    ticket = client.cookies.get("badamoa_infer", path="/media/infer")
    client.cookies.clear()
    client.cookies.set("badamoa_infer", ticket[:-1] + ("0" if ticket[-1] != "0" else "1"), path="/media/infer")
    assert client.get(address).status_code == 403  # a made-up ticket

    assert client.get("/api/infer/uploads", headers=admin).json() == []
    assert client.delete(f"/api/infer/uploads/{up['id']}", headers=admin).status_code == 404
    use = client.get("/api/infer/usage", headers=admin).json()
    assert use["people"] == [{"username": "lee", "files": 1, "bytes": up["bytes"]}]  # an admin sees how much, not what
    assert client.get("/api/infer/usage", headers=lee).status_code == 403
    assert client.put("/api/infer/policy", json={"keep_days": 3}, headers=lee).status_code == 403


# ---- the protocol, with a node of our own ----------------------------------------------------------------------

GPU = {"index": 0, "name": "Test GPU", "memory_total_mb": 12000}


@pytest.fixture
def stage(client, admin, settings):
    """A Hub with one server of one GPU (played by the test), a model of the dummy kind, and one upload."""
    join = client.post("/api/nodes/join-tokens", json={}, headers=admin).json()["token"]
    body = {"join_token": join, "agent_version": "0.125.0", "info": {"hostname": "box", "os": "linux", "gpus": [GPU]}}
    made = client.post("/api/agent/register", json=body).json()
    node = {"Authorization": f"Bearer {made['node_token']}"}
    beat = {"agent_version": "0.125.0", "metrics": {"gpus": [{**GPU, "memory_used_mb": 100, "utilization_pct": 0}]}}
    client.post("/api/agent/heartbeat", json={**beat, "running_job_ids": []}, headers=node)
    db = Database(settings.database_url)
    from badamoa.hub.catalog_models import Project
    from badamoa.hub.train_models import ModelVersion, Template

    with db.session() as s:
        project = Project(name="p")
        s.add(project)
        s.flush()
        kind = s.scalar(select(Template).where(Template.name == "dummy"))
        for name in ("m", "n"):
            s.add(ModelVersion(project_id=project.id, name=name, version=1, blob="0" * 64, classes=["a"], trainer="dummy",
                               template={"id": kind.id, "name": "dummy", "title": "테스트"}))  # fmt: skip
    models = {m["name"]: m["what"] for m in client.get("/api/infer/models", headers=admin).json()}

    class Stage:
        pass

    found = Stage()
    found.client, found.admin, found.node, found.db, found.models = client, admin, node, db, models
    found.upload = upload(client, picture(), "a.jpg", admin).json()["id"]
    found.claim = lambda: client.post("/api/agent/claim", json={"wait_seconds": 0}, headers=node).json()["job"]
    found.next = lambda job: client.post(f"/api/agent/jobs/{job}/serve/next", json={"wait_seconds": 0}, headers=node).json()
    found.say = lambda job, what, body: client.post(f"/api/agent/jobs/{job}/serve/{what}", json=body, headers=node).json()
    return found


def ask(stage, name="m", headers=None, inputs=None, **options):
    body = {"models": [{"what": stage.models[name]}], "options": options}
    body["inputs"] = inputs or [{"kind": "upload", "id": stage.upload}]
    resp = stage.client.post("/api/infer/looks", json=body, headers=headers or stage.admin)
    assert resp.status_code == 200, resp.text
    return resp.json()


def seen(stage, look_id: str, headers=None) -> dict:
    return stage.client.get(f"/api/infer/looks/{look_id}", headers=headers or stage.admin).json()


ANSWER = {"labels": [[0, 0.5, 0.5, 0.2, 0.2]], "scores": [0.9]}


def test_a_training_that_waits_gets_the_gpu_at_once(stage):
    first = ask(stage)
    assert first["models"][0]["session"]["state"] == "waiting"
    job = stage.claim()
    assert job["type"] == "model.serve" and job["gpu_indices"] == [0]
    stage.say(job["id"], "state", {"state": "ready"})
    task = stage.next(job["id"])["task"]
    stage.say(job["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 12})
    assert stage.next(job["id"]) == {}  # on, waiting for the next input
    assert seen(stage, first["id"])["models"][0]["session"]["gpus"] == [0]

    # someone's job wants the GPU: not taken while it is held, and the model goes off without its five minutes
    wants = stage.client.post("/api/jobs", json={"type": "system.gpu"}, headers=stage.admin).json()
    assert stage.claim() is None
    ask(stage)  # an input that came first is still answered
    task = stage.next(job["id"])["task"]
    stage.say(job["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 9})
    stop = stage.next(job["id"])
    assert stop["stop"] == "기다리는 작업이 있어 GPU를 비켜 주었습니다."
    done = {"status": "succeeded", "result": {}, "error": None}
    stage.client.post(f"/api/agent/jobs/{job['id']}/complete", json=done, headers=stage.node)
    assert stage.claim()["id"] == wants["id"]
    view = seen(stage, first["id"])
    assert view["models"][0]["session"]["state"] == "closed" and view["tasks"][0]["state"] == "done"

    # the next input waits like any job, and says why; it may go to the CPU instead
    again = ask(stage)
    session = again["models"][0]["session"]
    assert session["state"] == "waiting" and "빈 GPU가 부족합니다" in session["wait_reason"]
    moved = stage.client.post(f"/api/infer/looks/{again['id']}/device", json={"device": "cpu"}, headers=stage.admin).json()
    assert moved["models"][0]["session"]["device"] == "cpu"
    assert stage.claim()["gpu_indices"] == []
    with stage.db.session() as db:
        assert db.get(InferSession, session["id"]).state == "closed"  # it does not go on waiting for the GPU


def test_a_gpu_no_yielding_would_free_keeps_the_model_on(stage):
    ask(stage)
    job = stage.claim()
    stage.say(job["id"], "state", {"state": "ready"})
    task = stage.next(job["id"])["task"]
    stage.say(job["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 12})
    stage.client.post("/api/jobs", json={"type": "system.gpu", "gpus": 2}, headers=stage.admin)  # this server has one
    assert stage.next(job["id"]) == {}


def test_two_people_share_a_model_but_not_what_they_look_at(stage, lee):
    mine = ask(stage)
    theirs_up = upload(stage.client, picture(), "b.jpg", lee).json()["id"]
    theirs = ask(stage, headers=lee, inputs=[{"kind": "upload", "id": theirs_up}])
    assert mine["models"][0]["session"]["id"] == theirs["models"][0]["session"]["id"]
    job = stage.claim()
    stage.say(job["id"], "state", {"state": "ready"})
    first, second = stage.next(job["id"])["task"], None
    stage.say(job["id"], "answer", {"id": first["id"], "result": ANSWER, "ms": 1})
    second = stage.next(job["id"])["task"]
    assert {first["name"], second["name"]} == {"a.jpg", "b.jpg"}
    # someone else's input is being answered: not theirs to turn off
    session = mine["models"][0]["session"]["id"]
    member = stage.client.post(f"/api/infer/sessions/{session}/off", headers=lee)
    assert member.status_code == 200  # lee's own is the one running
    assert seen(stage, theirs["id"], lee)["tasks"][0]["state"] == "stopped"

    for path in (f"looks/{theirs['id']}", f"tasks/{second['id']}/rows/0", f"tasks/{second['id']}/bars"):
        assert stage.client.get(f"/api/infer/{path}", headers=stage.admin).status_code == 404
    body = {"models": [{"what": stage.models["m"]}], "inputs": [{"kind": "upload", "id": theirs_up}], "options": {}}
    assert stage.client.post("/api/infer/looks", json=body, headers=stage.admin).status_code == 404


def test_a_member_does_not_turn_off_what_answers_someone_else(stage, lee):
    view = ask(stage)
    stage.claim()
    off = stage.client.post(f"/api/infer/sessions/{view['models'][0]['session']['id']}/off", headers=lee)
    assert off.status_code == 409 and "다른 사람" in off.json()["detail"]


def test_two_models_on_one_gpu_take_turns(stage):
    body = {"models": [{"what": stage.models["m"]}, {"what": stage.models["n"]}],
            "inputs": [{"kind": "upload", "id": stage.upload}], "options": {}}  # fmt: skip
    view = stage.client.post("/api/infer/looks", json=body, headers=stage.admin).json()
    one = stage.claim()
    assert stage.claim() is None  # the other waits for the GPU
    stage.say(one["id"], "state", {"state": "ready"})
    task = stage.next(one["id"])["task"]
    stage.say(one["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 1})
    assert "비켜" in stage.next(one["id"])["stop"]
    stage.client.post(f"/api/agent/jobs/{one['id']}/complete", json={"status": "succeeded"}, headers=stage.node)
    two = stage.claim()
    assert two["gpu_indices"] == [0]
    stage.say(two["id"], "state", {"state": "ready"})
    task = stage.next(two["id"])["task"]
    stage.say(two["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 1})
    assert [t["state"] for t in seen(stage, view["id"])["tasks"]] == ["done", "done"]


def test_a_session_lost_with_its_node_says_so_and_the_rest_goes_on(stage):
    more = [upload(stage.client, picture(), f"{n}.jpg", stage.admin).json()["id"] for n in range(2)]
    view = ask(stage, inputs=[{"kind": "upload", "id": i} for i in (stage.upload, *more)])
    job = stage.claim()
    stage.say(job["id"], "state", {"state": "ready"})
    stage.next(job["id"])
    lost = {"status": "canceled", "result": None, "error": None}  # the agent was told to stop
    stage.client.post(f"/api/agent/jobs/{job['id']}/complete", json=lost, headers=stage.node)
    now = seen(stage, view["id"])
    assert [t["state"] for t in now["tasks"]] == ["failed", "queued", "queued"] and now["active"] == 2
    assert now["models"][0]["session"]["state"] == "waiting"  # another session has them
    assert stage.client.post(f"/api/agent/jobs/{job['id']}/serve/next", json={}, headers=stage.node).status_code == 404


def test_what_failed_is_told_in_words_and_can_be_asked_again(stage):
    view = ask(stage)
    job = stage.claim()
    line = {"ts": utcnow().isoformat(), "stream": "stdout", "text": "실패: 환경을 설치하지 못했습니다"}
    stage.client.post(f"/api/agent/jobs/{job['id']}/logs", json={"lines": [line]}, headers=stage.node)
    ended = {"status": "failed", "result": None, "error": "종료 코드 1"}
    stage.client.post(f"/api/agent/jobs/{job['id']}/complete", json=ended, headers=stage.node)
    now = seen(stage, view["id"])
    assert now["tasks"][0]["state"] == "failed" and now["tasks"][0]["error"] == "환경을 설치하지 못했습니다"
    body = {"models": [{"what": stage.models["m"]}], "inputs": [{"kind": "upload", "id": stage.upload}], "options": {}}
    same = stage.client.put(f"/api/infer/looks/{view['id']}", json=body, headers=stage.admin).json()
    assert same["active"] == 0
    again = stage.client.put(f"/api/infer/looks/{view['id']}", json={**body, "again": True}, headers=stage.admin).json()
    assert again["active"] == 1 and again["tasks"][0]["id"] == now["tasks"][0]["id"]


def test_an_image_is_answered_between_two_parts_of_a_video(stage):
    movies = [upload(stage.client, film(), f"{n}.mp4", stage.admin).json()["id"] for n in "ab"]
    first = ask(stage, inputs=[{"kind": "upload", "id": movies[0]}])
    job = stage.claim()["id"]
    stage.say(job, "state", {"state": "ready"})
    video = stage.next(job)["task"]
    assert video["kind"] == "video"
    second = ask(stage, inputs=[{"kind": "upload", "id": movies[1]}, {"kind": "upload", "id": stage.upload}])
    given = stage.next(job)["task"]  # asked while the video goes on: the image, though the other video came first
    assert given["name"] == "a.jpg"
    stage.say(job, "answer", {"id": given["id"], "result": ANSWER, "ms": 3})
    now = seen(stage, second["id"])
    assert sorted(t["state"] for t in now["tasks"]) == ["done", "queued"]
    assert now["models"][0]["session"]["video"] == {"left_s": None, "mine": True}
    # a training that waits does not end a video half-way, and gets the GPU when nothing is left, as before
    stage.client.post("/api/jobs", json={"type": "system.gpu"}, headers=stage.admin)
    assert stage.next(job) == {}
    stage.say(job, "answer", {"id": video["id"], "result": {}, "ms": 3})
    assert seen(stage, first["id"])["tasks"][0]["state"] == "done"
    other = stage.next(job)["task"]
    assert other["name"] == "b.mp4"
    stage.say(job, "answer", {"id": other["id"], "result": {}, "ms": 3})
    assert "비켜" in stage.next(job)["stop"]


def test_images_that_wait_go_together_to_code_started_for_every_answer(stage):
    more = [upload(stage.client, picture(), f"{n}.jpg", stage.admin).json()["id"] for n in range(3)]
    movie = upload(stage.client, film(), "a.mp4", stage.admin).json()["id"]
    ask(stage, inputs=[{"kind": "upload", "id": i} for i in (stage.upload, more[0], movie, *more[1:])])
    job = stage.claim()["id"]
    stage.say(job, "state", {"state": "ready"})
    given = stage.say(job, "next", {"wait_seconds": 0, "together": 3})
    assert [given["task"]["name"], *(t["name"] for t in given["more"])] == ["a.jpg", "0.jpg", "1.jpg"]
    assert stage.next(job)["task"]["name"] == "a.mp4"  # one that takes one at a time gets one


def test_one_bad_image_does_not_take_the_others_with_it(tmp_path):
    (tmp_path / "inputs").mkdir()
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"
    good.write_bytes(picture())
    bad.write_bytes(picture((64, 64)))
    told: dict[int, dict] = {}

    class Session:
        def input_file(self, task, folder):
            return {1: good, 2: bad, 3: good}[task["id"]]

        def call(self, what, body):
            told[body["id"]] = body

        def watch(self):
            pass

    class Engine:
        def answer(self, images, conf, watch):
            if bad in images:
                raise ValueError("못 읽음")
            return [{"labels": [], "scores": []}] * len(images), 1.0

    serving._look_at_images(Session(), Engine(), [{"id": n} for n in (1, 2, 3)], tmp_path, {"template": {"builtin": True}})
    assert "result" in told[1] and told[2]["error"] == "못 읽음" and "result" in told[3]


def test_what_was_taken_out_is_looked_at_again_when_put_back(stage):
    movie = upload(stage.client, film(), "a.mp4", stage.admin).json()["id"]
    body = {"models": [{"what": stage.models["m"]}], "inputs": [{"kind": "upload", "id": movie}]}
    view = ask(stage, inputs=body["inputs"])
    path = f"/api/infer/looks/{view['id']}"

    def every(n: int) -> list[tuple[str, str]]:
        now = stage.client.put(path, json={**body, "options": {"every": n}}, headers=stage.admin).json()
        return [(t["asked"], t["state"]) for t in now["tasks"]]

    assert every(1) == [("|0", "stopped"), ("|1", "queued")]
    assert every(0) == [("|0", "queued"), ("|1", "stopped")]
    stage.client.post(f"{path}/stop", headers=stage.admin)  # stopped by the person: stays so until asked again
    assert every(0) == [("|0", "stopped"), ("|1", "stopped")]


def test_a_model_goes_beside_someone_with_room_and_not_without(stage):
    def beat(used: int) -> None:
        work = [{"pid": 5, "user": "kgu", "name": "python", "memory_mb": used, "kind": "C", "own": False}]
        now = {**GPU, "memory_used_mb": used, "utilization_pct": 90, "drawing_mb": 0, "users": ["kgu"], "processes": work}
        body = {"agent_version": "0.125.0", "metrics": {"gpus": [now]}, "running_job_ids": []}
        stage.client.post("/api/agent/heartbeat", json=body, headers=stage.node)

    beat(11000)
    view = ask(stage)
    assert stage.claim() is None
    reason = seen(stage, view["id"])["models"][0]["session"]["wait_reason"]
    assert "python(kgu) 10.7 GB" in reason and "사용률 90%(기준 50%)" in reason and "2.0 GB가 비면 함께 돎" in reason
    beat(4000)
    training = stage.client.post("/api/jobs", json={"type": "system.gpu"}, headers=stage.admin).json()
    job = stage.claim()
    assert job["type"] == "model.serve" and job["gpu_indices"] == [0]  # the training still waits for kgu
    stage.say(job["id"], "state", {"state": "ready"})
    task = stage.next(job["id"])["task"]
    stage.say(job["id"], "answer", {"id": task["id"], "result": ANSWER, "ms": 1})
    assert stage.next(job["id"]) == {}  # leaving would not give the training the GPU: kgu has it
    beat(100)
    assert "비켜" in stage.next(job["id"])["stop"] and training["status"] == "queued"


def test_a_node_that_started_anew_is_believed_at_once(stage):
    view = ask(stage)
    job = stage.claim()
    stage.say(job["id"], "state", {"state": "ready"})
    stage.next(job["id"])
    time.sleep(2.2)
    beat = {"agent_version": "0.125.0", "metrics": {"agent_uptime_s": 0.2}, "running_job_ids": []}
    stage.client.post("/api/agent/heartbeat", json=beat, headers=stage.node)
    now = seen(stage, view["id"])
    assert now["models"][0]["session"]["state"] == "waiting" and now["tasks"][0]["state"] == "queued"  # asked once more


def test_an_older_node_is_not_asked(stage):
    beat = {"agent_version": "0.124.0", "metrics": {}, "running_job_ids": []}
    stage.client.post("/api/agent/heartbeat", json=beat, headers=stage.node)
    place = stage.client.get("/api/infer/places", params={"what": stage.models["m"]}, headers=stage.admin).json()[0]
    assert "0.125.0 이상" in place["why"]
    body = {"models": [{"what": stage.models["m"]}], "inputs": [{"kind": "upload", "id": stage.upload}], "options": {}}
    refused = stage.client.post("/api/infer/looks", json=body, headers=stage.admin)
    assert refused.status_code == 409 and "0.125.0 이상" in refused.json()["detail"]


def test_old_uploads_and_looks_go(stage, settings):
    view = ask(stage)
    file = infer.folder(settings, "uploads") / f"{stage.upload}.jpg"
    assert file.is_file()
    with stage.db.session() as db:
        assert infer.sweep(db, settings) == 0 and file.is_file()
        db.get(InferUpload, stage.upload).created_at = utcnow() - timedelta(days=8)
        db.get(InferLook, view["id"]).used_at = utcnow() - timedelta(days=8)
    with stage.db.session() as db:
        assert infer.sweep(db, settings) == 1
    with stage.db.session() as db:
        assert not file.exists() and not db.scalars(select(InferTask)).all() and not db.scalars(select(InferLook)).all()


def test_an_upload_deleted_takes_what_was_found_with_it(stage, settings):
    view = ask(stage)
    assert stage.client.delete(f"/api/infer/uploads/{stage.upload}", headers=stage.admin).status_code == 200
    now = seen(stage, view["id"])
    assert now["tasks"] == [] and now["inputs"][0]["gone"] and now["active"] == 0
    assert list(infer.folder(settings, "uploads").iterdir()) == []


def test_a_file_that_is_no_video_is_refused_when_it_is_put_in(client, admin):
    def said(data: bytes, name: str) -> str:
        resp = upload(client, data, name, admin)
        return "" if resp.status_code == 200 else resp.json()["detail"]

    assert said(film(), "a.mp4") == ""
    assert "소리만" in said(film(b"soun"), "소리.mp4")
    assert "끝까지 저장되지 않은" in said(film(whole=False), "cut.mov")
    for wrong in (b"hello" * 999, bytes(50000), b"RIFFxxxxWAVE" + bytes(99)):
        assert said(wrong, "b.avi")
    assert said(b"DHAV" + bytes(999), "c.dav") == ""  # a recorder's own
    assert infer_uploads(client, admin) == ["c.dav", "a.mp4"]


def infer_uploads(client, admin) -> list[str]:
    return [u["name"] for u in client.get("/api/infer/uploads", headers=admin).json()]


# ---- a video's answers (reading one needs OpenCV: tests/test_infer_video.py) -------------------------------------


def test_a_videos_answers_come_in_pieces(stage, settings):
    movie = upload(stage.client, film(), "입구.MP4", stage.admin).json()
    assert movie["kind"] == "video"
    view = ask(stage, inputs=[{"kind": "upload", "id": movie["id"]}], every=5)
    job = stage.claim()["id"]
    stage.say(job, "state", {"state": "ready"})
    task = stage.next(job)["task"]
    assert task["kind"] == "video" and task["every"] == 5 and task["copy"] is True
    info = {"width": 640, "height": 360, "duration": 30.0, "tick": 10, "segment": 2.0, "total": 150}
    rows = [[n, n / 5, [[0, 0.5, 0.5, 0.2, 0.2], [0, 0.1, 0.1, 0.1, 0.1]], [0.9, 0.3]] for n in range(130)]
    body = {"id": task["id"], "info": info, "rows": rows, "ms": 20, "elapsed": 13}
    assert stage.say(job, "frames", body) == {"stop": False}
    part = f"/api/agent/jobs/{job}/serve/part/{task['id']}"
    stage.client.put(part, params={"number": 1, "samples": "10x20"}, content=b"two", headers=stage.node)
    video = seen(stage, view["id"])["tasks"][0]["result"]["video"]
    assert video["parts"] == 0  # the first is not there yet
    stage.client.put(part, params={"number": 0, "samples": "0x2 1x18"}, content=b"one", headers=stage.node)
    video = seen(stage, view["id"])["tasks"][0]["result"]["video"]
    assert (video["parts"], video["frames"], video["upto"], video["left_s"]) == (2, 130, 25.8, 2)

    base = f"/api/infer/tasks/{task['id']}"
    get = lambda path: stage.client.get(base + path, headers=stage.admin)  # noqa: E731
    assert [r[0] for r in get("/rows/1").json()] == list(range(100, 130))
    assert get("/parts/0").content == b"one" and get("/parts/0").headers["X-Samples"] == "0x2 1x18"
    assert get("/parts/7").status_code == 404
    bars = get("/bars").json()
    assert sum(bars["samples"].values()) == 130 and bars["found"]["0:0:18"] == bars["samples"]["0"]
    found = get("/found?format=json&conf=0.5").json()
    assert len(found["frames"]) == 130 and len(found["frames"][3]["predictions"]) == 1
    assert found["frames"][3]["predictions"][0] == {
        "class": "a", "confidence": 0.9, "x": 256.0, "y": 144.0, "width": 128.0, "height": 72.0,
    }  # fmt: skip
    lines = get('/found?format=csv&conf=0.25&off=["a"]').text.strip().splitlines()
    assert len(lines) == 1  # the class is turned off on the screen
    assert len(get("/found?format=csv&conf=0.05").text.strip().splitlines()) == 261

    # stopped: the node is told at its next word, and what there was stays
    assert stage.client.post(f"/api/infer/looks/{view['id']}/stop", headers=stage.admin).json() == {"stopped": 1}
    assert stage.say(job, "frames", {**body, "rows": []}) == {"stop": True}
    stage.say(job, "answer", {"id": task["id"], "result": {}, "ms": 20})
    now = seen(stage, view["id"])["tasks"][0]
    assert now["state"] == "stopped" and now["result"]["video"]["frames"] == 130


def test_an_admin_token_is_needed_everywhere(client, admin):
    assert ADMIN
    for path in ("limits", "models", "uploads", "looks", "usage"):
        assert client.get(f"/api/infer/{path}").status_code == 401
    assert client.get("/media/infer/x/file").status_code == 403


# ---- an 오토라벨 module's models -----------------------------------------------------------------------------------


def test_a_modules_models_are_looked_with_too(hub, release):  # noqa: F811
    from test_modules import install

    assert install(hub).status_code == 200
    # asked what it has the first time it is listed
    models = until(lambda: [m for m in hub.get("/api/infer/models").json() if m["mode"] == "module"], 40)
    assert [(m["name"], m["text"]) for m in models] == [("Boxes", False), ("Words", True)]
    fixed, text = models
    up = upload(hub, picture(), "a.jpg").json()
    view = look(hub, fixed["what"], [{"kind": "upload", "id": up["id"]}])
    task = view["tasks"][0]
    assert task["state"] == "done", task
    assert task["result"] == {"labels": [[0, 0.5, 0.5, 0.25, 0.25]], "scores": [0.9]}
    assert view["models"][0]["classes"][0] == "person" and view["models"][0]["session"]["mode"] == "module"

    asked = {"inputs": [{"kind": "upload", "id": up["id"]}], "options": CPU}
    empty = hub.post("/api/infer/looks", json={**asked, "models": [{"what": text["what"], "words": " , "}]})
    assert empty.status_code == 400 and "단어" in empty.json()["detail"]
    words = hub.post("/api/infer/looks", json={**asked, "models": [{"what": text["what"], "words": "빨간 차, 사람"}]}).json()
    words = follow(hub, words)
    assert words["models"][0]["classes"] == ["빨간 차", "사람"] and words["tasks"][0]["state"] == "done"

    # turned off: no longer offered, what was looked at stays
    assert hub.patch("/api/modules/fake-labeler", json={"enabled": False}).status_code == 200
    assert not [m for m in hub.get("/api/infer/models").json() if m["mode"] == "module"]
    kept = hub.get(f"/api/infer/looks/{view['id']}").json()
    assert kept["tasks"][0]["result"] == task["result"] and kept["models"][0]["why"]


def test_an_agent_looks_at_a_datasets_images(hub, release):  # noqa: F811
    from test_e2e import INIT, _rpc

    _train(hub, release)
    model = hub.get("/api/infer/models").json()[0]
    token = hub.post("/api/tokens", json={"name": "agent"}).json()["token"]
    _rpc(hub, "initialize", INIT, token)
    given = {"model_id": model["id"], "release_id": release["id"], "count": 2, "split": "val", "device": "cpu"}
    said = _rpc(hub, "tools/call", {"name": "infer_images", "arguments": given}, token).json()["result"]
    assert not said.get("isError"), said
    found = said["structuredContent"]
    assert found["finished"] and len(found["images"]) == 2 and found["model"].endswith("v1")
    one = found["images"][0]
    assert one["predictions"] == [{"class": "person", "confidence": 0.9, "box": [0.5, 0.5, 0.2, 0.2]}] and one["labels"]
    # asked again with the look: the same answers, at another confidence
    again = {**given, "look_id": found["look_id"], "confidence": 0.05}
    more = _rpc(hub, "tools/call", {"name": "infer_images", "arguments": again}, token).json()["result"]["structuredContent"]
    assert more["look_id"] == found["look_id"] and len(more["images"][0]["predictions"]) == 2
