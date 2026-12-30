"""Modules: installed from one file, run on a real node, their answers checked and put into a dataset.

``fake_module`` is a small module on the standard library alone (docs/MODULES.md has the contract it keeps to).
"""

from __future__ import annotations

import io
import shutil
import time
import zipfile
from pathlib import Path

import httpx
import psutil
import pytest
from PIL import Image
from sample_data import make_yolo
from test_training import _logs, _wait, hub, release  # noqa: F401 (fixtures)
from test_transfer import two_nodes  # noqa: F401 (fixture)

from badamoa.core import modules as module_format
from badamoa.hub import modules as hub_modules

SOURCE = Path(__file__).parent / "fake_module"
NAME = "fake-labeler"


def bundle(changes: dict[str, str] | None = None, extra: dict[str, str] | None = None) -> bytes:
    """The fake module as its file; ``changes`` replaces words of module.toml, ``extra`` adds files."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(SOURCE.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if path.name == "module.toml":
                for old, new in (changes or {}).items():
                    assert old in text
                    text = text.replace(old, new)
            archive.writestr(path.relative_to(SOURCE).as_posix(), text)
        for name, text in (extra or {}).items():
            archive.writestr(name, text)
    return buffer.getvalue()


def install(hub, data: bytes | None = None):  # noqa: F811
    return hub.post("/api/modules", content=data if data is not None else bundle())


def call(hub, what: str, ok: bool = True, **args):  # noqa: F811
    resp = hub.post(f"/api/modules/{NAME}/call/{what}", json=args)
    if not ok:
        assert resp.status_code >= 400, resp.text
        return resp.json()["detail"]
    assert resp.status_code == 200, resp.text
    return resp.json()["result"]


def until(ask, wanted, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = ask()
        if wanted(found):
            return found
        time.sleep(0.2)
    raise AssertionError(f"still {found}")


LABELS = [
    {"name": "car", "words": ["car"], "from": {"boxes": ["car", "small_car"]}},
    {"name": "person", "words": ["person"], "from": {}},
]
KEEP = {"mode": "add", "map": {"car": ["car"], "person": ["person"]}}


def start(hub, release_id: str, act: str = "", labels=None, compare=None, **options):  # noqa: F811
    body = {
        "release": release_id, "server": hub.node_id, "gpus": [], "name": f"시험 {act}".strip(), "models": ["boxes"],
        "labels": labels or LABELS, "compare": compare, "settings": {"act": act, **options},
    }  # fmt: skip
    return call(hub, "runs.start", **body)["id"]


def ended(hub, run_id: str):  # noqa: F811
    return until(lambda: call(hub, "runs.get", id=run_id), lambda r: r["state"] not in ("queued", "running"))


def boxes_of(hub, release_id: str) -> dict[str, tuple[str, str, list, list]]:  # noqa: F811
    """file name → (state, source, boxes with class names, classes looked for) of a version."""
    out = {}
    for item in hub.get(f"/api/releases/{release_id}/items", params={"limit": 100}).json()["items"]:
        detail = hub.get(f"/api/releases/{release_id}/items/{item['id']}").json()
        revision = next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])
        names = {c["id"]: c["name"] for c in revision["classes"]}
        boxes = [[names[b[0]], *b[1:]] for b in revision["boxes"]]
        out[detail["file_name"]] = (revision["state"], revision["source"], boxes, revision["labelled_classes"])
    return out


# ---- the file itself ---------------------------------------------------------------------------------


def test_a_module_file_is_read_and_unsafe_ones_are_refused(tmp_path):
    path = tmp_path / "m.moamod"
    path.write_bytes(bundle())
    manifest = module_format.read(path)
    assert (manifest.name, manifest.version, manifest.screen.entry) == (NAME, "1.0.0", "web/module.html")
    module_format.unpack(path, tmp_path / "out")
    assert (tmp_path / "out" / "main.py").is_file()

    def refused(data: bytes) -> str:
        path.write_bytes(data)
        with pytest.raises(module_format.ModuleError) as e:
            module_format.read(path)
        return str(e.value)

    for name in ("../evil.py", "/etc/evil", "a/../../evil", "C:/evil", "a\\..\\evil"):
        assert "허용되지 않는 경로" in refused(bundle(extra={name: "x"}))
    link = io.BytesIO(bundle())
    with zipfile.ZipFile(link, "a") as archive:
        info = zipfile.ZipInfo("web/link")
        info.external_attr = 0o120777 << 16
        archive.writestr(info, "/etc/passwd")
    assert "링크" in refused(link.getvalue())
    assert "아니거나" in refused(b"not a zip")
    assert "이름의 파일이 두 번" in refused(bundle(extra={"./main.py": "x"}))
    assert "name은" in refused(bundle({'"fake-labeler"': '"Fake Labeler"'}))
    assert "모듈 파일에 없습니다" in refused(bundle({"python main.py module run": "python gone.py module run"}))
    assert "모듈 파일에 없습니다" in refused(bundle({"web/module.html": "web/gone.html"}))
    assert "자리 {config}가 없습니다" in refused(bundle({"run --config {config}": "run"}))
    assert "contract 번호가 없습니다" in refused(bundle({"contract = 1": ""}))
    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("folder/module.toml", "contract = 1")
    assert "맨 위에 module.toml이 없습니다" in refused(empty.getvalue())
    # another contract's file is read only as far as what it is called
    path.write_bytes(bundle({"contract = 1": "contract = 2", 'describe = "': 'explain = "'}))
    assert module_format.read(path).contract == 2 and "2번" in module_format.why_not(2)


# ---- installing, switching, taking out -------------------------------------------------------------------


def test_admins_install_switch_and_replace_and_members_only_use(client, admin, settings):
    client.post("/api/users", json={"username": "worker", "password": "badamoa-test-pw", "role": "member"}, headers=admin)
    login = client.post("/api/auth/login", json={"username": "worker", "password": "badamoa-test-pw"}).json()
    member = {"Authorization": f"Bearer {login['token']}"}
    listed = lambda who: client.get("/api/modules", headers=who).json()  # noqa: E731
    assert listed(admin) == [] and client.get("/api/modules").status_code == 401

    assert client.post("/api/modules", content=bundle()).status_code == 401
    assert client.post("/api/modules", content=bundle(), headers=member).status_code == 403
    assert client.post("/api/modules", content=b"", headers=admin).status_code == 400
    assert not list((settings.storage_dir / "incoming").glob("*"))  # nothing half-received is left

    # ---- contract 2: kept, never switched on, with the reason; members do not see it
    newer = client.post("/api/modules", content=bundle({"contract = 1": "contract = 2"}), headers=admin).json()
    assert not newer["enabled"] and "규격 2번" in newer["problem"] and newer["screen"] is None
    assert client.patch(f"/api/modules/{NAME}", json={"enabled": True}, headers=admin).status_code == 409
    assert listed(member) == [] and len(listed(admin)) == 1
    refused = client.post(f"/api/modules/{NAME}/call/projects.list", json={}, headers=admin)
    assert refused.status_code == 409 and "꺼져 있습니다" in refused.json()["detail"]

    # ---- one this Hub knows takes its place and is on; the other contract cannot push it out again
    first = client.post("/api/modules", content=bundle(), headers=admin).json()
    assert first["enabled"] and first["version"] == "1.0.0" and not first["problem"]
    blobs = lambda: {p.name for p in (settings.storage_dir / "blobs").rglob("*") if p.is_file()}  # noqa: E731
    assert len(blobs()) == 1  # the replaced file is gone
    pushed = client.post("/api/modules", content=bundle({"contract = 1": "contract = 2"}), headers=admin)
    assert pushed.status_code == 409 and "1.0.0은(는) 그대로" in pushed.json()["detail"]
    assert listed(admin)[0]["version"] == "1.0.0" and len(blobs()) == 1

    # ---- the screen's files: signed, cut off from the network, and never the module's code
    page = client.get(first["screen"])
    assert page.status_code == 200 and "가짜 라벨러" in page.text
    policy = page.headers["content-security-policy"]
    assert "connect-src 'none'" in policy and "default-src 'none'" in policy and "sandbox allow-scripts" in policy
    assert "allow-same-origin" not in policy
    folder = first["screen"].rsplit("/", 1)[0]
    assert client.get(f"{folder}/module.js").headers["content-type"].startswith("text/javascript")
    root = folder.rsplit("/", 1)[0]
    for hidden in ("main.py", "module.toml", "web/../main.py", "web/%2e%2e/main.py", "web/gone.js", "web/"):
        assert client.get(f"{root}/{hidden}").status_code == 404, hidden
    forged = first["screen"].replace("-", "-0", 1)
    assert client.get(forged).status_code == 403

    # ---- a new version keeps an admin's switch; off, the screen and the calls are gone
    assert client.patch(f"/api/modules/{NAME}", json={"enabled": False}, headers=member).status_code == 403
    assert not client.patch(f"/api/modules/{NAME}", json={"enabled": False}, headers=admin).json()["enabled"]
    assert client.get(first["screen"]).status_code == 404 and listed(member) == []
    second = client.post("/api/modules", content=bundle({'"1.0.0"': '"1.1.0"'}), headers=admin).json()
    assert second["version"] == "1.1.0" and not second["enabled"]
    assert client.patch(f"/api/modules/{NAME}", json={"enabled": True}, headers=admin).json()["enabled"]
    assert client.post(f"/api/modules/{NAME}/call/projects.list", json={}, headers=member).json() == {"result": []}
    assert client.post(f"/api/modules/{NAME}/call/users.list", json={}, headers=admin).status_code == 404

    assert client.delete(f"/api/modules/{NAME}", headers=member).status_code == 403
    assert client.delete(f"/api/modules/{NAME}", headers=admin).status_code == 200
    assert listed(admin) == [] and not blobs()
    assert client.delete(f"/api/modules/{NAME}", headers=admin).status_code == 404


# ---- the whole way --------------------------------------------------------------------------------------


def test_install_describe_run_decide_apply_remove_and_install_again(hub, release):  # noqa: F811
    assert install(hub).json()["enabled"]
    project = release["project_id"]

    # ---- what is there to run on
    assert call(hub, "projects.list") == [{"id": project, "name": "주차장"}]
    (dataset,) = call(hub, "datasets.list", project=project)
    assert (dataset["name"], dataset["version"], dataset["release"]) == ("street", "v1", release["id"])
    assert dataset["images"] == 8 and dataset["labelled"] == 8
    assert [c["name"] for c in dataset["classes"]] == ["person", "car", "dog"]
    assert sum(c["boxes"] for c in dataset["classes"]) > 0
    (server,) = until(lambda: call(hub, "servers.list"), lambda found: found and found[0]["online"])
    assert server["id"] == hub.node_id and server["installed"]  # it needs nothing installed

    # ---- describe: asked once, then kept
    assert call(hub, "module.describe", server=hub.node_id)["state"] == "running"
    said = until(lambda: call(hub, "module.describe", server=hub.node_id), lambda d: d["state"] != "running")
    assert said["state"] == "ready" and [m["id"] for m in said["description"]["models"]] == ["boxes", "words"]
    assert said["description"]["settings"][0]["key"] == "act"
    jobs = [j for j in hub.get("/api/jobs?limit=50").json() if j["type"] == "module.run"]
    assert len(jobs) == 1

    # ---- a run that adds to the labels there are (dog is not among its labels)
    run_id = start(hub, release["id"], compare=KEEP)
    done = ended(hub, run_id)
    assert done["state"] == "done", done["error"] or _logs(hub, done["job"])
    log = _logs(hub, done["job"])
    assert "token=False" in log and "device=cpu" in log and "gpus=''" in log  # no credentials, no GPU it was not given
    assert done["summary"]["images"] == 8 and done["summary"]["unanswered"] == 0 and done["request"]["labels"] == LABELS
    assert [r["id"] for r in call(hub, "runs.list", project=project)] == [run_id]
    assert not (hub.node_home / "runs" / done["job"]).exists()  # nothing left on the server
    assert (hub.node_home / "cache" / "template-data" / f"module-{NAME}" / "times.txt").read_text() == "1"

    page = call(hub, "runs.images", id=run_id, offset=0, limit=3, filter="all")
    assert page["total"] == 8 and len(page["items"]) == 3
    image = page["items"][0]
    base = str(hub.base_url).rstrip("/")
    assert httpx.get(base + image["url"]).status_code == 200 and httpx.get(base + image["thumb"]).status_code == 200
    assert (image["w"], image["h"]) == (320, 240) and image["row"]["id"] == image["id"] and image["decision"] is None
    assert image["row"]["labels"][-1] == [0, 0.5, 0.5, 0.25, 0.25] and image["findings"][0]["kind"] == "new"
    count = lambda f: call(hub, "runs.images", id=run_id, offset=0, limit=1, filter=f)["total"]  # noqa: E731
    assert count("unsure") == 4 and count("findings") == 8 and count("findings:new") == 8 and count("findings:ghost") == 0
    assert count("decided") == 0 and count("empty") == 0 and count("label:0") == 8 and 0 < count("label:1") < 8
    assert "거르기" in call(hub, "runs.images", ok=False, id=run_id, filter="nonsense")

    # ---- a person decides: one image cleared, one corrected, one decided and taken back
    clear, fixed, back = (i["id"] for i in page["items"])
    call(hub, "runs.decide", id=run_id, image=clear, decision={"labels": [], "hide": []})
    corrected = {"labels": [[1, 0.3, 0.3, 0.2, 0.2]], "hide": [[0.9, 0.9, 0.1, 0.1]]}
    call(hub, "runs.decide", id=run_id, image=fixed, decision=corrected)
    call(hub, "runs.decide", id=run_id, image=back, decision={"labels": [], "hide": []})
    call(hub, "runs.decide", id=run_id, image=back, decision=None)
    assert count("decided") == 2 and count("empty") == 1
    wrong = {"labels": [[2, 0.5, 0.5, 0.1, 0.1]]}
    assert "없는 라벨 번호" in call(hub, "runs.decide", ok=False, id=run_id, image=back, decision=wrong)
    assert "없는 이미지" in call(hub, "runs.decide", ok=False, id=run_id, image="123456", decision=None)

    # ---- into the work in progress: dog labels stay, the decided images are the person's
    before = boxes_of(hub, release["id"])
    assert (call(hub, "runs.get", id=run_id)["painted"], call(hub, "runs.get", id=run_id)["partial"]) == (4, 0)
    applied = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert (applied["images"], applied["skipped"], applied["painted"], applied["partial"]) == (8, 0, 4, 0)
    draft = applied["release"]
    assert hub.get(f"/api/releases/{draft}").json()["status"] == "draft"
    after = boxes_of(hub, draft)
    names = {i["id"]: i["name"] for i in page["items"]}
    dogs = lambda found, name: [b for b in found[name][2] if b[0] == "dog"]  # noqa: E731
    assert any(dogs(before, name) for name in before)
    for name in before:
        assert dogs(after, name) == dogs(before, name)
        others = [b for b in after[name][2] if b[0] != "dog"]
        if name == names[clear]:
            assert others == [] and after[name][1] == "human:admin"
        elif name == names[fixed]:
            assert others == [["person", 0.3, 0.3, 0.2, 0.2]] and after[name][1] == "human:admin"
        else:
            assert ["car", 0.5, 0.5, 0.25, 0.25] in others and after[name][1] == f"model:{NAME} 1.0.0"
            assert len(others) == 1 + sum(1 for b in before[name][2] if b[0] != "dog")
        assert sorted(after[name][3]) == ["car", "dog", "person"]

    # ---- once more: nothing to change; a change of mind goes in; what a person fixed since stays
    again = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert (again["images"], again["unchanged"], again["skipped"]) == (0, 8, 0)
    hub.put(f"/api/releases/{draft}/items/{back}/labels", json={"boxes": [[2, 0.2, 0.2, 0.1, 0.1]]}).raise_for_status()
    call(hub, "runs.decide", id=run_id, image=fixed, decision=None)
    third = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert (third["images"], third["skipped"], third["unchanged"]) == (1, 1, 6)
    after = boxes_of(hub, draft)
    assert after[names[back]][2] == [["dog", 0.2, 0.2, 0.1, 0.1]] and after[names[back]][1] == "human:admin"
    assert ["car", 0.5, 0.5, 0.25, 0.25] in after[names[fixed]][2]

    # ---- as a version: the run's own labels as classes, splits kept, the draft and v1 as they were
    assert "버전 이름" in call(hub, "runs.apply", ok=False, id=run_id, **{"as": "version", "name": " "})
    assert "이미 있습니다" in call(hub, "runs.apply", ok=False, id=run_id, **{"as": "version", "name": "v1"})
    made = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2-모듈"})
    assert made["images"] == 8
    version = hub.get(f"/api/releases/{made['release']}").json()
    assert version["status"] == "ready" and version["version"] == "v2-모듈" and version["digest"]
    assert [c["name"] for c in version["label_space"]["classes"]] == ["car", "person"]
    assert {k: v["items"] for k, v in version["stats"]["splits"].items()} == {"train": 6, "val": 2}
    assert version["stats"]["boxes"] == made["labels"]
    fresh = boxes_of(hub, made["release"])
    assert fresh[names[clear]][:3] == ("background", "human:admin", []) and boxes_of(hub, release["id"]) == before
    assert [a["as"] for a in call(hub, "runs.get", id=run_id)["applied"]] == ["draft", "draft", "draft", "version"]

    # ---- off, then out: the labels, versions and runs stay; installed again, its runs are there
    hub.patch(f"/api/modules/{NAME}", json={"enabled": False}).raise_for_status()
    assert "꺼져 있습니다" in call(hub, "runs.list", ok=False, project=project)
    hub.delete(f"/api/modules/{NAME}").raise_for_status()
    assert hub.get("/api/modules").json() == []
    assert boxes_of(hub, draft) == after and boxes_of(hub, made["release"]) == fresh
    assert install(hub).json()["runs"] == 1
    kept = call(hub, "runs.get", id=run_id)
    assert kept["state"] == "done" and len(kept["applied"]) == 4
    assert call(hub, "runs.images", id=run_id, offset=0, limit=9, filter="all")["total"] == 8


def test_the_autolabel_screen_names_the_models_and_lists_the_runs_beside_the_others(hub, release):  # noqa: F811
    """What the screen shows of a labeler comes from what is known: looking starts nothing on a server."""
    project = release["project_id"]
    engines = lambda: hub.get("/api/autolabel/engines").json()  # noqa: E731
    jobs = lambda: [j for j in hub.get("/api/jobs?limit=50").json() if j["type"] == "module.run"]  # noqa: E731
    assert engines() == [] and hub.get("/api/autolabel/runs", params={"engines": True}).json() == []
    install(hub)
    (known,) = engines()
    assert (known["name"], known["title"], known["models"], known["current"]) == (NAME, "가짜 라벨러", [], False)
    assert known["servers"] == [] and known["asking"] == [] and jobs() == []
    assert known["environment"] == {"packages": 0, "torch": False}

    call(hub, "module.describe", server=hub.node_id)
    until(lambda: call(hub, "module.describe", server=hub.node_id), lambda d: d["state"] != "running")
    (known,) = engines()
    assert [(m["name"], m["kind"]) for m in known["models"]] == [("Boxes", "fixed"), ("Words", "text")]
    assert known["current"] and known["servers"] == [hub.node_id] and known["settings"][0]["key"] == "act"
    assert known["ready"] == {hub.node_id: ["boxes", "words"]}
    # a newer file: what the earlier one said is shown until a server is asked again
    install(hub, bundle({'"1.0.0"': '"1.1.0"'}))
    (known,) = engines()
    assert len(known["models"]) == 2 and not known["current"] and known["servers"] == [] and len(jobs()) == 1

    # ---- its run: in the project's list only when asked for, on the first screen, and by its address
    run_id = start(hub, release["id"], compare=KEEP)
    assert ended(hub, run_id)["state"] == "done"
    assert hub.get("/api/autolabel/runs", params={"project_id": project}).json() == []
    (row,) = hub.get("/api/autolabel/runs", params={"project_id": project, "engines": True}).json()
    assert (row["id"], row["kind"], row["status"], row["models"]) == (run_id, "engine", "succeeded", ["Boxes"])
    assert row["model_ids"] == ["boxes"]
    assert row["module"] == {"name": NAME, "title": "가짜 라벨러", "enabled": True} and row["labels"] == ["car", "person"]
    assert row["dataset"]["name"] == "street" and row["result"]["images"] == 8 and row["started_by"] == "admin"
    assert (row["node_name"], row["gpus"], row["compare"], row["applied"]) == ("train-node", 0, "add", 0)
    assert hub.get("/api/autolabel/runs", params={"project_id": "nope", "engines": True}).json() == []
    alone = hub.get(f"/api/autolabel/runs/{run_id}").json()
    assert alone.pop("stands")["in_draft"] is None and alone == row
    board = hub.get("/api/autolabel/board").json()
    (card,) = [c for c in board["projects"] if c["project"]["id"] == project]
    assert (card["runs"], card["succeeded"], card["images"]) == (1, 1, 8) and card["recent"] == [row]
    assert card["labels"] == row["result"]["labels"] and board["models"] == {"total": 0, "newest": []}

    # ---- switched off, then out: its models go, its run stays in the records
    hub.patch(f"/api/modules/{NAME}", json={"enabled": False}).raise_for_status()
    assert engines() == [] and not hub.get(f"/api/autolabel/runs/{run_id}").json()["module"]["enabled"]
    hub.delete(f"/api/modules/{NAME}").raise_for_status()
    left = hub.get(f"/api/autolabel/runs/{run_id}").json()
    assert left["module"] == {"name": NAME, "title": NAME, "enabled": False} and left["result"] == row["result"]


def test_a_name_the_dataset_lacks_and_labels_people_fixed(hub, release):  # noqa: F811
    install(hub)
    # ---- names the dataset does not have: said by name, and a version is the way
    run_id = start(hub, release["id"], labels=[{"name": "car"}, {"name": "truck"}, {"name": "bus"}])
    assert ended(hub, run_id)["state"] == "done"
    why = call(hub, "runs.apply", ok=False, id=run_id, **{"as": "draft"})
    assert "truck, bus" in why and "새 버전" in why
    assert call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "v2"})["images"] == 8

    # ---- a run over the work in progress of the new version, where a person fixed two images first
    (dataset,) = call(hub, "datasets.list", project=release["project_id"])
    assert dataset["version"] == "v2"
    items = hub.get(f"/api/releases/{dataset['release']}/items", params={"limit": 100}).json()["items"]
    one, two = items[0]["id"], items[1]["id"]
    for item in (one, two):
        path = f"/api/releases/{dataset['release']}/items/{item}/labels"
        saved = hub.put(path, json={"boxes": [[1, 0.4, 0.4, 0.2, 0.2]]})
        assert saved.status_code == 200, saved.text
    draft = saved.json()["release_id"]
    run_id = start(hub, draft, act="partly", labels=[{"name": "car"}, {"name": "bus"}])
    assert ended(hub, run_id)["state"] == "done"
    call(hub, "runs.decide", id=run_id, image=str(two), decision={"labels": [[1, 0.6, 0.6, 0.2, 0.2]], "hide": []})
    applied = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert applied["skipped"] == 1  # the one a person fixed and nobody decided on in the run
    found = boxes_of(hub, draft)
    by_id = {i["id"]: i["file_name"] for i in items}
    assert found[by_id[one]][2] == [["truck", 0.4, 0.4, 0.2, 0.2]]
    assert found[by_id[two]][2] == [["bus", 0.6, 0.6, 0.2, 0.2], ["truck", 0.4, 0.4, 0.2, 0.2]]  # truck: not looked at
    # only car was looked for everywhere this time; truck still counts, as it was before
    rest = next(v for k, v in found.items() if k not in (by_id[one], by_id[two]))
    assert rest[1] == f"model:{NAME} 1.0.0" or rest[3] == ["car", "truck", "bus"]


def test_what_was_not_looked_for_is_not_background(hub, release):  # noqa: F811
    install(hub)
    run_id = start(hub, release["id"], act="empty")
    assert ended(hub, run_id)["state"] == "done"
    whole = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "빈 것"})
    assert {v[0] for v in boxes_of(hub, whole["release"]).values()} == {"background"}
    # one image it could not read: there, as not labelled yet
    run_id = start(hub, release["id"], act="unread")
    assert ended(hub, run_id)["state"] == "done"
    made = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": "못 읽음"})
    assert made["images"] == 8 and made["skipped"] == 1
    states = [v[0] for v in boxes_of(hub, made["release"]).values()]
    assert states.count("unlabelled") == 1 and states.count("labelled") == 7


# ---- modules that misbehave ----------------------------------------------------------------------------


ENDS_BADLY = {
    "die": "가중치를 읽지 못했습니다: 파일이 없습니다",
    "silent": "결과(result)를 알리지 않고",
    "outside": "결과 파일(findings)이 없습니다",
    "bad-json": "JSON이 아닙니다",
}
WRONG_RESULTS = {
    "bad-number": "없는 라벨 번호가 있습니다: 99",
    "bad-place": "좌표가 0~1 밖입니다",
    "bad-image": "보낸 적 없는 이미지",
    "bad-finding": "findings가 없는 라벨을 가리킵니다: 7",
    "twice": "두 번 나옵니다",
}


@pytest.mark.parametrize("acts", [ENDS_BADLY, WRONG_RESULTS], ids=["ends-badly", "wrong-results"])
def test_only_the_run_fails(hub, release, acts):  # noqa: F811
    install(hub)
    before = boxes_of(hub, release["id"])
    for act, why in acts.items():
        failed = ended(hub, start(hub, release["id"], act=act))
        assert failed["state"] == "failed" and why in failed["error"], (act, failed["error"])
        assert "끝까지 돈" in call(hub, "runs.apply", ok=False, id=failed["id"], **{"as": "draft"})
    assert boxes_of(hub, release["id"]) == before
    assert ended(hub, start(hub, release["id"]))["state"] == "done"  # the next one is none the worse


def test_stopping_ends_the_module_and_what_it_started(hub, release, tmp_path):  # noqa: F811
    install(hub)
    pids = tmp_path / "pids"
    run_id = start(hub, release["id"], act="slow", pids=str(pids))
    going = until(lambda: call(hub, "runs.get", id=run_id), lambda r: r["progress"] and r["live"])
    assert going["state"] == "running" and going["progress"]["total"] == 3000 and going["progress"]["stage"] == "detect"
    assert going["live"]["boxes"] == [[0, 0.5, 0.5, 0.2, 0.2, 0.9]] and going["live"]["url"].startswith("/media/item/")
    assert [r["id"] for r in hub.get(f"/api/modules/{NAME}/active").json()] == [run_id]
    family = [int(p) for p in pids.read_text().split()]
    assert len(family) == 2 and all(psutil.pid_exists(p) for p in family)
    assert hub.delete(f"/api/modules/{NAME}").status_code == 409  # not while it runs
    call(hub, "runs.stop", id=run_id)
    stopped = ended(hub, run_id)
    assert stopped["state"] == "stopped" and stopped["error"] == ""
    until(lambda: [p for p in family if psutil.pid_exists(p)], lambda left: not left, timeout=15)
    assert not (hub.node_home / "runs" / stopped["job"]).exists()
    assert "이미 끝난" in call(hub, "runs.stop", ok=False, id=run_id)


def test_starting_is_checked_and_a_failed_describe_is_tried_again(hub, release, monkeypatch):  # noqa: F811
    install(hub)
    good = {"release": release["id"], "server": hub.node_id, "gpus": [], "models": ["boxes"], "labels": [{"name": "car"}]}
    for change, why in (
        ({"labels": []}, "하나 이상"),
        ({"labels": [{"name": "car"}, {"name": "car"}]}, "두 번"),
        ({"models": []}, "모델을 하나 이상"),
        ({"compare": {"mode": "erase"}}, "check(확인만)"),
        ({"compare": {"mode": "check", "map": {"car": ["truck"]}}}, "truck"),
        ({"gpus": [7]}, "GPU 7이(가) 없습니다"),
        ({"server": ""}, "서버를 고르세요"),
        ({"release": "gone"}, "버전을 찾을 수 없습니다"),
    ):
        assert why in call(hub, "runs.start", ok=False, **{**good, **change}), change
    hub.patch(f"/api/nodes/{hub.node_id}", json={"roles": ["compute", "storage"]}).raise_for_status()
    assert "오토라벨용 서버가 아닙니다" in call(hub, "runs.start", ok=False, **good) and call(hub, "servers.list") == []
    hub.patch(f"/api/nodes/{hub.node_id}", json={"roles": ["autolabel", "storage"]}).raise_for_status()

    monkeypatch.setattr(hub_modules, "RETRY_S", 0.0)
    install(hub, bundle({"module describe --config": "module nothing --config", '"1.0.0"': '"1.0.1"'})).raise_for_status()
    ask = lambda: call(hub, "module.describe", server=hub.node_id)  # noqa: E731
    failed = until(ask, lambda d: d["state"] != "running")
    assert failed["state"] == "failed" and "AssertionError" in failed["error"]
    assert ask()["state"] == "running"  # asked again: tried again
    install(hub).raise_for_status()  # another file: what the last one said does not count
    assert until(ask, lambda d: d["state"] == "ready")["description"]["models"]


def test_a_version_a_stopped_hub_left_half_made_goes_at_start(hub, release, settings):  # noqa: F811
    from badamoa.hub.catalog_models import Release
    from badamoa.hub.db import Database

    database = Database(settings.database_url)
    with database.session() as db:
        whole = db.get(Release, release["id"])
        for version, stats in (("half", {"module_run": "x"}), ("importing", {})):
            db.add(Release(dataset_id=whole.dataset_id, version=version, label_space_id=whole.label_space_id, stats=stats))
    with database.session() as db:
        assert hub_modules.drop_unfinished(db) == 1
    with database.session() as db:
        assert {r.version for r in db.query(Release)} == {"v1", "importing"}


def test_another_server_receives_the_images_first(two_nodes, tmp_path):  # noqa: F811
    client = two_nodes
    data, worker = client.data.config.node_id, client.train.config.node_id
    client.patch(f"/api/nodes/{data}", json={"roles": ["storage"]}).raise_for_status()
    project = client.post("/api/projects", json={"name": "옮겨서"}).json()
    folder = make_yolo(tmp_path / "ds")
    turned = folder / "images" / "train" / "train_0000.jpg"  # stored lying on its side, shown upright
    with Image.open(turned) as image:
        exif = image.getexif()
        exif[0x0112] = 6
        image.save(turned, exif=exif)
    body = {"node_id": data, "path": str(folder), "dataset": "street", "version": "v1"}
    job = _wait(client, client.post(f"/api/projects/{project['id']}/imports", json=body).json()["id"])
    install(client).raise_for_status()
    assert [s["id"] for s in call(client, "servers.list")] == [worker]
    client.node_id = worker
    run_id = start(client, job["result"]["release_id"], compare=KEEP, sizes=str(tmp_path / "sizes"))
    done = ended(client, run_id)
    assert done["state"] == "done", done["error"]
    assert done["summary"]["images"] == 8 and done["summary"]["unanswered"] == 0
    syncs = [j for j in client.get("/api/jobs?limit=20").json() if j["type"] == "data.sync"]
    assert len(syncs) == 1 and syncs[0]["status"] == "succeeded"
    sizes = (tmp_path / "sizes").read_text().split()
    assert sizes.count("240x320") == 1 and sizes.count("320x240") == 7
    labels = {k["id"]: k["label"] for kind in _storage(client, worker) if kind["kind"] == "templates" for k in kind["items"]}
    assert list(labels.values()) == ["모듈 가짜 라벨러 1.0.0"]


def _storage(client, node_id: str) -> list:
    return until(
        lambda: client.get(f"/api/nodes/{node_id}/storage").json()["kinds"],
        lambda kinds: any(k["kind"] == "templates" and k.get("items") for k in kinds),
    )


def test_a_dataset_that_moves_takes_its_runs_along(hub, release):  # noqa: F811
    """Its images are shared with another dataset, so the project it moves to gets copies of them."""
    install(hub)
    body = {"sources": [release["id"]], "version": "v1", "dataset": "남는 것"}
    hub.post("/api/releases", json=body).raise_for_status()
    run_id = start(hub, release["id"], compare=KEEP)
    assert ended(hub, run_id)["state"] == "done"
    first = call(hub, "runs.images", id=run_id, offset=0, limit=1, filter="all")["items"][0]["id"]
    call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    dataset = next(d["id"] for d in call(hub, "datasets.list", project=release["project_id"]) if d["name"] == "street")
    target = hub.post("/api/projects", json={"name": "새 집"}).json()["id"]
    moved = hub.post(f"/api/datasets/{dataset}/move", json={"project_id": target})
    assert moved.status_code == 200 and moved.json()["copied"] == 8, moved.text
    assert call(hub, "runs.list", project=release["project_id"]) == []
    assert [r["id"] for r in call(hub, "runs.list", project=target)] == [run_id]
    page = call(hub, "runs.images", id=run_id, offset=0, limit=9, filter="all")
    assert page["total"] == 8 and first not in {i["id"] for i in page["items"]}  # the copies
    # what the run put in is still known as its own: a change of mind goes in
    image = page["items"][0]["id"]
    call(hub, "runs.decide", id=run_id, image=image, decision={"labels": [], "hide": []})
    again = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    assert (again["images"], again["unchanged"], again["skipped"]) == (1, 7, 0)


HIDE = [[0.8, 0.8, 0.1, 0.1]]


def hidden_of(hub, release_id: str) -> dict[str, list]:  # noqa: F811
    """file name → its places to hide, with class names (None: of no class)."""
    out = {}
    for item in hub.get(f"/api/releases/{release_id}/items", params={"limit": 100}).json()["items"]:
        detail = hub.get(f"/api/releases/{release_id}/items/{item['id']}").json()
        revision = next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])
        names = {c["id"]: c["name"] for c in revision["classes"]}
        out[detail["file_name"]] = [[names.get(b[0]), *b[1:]] for b in revision["hidden"]]
        assert item.get("hidden", []) == revision["hidden"]
    return out


@pytest.mark.parametrize("how", ["draft", "version"])
@pytest.mark.parametrize("mode", ["check", "add"])
def test_what_nobody_decided_is_hidden(hub, release, how, mode):  # noqa: F811
    """Images 0…3 of the run: settled, an unsure person, a place to hide, both. ``check`` leaves every label as it
    was, so only what is hidden changes."""
    install(hub)
    run_id = start(hub, release["id"], act="open", compare={**KEEP, "mode": mode})
    assert ended(hub, run_id)["state"] == "done"
    rows = call(hub, "runs.images", id=run_id, limit=8)["items"]
    ids = [i["id"] for i in rows]
    before = boxes_of(hub, release["id"])
    painted = lambda: call(hub, "runs.get", id=run_id)["painted"]  # noqa: E731
    decide = lambda n, decision: call(hub, "runs.decide", id=run_id, image=ids[n], decision=decision)  # noqa: E731
    settle = lambda n, hide=(): decide(n, {"labels": rows[n]["row"]["labels"], "hide": list(hide)})  # noqa: E731
    times = iter(range(9))
    person, place = ["person", 0.1, 0.1, 0.1, 0.1], [None, *HIDE[0]]

    def hidden() -> list[list]:
        """Put it in: the places to hide, image by image. Every class still counts as looked for."""
        expected = painted()
        done = call(hub, "runs.apply", id=run_id, **{"as": how, "name": f"m{next(times)}"})
        assert (done["painted"], done["partial"], done["skipped"]) == (expected, 0, 0)
        found = boxes_of(hub, done["release"])
        every = {"car", "person", "dog"} if how == "draft" else {"car", "person"}
        assert all(set(v[3]) == every for v in found.values())
        places = hidden_of(hub, done["release"])
        out = [places[i["name"]] for i in rows]
        stats = hub.get(f"/api/releases/{done['release']}").json()["stats"]
        assert (stats.get("hidden") or {}).get("items", 0) == sum(1 for p in out if p) == expected
        return out

    assert painted() == 3
    assert hidden() == [[], [person], [place], [person, place], [], [], [], []]
    if (how, mode) == ("draft", "check"):  # no label changed: they are still the import's, not the module's
        (draft,) = (d["release"] for d in call(hub, "datasets.list", project=release["project_id"]))
        assert {k: v[:3] for k, v in boxes_of(hub, draft).items()} == {k: v[:3] for k, v in before.items()}

    # ---- a person decides: only what they left to hide is
    settle(1)
    assert painted() == 2
    settle(2, HIDE)
    settle(3, HIDE)
    assert painted() == 2
    assert hidden() == [[], [], [place], [place], [], [], [], []]
    settle(2)
    settle(3)
    assert painted() == 0
    assert hidden() == [[]] * 8

    # ---- and takes it back
    for n in (1, 2, 3):
        decide(n, None)
    assert painted() == 3
    assert hidden() == [[], [person], [place], [person, place], [], [], [], []]


def test_unsure_boxes_a_person_chose_to_leave_are_not_kept(hub, release):  # noqa: F811
    """``paint_unsure`` false in the result, or in an image's line: its unsure boxes are only shown. ``hide`` always
    counts."""
    install(hub)
    for act, expected in (("open-leave", [0, 0, 1, 1]), ("open-leave-one", [0, 1, 1, 1])):
        run_id = start(hub, release["id"], act=act, compare=KEEP)
        assert ended(hub, run_id)["state"] == "done"
        assert call(hub, "runs.get", id=run_id)["painted"] == sum(expected)
        rows = call(hub, "runs.images", id=run_id)["items"]
        assert [len(r["row"]["unsure"]) for r in rows[:4]] == [0, 1, 0, 1]  # still there to look at
        done = call(hub, "runs.apply", id=run_id, **{"as": "version", "name": act})
        places = hidden_of(hub, done["release"])
        assert [len(places[r["name"]]) for r in rows[:4]] == expected and done["painted"] == sum(expected)


def test_places_hidden_before_a_run_stay_unless_it_looked_for_them(hub, release):  # noqa: F811
    install(hub)
    items = sorted(i["id"] for i in hub.get(f"/api/releases/{release['id']}/items").json()["items"])
    path = f"/api/releases/{release['id']}/items/{items[4]}"
    detail = hub.get(path).json()
    boxes = next(r for r in detail["revisions"] if r["id"] == detail["revision_id"])["boxes"]
    old = [[-1, 0.5, 0.5, 0.1, 0.1], [2, 0.2, 0.2, 0.1, 0.1], [0, 0.3, 0.3, 0.1, 0.1]]  # no class, dog, person
    draft = hub.put(f"{path}/labels", json={"boxes": boxes, "hidden": old}).json()["release_id"]
    hub.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}).raise_for_status()
    run_id = start(hub, draft, act="open", compare=KEEP)
    assert ended(hub, run_id)["state"] == "done"
    rows = call(hub, "runs.images", id=run_id)["items"]
    call(hub, "runs.decide", id=run_id, image=str(items[4]), decision={"labels": rows[4]["row"]["labels"], "hide": HIDE})
    for how, dog in (("draft", "dog"), ("version", None)):  # the version has no dog: the place stays, of no class
        done = call(hub, "runs.apply", id=run_id, **{"as": how, "name": "v3"})
        found = hidden_of(hub, done["release"])[rows[4]["name"]]
        assert found == [[None, 0.5, 0.5, 0.1, 0.1], [dog, 0.2, 0.2, 0.1, 0.1], [None, *HIDE[0]]]


def test_an_old_class_read_as_another_stays_looked_for(hub, release):  # noqa: F811
    """dog → person: the dogs are persons now, so no image has a dog nobody labelled."""
    install(hub)
    compare = {"mode": "add", "map": {"car": ["car"], "person": ["person"], "dog": ["person"]}}
    run_id = start(hub, release["id"], act="open", compare=compare)
    assert ended(hub, run_id)["state"] == "done"
    done = call(hub, "runs.apply", id=run_id, **{"as": "draft"})
    found = boxes_of(hub, done["release"])
    assert not any(b[0] == "dog" for v in found.values() for b in v[2])
    assert all(sorted(v[3]) == ["car", "dog", "person"] for v in found.values())


@pytest.mark.parametrize("how", ["draft", "version"])
def test_labels_keep_where_they_came_from(hub, release, how):  # noqa: F811
    """What the module added or changed is its own, what a person decided is theirs, and what the run left alone
    comes from where it came from, whatever number its class has now."""
    install(hub)
    items = hub.get(f"/api/releases/{release['id']}/items", params={"limit": 100}).json()["items"]
    ids = sorted(i["id"] for i in items)
    names = {i["id"]: i["file_name"] for i in items}
    # a person fixed two of the images before the run; the others are the import's
    draft = release["id"]
    for item in (ids[3], ids[5]):
        path = f"/api/releases/{draft}/items/{item}/labels"
        draft = hub.put(path, json={"boxes": [[2, 0.3, 0.3, 0.2, 0.2], [1, 0.6, 0.6, 0.2, 0.2]]}).json()["release_id"]
    before = boxes_of(hub, draft)
    imported = before[names[ids[0]]][1]
    assert imported.startswith("import:") and before[names[ids[5]]][1] == "human:admin"
    model = f"model:{NAME} 1.0.0"
    times = iter(range(9))

    def sources(run_id: str) -> list[str]:
        done = call(hub, "runs.apply", id=run_id, **{"as": how, "name": f"m{next(times)}"})
        found = boxes_of(hub, done["release"])
        return [found[names[i]][1] for i in ids]

    # ---- check: no label is the module's, though the classes are numbered (and one is named) otherwise
    renamed = {"car": ["car"], "person": ["person"], "dog": ["person"]}
    first = [imported] * 3 + ["human:admin", imported, "human:admin"] + [imported] * 2
    run_id = start(hub, draft, act="some", compare={"mode": "check", "map": renamed})
    assert ended(hub, run_id)["state"] == "done"
    assert call(hub, "runs.images", id=run_id)["items"][3]["row"]["labels"][0][3] != 0.2  # but it moved that one
    first[3] = "human:admin" if how == "draft" else model  # the work in progress keeps the person's label itself
    assert sources(run_id) == first

    # ---- decided by a person without a change: theirs; taken back: the import's again
    rows = call(hub, "runs.images", id=run_id)["items"]
    call(hub, "runs.decide", id=run_id, image=str(ids[0]), decision={"labels": rows[0]["row"]["labels"], "hide": []})
    assert sources(run_id) == ["human:admin", *first[1:]]
    call(hub, "runs.decide", id=run_id, image=str(ids[0]), decision=None)
    assert sources(run_id) == first


@pytest.mark.parametrize("how", ["draft", "version"])
def test_only_images_the_module_added_to_are_its_own(hub, release, how):  # noqa: F811
    install(hub)
    before = boxes_of(hub, release["id"])
    run_id = start(hub, release["id"], act="some", compare=KEEP)
    assert ended(hub, run_id)["state"] == "done"
    rows = call(hub, "runs.images", id=run_id)["items"]
    done = call(hub, "runs.apply", id=run_id, **{"as": how, "name": "v2"})
    found = boxes_of(hub, done["release"])
    moved = bool(rows[3]["row"]["labels"])
    for n, image in enumerate(rows):
        theirs = n == 1 or (n == 3 and moved)
        assert found[image["name"]][1] == (f"model:{NAME} 1.0.0" if theirs else before[image["name"]][1]), n


@pytest.mark.parametrize("how", ["draft", "version"])
def test_finding_nothing_where_nobody_looked_is_the_modules_word(hub, release, tmp_path, how):  # noqa: F811
    """Images nobody labelled: background now because the module says so; one it could not read is as it was."""
    root = make_yolo(tmp_path / "raw", seed=7)
    shutil.rmtree(root / "labels")
    (root / "data.yaml").unlink()
    body = {"node_id": hub.node_id, "path": str(root), "dataset": "raw", "version": "v1", "classes": ["car", "person"]}
    job = _wait(hub, hub.post(f"/api/projects/{release['project_id']}/imports", json=body).json()["id"])
    raw = job["result"]["release_id"]
    install(hub)
    run_id = start(hub, raw, act="unread-empty", compare=KEEP)
    assert ended(hub, run_id)["state"] == "done"
    done = call(hub, "runs.apply", id=run_id, **{"as": how, "name": "v2"})
    found = boxes_of(hub, done["release"])
    first, *rest = (found[i["name"]][:2] for i in call(hub, "runs.images", id=run_id)["items"])
    assert first == ("unlabelled", next(iter(boxes_of(hub, raw).values()))[1])
    assert set(rest) == {("background", f"model:{NAME} 1.0.0")}
