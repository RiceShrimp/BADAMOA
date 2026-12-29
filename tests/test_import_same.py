"""A new version of a dataset whose files the project holds already: the node asks which are unchanged (the same
path in the folder, size and modification time as when an earlier import read them) and does not read those again;
"모든 파일 다시 읽기" (full_read) reads every file all the same."""

from __future__ import annotations

INFO = {"hostname": "data-pc", "os": "linux", "cpu_count": 4, "memory_mb": 8192, "gpus": []}
T = 1_700_000_000_000_000_000  # a modification time, ns


def _node(client, admin):
    token = client.post("/api/nodes/join-tokens", json={}, headers=admin).json()["token"]
    reg = client.post("/api/agent/register", json={"join_token": token, "agent_version": "0.95.0", "info": INFO}).json()
    node = {"Authorization": f"Bearer {reg['node_token']}"}
    client.post("/api/agent/heartbeat", json={"agent_version": "0.95.0", "metrics": {}}, headers=node)
    return reg["node_id"], node


def _item(n, mtime_ns=0):
    return {
        "sha256": f"{n:064x}",
        "file_name": f"{n}.jpg",
        "rel_path": f"images/train/{n}.jpg",
        "width": 64,
        "height": 48,
        "bytes": 100 + n,
        "split": "train",
        "state": "labelled",
        "boxes": [[0, 0.5, 0.5, 0.2, 0.2]],
        "mtime_ns": mtime_ns,
    }


def _start(client, admin, node, project_id, node_id, version, **extra):
    body = {"node_id": node_id, "path": "/data/street", "dataset": "street", "version": version, **extra}
    assert client.post(f"/api/projects/{project_id}/imports", json=body, headers=admin).status_code == 200
    job = client.post("/api/agent/claim", json={"wait_seconds": 0}, headers=node).json()["job"]
    return job["id"], f"/api/agent/jobs/{job['id']}/import"


def _end(client, node, job_id, base):
    assert client.post(base + "/finish", json={}, headers=node).status_code == 200
    client.post(f"/api/agent/jobs/{job_id}/complete", json={"status": "succeeded", "result": {}}, headers=node)


def _same(client, node, base, files):
    resp = client.post(base + "/same", json={"files": files}, headers=node)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_unchanged_files_are_found_by_path_size_and_time(client, admin):
    node_id, node = _node(client, admin)
    project = client.post("/api/projects", json={"name": "같은 파일"}, headers=admin).json()

    # ---- the first version: nothing to know yet, every file is read (two with their time, one from an older node)
    job, base = _start(client, admin, node, project["id"], node_id, "v1")
    assert _same(client, node, base, []) == {"found": {}, "may_know": False}
    client.post(base + "/begin", json={"classes": ["car"], "total": 3, "format": "yolo"}, headers=node)
    items = [_item(1, T + 1), _item(2, T + 2), _item(3)]
    assert client.post(base + "/items", json={"items": items}, headers=node).status_code == 200
    _end(client, node, job, base)

    # ---- the next: only the file with the same path, size and time is known unchanged
    job, base = _start(client, admin, node, project["id"], node_id, "v2")
    asked = [
        ["images/train/1.jpg", 101, T + 1],  # unchanged
        ["images/train/2.jpg", 102, T + 99],  # touched since
        ["images/train/3.jpg", 103, T + 3],  # registered without its time
        ["images/train/9.jpg", 109, T + 9],  # new
        ["images/val/1.jpg", 101, T + 1],  # the same file somewhere else in the folder
    ]
    assert _same(client, node, base, asked) == {"found": {"images/train/1.jpg": [f"{1:064x}", 64, 48]}, "may_know": True}
    client.post(base + "/begin", json={"classes": ["car"], "total": 3, "format": "yolo"}, headers=node)
    # the unchanged one sent as the Hub has it (no thumbnail), the one without a time read again: it learns it
    sent = [{**_item(1, T + 1), "thumb_b64": None}, _item(3, T + 3)]
    assert client.post(base + "/items", json={"items": sent}, headers=node).status_code == 200
    _end(client, node, job, base)
    releases = client.get(f"/api/projects/{project['id']}/datasets", headers=admin).json()[0]["releases"]
    counts = {r["version"]: client.get(f"/api/releases/{r['id']}", headers=admin).json()["stats"]["items"] for r in releases}
    assert counts == {"v1": 3, "v2": 2}

    job, base = _start(client, admin, node, project["id"], node_id, "v3")
    assert set(_same(client, node, base, asked)["found"]) == {"images/train/1.jpg", "images/train/3.jpg"}
    client.post(f"/api/agent/jobs/{job}/complete", json={"status": "failed", "result": {}}, headers=node)

    # ---- "모든 파일 다시 읽기": the node is told it may know none
    job, base = _start(client, admin, node, project["id"], node_id, "v4", full_read=True)
    assert _same(client, node, base, asked) == {"found": {}, "may_know": False}


def test_only_the_importing_node_may_ask(client, admin):
    node_id, node = _node(client, admin)
    _, other = _node(client, admin)
    project = client.post("/api/projects", json={"name": "남의 작업"}, headers=admin).json()
    _, base = _start(client, admin, node, project["id"], node_id, "v1")
    assert client.post(base + "/same", json={"files": []}, headers=other).status_code == 404


def test_images_to_label_keep_their_labels_in_the_next_version(client, admin):
    """A folder of images with no labels of its own, imported once more with one image more: what was labelled on the
    screen meanwhile (and the split dealt out) goes on; a folder that says something about an image is believed."""
    node_id, node = _node(client, admin)
    project = client.post("/api/projects", json={"name": "이어받기"}, headers=admin).json()

    def bare(n):
        return {**_item(n, T + n), "split": "", "state": "unlabelled", "boxes": []}

    def version(name, items, **extra):
        job, base = _start(client, admin, node, project["id"], node_id, name, **extra)
        begin = {"classes": extra.pop("told", []), "total": len(items), "format": "yolo"}
        assert client.post(base + "/begin", json=begin, headers=node).status_code == 200
        assert client.post(base + "/items", json={"items": items}, headers=node).status_code == 200
        _end(client, node, job, base)
        releases = client.get(f"/api/projects/{project['id']}/datasets", headers=admin).json()[0]["releases"]
        return next(r["id"] for r in releases if r["version"] == name)

    def items_of(release_id):
        listed = client.get(f"/api/releases/{release_id}/items", headers=admin).json()["items"]
        return {i["file_name"]: i for i in listed}

    v1 = version("v1", [bare(1), bare(2)], classes=["car"])
    first = items_of(v1)["1.jpg"]["id"]
    detail = client.get(f"/api/releases/{v1}/items/{first}", headers=admin).json()
    fix = {"boxes": [[0, 0.5, 0.5, 0.4, 0.4]], "base_revision_id": detail["revision_id"]}
    draft = client.put(f"/api/releases/{v1}/items/{first}/labels", json=fix, headers=admin).json()["release_id"]
    v2 = client.post(f"/api/releases/{draft}/confirm", json={"version": "v2"}, headers=admin).json()["release_id"]
    dealt = {"sources": [v2], "version": "v3", "split": {"val": 1}}
    client.post("/api/releases", json=dealt, headers=admin)

    v4 = items_of(version("v4", [bare(1), bare(2), bare(3)]))
    assert {n: (i["state"], i["split"], i["box_count"]) for n, i in v4.items()} == {
        "1.jpg": ("labelled", "val", 1), "2.jpg": ("unlabelled", "val", 0), "3.jpg": ("unlabelled", "", 0),
    }  # fmt: skip
    # a label file since: the folder's word counts
    now = {**bare(1), "state": "labelled", "split": "train", "boxes": [[0, 0.1, 0.1, 0.1, 0.1]]}
    v5 = items_of(version("v5", [now]))
    assert (v5["1.jpg"]["split"], v5["1.jpg"]["boxes"]) == ("train", [[0, 0.1, 0.1, 0.1, 0.1]])
