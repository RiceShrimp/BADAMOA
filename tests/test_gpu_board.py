"""The node screens: every GPU on one board, GPUs kept for people, and who held each GPU over time."""

from __future__ import annotations

import re
from datetime import timedelta

from test_resources import _beat, _claim, _gpu, _join

from badamoa.hub import resources
from badamoa.hub.db import Database, utcnow
from badamoa.hub.models import GpuSpan, Node


def _person(index, used_mb, user, program, util=90):
    gpu = _gpu(index, used_mb, util=util, users=[user])
    gpu["processes"] = [{"pid": 100 + index, "user": user, "name": program, "memory_mb": used_mb}]
    return gpu


def test_board_shows_who_holds_each_gpu_and_why_jobs_wait(client, admin):
    node_id, node = _join(client, admin)
    _beat(client, node, [_person(0, 18000, "kgu", "python"), _gpu(1, 300)])
    job = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()
    assert _claim(client, node)["gpu_indices"] == [1]
    waiting = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()

    board = client.get("/api/gpu-board", headers=admin).json()
    (server,) = board["nodes"]
    assert server["id"] == node_id and server["status"] == "online" and server["gpu_name"] == "RTX 4090"
    person, ours = server["gpus"]
    assert person["state"] == "busy" and person["occupant"] == {
        "kind": "person",
        "who": "kgu",
        "programs": "python",
        "light": False,
    }
    assert ours["state"] == "job" and ours["occupant"]["job_id"] == job["id"]
    assert ours["occupant"]["label"] == "GPU 점검" and ours["occupant"]["href"] == "#/jobs"
    assert board["counts"] == {
        "free": 0, "job": 1, "busy": 1, "reserved": 0, "resting": 0, "offline": 0, "waiting": 1,
    }  # fmt: skip
    assert board["waiting"][0]["job_id"] == waiting["id"] and "kgu" in board["waiting"][0]["reason"]


def test_gpus_kept_for_people_are_never_given_to_jobs(client, admin):
    node_id, node = _join(client, admin)
    _beat(client, node, [_gpu(0, 200), _gpu(1, 200)])
    kept = client.patch(f"/api/nodes/{node_id}", json={"reserved_gpus": [1, 7]}, headers=admin)
    assert kept.status_code == 200 and kept.json()["reserved_gpus"] == [1]  # an index the server lacks is dropped

    states = client.get(f"/api/nodes/{node_id}", headers=admin).json()["gpu_states"]
    assert [(s["state"], s["reserved"]) for s in states] == [("free", False), ("reserved", True)]
    first = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()
    second = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()
    assert _claim(client, node)["gpu_indices"] == [0] and _claim(client, node) is None
    reason = client.get(f"/api/jobs/{second['id']}", headers=admin).json()["wait_reason"]
    assert "사람 전용 1개" in reason
    assert client.get("/api/gpu-board", headers=admin).json()["counts"]["reserved"] == 1

    # someone uses the kept GPU: it shows as theirs; released, it is kept again
    _beat(client, node, [_gpu(0, 200), _person(1, 20000, "lee", "jupyter")], running=[first["id"]])
    gpu = client.get("/api/gpu-board", headers=admin).json()["nodes"][0]["gpus"][1]
    assert gpu["state"] == "busy" and gpu["reserved"] and gpu["occupant"]["who"] == "lee"
    assert client.patch(f"/api/nodes/{node_id}", json={"reserved_gpus": []}, headers=admin).json()["reserved_gpus"] == []


def test_a_server_switched_off_for_new_jobs_still_shows_what_runs_there(client, admin, settings):
    node_id, node = _join(client, admin)
    _beat(client, node, [_gpu(0, 300), _gpu(1, 300)])
    job = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()
    assert _claim(client, node)["gpu_indices"] == [0]
    patched = client.patch(f"/api/nodes/{node_id}", json={"enabled": False}, headers=admin).json()
    assert patched["status"] == "disabled" and patched["connected"]  # it answers: resting is not away
    _beat(client, node, [_gpu(0, 9000), _gpu(1, 300)], running=[job["id"]])

    board = client.get("/api/gpu-board", headers=admin).json()
    (server,) = board["nodes"]
    assert server["connected"] and not server["enabled"] and server["running"] == 1
    ours, idle = server["gpus"]
    assert ours["state"] == "job" and ours["occupant"]["job_id"] == job["id"] and ours["memory_used_mb"] == 9000
    assert idle["state"] == "resting"  # nothing is sent to it, so it is no free GPU
    counts = board["counts"]
    assert (counts["job"], counts["resting"], counts["free"], counts["offline"]) == (1, 1, 0, 0)
    metrics = client.get("/metrics", headers=admin).text
    assert re.search(r'^badamoa_node_up\{node="[^"]+"\} 1$', metrics, re.M) and 'state="resting"} 1' in metrics

    # once it really is out of touch, that is what is said
    database = Database(settings.database_url)
    with database.session() as db:
        db.get(Node, node_id).last_seen_at = utcnow() - timedelta(hours=1)
        db.commit()
    board = client.get("/api/gpu-board", headers=admin).json()
    assert not board["nodes"][0]["connected"] and board["counts"]["offline"] == 2


def test_timeline_has_jobs_and_people_on_each_gpu(client, admin, settings):
    node_id, node = _join(client, admin)
    _beat(client, node, [_person(0, 9000, "kgu", "python"), _gpu(1, 300)])
    _beat(client, node, [_person(0, 12000, "kgu", "train.py"), _gpu(1, 300)])  # the same person: one span
    job = client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin).json()
    assert _claim(client, node)["gpu_indices"] == [1]

    database = Database(settings.database_url)
    with database.session() as db:
        spans = db.query(GpuSpan).all()
        assert [(s.gpu_index, s.who, s.programs, s.memory_mb) for s in spans] == [(0, "kgu", "python, train.py", 12000)]
        # a span from long ago stretches to now no more; a later use by someone else is a new span
        spans[0].ended_at = spans[0].started_at = utcnow() - timedelta(hours=2)
    _beat(client, node, [_person(0, 5000, "lee", "jupyter"), _gpu(1, 300)], running=[job["id"]])

    line = client.get(f"/api/nodes/{node_id}/timeline", params={"range": "24h"}, headers=admin).json()
    assert line["range"] == "24h" and len(line["gpus"]) == 2 and len(line["timestamps"]) >= 1
    first, second = line["gpus"]
    assert [(s["kind"], s.get("who")) for s in first["spans"]] == [("person", "kgu"), ("person", "lee")]
    assert [(s["kind"], s["job_id"], s["label"]) for s in second["spans"]] == [("job", job["id"], "GPU 점검")]
    assert first["util"] and first["util"][-1] is not None
    assert client.get(f"/api/nodes/{node_id}/timeline", params={"range": "1y"}, headers=admin).status_code == 400

    # kept as long as the coarsest history
    with database.session() as db:
        db.query(GpuSpan).update({GpuSpan.ended_at: utcnow() - timedelta(days=40)})
    with database.session() as db:
        resources.prune(db)
        assert db.query(GpuSpan).count() == 0
    database.engine.dispose()


def test_zoomed_history_picks_a_resolution_that_covers_the_window(client, admin):
    node_id, node = _join(client, admin)
    _beat(client, node, [_gpu(0, 12000, util=40), _gpu(1, 0)])
    now = utcnow()

    def zoom(hours_ago, hours_to=0):
        start, end = now - timedelta(hours=hours_ago), now - timedelta(hours=hours_to)
        params = {"from": start.isoformat() + "Z", "to": (end + timedelta(minutes=1)).isoformat() + "Z"}
        return client.get(f"/api/nodes/{node_id}/metrics", params=params, headers=admin)

    near = zoom(2).json()
    assert (near["range"], near["resolution"]) == ("custom", "1m") and near["series"]["gpu0_util"]["avg"][-1] == 40.0
    assert zoom(3 * 24).json()["resolution"] == "10m"  # minute buckets are kept a day: older windows read 10-minute ones
    assert zoom(20 * 24).json()["resolution"] == "1h"
    assert zoom(1, 2).status_code == 400  # the end before the start


def test_prometheus_metrics(client, admin):
    node_id, node = _join(client, admin)
    _beat(client, node, [_person(0, 18000, "kgu", "python"), _gpu(1, 300)])
    client.patch(f"/api/nodes/{node_id}", json={"reserved_gpus": [1]}, headers=admin)
    client.post("/api/jobs", json={"type": "system.gpu"}, headers=admin)  # waits: one busy, one kept for people

    assert client.get("/metrics").status_code == 401  # a scraper signs in with an API token
    text = client.get("/metrics", headers=admin).text
    name = client.get(f"/api/nodes/{node_id}", headers=admin).json()["name"]
    assert "# TYPE badamoa_gpu_utilization_percent gauge" in text
    assert f'badamoa_node_up{{node="{name}"}} 1' in text
    assert f'badamoa_gpu_state{{node="{name}",gpu="0",state="busy"}} 1' in text
    assert f'badamoa_gpu_state{{node="{name}",gpu="1",state="reserved"}} 1' in text
    assert f'badamoa_gpu_memory_used_bytes{{node="{name}",gpu="0",name="RTX 4090"}} {18000 * 1024 * 1024:g}' in text
    assert 'badamoa_jobs{status="queued"} 1' in text


def test_board_shows_processor_memory_and_disks(client, admin):
    """Beside the GPUs: how busy the processor is, memory in use, and what is left on each disk."""
    _, node = _join(client, admin)
    disks = [
        {"mount": "/data", "total_gb": 3725.0, "used_gb": 3500.0, "free_gb": 225.0, "pct": 94.0},
        {"mount": "/", "total_gb": 931.5, "used_gb": 500.0, "free_gb": 431.5, "pct": 53.7},
        {"mount": "/boot/efi", "total_gb": 0.5, "used_gb": 0.1, "free_gb": 0.4, "pct": 20.0},
    ]
    metrics = {"cpu_pct": 37.5, "memory_used_mb": 8192, "memory_total_mb": 32768, "gpus": [_gpu(0, 200)], "disks": disks}
    body = {"agent_version": "0.3.0", "metrics": metrics, "running_job_ids": []}
    assert client.post("/api/agent/heartbeat", json=body, headers=node).status_code == 200
    (server,) = client.get("/api/gpu-board", headers=admin).json()["nodes"]
    assert server["cpu"]["pct"] == 37.5
    assert server["memory"] == {"used_gb": 8.0, "total_gb": 32.0}
    assert [d["mount"] for d in server["disks"]] == ["/", "/data"]  # the EFI partition is too small to show
    assert server["disks"][1] == {"mount": "/data", "total_gb": 3725.0, "free_gb": 225.0, "pct": 94.0}
