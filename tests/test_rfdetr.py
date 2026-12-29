"""A real RF-DETR through the Hub: opt-in (``BADAMOA_TEST_RFDETR=1``), because the first run installs PyTorch and RF-DETR
(CPU builds, about 1 GB into uv's cache) and downloads the pretrained weights (350 MB). Later runs take about a minute.

The data ships with BADAMOA (``badamoa/samples/coco8``: 4 images to train on, 4 to validate).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import httpx
import pytest
from conftest import ADMIN

import badamoa
from badamoa.node import agent as node_agent

COCO8 = Path(badamoa.__file__).parent / "samples" / "coco8"


@pytest.mark.skipif(not os.environ.get("BADAMOA_TEST_RFDETR"), reason="set BADAMOA_TEST_RFDETR=1 to train a real RF-DETR")
def test_train_evaluate_and_export_rfdetr(live_hub, tmp_path, monkeypatch):
    monkeypatch.setattr(node_agent, "HEARTBEAT_INTERVAL_S", 1.0)
    monkeypatch.setenv("BADAMOA_TORCH_BACKEND", "cpu")
    token = httpx.post(f"{live_hub}/api/setup", json=ADMIN).json()["token"]
    with httpx.Client(base_url=live_hub, headers={"Authorization": f"Bearer {token}"}, timeout=60) as hub:
        join = hub.post("/api/nodes/join-tokens", json={}).json()
        home = tmp_path / "node"
        home.mkdir()
        runner = node_agent.NodeAgent(node_agent.join(live_hub, join["token"], home, name="train-node"), home)
        threading.Thread(target=runner.run_forever, daemon=True).start()

        def wait(job_id: str, timeout: float = 900) -> dict:
            deadline = time.monotonic() + timeout
            job = hub.get(f"/api/jobs/{job_id}").json()
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(0.5)
                job = hub.get(f"/api/jobs/{job_id}").json()
            logs = "\n".join(line["text"] for line in hub.get(f"/api/jobs/{job_id}/logs?limit=5000").json())
            assert job["status"] == "succeeded", logs[-3000:]
            return job

        try:
            project = hub.post("/api/projects", json={"name": "COCO"}).json()
            body = {"node_id": runner.config.node_id, "path": str(COCO8), "dataset": "coco8", "version": "v1"}
            imported = wait(hub.post(f"/api/projects/{project['id']}/imports", json=body).json()["id"], 180)

            params = {"model": "rfdetr-nano", "epochs": 1, "batch": 2, "accumulate": 1, "workers": 0, "multi_scale": False}
            body = {"release_id": imported["result"]["release_id"], "template": "rfdetr", "params": params, "gpus": 0}
            run = hub.post("/api/runs", json=body).json()
            wait(run["job_id"])
            done = hub.get(f"/api/runs/{run['id']}").json()
            assert done["history"]["steps"] == [1] and done["info"]["rfdetr"].startswith("1.13")
            assert {"map50_95", "map50", "precision", "recall", "train_loss", "lr"} <= set(done["history"]["series"])
            model = hub.get(f"/api/models/{done['model']['id']}").json()
            assert (model["arch"], model["imgsz"], len(model["classes"])) == ("rfdetr-nano", 384, 80)  # its own size
            assert 0 <= model["metrics"]["map50_95"] <= 1 and model["class_metrics"]

            asked = [("eval", {"release_id": body["release_id"], "split": "train"}), ("export", {"format": "onnx"})]
            for what, options in asked:
                op = hub.post(f"/api/models/{model['id']}/{what}", json={**options, "gpus": 0})
                assert op.status_code == 200, op.text
                wait(op.json()["job_id"])
            done = {o["kind"]: o for o in hub.get(f"/api/models/{model['id']}/ops").json()}
            assert done["eval"]["result"]["metrics"]["map50"] > 0 and done["eval"]["predicted"] == 4
            assert [f["name"] for f in done["export"]["files"]] == ["model.onnx"]
        finally:
            runner.stop()
