"""An evaluation of its own: detail, running it again, and models compared on the same data."""

from __future__ import annotations

import httpx
from test_training import _logs, _train, _wait, hub, release  # noqa: F401  (the fixtures)

from badamoa.hub import modelops
from badamoa.hub.catalog_models import (
    Dataset,
    Item,
    ItemPrediction,
    LabelRevision,
    LabelSpace,
    Project,
    Release,
    ReleaseItem,
)
from badamoa.hub.db import Database
from badamoa.hub.models import User
from badamoa.hub.train_models import ModelJob, ModelVersion


def _eval(hub, model_id, release_id, **body):  # noqa: F811
    op = hub.post(f"/api/models/{model_id}/eval", json={"release_id": release_id, "gpus": 0, **body}).json()
    assert _wait(hub, op["job_id"])["status"] == "succeeded", _logs(hub, op["job_id"])
    return op


def test_an_evaluation_shows_reruns_and_compares(hub, release):  # noqa: F811
    first, _ = _train(hub, release, {"epochs": 1})
    second, _ = _train(hub, release, {"epochs": 1})
    a = hub.get(f"/api/runs/{first['id']}").json()["model"]
    b = hub.get(f"/api/runs/{second['id']}").json()["model"]
    op = _eval(hub, a["id"], release["id"], split="val")

    # ---- its own screen: where, how long, the numbers per class, the log
    detail = hub.get(f"/api/model-ops/{op['id']}").json()
    assert detail["status"] == "succeeded" and detail["model"]["id"] == a["id"] and detail["splits"] == ["val"]
    assert detail["node_name"] == "train-node" and detail["started_at"] and detail["finished_at"]
    assert detail["result"]["metrics"]["map50_95"] == 0.4 and detail["class_metrics"][0]["map50_95"] == 0.4
    assert detail["log_count"] > 0

    # ---- again, with the same settings, on the server it ran on
    again = hub.post(f"/api/model-ops/{op['id']}/rerun", json={}).json()
    assert again["id"] != op["id"] and again["params"]["split"] == "val"
    assert _wait(hub, again["job_id"])["status"] == "succeeded", _logs(hub, again["job_id"])
    assert hub.get(f"/api/jobs/{again['job_id']}").json()["gpus_requested"] == 0  # as the first one: no GPU
    assert hub.get(f"/api/jobs/{again['job_id']}").json()["node_id"] == hub.node_id

    # ---- several splits in one evaluation, and another model: the board of the same data
    both = _eval(hub, b["id"], release["id"], splits=["train", "val"])
    board = hub.get(f"/api/releases/{release['id']}/evaluations").json()
    assert board["splits"] == ["val", "train"] and board["release"]["version"] == "v1"
    val = [r for r in board["rows"] if r["split"] == "val"]
    assert [(r["model"]["id"], r["latest"]) for r in val] == [(b["id"], True), (a["id"], True), (a["id"], False)]
    assert val[0]["op_id"] == both["id"] and val[0]["class_metrics"]  # per class: of each of its splits
    train = hub.get(f"/api/releases/{release['id']}/evaluations", params={"split": "train"}).json()["rows"]
    assert [(r["model"]["id"], len(r["class_metrics"]) > 0) for r in train] == [(b["id"], True)]

    # ---- a running one cannot be run again; the rest can
    queued = hub.post(f"/api/models/{a['id']}/eval", json={"release_id": release["id"], "split": "val", "gpus": 0}).json()
    if hub.get(f"/api/jobs/{queued['job_id']}").json()["status"] in ("queued", "running"):
        assert hub.post(f"/api/model-ops/{queued['id']}/rerun", json={}).status_code == 409
    _wait(hub, queued["job_id"])


def test_an_evaluation_an_older_node_ran_shows_every_splits_images(hub, release, settings):  # noqa: F811
    """It kept the last split's table only, and the first one's classes: the others are made from the predictions."""
    run, _ = _train(hub, release, {"epochs": 1})
    model = hub.get(f"/api/runs/{run['id']}").json()["model"]
    op = _eval(hub, model["id"], release["id"], splits=["val", "train"])
    base = str(hub.base_url).rstrip("/")

    def tables():
        shown = hub.get(f"/api/model-ops/{op['id']}").json()
        return {t["split"]: httpx.get(base + t["url"]).json() for t in shown["tables"]}

    now = tables()
    with Database(settings.database_url).session() as db:
        row = db.get(ModelJob, op["id"])
        row.files = [{k: v for k, v in f.items() if k != "split"} for f in row.files if f.get("split") != "val"]
        row.result = {k: v for k, v in row.result.items() if k != "split_classes"}
        db.commit()
    then = tables()
    assert then["train"] == now["train"]  # as recorded
    assert then["val"]["columns"] == now["val"]["columns"]
    assert sorted(r[0] for r in then["val"]["rows"]) == sorted(r[0] for r in now["val"]["rows"])
    for _, truth, predicted, found, missed, extra in then["val"]["rows"]:
        assert truth == found + missed and predicted == found + extra == 1
    board = hub.get(f"/api/releases/{release['id']}/evaluations").json()["rows"]
    assert {r["split"]: bool(r["class_metrics"]) for r in board} == {"val": True, "train": False}
    link = next(t for t in hub.get(f"/api/model-ops/{op['id']}").json()["tables"] if t["split"] == "val")["url"]
    assert httpx.get(base + link.replace("-images-val", "-images-test")).status_code == 403


def test_a_classifications_images_are_told_by_the_names_of_their_classes(client, admin, settings):
    """Made from the predictions kept, for a split whose table an older node did not keep."""
    with client.app.state.hub.db.session() as db:
        user = db.query(User).first()
        project = Project(name="p", created_by=user.id)
        db.add(project)
        db.flush()
        space = LabelSpace(project_id=project.id, name="s", classes=[{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}])
        dataset = Dataset(project_id=project.id, name="pets", task="classify")
        db.add_all([space, dataset])
        db.flush()
        made = Release(dataset_id=dataset.id, version="v1", label_space_id=space.id, created_by=user.id, status="ready")
        model = ModelVersion(project_id=project.id, name="m", version=1, trainer="torchvision", task="classify", blob="b")
        db.add_all([made, model])
        db.flush()
        op = ModelJob(model_id=model.id, kind="eval", release_id=made.id, params={"splits": ["val", "train"]})
        db.add(op)
        db.flush()
        for n, (split, truth, guess, score) in enumerate(
            [("val", 0, 0, 0.9), ("val", 1, 0, 0.6), ("val", 0, 1, 0.8), ("train", 1, 1, 0.7), ("", 1, 0, 0.5)]
        ):
            item = Item(project_id=project.id, sha256=f"{n:064d}", file_name=f"{n}.jpg", width=8, height=8, bytes=1)
            db.add(item)
            db.flush()
            label = LabelRevision(
                item_id=item.id, rev=1, label_space_id=space.id, state="labelled", box_count=1, boxes=[[truth]],
                digest=str(n),
            )  # fmt: skip
            db.add(label)
            db.flush()
            db.add(ReleaseItem(release_id=made.id, item_id=item.id, split=split, revision_id=label.id, state="labelled"))
            db.add(ItemPrediction(op_id=op.id, item_id=item.id, labels=[[guess]], scores=[score]))
        db.commit()
        val, train = (modelops.per_image(db, op.id, split) for split in ("val", "train"))
    assert val["columns"] == ["image", "truth", "predicted", "confidence", "correct"]
    # the wrong ones first, the surest of them first
    assert val["rows"] == [["2.jpg", "cat", "dog", 0.8, 0], ["1.jpg", "dog", "cat", 0.6, 0], ["0.jpg", "cat", "cat", 0.9, 1]]
    assert [r[0] for r in train["rows"]] == ["4.jpg", "3.jpg"]  # images of no split are trained on
