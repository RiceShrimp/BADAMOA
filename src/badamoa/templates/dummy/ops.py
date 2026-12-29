"""Evaluate, export and test for the ``dummy`` template: the same paths a real template takes, without torch."""

from __future__ import annotations

import json
import shutil

import badamoa_sdk as bm

run = bm.init()
action = run.cfg["action"]
assert run.weights is not None and run.weights.is_file(), "the node hands over the model's weights"
if action == "eval":
    images = len([p for p in (run.data_dir / "images" / run.split).iterdir() if p.is_file()])
    print(f"평가: {run.split} split {images}장 · 학습 때 설정 {run.train_params}")
    # A model trained to a higher ceiling measures higher (0.6, the default: 0.4 · 0.6), so gates can be tried
    ceiling = float(run.train_params.get("ceiling", 0.6))
    score, score50 = round(ceiling * 2 / 3, 4), round(min(0.99, ceiling), 4)
    per_class = [{"id": i, "name": name, "map50_95": score, "map50": score50} for i, name in enumerate(run.classes)]
    # per-image results by name, and (as templates may) the worst as a picture with boxes: the Hub keeps no pictures
    # of an evaluation
    pictures = sorted(p for p in (run.data_dir / "images" / run.split).iterdir() if p.is_file())
    registered = json.loads((run.data_dir / "files.json").read_text(encoding="utf-8"))
    columns = ["image", "truth", "predicted", "found", "missed", "extra"]
    bm.log_table("per_image", columns, [[registered.get(p.stem, p.name).split("/")[-1], 1, 1, 1, 0, 0] for p in pictures])
    bm.log_table("failures", columns, [[bm.overlay(pictures[0], boxes=[[0, 0.9, 0.5, 0.5, 0.2, 0.2]]), 1, 1, 0, 1, 1]])
    bm.log_predictions(
        [
            {
                "image": p.stem,
                "labels": [[0, 0.5, 0.5, 0.2, 0.2]],
                "scores": [0.9],
                "found": 0 if n == 0 else 1,
                "missed": 2 if n == 0 else 0,
                "extra": 1 if n == 0 else 0,
            }
            for n, p in enumerate(pictures)
        ]
    )
    bm.finish({"map50_95": score, "map50": score50, "images": images}, classes=per_class)
elif action == "autolabel":
    # one image in three each: a sure box, an unsure one, nothing (so the confidences can be tried)
    predicted = []
    for n, image in enumerate(sorted(run.source.iterdir())):
        labels, scores = ([[0, 0.5, 0.5, 0.2, 0.2]], [[0.95], [0.5]][n % 3]) if n % 3 < 2 else ([], [])
        predicted.append({"image": image.stem, "labels": labels, "scores": scores})
    print(f"오토라벨: {len(predicted)}장")
    bm.log_predictions(predicted)
    bm.finish(images=len(predicted), labels=sum(len(p["labels"]) for p in predicted))
elif action == "serve":  # the model stays loaded: a sure box and an unsure one on every image

    def look(image):
        if image.stat().st_size == 13:  # a test's way to see one request fail
            raise ValueError("읽을 수 없는 이미지입니다")
        return {"labels": [[0, 0.5, 0.5, 0.2, 0.2], [0, 0.3, 0.3, 0.1, 0.1]], "scores": [0.9, 0.06]}

    bm.serve(lambda images, conf: [look(p) for p in images])
elif action == "export":
    exported = run.out / f"model.{run.config.get('format', 'onnx')}"
    exported.write_bytes(b"exported:" + run.weights.read_bytes())
    bm.log_artifact(exported)
    bm.finish(file=exported.name)
else:
    predictions = []
    for image in sorted(run.source.iterdir()):
        shutil.copy(image, run.out / image.name)  # a real template draws its boxes on this copy
        bm.log_artifact(run.out / image.name)
        predictions.append({"image": image.name, "boxes": [[0, float(run.config.get("conf", 0.25)), 0.5, 0.5, 0.2, 0.2]]})
    bm.finish(predictions=predictions)
