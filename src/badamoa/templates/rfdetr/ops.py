"""Evaluate, export, test, serve and 오토라벨 with a trained RF-DETR model: the ``eval`` / ``export`` / ``predict`` /
``serve`` entry points (오토라벨 is predict with ``action = "autolabel"``)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import badamoa_sdk as bm
from common import (
    IMAGE_SUFFIXES,
    MATCH_CONF,
    MAX_OUTLINE,
    device_of,
    eval_batch_of,
    match,
    measure,
    open_model,
    shape_kept,
    start,
    task_of,
    truth_of,
)

COLUMNS = ["image", "truth", "predicted", "found", "missed", "extra"]
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#000075", "#f032e6"]
BATCH = 8
SEEN = 0.5  # a keypoint found with at least this confidence is labelled as seen (2), else as not there (0 0 0)


def outline_of(mask, width: int, height: int) -> list[float]:
    """A predicted mask's outline as the dataset stores it (x, y fractions): its largest region's border, without the
    pixel steps, so that people fixing it move a few points."""
    import cv2

    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    border = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
    if len(border) < 3:
        return []
    border = border[:: max(1, -(-len(border) // MAX_OUTLINE))]
    return [float(v) for x, y in border.tolist() for v in (x / width, y / height)]


def rows_of(result, size: tuple[int, int], task: str, classes: int) -> list[dict[str, Any]]:
    """RF-DETR's result for one image: class, score, the box as fractions, and the rest of the dataset's label (the
    outline, or the keypoints with their visibility). Its "nothing" class is left out."""
    import numpy as np

    width, height = size
    if task == "pose":
        corners, scores = result.data.get("xyxy"), result.detection_confidence
    else:
        corners, scores = result.xyxy, result.confidence
    if corners is None or not len(corners):
        return []
    rows = []
    for n, ((x0, y0, x1, y1), score, index) in enumerate(zip(corners, scores, result.class_id, strict=True)):
        if not 0 <= int(index) < classes:
            continue
        x0, x1 = (min(max(float(v), 0.0), width) for v in (x0, x1))
        y0, y1 = (min(max(float(v), 0.0), height) for v in (y0, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        box = [(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height]
        row: dict[str, Any] = {"class": int(index), "score": float(score), "box": box, "rest": []}
        if task == "segment" and result.mask is not None:
            around = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # a mask too small to have an outline: its box
            drawn = outline_of(np.asarray(result.mask[n]).reshape(height, width), width, height)
            row["rest"] = drawn or [v for x, y in around for v in (x / width, y / height)]
        elif task == "pose":
            for (x, y), sure in zip(result.xy[n].tolist(), result.keypoint_confidence[n].tolist(), strict=True):
                seen = sure >= SEEN and 0 <= x <= width and 0 <= y <= height
                row["rest"] += [x / width, y / height, 2.0] if seen else [0.0, 0.0, 0.0]
        rows.append(row)
    return rows


def predict_each(model, paths: list[Path], task: str, conf: float, classes: int) -> Iterator[tuple[Path, Any, list]]:
    """Each image, opened, with its predictions; a few at a time. ``model``: a model, or what looks at pictures with
    their proportions kept (``ratio.Detector``)."""
    from PIL import Image, ImageOps

    if hasattr(model, "rows"):
        yield from model.rows(paths, conf)
        return
    for at in range(0, len(paths), BATCH):
        some, pictures = paths[at : at + BATCH], []
        for path in some:
            with Image.open(path) as opened:
                pictures.append(ImageOps.exif_transpose(opened).convert("RGB"))
        results = model.predict(pictures, threshold=conf, include_source_image=False)
        for path, picture, result in zip(some, pictures, results, strict=True):
            yield path, picture, rows_of(result, picture.size, task, classes)


def as_labels(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Predictions in the dataset's label form: [class, cx, cy, w, h, then the outline or keypoints]."""
    labels = [[r["class"], *(round(v, 5) for v in [*r["box"], *r["rest"]])] for r in rows]
    return {"labels": labels, "scores": [round(r["score"], 4) for r in rows]}


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []


def per_image(run, model, task: str) -> None:
    """Every image of the evaluated split: true, predicted, found, missed and extra boxes, and the predictions
    themselves: 검수 and the dataset screen draw them."""
    paths = images_in(run.data_dir / "images" / run.split)
    try:  # the exported images are named by their hash: show the names they were registered under
        registered = json.loads((run.data_dir / "files.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        registered = {}
    print(f"이미지별 결과: {len(paths):,}장을 확신도 {MATCH_CONF} 이상으로 예측합니다", flush=True)
    table, predicted = [], []
    for path, _, rows in predict_each(model, paths, task, MATCH_CONF, len(run.classes)):
        truth = truth_of(run.data_dir / "labels" / run.split / f"{path.stem}.txt", task)
        found, missed, extra = match(rows, truth)
        predicted.append({"image": path.stem, **as_labels(rows), "found": found, "missed": missed, "extra": extra})
        table.append([Path(registered.get(path.stem, path.name)).name, len(truth), len(rows), found, missed, extra])
    table.sort(key=lambda r: (-(r[4] + r[5]), r[0]))
    bm.log_table("per_image", COLUMNS, table)
    bm.log_predictions(predicted)
    print(f"틀린 것이 있는 이미지 {sum(1 for r in table if r[4] + r[5]):,}장 / {len(table):,}장", flush=True)


def export(run, model, shape: tuple[int, int] | None) -> None:
    if run.config.get("format", "onnx") != "onnx":
        raise SystemExit("RF-DETR은 ONNX로만 내보낼 수 있습니다. 형식을 ONNX로 고르세요.")
    more: dict[str, Any] = {"shape": shape, "dynamic_batch": True} if shape else {}
    made = Path(model.export(output_dir=str(run.out / "export"), format="onnx", verbose=False, **more))
    exported = made.replace(run.out / "model.onnx")
    size = model.model_config.resolution
    print(f"내보낸 파일: {exported.name} ({exported.stat().st_size / 1024**2:.1f} MB)")
    taken = "RGB를 0~1로 나눈 뒤 ImageNet 평균 · 표준편차로 정규화"
    if shape:
        placed = "비율을 지켜 줄이거나 키워 왼쪽 위에 놓고, 남는 오른쪽과 아래는 평균색(정규화 뒤 0)"
        print(f"입력: 배치×3×{shape[0]}×{shape[1]}, {taken}. {placed}")
    else:
        print(f"입력: 1×3×{size}×{size}, {taken} (비율은 유지하지 않음)")
    bm.log_artifact(exported)
    bm.finish(file=exported.name, bytes=exported.stat().st_size)


def draw(picture, rows: list[dict[str, Any]], names: list[str]):
    """The predictions on the image: boxes with class and score, outlines, keypoints."""
    from PIL import ImageDraw

    width, height = picture.size
    pen = ImageDraw.Draw(picture)
    for row in rows:
        color, (cx, cy, w, h), rest = COLORS[row["class"] % len(COLORS)], row["box"], row["rest"]
        x0, y0 = (cx - w / 2) * width, (cy - h / 2) * height
        pen.rectangle((x0, y0, (cx + w / 2) * width, (cy + h / 2) * height), outline=color, width=3)
        title = names[row["class"]] if names[row["class"]].isascii() else f"#{row['class']}"
        pen.text((x0 + 4, max(0, y0 - 12)), f"{title} {row['score']:.2f}", fill=color)
        if len(rest) >= 6 and "points" not in row:
            pen.line([(x * width, y * height) for x, y in zip(rest[::2], rest[1::2], strict=True)], fill=color, width=2)
        for x, y, seen in row.get("points", []):
            if seen:
                pen.ellipse((x * width - 3, y * height - 3, x * width + 3, y * height + 3), fill=color, outline="white")
    return picture


def predict(run, model, task: str) -> None:
    conf, predictions = float(run.config.get("conf", 0.25)), []
    for path, picture, rows in predict_each(model, images_in(run.source), task, conf, len(run.classes)):
        for row in rows if task == "pose" else []:
            row["points"] = list(zip(row["rest"][::3], row["rest"][1::3], row["rest"][2::3], strict=True))
        draw(picture, rows, run.classes).save(run.out / path.name)
        bm.log_artifact(run.out / path.name)
        boxes = [[r["class"], round(r["score"], 4), *(round(v, 5) for v in r["box"])] for r in rows]
        predictions.append({"image": path.name, "boxes": boxes})
        print(f"{path.name}: {len(boxes)}개 검출", flush=True)
    bm.finish(predictions=predictions)


def autolabel(run, model, task: str) -> None:
    """A labeling set's images (the node named each file by its hash): every image's predictions in the dataset's
    label form. No pictures: there may be thousands."""
    paths, conf = images_in(run.source), float(run.config.get("conf", 0.25))
    print(f"오토라벨: {len(paths):,}장을 확신도 {conf} 이상으로 예측합니다", flush=True)
    predicted = []
    for path, _, rows in predict_each(model, paths, task, conf, len(run.classes)):
        predicted.append({"image": path.stem, **as_labels(rows)})
        if len(predicted) % 200 == 0 or len(predicted) == len(paths):
            print(f"{len(predicted):,}/{len(paths):,}장", flush=True)
    bm.log_predictions(predicted)
    labels = sum(len(p["labels"]) for p in predicted)
    print(f"라벨 {labels:,}개를 그렸습니다 (예측이 없는 이미지 {sum(1 for p in predicted if not p['labels']):,}장)")
    bm.finish(images=len(predicted), labels=labels)


def main() -> None:
    run = start()
    task, action = task_of(run.cfg), run.cfg["action"]
    model = open_model(run.weights, "cpu" if action == "export" else device_of(run))
    shape = shape_kept(run.weights, run.train_params) if task == "detect" else None
    if shape and action != "export":
        import ratio

        model = ratio.Detector(model, shape, device_of(run), eval_batch_of(run.train_params, shape))
    if action == "eval":
        if shape:
            paths, labels = images_in(run.data_dir / "images" / run.split), run.data_dir / "labels" / run.split
            metrics, classes = ratio.measure(ratio.entries_of(model, paths, labels, truth_of), shape, run.classes)
        else:
            metrics, classes = measure(run, model, task, run.split, eval_batch_of(run.train_params, shape), 0)
        try:
            per_image(run, model, task)
        except Exception as e:  # the metrics stand without it
            print(f"이미지별 결과를 남기지 못했습니다: {e}", flush=True)
        bm.finish(metrics, classes=classes)
    elif action == "export":
        export(run, model, shape)
    elif action == "autolabel":
        autolabel(run, model, task)
    elif action == "serve":  # the model stays loaded and answers images as they come (추론)
        classes = len(run.classes)
        bm.serve(lambda images, conf: [as_labels(rows) for *_, rows in predict_each(model, images, task, conf, classes)])
    else:
        predict(run, model, task)


if __name__ == "__main__":  # required: dataloader workers re-import this file on Windows
    main()
