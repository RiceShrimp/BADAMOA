"""비율 유지 (``keep_ratio``): pictures go in at a width and height of one's own with their proportions kept, the rest
filled with the mean colour, instead of stretched to a square. In wide or tall pictures small objects keep their shape
and more of their pixels. RF-DETR trains that way itself; it only measures and predicts on squares, so that is done here.
Detection only."""

from __future__ import annotations

import contextlib
import copy
import io
import math
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TOP = 100  # boxes kept of a picture (COCO's maxDets)
PART = 2000  # pictures measured at a time: COCO's evaluation keeps every box as a Python object


def picture(path: Path):
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        return np.array(ImageOps.exif_transpose(opened).convert("RGB"))


class Detector:
    """A trained model at ``shape`` (height, width): one forward, the best ``TOP`` boxes of each picture."""

    def __init__(self, model, shape: tuple[int, int], device: str, batch: int = 8) -> None:
        self.net = model.model.model.eval().to(device)
        self.net.export()
        self.shape, self.device, self.batch = shape, device, batch

    def fit(self, frame, out) -> tuple[float, int, int]:
        """The picture into ``out``, in its upper left corner; how much it was scaled, and its width and height."""
        import torch
        import torch.nn.functional as F

        x = torch.from_numpy(frame).to(self.device)[None].permute(0, 3, 1, 2).float().div_(255)
        h, w = x.shape[-2:]
        scale = min(self.shape[0] / h, self.shape[1] / w)
        nh, nw = min(self.shape[0], round(h * scale)), min(self.shape[1], round(w * scale))
        if (nh, nw) != (h, w):
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in (MEAN, STD))
        out.zero_()  # the mean colour, once normalized
        out[:, :nh, :nw] = ((x.clamp_(0, 1) - mean) / std)[0]
        return scale, w, h

    def boxes(self, frames: list[Any]) -> list[tuple[Any, Any, Any]]:
        """For each picture: (boxes x1 y1 x2 y2 in its pixels, scores, classes), the best score first."""
        import torch

        with torch.inference_mode():
            x = torch.empty(len(frames), 3, *self.shape, device=self.device)
            sizes = torch.tensor([self.fit(f, x[i]) for i, f in enumerate(frames)], device=self.device).float()
            found, logits = self.net(x)[:2]
            prob = logits.float().sigmoid()[..., :-1]  # the last output is never a class
            kinds = prob.shape[-1]
            scores, at = torch.topk(prob.flatten(1), min(TOP, prob.shape[1] * kinds), dim=1, largest=True, sorted=True)
            query = (at // kinds).unsqueeze(-1).expand(-1, -1, 4)
            cx, cy, w, h = torch.gather(found.float(), 1, query).unbind(-1)
            xyxy = torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)
            fx, fy = self.shape[1] / sizes[:, 0], self.shape[0] / sizes[:, 0]
            limit = torch.stack((sizes[:, 1], sizes[:, 2]) * 2, dim=-1)
            xyxy = torch.minimum((xyxy * torch.stack((fx, fy, fx, fy), dim=-1)[:, None]).clamp_min(0), limit[:, None])
            boxes, sure = (v.cpu().numpy().astype(np.float64) for v in (xyxy, scores))
            return list(zip(boxes, sure, (at % kinds).cpu().numpy(), strict=True))

    def each(self, paths: list[Path]) -> Iterator[tuple[Path, Any, Any, Any, Any]]:
        """(path, picture, boxes, scores, classes) of every file, read ahead on a few threads."""
        with ThreadPoolExecutor(4) as pool:
            parts = [paths[i : i + self.batch] for i in range(0, len(paths), self.batch)]

            def read(part: list[Path]):
                return pool.submit(lambda: [picture(p) for p in part])

            ahead = [read(part) for part in parts[:2]]
            for n, part in enumerate(parts):
                frames = ahead[n].result()
                ahead[n] = None  # type: ignore[call-overload]  # the pictures go once they are used
                if n + 2 < len(parts):
                    ahead.append(read(parts[n + 2]))
                for path, frame, said in zip(part, frames, self.boxes(frames), strict=True):
                    yield path, frame, *said

    def rows(self, paths: list[Path], conf: float) -> Iterator[tuple[Path, Any, list[dict[str, Any]]]]:
        """Each picture with its predictions as the other steps take them: class, score, the box as fractions."""
        from PIL import Image

        for path, frame, boxes, scores, classes in self.each(paths):
            h, w = frame.shape[:2]
            out = []
            for (x1, y1, x2, y2), score, index in zip(boxes.tolist(), scores.tolist(), classes.tolist(), strict=True):
                if score >= conf and x2 > x1 and y2 > y1:
                    box = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
                    out.append({"class": int(index), "score": float(score), "box": box, "rest": []})
            yield path, Image.fromarray(frame), out


# ---- the measures of a split ---------------------------------------------------------------------------


def entries_of(detector: Detector, paths: list[Path], labels: Path, truth_of) -> list[dict[str, Any]]:
    """Every picture with its labels and what was found, in its pixels."""
    out = []
    for path, frame, boxes, scores, classes in detector.each(paths):
        h, w = frame.shape[:2]
        truth = [
            (int(c), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            for c, cx, cy, bw, bh in truth_of(labels / f"{path.stem}.txt", "detect")
        ]
        out.append({"w": w, "h": h, "truth": truth, "boxes": boxes, "scores": scores, "classes": classes})
        if len(out) % 1000 == 0:
            print(f"{len(out):,}/{len(paths):,}장", flush=True)
    return out


def _evaluated(entries: list[dict[str, Any]], shape: tuple[int, int], kinds: int):
    """COCO's matching on some of the pictures. Small, medium and large are sizes at the model's input."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, labels, found = [], [], []
    for i, e in enumerate(entries):
        s2 = min(shape[0] / e["h"], shape[1] / e["w"]) ** 2

        def size(b, s2=s2) -> dict[str, Any]:
            return {"bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1]) * s2}

        images.append({"id": i, "width": e["w"], "height": e["h"]})
        for kind, box in e["truth"]:
            labels.append({"id": len(labels) + 1, "image_id": i, "category_id": kind + 1, "iscrowd": 0, **size(box)})
        for box, score, kind in zip(e["boxes"], e["scores"], e["classes"], strict=True):
            found.append({"image_id": i, "category_id": int(kind) + 1, "score": float(score), **size(box)})
    with contextlib.redirect_stdout(io.StringIO()):
        truth, said = COCO(), COCO()
        names = [{"id": k + 1, "name": str(k)} for k in range(kinds)]
        truth.dataset = {"images": images, "annotations": labels, "categories": names}
        truth.createIndex()
        if found:
            areas = [d["area"] for d in found]
            said = truth.loadRes(found)
            for d, area in zip(said.dataset["annotations"], areas, strict=True):  # loadRes measures them anew
                d["area"] = area
        else:  # loadRes takes no empty list
            said.dataset = {**truth.dataset, "annotations": []}
        said.createIndex()
        run = COCOeval(truth, said, "bbox")
        run.evaluate()
    kept = ("dtMatches", "dtIgnore", "gtIgnore")  # what accumulate() asks of a picture; whether, not which
    run.evalImgs = [
        e and {**{k: np.asarray(e[k]) != 0 for k in kept}, "dtScores": np.asarray(e["dtScores"])} for e in run.evalImgs
    ]
    run.cocoGt = run.cocoDt = None
    run.ious, run._gts, run._dts = {}, {}, {}
    return run


def _together(parts: list[Any]):
    """The parts as one evaluation: the same numbers as of all the pictures at once."""
    run = parts[0]
    groups = len(run.params.catIds) * len(run.params.areaRng)
    of = [[p.evalImgs[g * len(p.params.imgIds) : (g + 1) * len(p.params.imgIds)] for g in range(groups)] for p in parts]
    run.evalImgs = [e for g in range(groups) for part in of for e in part[g]]
    run.params.imgIds = list(range(sum(len(p.params.imgIds) for p in parts)))
    run._paramsEval = copy.deepcopy(run.params)
    with contextlib.redirect_stdout(io.StringIO()):
        run.accumulate()
        run.summarize()
    return run


def _best_f1(run) -> dict[str, float]:
    """Precision and recall over every class where their F1 is best, at half an overlap."""
    images, areas = len(run.params.imgIds), len(run.params.areaRng)
    scores, hits, truths = [], [], 0
    for k in range(len(run.params.catIds)):
        for e in run.evalImgs[k * areas * images : k * areas * images + images]:  # of any size
            if e:
                counted = ~e["dtIgnore"][0]
                scores.append(e["dtScores"][counted])
                hits.append(e["dtMatches"][0][counted])
                truths += int((~e["gtIgnore"]).sum())
    if not truths or not scores or not sum(len(s) for s in scores):
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    order = np.argsort(-np.concatenate(scores), kind="stable")
    hit = np.cumsum(np.concatenate(hits)[order])
    precision, recall = hit / np.arange(1, len(hit) + 1), hit / truths
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    at = int(np.argmax(f1))
    return {"precision": float(precision[at]), "recall": float(recall[at]), "f1": float(f1[at])}


def measure(
    entries: list[dict[str, Any]], shape: tuple[int, int], names: list[str]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """The metrics of a split, and each class's AP."""
    some = [entries[at : at + PART] for at in range(0, len(entries), PART)]
    if not some or not any(len(e["scores"]) for e in entries):
        return dict.fromkeys(("map50_95", "map50", "map75", "mar", "precision", "recall", "f1"), 0.0), []
    if len(some) > 1:  # milliseconds a picture: a quarter of an hour for a hundred thousand on one core
        with ProcessPoolExecutor(min(4, len(some)), mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_evaluated, some, [shape] * len(some), [len(names)] * len(some)))
    else:
        parts = [_evaluated(some[0], shape, len(names))]
    run = _together(parts)
    said = [max(0.0, float(v)) for v in run.stats]
    out = {"map50_95": said[0], "map50": said[1], "map75": said[2], "mar": said[8], **_best_f1(run)}
    for name, value in zip(("ap_small", "ap_medium", "ap_large"), run.stats[3:6], strict=True):
        if value >= 0:  # (-1: no object of that size)
            out[name] = float(value)
    classes = []
    for k, name in enumerate(names):
        p = run.eval["precision"][:, :, k, 0, -1]
        if (p > -1).any():
            classes.append({"id": k, "name": name, "map50_95": float(p[p > -1].mean())})
    return {k: round(v, 5) for k, v in out.items() if math.isfinite(v)}, classes
