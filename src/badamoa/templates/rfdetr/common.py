"""What training and the later steps share: which model a run means, how it is opened, its measured numbers, and the
labels of an image. RF-DETR reads the YOLO layout BADAMOA writes (data.yaml, ``images/<split>``, ``labels/<split>``)."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import badamoa_sdk as bm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# The model names of the form, and rfdetr's class for each.
MODELS = {
    "detect": {
        "rfdetr-nano": "RFDETRNano",
        "rfdetr-small": "RFDETRSmall",
        "rfdetr-medium": "RFDETRMedium",
        "rfdetr-large": "RFDETRLarge",
    },
    "segment": {
        "rfdetr-seg-nano": "RFDETRSegNano",
        "rfdetr-seg-small": "RFDETRSegSmall",
        "rfdetr-seg-medium": "RFDETRSegMedium",
        "rfdetr-seg-large": "RFDETRSegLarge",
        "rfdetr-seg-xlarge": "RFDETRSegXLarge",
        "rfdetr-seg-2xlarge": "RFDETRSeg2XLarge",
    },
    "pose": {"rfdetr-keypoint-preview": "RFDETRKeypointPreview"},
}
# RF-DETR's names (after ``val/`` or ``test/``) and the platform's.
NAMES = {
    "mAP_50_95": "map50_95",
    "mAP_50": "map50",
    "mAP_75": "map75",
    "mAR": "mar",
    "F1": "f1",
    "precision": "precision",
    "recall": "recall",
    "segm_mAP_50_95": "mask_map50_95",
    "segm_mAP_50": "mask_map50",
    "keypoint_map_50_95": "pose_map50_95",
    "keypoint_map_50": "pose_map50",
    "keypoint_mAR": "pose_mar",
}
PRIMARY = {"detect": "map50_95", "segment": "mask_map50_95", "pose": "pose_map50_95"}
LONGEST = 1333  # as long as RF-DETR lets a picture get while training with its proportions kept
NEVER = 0  # the row of the pretrained class head that stands for no class: no picture was ever taught as it
MATCH_CONF = 0.25  # predictions an evaluation compares with the labels, image by image
MAX_OUTLINE = 200  # points kept of one predicted outline


def start(**info: Any):
    """The run, with RF-DETR's downloaded weights kept between runs (it reads the place when it is imported)."""
    run = bm.init(**info)
    os.environ["RF_HOME"] = str((run.cache / "rfdetr").resolve())
    return run


def task_of(cfg: dict[str, Any]) -> str:
    """The dataset's task as the config says it, else what the model's name says."""
    task = str(cfg.get("task") or "").lower()
    if task in MODELS:
        return task
    name = str((cfg.get("train_params") or cfg.get("params") or {}).get("model") or "")
    return next((task for task, known in MODELS.items() if name in known), "detect")


def device_of(run) -> str:
    """RF-DETR's name of the device. One GPU: training on several starts this code once per GPU, which is not
    supported yet, so the others assigned to the run stay idle (and the log says so)."""
    if run.device == "cpu":
        return "cpu"
    if "," in run.device:
        print("RF-DETR은 지금 GPU 1개로 학습합니다. 배정된 나머지 GPU는 쓰지 않습니다.", flush=True)
    return "cuda:0"


@functools.cache
def ready_to_match(device: str) -> None:
    """Which predictions belong to which labels is worked out on the GPU by code that Triton builds on this server when
    it is first used: that takes a C compiler and Python's headers (``python3-dev``), and without them training stops in
    its first step. The library has a way without Triton, with the same result, but only takes it where Triton is not
    installed: so try Triton first, and where it cannot build, say that it is not there."""
    if device == "cpu" or sys.platform != "linux":
        return
    tried = [sys.executable, "-c", "from triton.runtime.driver import driver; driver.active"]
    try:
        if subprocess.run(tried, capture_output=True, timeout=300).returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    sys.modules["torch_linear_assignment._triton"] = None  # type: ignore[assignment]  # importing it now fails
    print(
        "이 서버에는 GPU용 코드를 만들 도구(C 컴파일러, 파이썬 개발용 파일)가 없어 예측과 라벨의 짝을 CPU로 맞춥니다. "
        "결과는 같고 조금 느릴 수 있습니다. Ubuntu에서는 gcc와 python3-dev를 설치하면 GPU로 합니다.",
        flush=True,
    )


def points_of(run) -> list[int]:
    """How many keypoints each class has: every class the dataset's number (``kpt_shape`` in data.yaml)."""
    import yaml

    shape = yaml.safe_load((run.data_dir / "data.yaml").read_text(encoding="utf-8")).get("kpt_shape") or []
    if len(shape) != 2:
        raise SystemExit("data.yaml에 kpt_shape가 없습니다. 키포인트(Kpt) 데이터셋으로 학습하세요.")
    return [int(shape[0])] * len(run.classes)


def coco_rows(names: list[str], said: str) -> list[int | None]:
    """For each class the COCO class it starts as: the one of the same name, or as the form says (``man=person``)."""
    from rfdetr.assets.coco_classes import COCO_CLASSES

    known = {name.lower(): index for index, name in COCO_CLASSES.items()}
    pairs = {}
    for part in filter(None, (p.strip() for p in (said or "").split(","))):
        ours, _, theirs = (v.strip() for v in part.partition("="))
        if ours.lower() not in {n.lower() for n in names}:
            raise SystemExit(f"분류층 시작: 이 데이터셋에 없는 클래스입니다: {ours}. 있는 클래스: {', '.join(names)}")
        if theirs.lower() not in known:
            given = theirs or "(비어 있음)"
            raise SystemExit(f"분류층 시작: COCO에 없는 클래스입니다: {given}. 예: man=person, sofa=couch")
        pairs[ours.lower()] = known[theirs.lower()]
    return [pairs.get(n.lower(), known.get(n.lower())) for n in names]


def pretrained_with(run, kind, rows: list[int | None]) -> Path:
    """The COCO weights with the class head made of the rows our classes start as, kept between runs. (rfdetr's own way
    takes the first rows, whatever they stand for.)"""
    import rfdetr
    import torch

    order = [NEVER if row is None else row for row in rows] + [NEVER]
    source_name = Path(kind._model_config_class().pretrain_weights)
    which = hashlib.sha256(repr(order).encode()).hexdigest()[:12]  # (of 80 classes the rows make no file name)
    out = run.cache / f"rfdetr-head-{source_name.stem}-{which}.pth"
    if out.is_file():
        return out
    model = kind()  # the whole head; downloads the weights when they are not here
    source = source_name if source_name.is_file() else Path(os.environ["RF_HOME"]) / source_name
    net = model.model.model
    net.reorder_detection_head(order)
    names = ("class_embed.", "transformer.enc_out_class_embed.")
    head = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if k.startswith(names)}
    ready = torch.load(source, map_location="cpu", weights_only=False)
    ready["model"].update(head)
    partial = out.with_suffix(f".{os.getpid()}.part")
    about = {"source": source.name, "order": order, "rfdetr": getattr(rfdetr, "__version__", "")}
    torch.save({"model": ready["model"], "args": ready.get("args"), "head": about}, partial)
    os.replace(partial, out)
    del model, net
    return out


def new_model(run, name: str, task: str, pretrained: bool, device: str, rows: list[int | None] | None = None, **more: Any):
    """An RF-DETR of the form's ``name``, with COCO weights (downloaded once) or random ones. ``rows``: the COCO class
    each of ours starts as."""
    import rfdetr

    known = MODELS[task]
    if name not in known:
        raise SystemExit(f"모델 {name}은(는) 이 태스크에 쓸 수 없습니다. 쓸 수 있는 모델: {', '.join(known)}")
    options: dict[str, Any] = {} if pretrained else {"pretrain_weights": None}
    if pretrained and rows and any(row is not None for row in rows):
        options["pretrain_weights"] = str(pretrained_with(run, getattr(rfdetr, known[name]), rows))
    options |= more
    if task == "pose":
        # The pretrained weights hold the person in class 1 (0 is "nothing"), a dataset in class 0. Left to itself,
        # rfdetr 1.13 keeps that order for 17 points: no class of the data has keypoints then, and none are learned.
        options["num_keypoints_per_class"] = points_of(run)
    return getattr(rfdetr, known[name])(device=device, **options)


def open_model(weights: Path, device: str, **more: Any):
    """A trained RF-DETR: its size, classes and keypoints are in the file. ``trust_checkpoint``: these files are
    BADAMOA's own (written by ``train.py`` and kept by the Hub), not something downloaded."""
    import rfdetr

    return rfdetr.RFDETR.from_checkpoint(str(weights), trust_checkpoint=True, device=device, **more)


def input_size(model, wanted: float) -> int:
    """The nearest size the model can take: a multiple of its patch size × windows (0: the size it was made for)."""
    config = model.model_config
    if not wanted:
        return int(config.resolution)
    step = int(config.patch_size) * int(config.num_windows)
    return max(2, round(wanted / step)) * step


def aspect_of(folder: Path, look_at: int = 400) -> float:
    """Width over height of the pictures to train on: the middle one of some of them."""
    from PIL import Image

    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []
    found = []
    for path in paths[:: max(1, len(paths) // look_at)]:
        with contextlib.suppress(OSError), Image.open(path) as opened:  # (its size alone: the picture is not read)
            width, height = opened.size
            turned = opened.getexif().get(0x0112, 1) >= 5  # stored on its side: taken upright
            found.append(height / width if turned else width / height)
    return sorted(found)[len(found) // 2] if found else 1.0


def shape_for(model, params: dict[str, Any], task: str, folder: Path) -> tuple[int, int] | None:
    """비율 그대로: the height and width pictures are fitted into, what is not given going by the pictures to train on
    (``folder``). None: a square."""
    if task != "detect" or not params.get("keep_ratio"):
        return None
    height, width = int(params.get("height") or 0), int(params.get("width") or 0)
    if not (height and width):
        aspect = aspect_of(folder)
        if width:
            height = width / aspect
        elif height:
            width = height * aspect
        else:
            short = int(model.model_config.resolution)
            long = min(short * max(aspect, 1 / aspect), LONGEST)
            height, width = (short, long) if aspect >= 1 else (long, short)
    return input_size(model, height), input_size(model, width)


def shape_kept(weights: Path, params: dict[str, Any]) -> tuple[int, int] | None:
    """The height and width a trained model takes pictures at, as its file says. None: a square."""
    if not params.get("keep_ratio"):
        return None
    import torch

    kept = torch.load(weights, map_location="cpu", weights_only=False).get("input_shape")
    if kept:
        return int(kept[0]), int(kept[1])
    return int(params.get("imgsz") or 576), int(params.get("width") or 1024)  # trained by version 3 of this kind


def eval_batch_of(params: dict[str, Any], shape: tuple[int, int] | None) -> int:
    """How many pictures are measured at a time: the same at the end of a training and in every evaluation after it.
    (rfdetr calculates in a fast, less exact way whose last digits depend on it.)"""
    return int(params.get("eval_batch") or 0) or (8 if shape else int(params.get("batch") or 4))


def named(metrics: dict[str, Any]) -> dict[str, float]:
    """The platform's metric names. ``val/ema_…`` says the same as ``val/…`` (validation runs the averaged model)."""
    out: dict[str, float] = {}
    for key, value in metrics.items():
        where, _, name = str(key).partition("/")
        found = NAMES.get(name) if where in ("val", "test") else None
        found = found or {"train/loss": "train_loss", "train/lr": "lr", "val/loss": "val_loss"}.get(str(key))
        if found and math.isfinite(number := float(value)):
            out[found] = number
    return out


def measure(run, model, task: str, split: str, batch: int, workers: int) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """The metrics of a split as RF-DETR computes them during training (COCO mAP; precision and recall where their
    F1 is best), and each class's AP."""
    import yaml

    device, data = device_of(run), run.data_dir / "data.yaml"
    ready_to_match(device)
    before = data.read_text(encoding="utf-8")
    if split != "val":  # RF-DETR evaluates "val" and "test": any other split is evaluated as "test"
        data.write_text(yaml.safe_dump({**yaml.safe_load(before), "test": f"images/{split}"}, allow_unicode=True), "utf-8")
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # it prints every class twice, in tables
            found = model.evaluate(
                split="val" if split == "val" else "test",
                dataset_file="yolo",
                dataset_dir=str(run.data_dir),
                output_dir=str(run.out / "eval"),
                device=device,
                batch_size=batch,
                num_workers=workers,
                log_per_class_metrics=True,
                tensorboard=False,
            )
    finally:
        data.write_text(before, encoding="utf-8")
    metrics = {k: v for k, v in named(found).items() if k != "val_loss"}
    classes = []
    for index, name in enumerate(run.classes):
        value = next((found[k] for k in (f"val/AP/{name}", f"test/AP/{name}") if k in found), None)
        if value is not None and math.isfinite(value):
            classes.append({"id": index, "name": name, PRIMARY[task]: max(0.0, float(value))})
    return metrics, classes


# ---- the labels of an image -----------------------------------------------------------------


def truth_of(label: Path, task: str) -> list[list[float]]:
    """A YOLO label file's boxes: ``[class, cx, cy, w, h]`` (of an outline, the box around it)."""
    boxes: list[list[float]] = []
    for line in label.read_text(encoding="utf-8").splitlines() if label.is_file() else []:
        try:
            values = [float(v) for v in line.split()]
        except ValueError:
            continue
        if task == "segment" and len(values) >= 7:
            xs, ys = values[1::2], values[2::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            boxes.append([int(values[0]), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
        elif len(values) >= 5:
            boxes.append([int(values[0]), *values[1:5]])
    return boxes


def overlap(a: list[float], b: list[float]) -> float:
    """IoU of two ``cx, cy, w, h`` boxes."""
    wide = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    high = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inner = max(0.0, wide) * max(0.0, high)
    union = a[2] * a[3] + b[2] * b[3] - inner
    return inner / union if union > 0 else 0.0


def match(rows: list[dict[str, Any]], truth: list[list[float]]) -> tuple[int, int, int]:
    """Found, missed and extra: a prediction finds a true box of its class it overlaps by half (best score first)."""
    left = list(range(len(truth)))
    for row in sorted(rows, key=lambda r: -r["score"]):
        same = [(overlap(row["box"], truth[i][1:5]), i) for i in left if truth[i][0] == row["class"]]
        best = max(same, default=(0.0, -1))
        if best[0] >= 0.5:
            left.remove(best[1])
    found = len(truth) - len(left)
    return found, len(left), len(rows) - found
