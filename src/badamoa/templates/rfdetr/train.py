"""RF-DETR trainer, the ``train`` entry point of the built-in ``rfdetr`` template:

    python train.py --config config.json

RF-DETR trains with PyTorch Lightning. It writes ``last.ckpt`` after every epoch (what a run continues from) and
keeps the best weights by the task's mAP on the validation split; those become the model.
"""

from __future__ import annotations

import gc
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

import badamoa_sdk as bm
import mixing
from common import (
    IMAGE_SUFFIXES,
    PRIMARY,
    coco_rows,
    device_of,
    eval_batch_of,
    input_size,
    measure,
    named,
    new_model,
    open_model,
    ready_to_match,
    shape_for,
    start,
    task_of,
    truth_of,
)


def reporter(last: Path, primary: str):
    """Tells BADAMOA each epoch's metrics, and where the checkpoint to continue from is."""
    from pytorch_lightning.callbacks import Callback

    class Report(Callback):
        def on_train_epoch_end(self, trainer, pl_module) -> None:  # the epoch's validation has run by now
            metrics = named(trainer.callback_metrics)
            epoch = trainer.current_epoch + 1
            bm.epoch(epoch, trainer.max_epochs, metrics)
            shown = " · ".join(f"{k} {metrics[k]:.3f}" for k in ("train_loss", primary) if k in metrics)
            print(f"epoch {epoch}/{trainer.max_epochs} · {shown}", flush=True)

        def saved(self, epoch: int) -> None:
            if last.is_file():
                bm.save_checkpoint(last, epoch)

        # Lightning writes last.ckpt after every callback's on_train_epoch_end: it is there when the next one starts.
        def on_train_epoch_start(self, trainer, pl_module) -> None:
            self.saved(trainer.current_epoch)

        def on_fit_end(self, trainer, pl_module) -> None:
            self.saved(trainer.current_epoch)

    return Report()


def augmented(hp: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """How training pictures are changed (증강), as rfdetr takes it. None: its own, a horizontal flip."""
    amount = {k: float(hp.get(k) or 0) for k in ("brightness", "color", "gray", "noise", "blur")}
    flip = bool(hp.get("flip", True))
    if not any(amount.values()):
        return None if flip else {}
    out: dict[str, dict[str, Any]] = {"HorizontalFlip": {"p": 0.5}} if flip else {}
    if limit := amount["brightness"]:
        out["RandomBrightnessContrast"] = {"brightness_limit": limit, "contrast_limit": limit, "p": 0.5}
    if limit := amount["color"]:
        hue = min(0.5, round(limit / 15, 4))
        out["ColorJitter"] = {"brightness": 0.0, "contrast": 0.0, "saturation": limit, "hue": hue, "p": 0.3}
    if share := amount["gray"]:
        out["ToGray"] = {"p": share}
    if share := amount["noise"]:
        out["GaussNoise"] = {"std_range": (0.01, 0.03), "p": share}
    if share := amount["blur"]:
        out["GaussianBlur"] = {"blur_limit": 3, "p": share}
    return out


def fit(model, callbacks: list[Any], **settings) -> None:
    """``model.train`` with our callbacks added: it takes none itself, but builds its trainer with this function."""
    import rfdetr.training as training

    build = training.build_trainer

    def with_ours(*args, extra_callbacks=(), **kwargs):
        return build(*args, extra_callbacks=[*extra_callbacks, *callbacks], **kwargs)

    training.build_trainer = with_ours
    try:
        model.train(**settings)
    finally:
        training.build_trainer = build


def carry_best(checkpoint: Path, written: Path, out: Path) -> tuple[Path, int]:
    """The checkpoint to continue from, and the first epoch the best model may be of (1: all of them).

    A checkpoint remembers how good the best model so far was, not the model: that is a file in the interrupted run's
    folder. Still on this server, it goes along, and an epoch from here on has to beat it. Gone, its score has to go
    too: with no epoch better than a model nobody has, RF-DETR would take the last epoch's weights for the best."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    before = checkpoint.parent.parent / "out" / "train"
    since, changed = 1, False
    written.mkdir(parents=True, exist_ok=True)

    def taken(name: str) -> bool:
        if before.resolve() == written.resolve() or not (before / name).is_file():
            return False
        try:
            torch.load(before / name, map_location="cpu", weights_only=False)  # whole: not cut off as it was written
        except Exception:  # noqa: BLE001 - any broken file is one we do not have
            return False
        shutil.copyfile(before / name, written / name)
        return True

    for kept in (state.get("callbacks") or {}).values():
        if not isinstance(kept, dict) or "_best_ema" not in kept:
            continue  # not the one that picks the best model
        gone = False
        if kept["_best_ema"] and not taken("checkpoint_best_ema.pth"):
            kept.update(_best_ema=0.0, _eligible_ema_seen=False)
            gone = changed = True
        if kept.get("best_model_path"):
            changed = True
            if taken(name := Path(str(kept["best_model_path"])).name):
                here = str((written / name).resolve())
                score = kept.get("best_model_score")
                kept.update(dirpath=str(written.resolve()), best_model_path=here, kth_best_model_path=here)
                kept.update(best_k_models={here: score}, last_model_path="")
            else:
                empty = {"best_model_score": None, "best_model_path": "", "best_k_models": {}, "kth_best_model_path": ""}
                kept.update(**empty, last_model_path="", _best_raw_regular=0.0)
                gone = True
        if gone:
            since = int(state.get("epoch", -1)) + 2
    if not changed:
        return checkpoint, since
    moved = out.parent / "resume.ckpt"
    torch.save(state, moved)
    return moved, since


def forget() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def val_of(run, weights: Path, task: str, device: str, shape: tuple[int, int] | None, batch: int, workers: int):
    """The metrics of the validation split and each class's AP, the way pictures go into this model."""
    model = open_model(weights, device)
    try:
        if shape is None:
            return measure(run, model, task, "val", batch, workers)
        import ratio

        folder = run.data_dir / "images" / "val"
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []
        detector, labels = ratio.Detector(model, shape, device, batch), run.data_dir / "labels" / "val"
        return ratio.measure(ratio.entries_of(detector, paths, labels, truth_of), shape, run.classes)
    finally:
        del model
        forget()


def main() -> int:
    run = start()
    import rfdetr
    import torch
    from rfdetr.utilities.package import get_version

    if run.device != "cpu" and not torch.cuda.is_available():
        print(
            "GPU를 배정받았지만 이 환경의 PyTorch가 CUDA를 쓰지 못합니다. "
            "노드의 드라이버를 확인하거나 BADAMOA_TORCH_BACKEND를 지정해 환경을 다시 만드세요.",
            file=sys.stderr,
        )
        return 3
    device, task, hp = device_of(run), task_of(run.cfg), run.config
    gpus = [torch.cuda.get_device_name(0)] if device != "cpu" else []
    warnings.filterwarnings("ignore", message=".*already been trained.*")  # said when starting from a registered model
    pretrained, more = bool(hp.get("pretrained", True)), {"gradient_checkpointing": True} if hp.get("checkpointing") else {}
    alpha = mixing.wanted(hp.get("wise_ft")) if task != "pose" else 1.0
    if alpha != 1 and not pretrained and not run.init_weights:
        why = "가중치 섞기(WiSE-FT)는 사전학습 가중치나 등록된 모델에서 시작할 때만 됩니다. 둘 중 하나를 끄세요."
        print(why, file=sys.stderr)
        return 2

    rows = None
    if run.init_weights:  # continue from a registered model: its own kind and size, whatever the form says
        model = open_model(run.init_weights, device, **more)
        print(f"등록된 모델에서 시작합니다: {type(model).__name__}", flush=True)
    else:
        rows = coco_rows(run.classes, str(hp.get("coco_classes") or "")) if pretrained and task != "pose" else None
        model = new_model(run, str(hp["model"]), task, pretrained, device, rows, **more)
        if rows and any(row is not None for row in rows):
            from rfdetr.assets.coco_classes import COCO_CLASSES

            pairs = [f"{n}={COCO_CLASSES[row]}" for n, row in zip(run.classes, rows, strict=True) if row is not None]
            shown = ", ".join(pairs[:10]) + (" …" if len(pairs) > 10 else "")
            print(f"분류층을 COCO의 같은 클래스에서 시작합니다: {shown}", flush=True)
    shape = shape_for(model, hp, task, run.data_dir / "images" / "train")
    size = min(shape) if shape else input_size(model, int(hp.get("imgsz") or 0))  # (RF-DETR goes by the shorter side)
    if shape:
        asked, given = [int(hp.get(k) or 0) for k in ("width", "height")], [shape[1], shape[0]]
        if any(a and a != g for a, g in zip(asked, given, strict=True)):
            print(f"너비와 높이를 이 모델이 받을 수 있는 {given[0]}×{given[1]}(으)로 맞췄습니다.", flush=True)
    elif hp.get("imgsz") and size != hp["imgsz"]:
        print(f"크기 {hp['imgsz']}을(를) 이 모델이 받을 수 있는 {size}(으)로 맞췄습니다.", flush=True)
    taken = f"너비 {shape[1]} × 높이 {shape[0]} (비율 그대로)" if shape else f"{size}px"
    bm.info(rfdetr=get_version() or getattr(rfdetr, "__version__", ""), torch=torch.__version__, gpus=gpus, imgsz=size)
    if shape:
        bm.info(input=f"{shape[1]}×{shape[0]}")
    print(f"{type(model).__name__} · {task} · 클래스 {len(run.classes)}개 · {taken} · 장치 {device}", flush=True)

    epochs, batch, workers = int(hp["epochs"]), int(hp.get("batch", 4)), int(hp.get("workers", 4))
    eval_batch = eval_batch_of(hp, shape)
    written = run.out / "train"
    resume = run.resume_checkpoint if run.resume_checkpoint and run.resume_checkpoint.is_file() else None
    if resume:
        resume, since = carry_best(resume, written, run.out)
        bm.info(best_since=since)
        which = "끊기기 전의 것까지 함께" if since == 1 else f"epoch {since}부터의 것에서"
        print(f"체크포인트에서 이어 갑니다: {run.resume_checkpoint}. 가장 좋은 모델은 {which} 고릅니다.", flush=True)
    if task == "pose":  # its first epochs do not count for the best model: 10 by default, too many for a short run
        hp = {**hp, "extra": {"skip_best_epochs": min(10, epochs // 5), **(hp.get("extra") or {})}}
    ready_to_match(device)
    several = bool(hp.get("multi_scale", True))
    kept_start = mixing.keeper() if alpha != 1 else None
    fit(
        model,
        [reporter(written / "last.ckpt", PRIMARY[task]), *([kept_start] if kept_start else [])],
        **{
            "dataset_file": "yolo",
            "dataset_dir": str(run.data_dir),
            "output_dir": str(written),
            "device": device,
            "resolution": size,
            "epochs": epochs,
            "batch_size": batch,
            "grad_accum_steps": int(hp.get("accumulate", 4)),
            "num_workers": workers,
            "lr": float(hp.get("lr", 1e-4)),
            "lr_encoder": float(hp.get("lr_encoder", 1.5e-4)),
            "weight_decay": float(hp.get("weight_decay", 1e-4)),
            "warmup_epochs": float(hp.get("warmup_epochs", 0)),
            "lr_scheduler": "cosine" if hp.get("cos_lr") else "step",
            "use_ema": bool(hp.get("ema", True)),
            # in batches of one size when stretched to squares; each picture its own when the proportions are kept
            "multi_scale": several if shape is None else "per-sample" if several else "off",
            "expanded_scales": str(hp.get("scales") or "wide") != "narrow",
            "square_resize_div_64": shape is None,
            "eval_batch_size": eval_batch,
            "aug_config": augmented(hp),
            "early_stopping": bool(hp.get("patience")),
            "early_stopping_patience": int(hp.get("patience") or 1),
            "seed": int(hp.get("seed", 0)),
            "checkpoint_interval": epochs + 1,  # no archive of every tenth epoch: last.ckpt and the best are enough
            "tensorboard": False,
            "resume": str(resume) if resume else None,
            **(hp.get("extra") or {}),
        },
    )

    best = run.out / "best.pth"
    # Without an epoch better than nothing (metrics all 0) there is no "total": then the last weights it kept.
    kept = [written / f"checkpoint_best_{which}.pth" for which in ("total", "ema", "regular")]
    chosen = next((path for path in kept if path.is_file()), None)
    if chosen is None:
        print("학습이 가중치를 남기지 않았습니다. 위의 기록을 확인하세요.", file=sys.stderr)
        return 1
    shutil.move(chosen, best)
    for other in written.glob("checkpoint_best_*.pth"):  # the same weights once more, and the runner-up
        other.unlink()
    del model
    forget()
    metrics, classes = None, []
    taken_at = {"input_shape": list(shape)} if shape else {}  # the later steps take pictures as this training did
    if kept_start is None and shape:
        file = torch.load(best, map_location="cpu", weights_only=False)
        torch.save({**file, **taken_at}, best)
        del file
    if kept_start is not None:
        trained = best.replace(run.out / "trained.pth")
        # a class that began as none of the pretrained ones has nothing to go back to
        new = [i for i, row in enumerate(rows) if row is None] if rows and not run.init_weights else []
        if alpha == mixing.AUTO:
            print(f"가중치 섞기(WiSE-FT): α {len(mixing.ALPHAS)}가지를 검증 이미지로 재서 고릅니다", flush=True)
            tried, said = {}, {}
            for one in mixing.ALPHAS:
                mixed = mixing.mix(trained, kept_start.weights, one, run.out / "mixed.pth", new)
                said[one] = val_of(run, mixed, task, device, shape, eval_batch, workers)
                tried[one] = said[one][0].get(PRIMARY[task], 0.0)
                print(f"  α {one:g}: {PRIMARY[task]} {tried[one]:.4f}", flush=True)
            alpha = mixing.choose(tried)
            bm.log_table("wise_ft", ["α", PRIMARY[task]], [[f"{a:g}", round(v, 4)] for a, v in tried.items()])
            (run.out / "mixed.pth").unlink(missing_ok=True)
            metrics, classes = said[alpha]
        mixing.mix(trained, kept_start.weights, alpha, best, new, **taken_at)
        trained.unlink(missing_ok=True)
        bm.info(wise_ft=alpha)
        print(f"학습한 가중치 {alpha:g} + 시작한 가중치 {1 - alpha:g}로 섞은 것을 모델로 등록합니다.", flush=True)
        kept_start.weights.clear()
    if metrics is None:
        metrics, classes = val_of(run, best, task, device, shape, eval_batch, workers)
    print(" · ".join(f"{k} {v:.3f}" for k, v in metrics.items()), flush=True)
    if resume and resume != run.resume_checkpoint:
        resume.unlink(missing_ok=True)
    for left in ("last.ckpt", "last_ema.pth"):  # only an interrupted run continues: a finished one need not keep 0.5 GB
        (written / left).unlink(missing_ok=True)
    bm.log_model(best, classes=classes)
    bm.finish(metrics)
    return 0


if __name__ == "__main__":  # required: dataloader workers re-import this file on Windows
    sys.exit(main())
