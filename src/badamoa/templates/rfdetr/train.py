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

import badamoa_sdk as bm
from common import PRIMARY, device_of, input_size, measure, named, new_model, open_model, ready_to_match, start, task_of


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


def fit(model, report, **settings) -> None:
    """``model.train`` with our callback added: it takes none itself, but builds its trainer with this function."""
    import rfdetr.training as training

    build = training.build_trainer

    def with_report(*args, extra_callbacks=(), **kwargs):
        return build(*args, extra_callbacks=[*extra_callbacks, report], **kwargs)

    training.build_trainer = with_report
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

    if run.init_weights:  # continue from a registered model: its own kind and size, whatever the form says
        model = open_model(run.init_weights, device)
        print(f"등록된 모델에서 시작합니다: {type(model).__name__}", flush=True)
    else:
        model = new_model(run, str(hp["model"]), task, bool(hp.get("pretrained", True)), device)
    size = input_size(model, int(hp.get("imgsz") or 0))
    if hp.get("imgsz") and size != hp["imgsz"]:
        print(f"이미지 크기 {hp['imgsz']}을(를) 이 모델이 받을 수 있는 {size}(으)로 맞췄습니다.", flush=True)
    bm.info(rfdetr=get_version() or getattr(rfdetr, "__version__", ""), torch=torch.__version__, gpus=gpus, imgsz=size)
    print(f"{type(model).__name__} · {task} · 클래스 {len(run.classes)}개 · {size}px · 장치 {device}", flush=True)

    epochs, batch, workers = int(hp["epochs"]), int(hp.get("batch", 4)), int(hp.get("workers", 4))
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
    fit(
        model,
        reporter(written / "last.ckpt", PRIMARY[task]),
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
            "multi_scale": bool(hp.get("multi_scale", True)),
            "aug_config": None if hp.get("flip", True) else {},  # None: RF-DETR's own, a horizontal flip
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
    gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()
    metrics, classes = measure(run, open_model(best, device), task, "val", batch, workers)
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
