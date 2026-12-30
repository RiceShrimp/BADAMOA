"""가중치 섞기 (WiSE-FT, Wortsman et al. 2022): the trained weights averaged with those the training began with,

    weights(α) = α × trained + (1 − α) × start

What a model learned from much and varied data is partly lost while it learns one's own; the average keeps some of it,
which makes the model steadier in places it has not seen, often at no cost where it has. α 1 is the trained model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ALPHAS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # what "auto" tries
NEAR = 0.002  # as good as the best: of those the smallest α is taken, the nearest to the start
AUTO = "auto"
HEADS = ("class_embed.", "transformer.enc_out_class_embed.")  # a row for each class


def wanted(value: Any) -> float | str:
    """The form's value: a number from 0 to 1, or ``auto``."""
    text = str(value if value not in (None, "") else 1).strip().lower()
    if text in (AUTO, "자동"):
        return AUTO
    try:
        alpha = float(text)
    except ValueError:
        alpha = -1.0
    if not 0 <= alpha <= 1:
        raise SystemExit(f"가중치 섞기(WiSE-FT)의 α는 0~1의 숫자나 자동이어야 합니다: {value}")
    return alpha


def keeper():
    """Keeps the weights the training begins with: taken before a checkpoint to continue from is put into the model."""
    from pytorch_lightning.callbacks import Callback

    class Start(Callback):
        weights: dict[str, Any] = {}

        def setup(self, trainer, pl_module, stage: str) -> None:
            if stage == "fit" and not self.weights:
                self.weights = {k: v.detach().cpu().clone() for k, v in pl_module.model.state_dict().items()}

    return Start()


def mix(trained: Path, start: dict[str, Any], alpha: float, out: Path, new: list[int], **more: Any) -> Path:
    """``out``: a file like the trained one with the mixed weights. ``new``: the rows of the class head that began with
    no class of the start (nothing to go back to): those stay as they were trained. ``more``: kept in the file."""
    import torch

    file = torch.load(trained, map_location="cpu", weights_only=False)
    odd = [k for k, v in file["model"].items() if k in start and start[k].shape != v.shape]
    if odd:
        raise SystemExit(f"학습을 시작한 가중치와 모양이 달라 섞을 수 없습니다: {', '.join(odd[:3])}")
    mixed = {}
    for key, value in file["model"].items():
        if key not in start or not value.is_floating_point() or alpha == 1:
            mixed[key] = value
            continue
        one = alpha * value.float() + (1 - alpha) * start[key].float()
        if new and key.startswith(HEADS):
            one[new] = value.float()[new]
        mixed[key] = one.to(value.dtype)
    kept = {k: v for k, v in file.items() if k not in ("model", "state_dict", "optimizer_states")}
    partial = out.with_suffix(".part")
    torch.save({**kept, "model": mixed, "wise_ft": {"alpha": alpha}, **more}, partial)
    os.replace(partial, out)
    return out


def choose(tried: dict[float, float]) -> float:
    """Of the α whose metric is within ``NEAR`` of the best, the smallest."""
    best = max(tried.values())
    return min(alpha for alpha, value in tried.items() if value >= best - NEAR)
