"""추론 with a module's model (docs/MODULES.md): one ``run`` of the module for each input, or each batch of a video.

The module is given the images as for 오토라벨, without their labels, and what it answers (sure boxes, and the ones it
was not sure of with their scores) becomes the answer. It ends after each; the next look starts it anew.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from badamoa.core import modules as module_format

from . import envs, modules, places, trainer


class ModuleRuns:
    """Answers like the other two ways of ``serving`` do; ``words`` is set before each input."""

    per_video = 64  # frames given at once: starting the module is what takes long
    together = 32  # and images that wait for the same

    def __init__(self, home: Path, work: Path, job_id: str, code: Path, python: Path, params: dict[str, Any]) -> None:
        self._where, self._work, self._job = places.of(home), work, job_id
        self._code, self._python, self._module = code, python, params["module"]
        self._classes = [str(c) for c in params.get("classes") or []]
        self._gpu = bool(os.environ.get("CUDA_VISIBLE_DEVICES", "").strip())
        self._count = 0
        self.words = ""
        self.proc: Any = None

    def ready(self, watch: Callable[[], None]) -> None:
        return

    def _labels(self) -> list[dict[str, Any]]:
        model = self._module["model"]
        if self._module.get("text"):
            names = [w.strip() for w in self.words.split(",") if w.strip()]
            return [{"name": w, "words": [w], "from": {}} for w in names]
        return [{"name": c, "words": [], "from": {model: [c]}} for c in self._classes]

    def answer(self, images: list[Path], conf: float, watch: Callable[[], None]) -> tuple[list[dict[str, Any]], float]:
        from PIL import Image

        self._count += 1
        turn = self._work / f"turn-{self._count}"
        shutil.rmtree(turn, ignore_errors=True)
        (turn / "out").mkdir(parents=True)
        kept = self._where.find("cache", "template-data", f"module-{self._module['name']}")
        kept.mkdir(parents=True, exist_ok=True)
        labels = self._labels()
        lines = []
        for n, image in enumerate(images):
            with Image.open(image) as opened:
                width, height = opened.size
                if opened.getexif().get(0x0112) in (5, 6, 7, 8):  # as people see it
                    width, height = height, width
            row = {"id": str(n), "path": str(image), "w": width, "h": height, "labels": None}
            lines.append(json.dumps(row, ensure_ascii=False))
        (turn / "images.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        config = {
            "contract": module_format.CONTRACT,
            "action": "run",
            "out": str(turn / "out"),
            "cache": str(kept),
            "device": trainer._device() if self._gpu else "cpu",
            "models": [self._module["model"]],
            "labels": labels,
            "images": str(turn / "images.jsonl"),
            "compare": None,
            "settings": self._module.get("settings") or {},
        }
        path = turn / "config.json"
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        started = time.perf_counter()
        proc = self.proc = modules._start(self._module["entrypoint"], self._python, path, self._code, self._gpu, self._job)
        note = modules._remember(self._where.home, self._job, proc)
        guard = modules._Watch(proc)
        try:
            said = modules._follow(proc, None, "result")
            files = said.get("files") if isinstance(said.get("files"), dict) else {}
            found = {row["id"]: row for row in modules._lines(turn / "out", files.get("labels"), "labels")}
            took = time.perf_counter() - started
            return [self._row(found.get(str(n)), len(labels)) for n in range(len(images))], took
        except RuntimeError as e:  # this look's trouble; the next one starts the module anew
            raise ValueError(guard.why or str(e)) from e
        finally:
            guard.close()
            self.close()
            if note is not None:
                note.unlink(missing_ok=True)
            shutil.rmtree(turn, ignore_errors=True)

    @staticmethod
    def _row(row: dict[str, Any] | None, count: int) -> dict[str, Any]:
        if row is None:
            raise ValueError("모듈이 이 이미지의 결과를 내지 않았습니다.")
        if row.get("error"):
            raise ValueError(f"모듈이 이미지를 읽지 못했습니다: {row['error']}")
        sure = row.get("labels") or []
        scores = row.get("scores") or [None] * len(sure)
        found = [(box[:5], score) for box, score in zip(sure, scores, strict=False)]
        found += [(box[:5], box[5] if len(box) > 5 else None) for box in row.get("unsure") or []]
        good = [(box, score) for box, score in found if len(box) == 5 and 0 <= int(box[0]) < count]
        return {"labels": [box for box, _ in good], "scores": [score for _, score in good]}

    def close(self) -> None:
        if self.proc is not None:
            modules._end_group(self.proc)
            self.proc.wait()
            self.proc = None


def open_module(
    client: httpx.Client, session: Any, home: Path, work: Path, job_id: str, params: dict[str, Any]
) -> ModuleRuns:
    where = places.of(home)
    code = modules.code_dir(client, session.base, where, params["module"])
    python = envs.resolve(where.home, params.get("environment") or {}, print, trainer.package_getter(client))
    session.call("state", {"state": "loading"})
    return ModuleRuns(home, work, job_id, code, python, params)
