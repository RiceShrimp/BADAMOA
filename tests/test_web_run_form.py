"""What 새 학습 is filled with (``web/src/runForm.ts``), run by node itself: the steps after a run done again, and which
settings stand outside of 세부 설정."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from badamoa.core import templates

FORM = Path(__file__).parent.parent / "web" / "src" / "runForm.ts"
KINDS = Path(templates.__file__).parent.parent / "templates"


@pytest.fixture(scope="module")
def ask():
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not here; the web app is built with it")

    def run(expression: str, *values) -> list:
        code = (
            f"const m = await import({json.dumps(FORM.as_uri())});"
            f"console.log(JSON.stringify({json.dumps(values)}.map((v) => {expression})));"
        )
        command = [exe, "--experimental-strip-types", "--input-type=module", "-e", code]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def step(kind, **config):
    return {"kind": kind, "config": config}


def test_the_steps_after_a_run_are_ticked_again_or_kept_as_they_were(ask):
    evaluated = step("eval", release_id="", split="val", review=False)
    promoted, exported = step("promote", alias="best"), step("export", format="onnx")
    ticks = ([], [evaluated], [evaluated, promoted], [evaluated, promoted, exported], [exported])
    for steps, spec in zip(ticks, ask("m.followOf(v)", *ticks), strict=True):
        assert "template" not in spec  # said by the choices of the dialog …
        assert (spec["eval"], spec["promote"], spec["export"]) == tuple(
            any(s["kind"] == kind for s in steps) for kind in ("eval", "promote", "export")
        )
    # … which make the same steps
    assert ask("m.followSteps(m.followOf(v))", *ticks) == [list(steps) for steps in ticks]

    # what they cannot say: a gate of its own, a server, another order or kind
    others = (
        [evaluated, step("promote", alias="best", metric="map50_95", at_least=0.5)],
        [step("eval", release_id="", split="val", review=False, node_id="n1")],
        [exported, evaluated],
        [evaluated, step("embed")],
    )
    assert all(spec["template"] for spec in ask("m.followOf(v)", *others))
    assert ask("m.followSteps(m.followOf(v))", *others) == [list(steps) for steps in others]


def test_epochs_and_image_size_stand_outside_in_every_kind_that_has_them(ask):
    fields = {}
    for name in ("yolo", "torchvision", "rfdetr"):
        manifest = templates.load_manifest(KINDS / name)
        fields[name] = [{"name": n, "only_when": p.only_when} for n, p in manifest.params.items()]
    own = [{"name": "num_epochs"}, {"name": "resolution"}, {"name": "warmup_epochs"}, {"name": "lr"}]
    yolo, torchvision, rfdetr, mine, none = ask("[...m.frontOf(v)]", *fields.values(), own, [{"name": "lr"}])
    assert yolo == torchvision == ["epochs", "imgsz"]
    assert rfdetr == ["epochs", "keep_ratio", "imgsz", "width", "height"]  # which size there is, too
    assert mine == ["num_epochs", "resolution"] and none == []
