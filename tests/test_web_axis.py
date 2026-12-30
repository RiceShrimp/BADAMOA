"""The curves' axis (``web/src/axis.ts``), run by node itself: it takes the types off."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

AXIS = Path(__file__).parent.parent / "web" / "src" / "axis.ts"
CASES = {
    "two close runs": ([0.628, 0.642], False),
    "the same from 0": ([0.628, 0.642], True),
    "from the first epoch on": ([0.02, 0.4, 0.64], False),
    "a loss": ([1.21, 3.8], False),
    "a loss from 0": ([1.21, 3.8], True),
    "learning rates": ([1e-5, 3e-4], False),
    "closer still": ([0.6420, 0.6421], False),
    "one value": ([0.5], False),
    "a perfect one": ([1, 1], False),
    "nothing but 0": ([0], False),
    "nothing": ([], False),
    "below 0": ([-0.4, 0.3], False),
    "all below 0": ([-3, -2.9], False),
    "all below 0, from 0": ([-3, -2.9], True),
}


@pytest.fixture(scope="module")
def node():
    """Runs a piece of JavaScript and reads what it prints."""
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not here; the web app is built with it")

    def run(code):
        command = [exe, "--experimental-strip-types", "--input-type=module", "-e", code]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


@pytest.fixture(scope="module")
def axes(node):
    return node(
        f"const {{ fitAxis }} = await import({json.dumps(AXIS.as_uri())});"
        f"const cases = {json.dumps(CASES)};"
        "console.log(JSON.stringify(Object.fromEntries(Object.entries(cases).map(([k, [v, z]]) => {"
        " const a = fitAxis(v, z); return [k, { ...a, words: a.ticks.map(a.text) }]; }))));"
    )


def test_the_axis_fits_what_is_shown(axes):
    for name, (values, _) in CASES.items():
        axis = axes[name]
        assert axis["lo"] < axis["hi"], name
        assert all(axis["lo"] <= v <= axis["hi"] for v in values), name
        assert (axis["ticks"][0], axis["ticks"][-1]) == (axis["lo"], axis["hi"]), name
        assert 3 <= len(axis["ticks"]) <= 7 and len(set(axis["words"])) == len(axis["words"]), name  # no number twice
    assert axes["two close runs"]["words"] == ["0.625", "0.630", "0.635", "0.640", "0.645"]
    assert (axes["a loss"]["lo"], axes["a loss"]["hi"]) == (1, 4)
    assert axes["learning rates"]["words"] == ["0", "1e-4", "2e-4", "3e-4"]


def test_a_start_far_off_does_not_stretch_the_axis(node):
    def late(*series):
        said = node(
            f"const {{ settledValues }} = await import({json.dumps(AXIS.as_uri())});"
            f"console.log(JSON.stringify(settledValues({json.dumps([{'steps': s, 'values': v} for s, v in series])})));"
        )
        return said and (min(said), max(said))

    steps = list(range(1, 21))
    climbs = [0.1, 0.3, 0.45, 0.55] + [0.6 + 0.001 * i for i in range(16)]
    assert late((steps, climbs)) == (0.6, 0.615)
    assert late((steps, climbs), (steps, [None, *climbs[1:]])) == (0.6, 0.615)
    assert late((steps, [0.1 + 0.03 * i for i in range(20)])) is None  # climbing all the way: all of it matters
    assert late((steps[:8], climbs[:8])) is None  # too short to tell
    assert late((steps, climbs), (steps[:3], climbs[:3])) is None  # a run that stopped early stays in sight
    assert late((steps, [0.5] * 20)) is None


def test_from_zero_and_ends_that_mean_something(axes):
    for name in ("the same from 0", "a loss from 0", "from the first epoch on"):
        assert axes[name]["lo"] == 0, name
    assert axes["all below 0, from 0"]["hi"] == 0
    assert axes["a perfect one"]["hi"] == 1  # a share is never above 1
    assert (axes["nothing"]["lo"], axes["nothing"]["hi"]) == (0, 1)
