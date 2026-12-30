"""Which project an address is in and where a choice leads (``web/src/projectRoute.ts``), run by node itself."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROUTES = Path(__file__).parent.parent / "web" / "src" / "projectRoute.ts"


@pytest.fixture(scope="module")
def ask():
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not here; the web app is built with it")

    def run(name: str, *calls: list) -> list:
        code = (
            f"const m = await import({json.dumps(ROUTES.as_uri())});"
            f"console.log(JSON.stringify({json.dumps(calls)}.map((args) => m.{name}(...args))));"
        )
        command = [exe, "--experimental-strip-types", "--input-type=module", "-e", code]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def test_the_project_an_address_names(ask):
    said = {
        "#/training": "",  # the board of every project
        "#/training/project/p1": "p1",
        "#/explore/project/p1?like=5": "p1",
        "#/datasets/mix/p1?from=r1": "p1",
        "#/labeling/project/p1": "p1",
        "#/pipelines": "",
        "#/training/run1": None,  # only the run can tell
        "#/training/new/r1": None,
        "#/models/compare/a,b": None,
        "#/autolabel": "",
        "#/autolabel/project/p1": "p1",
        "#/autolabel/run/o1": None,  # its page says whose it is
        "#/autolabel/new": None,  # it follows the choice
        "#/autolabel/new/text": None,
        "#/autolabel/new/set/l1": None,
        "#/infer": None,  # one screen for all: it follows the choice
        "#/infer/model/m1": None,
        "#/nodes": None,
        "#/jobs": None,
        "#/home": None,
        "": None,
    }
    assert ask("routeProject", *([h] for h in said)) == list(said.values())


def test_where_the_menu_and_a_choice_lead(ask):
    assert ask("projectHref", ["training", "p1"], ["training", ""], ["infer", "p1"], ["nodes", "p1"]) == [
        "#/training/project/p1", "#/training", "#/infer", "#/nodes",
    ]  # fmt: skip
    # what is open belongs to another project: off to the chosen one's page; null: it stays and follows
    assert ask(
        "hrefOnChoice",
        ["#/training/run1", "p2"],
        ["#/datasets/r1/charts", ""],
        ["#/infer/look/l1", "p2"],
        ["#/autolabel/new", "p2"],
        ["#/autolabel/new/text", ""],
        ["#/autolabel/new/set/l1", "p2"],
        ["#/autolabel/new/run/o1", ""],
        ["#/autolabel/run/o1", "p2"],
        ["#/autolabel/run/o1", ""],
        ["#/pipelines/new/t1", "p2"],
        ["#/pipelines/new/t1", ""],
    ) == [
        "#/training/project/p2", "#/datasets", None, None, None, "#/autolabel/new", "#/autolabel/new",
        "#/autolabel/project/p2", "#/autolabel", None, "#/pipelines",
    ]  # fmt: skip
