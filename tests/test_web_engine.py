"""What 새 오토라벨 asks a labeler for (``web/src/engineLabels.ts``), run by node itself."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "web" / "src"


@pytest.fixture(scope="module")
def node():
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not here; the web app is built with it")

    def run(name: str, code: str):
        load = f"const m = await import({json.dumps((SRC / name).as_uri())});"
        code = f"{load}\nconsole.log(JSON.stringify(await (async () => {{{code}}})()));"
        command = [exe, "--experimental-strip-types", "--input-type=module", "-e", code]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


MODELS = """
const fixed = {id: "det", kind: "fixed", family: "a", classes: [{id: 0, name: "Traffic_Light"}, {id: 1, name: "dog"}, {id: 2, name: "puppy"}]};
const text = {id: "say", kind: "text", family: "b", classes: []};
"""  # noqa: E501


def test_the_datasets_classes_become_labels_with_words_and_the_models_same_classes(node):
    said = node(
        "engineLabels.ts",
        MODELS
        + """
        const labels = m.fromClasses(["traffic light", "dog", "red_apple"], [], [fixed, text]);
        const old = {mode: "add", picks: {}}, classes = ["traffic light", "dog", "red_apple"];
        const both = m.wantedLabels(labels, [fixed, text], old, classes);
        const alone = m.wantedLabels(labels, [fixed], {mode: "", picks: {}}, classes);
        return {
          asked: m.askedLabels(both, [fixed, text]),
          families: labels.map((l) => m.familiesOf(l, [fixed, text])),
          alone: alone.map((l) => l.name),  // nobody looks for the apple, and nothing is compared with it
          kept: m.wantedLabels(labels, [fixed], old, classes).map((l) => l.name),
          words: m.askedLabels(alone, [fixed]).map((l) => l.words),
        };
        """,
    )
    assert said["asked"] == [
        {"name": "traffic light", "words": ["traffic light"], "from": {"det": ["Traffic_Light"]}},
        {"name": "dog", "words": ["dog"], "from": {"det": ["dog"]}},
        {"name": "red_apple", "words": ["red apple"], "from": {}},
    ]
    assert said["families"] == [2, 2, 1] and said["alone"] == ["traffic light", "dog"]
    assert said["kept"] == ["traffic light", "dog", "red_apple"] and said["words"] == [[], []]


def test_the_labels_there_are_told_by_name_and_come_back_from_an_earlier_run(node):
    said = node(
        "engineLabels.ts",
        MODELS
        + """
        const classes = ["dog", "animal", "blur", "sky"];
        const labels = m.fromClasses(["dog", "cat"], [], [fixed]);
        const [dog, cat] = labels;
        const old = {mode: "check", picks: {animal: [dog.id, cat.id], blur: "hide", gone: ["nobody"]}};
        const map = m.oldMap(old, classes, labels);
        const again = m.fromRequest(m.askedLabels(labels, [fixed, text]));
        const back = {mode: "check", picks: m.picksFrom(map, classes, again)};
        const renamed = labels.map((l) => (l === dog ? {...l, name: "hound"} : l));
        return {map, same: m.oldMap(back, classes, again), renamed: m.oldMap(old, classes, renamed)};
        """,
    )
    assert said["map"] == {"dog": ["dog"], "animal": ["dog", "cat"], "blur": "hide"}  # sky: not compared, not told
    assert said["same"] == said["map"]
    assert said["renamed"] == {"dog": ["hound"], "animal": ["hound", "cat"], "blur": "hide"}  # by its word still
