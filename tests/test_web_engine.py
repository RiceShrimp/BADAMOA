"""What 새 오토라벨 asks a labeler for and what a decision keeps (``web/src/engineLabels.ts``, ``engineMarks.ts``), run
by node itself."""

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


ITEM = """
const item = {
  row: {
    labels: [[0, .2, .2, .1, .1], [1, .5, .5, .2, .2]], by: ["original", "model"], scores: [null, .9],
    unsure: [[0, .8, .8, .1, .1, .4], [0, .1, .9, .1, .1, 0]], among: [null, [0, 1]], was: [null, "thing"],
    hide: [[.9, .1, .05, .05]],
  },
  findings: [
    {kind: "shift", score: .8, box: [.22, .2, .12, .1], label: 0, to: null},
    {kind: "class", score: .7, box: [.5, .5, .2, .2], label: 1, to: 0},
    {kind: "missing", score: .6, box: [.4, .1, .1, .1], label: null, to: 1},
  ],
  decision: null,
};
const decide = (marks, key, to, said) => m.decisionOf(item, marks.map((x) => (x.key === key ? {...x, ...to, open: false} : x)), said);
const states = (marks) => Object.fromEntries(marks.map((x) => [x.key, [x.state, x.label, x.open]]));
"""  # noqa: E501


def test_a_decision_keeps_the_whole_image_and_reads_back_the_same(node):
    said = node(
        "engineMarks.ts",
        ITEM
        + """
        const marks = m.marksOf(item, true);
        const fixes = item.findings.map((f) => m.fixOf(f, m.markOf(f, marks)));
        const moved = decide(marks, "label0", fixes[0], false);
        const after = m.marksOf({...item, decision: moved}, true);
        return {
          first: states(marks), nothing: m.decisionOf(item, marks), fixes, moved, after: states(after),
          box: after.find((x) => x.key === "label0").box, own: m.ownHides({...item, decision: moved}, after),
          named: states(m.marksOf({...item, decision: decide(marks, "unsure1", {state: "in", label: 1}, true)}, true)),
          out: decide(m.marksOf(item, false), "unsure0", {state: "out"}, true),
          left: states(m.marksOf(item, false)),
        };
        """,
    )
    assert said["nothing"] is None  # as the run had it: no decision
    assert said["first"] == {
        "label0": ["in", 0, False],
        "label1": ["in", 1, False],
        "unsure0": ["hide", 0, True],
        "unsure1": ["hide", 0, True],  # a label that was there without a name: open, and never named by itself
        "gap2": ["out", 1, False],
    }
    move = {"state": "in", "box": [0.22, 0.2, 0.12, 0.1]}
    assert said["fixes"] == [move, {"state": "in", "label": 0}, {"state": "in", "label": 1}]
    moved = said["moved"]
    assert moved["labels"] == [[0, 0.22, 0.2, 0.12, 0.1], [1, 0.5, 0.5, 0.2, 0.2]] and moved["open"] == [1]
    assert moved["hide"] == [[0.9, 0.1, 0.05, 0.05], [0.8, 0.8, 0.1, 0.1], [0.1, 0.9, 0.1, 0.1]]  # the run's own too
    assert said["box"] == [0.22, 0.2, 0.12, 0.1] and said["own"] == [[0.9, 0.1, 0.05, 0.05]]
    assert said["after"]["unsure1"] == ["hide", 0, True] and said["after"]["unsure0"] == ["hide", 0, False]
    assert said["named"]["unsure1"] == ["in", 1, False]
    # not to be hidden: out until somebody says otherwise, and saying "out" is a decision too
    assert said["left"]["unsure0"] == ["out", 0, True] and said["left"]["unsure1"][0] == "hide"
    assert said["out"]["open"] == [1] and [0.8, 0.8, 0.1, 0.1] not in said["out"]["hide"]
