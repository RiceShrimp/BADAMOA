"""What a training's code says is read wherever it stands in its output (``node.output``)."""

from __future__ import annotations

import json
import shutil

import pytest
from test_training import _logs, _train, hub, release  # noqa: F401 (fixtures)

from badamoa import templates as shipped
from badamoa.core import templates as fmt
from badamoa.node.output import BROKEN_SHOWN, Output


def _read(*lines: str, **more) -> tuple[list[dict], list[str]]:
    shown: list[str] = []
    return list(Output(show=shown.append, **more).events(f"{line}\n" for line in lines)), shown


def _said(n: int, **data) -> str:
    return "@@badamoa " + json.dumps({"event": "epoch", "epoch": n, **data}, ensure_ascii=False)


def test_an_event_behind_an_unfinished_bar_is_read():
    bar = " 40%|████      | 4/10 [00:01<00:02,  3.1it/s]"
    events, shown = _read(_said(1), bar + _said(2), "\x1b[1mloss\x1b[0m 0.3" + _said(3, note="@@badamoa {"), "끝")
    assert [e["epoch"] for e in events] == [1, 2, 3] and events[2]["note"] == "@@badamoa {"
    assert shown == [bar, "loss 0.3", "끝"]  # what stood before it is an ordinary line
    # two threads, one line: both are whole, or the one that is
    events, shown = _read(_said(4) + _said(5) + " 다음", '@@badamoa {"event": "epoch", "ep' + _said(6))
    assert [e["epoch"] for e in events] == [4, 5, 6]
    assert shown[0] == " 다음" and "읽지 못해" in shown[1] and '"ep' in shown[1]


def test_one_that_cannot_be_read_is_said():
    events, shown = _read('@@badamoa {"event": "epoch", "epoch": 1', "@@badamoa 5", "@@badamoa")
    assert events == [] and len(shown) == 3 and all("읽지 못해" in line for line in shown)
    _, shown = _read(*["@@badamoa {"] * 40)
    assert len(shown) == BROKEN_SHOWN + 1 and "모두 40개" in shown[-1]
    # somebody's sentence is no event
    events, shown = _read("표시는 @@badamoa 로 시작합니다", "x @@badamoa: {", "@@badamoables {}")
    assert events == [] and shown == ["표시는 @@badamoa 로 시작합니다", "x @@badamoa: {", "@@badamoables {}"]


def test_a_bar_is_shown_now_and_then_or_not_at_all():
    bars = [f"{n}% ━━━ 3.1it/s" for n in range(50)]
    assert _read(*bars, "100% ━━━ 3.1it/s")[1] == [bars[0], "100% ━━━ 3.1it/s"]
    assert _read(*bars, "done", bars=False)[1] == ["done"]


@pytest.mark.parametrize("mark", ["@@module "])
def test_a_modules_mark(mark):
    events, shown = _read(f' 3%|      | {mark}{{"event": "done"}}', _said(1), prefix=mark)
    assert events == [{"event": "done"}] and shown == [" 3%|      |", _said(1)]


def test_a_training_with_a_bar_on_screen_keeps_its_metrics(hub, release, tmp_path):  # noqa: F811
    """A library's bar leaves its line without an end: every metric, checkpoint and the result come right behind it."""
    folder = tmp_path / "kind"
    shutil.copytree(shipped.builtin()["dummy"], folder)
    code = (folder / "train.py").read_text(encoding="utf-8")
    before = "def emit(event: str, **data) -> None:\n"
    assert before in code
    bar = "    sys.stdout.write('\\r 40%|████      | 4/10 [00:01<00:02,  3.1it/s]')\n"
    (folder / "train.py").write_text(code.replace(before, before + bar), encoding="utf-8")
    declared = (folder / "badamoa.toml").read_text(encoding="utf-8")
    (folder / "badamoa.toml").write_text(declared.replace('name = "dummy"', 'name = "barred"', 1), encoding="utf-8")
    assert hub.post("/api/templates", content=fmt.bundle(folder)).status_code == 200
    run, job = _train(hub, release, template="barred", params={"epochs": 6})
    assert job["status"] == "succeeded", _logs(hub, job["id"])
    seen = hub.get(f"/api/runs/{run['id']}").json()
    assert seen["history"]["steps"] == [1, 2, 3, 4, 5, 6] and seen["model"] and seen["metrics"]["map50_95"]
