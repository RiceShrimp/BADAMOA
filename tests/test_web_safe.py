"""Not losing work in the browser: which key was pressed, leaving with something unsaved, and a Hub that is away
(``web/src/keys.ts``, ``leave.ts``, ``connection.ts``), run by node itself."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).parent.parent / "web" / "src"


@pytest.fixture(scope="module")
def run():
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not here; the web app is built with it")

    def script(module: str, body: str) -> dict:
        code = (
            f"const m = await import({json.dumps((WEB / module).as_uri())});\nconst out = {{}};\n{body}\n"
            "console.log(JSON.stringify(out));"
        )
        command = [exe, "--experimental-strip-types", "--input-type=module", "-e", code]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return script


def test_shortcuts_go_by_the_keyboard_with_korean_on(run):
    said = run(
        "keys.ts",
        """
        const key = (key, code, more = {}) => m.keyOf({ key, code, ...more });
        out.hangul = [key("ㄷ", "KeyE"), key("ㅠ", "KeyB"), key("ㄸ", "KeyE")];
        const ime = { keyCode: 229 };
        out.input = [key("Process", "KeyV", ime), key("Process", "Digit3", ime), key("Process", "Escape", ime),
          key("Unidentified", "Minus"), key("ㅔ", "KeyP", { isComposing: true })];
        out.latin = [key("E", "KeyE"), key("a", "KeyQ"), key("Enter", "Enter"), key(" ", "Space"),
          key("ArrowLeft", "ArrowLeft")];
        out.signs = [key("&", "Digit1"), key("1", "Digit1"), key("+", "BracketRight"), key("=", "Equal"),
          key("0", "Numpad0")];
        const at = (tagName, type, more) => ({ tagName, type, ...more });
        out.typing = [at("INPUT", "text"), at("INPUT", "search"), at("TEXTAREA"), at("SELECT"),
          at("DIV", undefined, { isContentEditable: true }),
          at("INPUT", "checkbox"), at("BUTTON"), at("BODY"), null].map(m.typingIn);
        out.held = [m.heldBy(at("INPUT", "checkbox"), " "), m.heldBy(at("INPUT", "checkbox"), "e"),
          m.heldBy(at("INPUT", "range"), "ArrowLeft"), m.heldBy(at("BUTTON"), " ")];
        """,
    )
    assert said["hangul"] == ["e", "b", "e"]
    assert said["input"] == ["v", "3", "Escape", "-", "p"]
    assert said["latin"] == ["e", "a", "Enter", " ", "ArrowLeft"]  # another layout's A stays A
    assert said["signs"] == ["&", "1", "+", "=", "0"]
    assert said["typing"] == [True] * 5 + [False] * 4
    assert said["held"] == [True, False, True, False]


# A browser's history, as far as leaving needs it: entries, and what it tells of a move.
BROWSER = """
const listeners = {};
const fire = (type, e = {}) => {
  let stopped = false;
  const prevent = { preventDefault() { this.defaultPrevented = true; } };
  const event = { ...e, ...prevent, stopImmediatePropagation() { stopped = true; } };
  for (const f of listeners[type] ?? []) { if (!stopped) f(event); }
  return event;
};
const line = [{ hash: "#/list", state: null }];
let i = 0, timers = [], asked = 0, answer = true;
const later = [];
const moved = (from) => { fire("popstate"); if (line[i].hash !== from) fire("hashchange"); };
const page = {
  history: {
    get state() { return line[i].state; },
    pushState(state) { line.splice(i + 1, Infinity, { hash: line[i].hash, state }); i += 1; },
    replaceState(state, _, href) {
      line[i] = { hash: href?.includes("#") ? "#" + href.split("#")[1] : line[i].hash, state };
    },
    go(n) {
      later.push(() => { if (!line[i + n]) return; const from = line[i].hash; i += n; moved(from); });
    },
  },
  location: {
    get hash() { return line[i].hash; },
    get href() { return "http://hub/" + line[i].hash; },
    replace(hash) { const from = line[i].hash; line[i] = { hash, state: null }; moved(from); },
  },
  confirm() { asked += 1; return answer; },
  addEventListener(type, f, first) { (listeners[type] ??= [])[first ? "unshift" : "push"](f); },
  setTimeout(f, ms) { if (ms === 0) timers.push(f); },
};
const settle = () => { while (later.length || timers.length) (later.shift() ?? timers.shift())(); };
const go = (n) => { page.history.go(n); settle(); };
const push = (hash) => {
  const from = line[i].hash;
  line.splice(i + 1, Infinity, { hash, state: null });
  i += 1;
  moved(from);
  settle();
};
let clock = 100000;
const leave = m.createLeaving(page, () => clock);
leave.start();
const told = [];
page.addEventListener("hashchange", () => told.push(line[i].hash));
const click = (hash) => {
  const link = { href: "http://hub/" + hash, target: "", hasAttribute: () => false };
  const e = fire("click", { button: 0, target: { closest: () => link } });
  if (!e.defaultPrevented) push(hash);
  settle();
};
let dirty = false;
leave.guard({ dirty: () => dirty, ask: () => "?" });
const where = () => line[i].hash + ":" + i;
"""


def test_back_closes_the_view_over_a_list_and_nothing_else(run):
    said = run(
        "leave.ts",
        BROWSER
        + """
        push("#/version");
        let open = true;
        leave.layer(() => { open = false; });
        out.opened = [where(), line.length];
        go(-1);
        out.back = [open, where(), asked, told.slice()];
        go(1); // the view's entry ahead is empty now
        out.forward = where();
        open = true;
        const closed = leave.layer(() => { open = false; });
        dirty = true; answer = false;
        go(-1);
        out.refused = [open, where(), asked];
        go(-2); // the browser's list of pages, two at once
        out.further = [open, where(), asked, told.length];
        answer = true;
        go(-1);
        out.agreed = [open, where(), asked];
        dirty = false;
        const again = leave.layer(() => {});
        again(); settle(); // closed by its own button
        out.closed = where();
        """,
    )
    assert said["opened"] == ["#/version:2", 3]
    assert said["back"] == [False, "#/version:1", 0, ["#/version"]]
    assert said["forward"] == "#/version:1"
    assert said["refused"] == [True, "#/version:2", 1]
    assert said["further"] == [True, "#/version:2", 2, 1]  # the screens heard nothing of it
    assert said["agreed"] == [False, "#/version:1", 3]
    assert said["closed"] == "#/version:1"


def test_leaving_with_something_unsaved_asks_once_and_no_changes_nothing(run):
    said = run(
        "leave.ts",
        BROWSER
        + """
        push("#/version");
        let open = true;
        leave.layer(() => { open = false; });
        dirty = true; answer = false;
        click("#/other");
        out.link = [open, where(), asked, line.length];
        push("#/typed"); // an address typed in
        out.typed = [open, where(), asked, told.length];
        out.reload = Boolean(fire("beforeunload").defaultPrevented);
        answer = true;
        click("#/other");
        out.agreed = [open, where(), asked, told.at(-1)];
        dirty = false;
        go(-1);
        out.back = [where(), told.at(-1)]; // to the list, not to an image that is not open
        out.quiet = Boolean(fire("beforeunload").defaultPrevented);
        dirty = true; answer = false;
        leave.saved();
        push("#/made"); // the app itself, right after what was typed was saved
        out.saved = [where(), told.at(-1), asked];
        clock += 60000;
        leave.setAddress("#/made/2");
        dirty = false;
        click("#/made");
        out.same = [where(), told.at(-1)];
        """,
    )
    assert said["link"] == [True, "#/version:2", 1, 3]
    assert said["typed"] == [True, "#/version:2", 2, 1]
    assert said["reload"] is True and said["quiet"] is False
    assert said["agreed"] == [False, "#/other:2", 3, "#/other"]  # in the view's place in the line
    assert said["back"] == ["#/version:1", "#/version"]
    assert said["saved"] == ["#/made:2", "#/made", 3]
    assert said["same"] == ["#/made:3", "#/made"]


HUB = """
let up = true, t = 0, probes = 0, timers = [];
const hub = m.createConnection({
  probe: async () => { probes += 1; return up; },
  now: () => t,
  wait: (f, ms) => timers.push({ at: t + ms, f }),
});
const seen = [];
hub.watch(() => seen.push(hub.get()));
let backs = 0;
hub.back(() => { backs += 1; });
const rest = async () => { for (let k = 0; k < 20; k++) await null; };
const pass = async (ms) => {
  const end = t + ms;
  for (;;) {
    await rest();
    timers.sort((a, b) => a.at - b.at);
    if (!timers.length || timers[0].at > end) break;
    const next = timers.shift();
    t = next.at;
    next.f();
  }
  t = end;
};
"""


def test_the_bar_is_for_a_hub_that_stays_away(run):
    said = run(
        "connection.ts",
        HUB
        + """
        hub.silent(); // one request lost, the Hub is there
        await pass(1000);
        out.lost = [hub.get(), probes, seen.length, hub.quiet()];
        up = false; hub.silent();
        let waited = false;
        hub.ready().then(() => { waited = true; });
        await pass(4000); // a Hub that restarts for an update
        up = true;
        await pass(3000);
        out.restart = [hub.get(), seen.length, backs, waited];
        up = false; hub.silent();
        await pass(7000);
        out.soon = hub.get();
        await pass(5000);
        out.away = [hub.get(), seen.slice(), hub.answeredAt() < t];
        const before = probes;
        await pass(30000);
        out.asks = probes - before;
        up = true;
        await pass(4000);
        out.back = [hub.get(), backs, seen.slice()];
        await pass(60000);
        out.idle = timers.length;
        """,
    )
    assert said["lost"] == ["ok", 1, 0, False]
    assert said["restart"] == ["ok", 0, 0, True]  # what waited was asked again, and nobody was alarmed
    assert said["soon"] == "ok"
    assert said["away"] == ["away", ["away"], True]
    assert 8 <= said["asks"] <= 11
    assert said["back"] == ["ok", 1, ["away", "ok"]]
    assert said["idle"] == 0
