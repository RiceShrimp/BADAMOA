"""검수 in the image view: a run's findings answered one by one or together (``web/src/runFindings.ts``), and labels that
take a model's box (``modelBox.ts``), run by node itself."""

from __future__ import annotations

from test_web_engine import node  # noqa: F401 (fixture)

# the labels as the run was held against them: a car and a bus, and a place hidden for a box it was not sure of
NOW = """
const place = (b) => b[0] < -50, hide = (b) => [-100 + b[0], ...b.slice(1, 5)];
const car = [0, .2, .2, .1, .1], bus = [1, .5, .5, .2, .2], thing = [3, .1, .9, .1, .1], grey = [-101, .8, .8, .1, .1];
const first = [car, bus, thing];
const same = first.map((_, at) => ({at, same: true}));
const now = {boxes: [...first, grey], follow: same, hidden: [[.8, .8, .1, .1]], isPlace: place};
const f = (key, check, kind, at, box, more = {}) =>
  ({key, check, kind, s: .6, at, box, name: null, cls: null, to_cls: null, among_cls: [], ...more});
const all = {
  shift: f("f0", "shifted", "shift", 0, [.22, .2, .12, .1], {cls: 0}),
  cls: f("f1", "reclass", "class", 1, [.5, .5, .2, .2], {cls: 1, to_cls: 0}),
  gap: f("f2", "extra", "missing", null, [.4, .1, .1, .1], {cls: 1}),
  grey: f("u0", "unsure", "unsure", null, [.8, .8, .1, .1], {cls: 0}),
  name: f("u1", "unsure", "name", 2, [.1, .9, .1, .1], {cls: 3, among_cls: [0, 1]}),
  word: f("f3", "extra", "missing", null, [.6, .1, .05, .05], {word: "cart"}),
  fresh: f("l1", "fresh", "fresh", 1, [.5, .5, .2, .2], {cls: 1}),
};
const open = (n) => Object.entries(all).filter(([, x]) => m.isOpen(x, n)).map(([k]) => k);
/** The labels after an answer, each followed as the screen does (here: told, for only one changes at a time). */
const after = (x, answer) => {
  const done = m.answered(x, answer, now, hide);
  if (!done.boxes) return {said: done.said, boxes: null, open: null};
  const follow = first.map((b) => {
    const at = done.boxes.findIndex((n) => !place(n) && n.slice(1, 5).join() === b.slice(1, 5).join());
    return {at, same: at >= 0 && done.boxes[at][0] === b[0]};
  });
  return {said: done.said, boxes: done.boxes, open: open({...now, boxes: done.boxes, follow})};
};
"""


def test_every_answer_is_a_change_of_the_labels_or_a_word(node):  # noqa: F811
    said = node(
        "runFindings.ts",
        NOW
        + """
        return {
          open: open(now),
          box: after(all.shift, {act: "box"}),
          other: after(all.cls, {act: "in", cls: 0}), right: after(all.cls, {act: "keep"}),
          gone: after(all.cls, {act: "out"}), greyed: after(all.cls, {act: "hide"}),
          put: after(all.gap, {act: "in", cls: 1}), nothing: after(all.gap, {act: "out"}),
          cover: after(all.gap, {act: "hide"}),
          unhide: after(all.grey, {act: "in", cls: 0}), left: after(all.grey, {act: "hide"}),
          bare: after(all.grey, {act: "out"}),
          named: after(all.name, {act: "in", cls: 1}), itself: after(all.name, {act: "in", cls: 3}),
        };
        """,
    )
    every = ["shift", "cls", "gap", "grey", "name", "word", "fresh"]
    assert said["open"] == every
    without = lambda *gone: [k for k in every if k not in gone]  # noqa: E731
    car, bus = [0, 0.2, 0.2, 0.1, 0.1], [1, 0.5, 0.5, 0.2, 0.2]
    thing, grey = [3, 0.1, 0.9, 0.1, 0.1], [-101, 0.8, 0.8, 0.1, 0.1]
    # the models' box, the class staying; another class: what else was said of that label is settled with it
    assert said["box"]["boxes"] == [[0, 0.22, 0.2, 0.12, 0.1], bus, thing, grey] and said["box"]["open"] == without("shift")
    assert said["other"]["boxes"] == [car, [0, *bus[1:]], thing, grey]
    assert said["other"]["open"] == without("cls", "fresh") and not said["other"]["said"]
    assert said["right"] == {"said": True, "boxes": None, "open": None}
    assert said["gone"]["boxes"] == [car, thing, grey] and said["gone"]["open"] == without("cls", "fresh")
    assert said["greyed"]["boxes"] == [car, thing, grey, [-99, *bus[1:]]]
    # a place without a label: a label there, a place to hide, or a word that it is nothing
    assert said["put"]["boxes"][-1] == [1, 0.4, 0.1, 0.1, 0.1] and said["put"]["open"] == without("gap")
    assert said["nothing"]["said"] and said["nothing"]["boxes"] is None
    assert said["cover"]["boxes"][-1] == [-99, 0.4, 0.1, 0.1, 0.1] and said["cover"]["open"] == without("gap")
    # hidden by the run: a label takes the place's place; left so by a word; neither label nor hidden
    assert said["unhide"]["boxes"] == [car, bus, thing, [0, 0.8, 0.8, 0.1, 0.1]]
    assert said["unhide"]["open"] == without("grey")
    assert said["left"] == {"said": True, "boxes": None, "open": None}
    assert said["bare"]["boxes"] == [car, bus, thing] and said["bare"]["said"]
    # one that had no name: one of several, or it keeps the one it had
    assert said["named"]["boxes"] == [car, bus, [1, *thing[1:]], grey] and said["named"]["open"] == without("name")
    assert said["itself"] == {"said": True, "boxes": None, "open": None}


def test_all_at_once_and_what_lies_under_the_pointer(node):  # noqa: F811
    said = node(
        "runFindings.ts",
        NOW
        + """
        const list = Object.values(all), keys = (x) => x.map((y) => y.key);
        const at = (x, y) => m.under(list, now, x, y, [.001, .001])?.key ?? null;
        const pair = {...now, boxes: [car, [0, .21, .2, .1, .1]], follow: [{at: 0, same: true}, {at: 1, same: true}]};
        const twice = f("d", "boxes", "double", 0, car.slice(1), {cls: 0});
        return {
          into: keys(m.together(list, now, "in")), out: keys(m.together(list, now, "out")),
          under: [at(.4, .1), at(.8, .8), at(.5, .5), at(.95, .05)],
          double: [m.isOpen(twice, pair), m.isOpen(twice, {...pair, boxes: [car]})],
          drawn: open({...now, boxes: [...now.boxes, [2, .4, .1, .1, .1]]}),
          words: [.9, .6, .1].map(m.doubt),
        };
        """,
    )
    assert said["into"] == ["f2", "u0"]  # what has no class of the dataset, or needs a name, is left for a person
    assert said["out"] == ["f2", "u0", "f3"]
    assert said["under"] == ["f2", "u0", "f1", None]
    assert said["double"] == [True, False]
    assert "gap" not in said["drawn"]  # drawn by hand, of whatever class: answered
    assert said["words"] == ["높음", "보통", "낮음"]


def test_a_label_takes_the_models_box_of_its_object(node):  # noqa: F811
    said = node(
        "modelBox.ts",
        """
        const iou = ([, ax, ay, aw, ah], [, bx, by, bw, bh]) => {
          const w = Math.min(ax + aw / 2, bx + bw / 2) - Math.max(ax - aw / 2, bx - bw / 2);
          const h = Math.min(ay + ah / 2, by + bh / 2) - Math.max(ay - ah / 2, by - bh / 2);
          return w > 0 && h > 0 ? (w * h) / (aw * ah + bw * bh - w * h) : 0;
        };
        // the labels as they are now: the first was moved, the second deleted, one drawn here, one place to hide
        const now = [[0, .3, .3, .2, .2], [2, .7, .2, .1, .1], [1, .6, .6, .2, .2], [-101, .1, .1, .1, .1]];
        const where = [0, -1, 1];
        const p = {
          who: "det v3",
          labels: [
            [0, .31, .3, .2, .2], [1, .9, .9, .1, .1], [2, .7, .2, .1, .1], [5, .61, .6, .2, .2], [0, .1, .1, .1, .1],
          ],
          scores: [.9, .8, .7, .6, .9], pairs: [[0, 0, 1], [1, 1, 0], [2, 2, 0]],
        };
        const list = m.offersOf(p, now, where, .25, (b) => b[0] > -50, iou);
        const sure = m.offersOf(p, now, where, .85, (b) => b[0] > -50, iou);
        const seg = {who: "seg v1", labels: [[0, .3, .31, .2, .2]], scores: [null], pairs: [[0, 0, 0]]};
        const other = m.offersOf(seg, now, where, .5, () => true, iou);
        const shape = [4, .3, .3, .2, .2, .2, .2, .4, .2, .3, .4];
        const both = m.firstOffers([other, list]);
        return {
          list: list.map((o) => [o.at, o.box[0], o.covers, m.hasIt(o)]), sure: sure.map((o) => o.at),
          who: [...both.values()].map((o) => [o.at, o.who]).sort(),
          one: m.allOffers(both.values(), () => false).map((o) => o.at).sort(),
          off: m.allOffers(both.values(), (at) => at === 0).map((o) => o.at),
          taken: m.withBox(now[2], list[2]),
          outline: m.withBox(shape, {box: [9, .5, .5, .1, .1, .4, .4, .5, .4, .5, .5]}),
        };
        """,
    )
    # paired by the Hub (one whose box takes in a neighbour), one that has it already, and by overlap for a drawn one
    assert said["list"] == [[0, 0, True, False], [1, 2, False, True], [2, 5, False, False]]
    assert said["sure"] == [0]
    assert said["who"] == [[0, "seg v1"], [1, "det v3"], [2, "det v3"]]  # the first model's that has any
    assert said["one"] == [0, 2] and said["off"] == [2]
    assert said["taken"] == [1, 0.61, 0.6, 0.2, 0.2]  # its class stays
    assert said["outline"] == [4, 0.5, 0.5, 0.1, 0.1, 0.4, 0.4, 0.5, 0.4, 0.5, 0.5]
