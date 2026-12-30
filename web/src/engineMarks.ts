/**
 * One image of a labeler's result while a person looks through it. Everything that can be decided about is a mark: the
 * labels, the unsure boxes, the places a finding says a label is missing. What was decided is kept for the whole image
 * (``Decision``): its labels and its places to hide; null is the image as the run left it.
 */
import type { Decision, Finding, ResultItem } from "./engine";

export type MarkState = "in" | "out" | "hide"; // a label · none · a place to hide

export interface Mark {
  key: string;
  kind: "label" | "unsure" | "gap" | "added"; // gap: a finding's place without a label; added: only in the decision
  at: number; // which of its kind on the image
  label: number | null;
  box: number[]; // [cx, cy, w, h]
  state: MarkState;
  open: boolean; // nobody said anything about it yet
  first: { label: number | null; box: number[]; state: MarkState };
  oneOf: number[] | null; // a label that was there and may be one of these: a person has to say which
  was: string | null; // the class it had
  score: number | null;
  original: boolean; // it was there before the run
}

const SAME = 0.97; // overlap from which two boxes are one place
const ROUNDED = 2e-6;

/** Intersection over union. (Written out here: this file imports nothing at run time, so node can try it alone.) */
function overlap([ax, ay, aw, ah]: number[], [bx, by, bw, bh]: number[]): number {
  const w = Math.min(ax + aw / 2, bx + bw / 2) - Math.max(ax - aw / 2, bx - bw / 2);
  const h = Math.min(ay + ah / 2, by + bh / 2) - Math.max(ay - ah / 2, by - bh / 2);
  return w > 0 && h > 0 ? (w * h) / (aw * ah + bw * bh - w * h) : 0;
}
const samePlace = (a: number[], b: number[]) => overlap(a, b) >= SAME;
const equal = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]) < ROUNDED);

/** A label that was there and still needs a name. It is never named by itself. */
export const needsName = (m: Mark) => m.open && m.oneOf !== null;
export const touched = (m: Mark) =>
  m.state !== m.first.state || m.label !== m.first.label || m.box !== m.first.box || (m.oneOf !== null && !m.open);

/** The image's marks, as the run left them or as decided. ``hides``: whether unsure boxes nobody decides about are
 * hidden from trainings; the image's own word (``paint_unsure``) comes first. */
export function marksOf(item: ResultItem, hides: boolean): Mark[] {
  const { row, decision } = item;
  if (row.error && !decision) return [];
  const left = decision ? [...decision.labels] : [];
  const take = (box: number[]) => {
    const at = left.findIndex((l) => samePlace(l.slice(1, 5), box));
    return at < 0 ? null : left.splice(at, 1)[0];
  };
  const out: Mark[] = [];
  const add = (mark: Pick<Mark, "kind" | "at" | "label" | "box"> & Partial<Mark>, state: MarkState) => {
    const m: Mark = {
      key: `${mark.kind}${mark.at}`,
      oneOf: null,
      was: null,
      score: null,
      original: false,
      ...mark,
      state,
      open: mark.kind === "unsure" && !decision,
      first: { label: mark.label, box: mark.box, state },
    };
    if (decision) {
      // a label may have been given the box a finding proposed
      const moved = m.kind === "label" ? item.findings.filter((f) => f.kind === "shift" && f.label === m.at).map((f) => f.box) : [];
      let kept: number[] | null = null;
      for (const box of [m.box, ...moved]) if ((kept = take(box))) break;
      if (kept) {
        const box = kept.slice(1, 5);
        Object.assign(m, { state: "in", label: kept[0], box: equal(box, m.box) ? m.box : box });
      } else m.state = decision.hide.some((h) => samePlace(h, m.box)) ? "hide" : "out";
      if (m.oneOf && m.state === "hide") m.open = !decision.open || decision.open.includes(m.at);
    }
    out.push(m);
  };
  (row.labels ?? []).forEach((b, at) =>
    add({ kind: "label", at, label: b[0], box: b.slice(1, 5), score: row.scores?.[at] ?? null, original: row.by?.[at] === "original" }, "in"),
  );
  const hidden = row.paint_unsure ?? hides;
  (row.unsure ?? []).forEach((b, at) => {
    const oneOf = row.among?.[at] ?? null;
    add({ kind: "unsure", at, label: b[0], box: b.slice(1, 5), score: b[5], oneOf, was: row.was?.[at] ?? null }, hidden || oneOf ? "hide" : "out");
  });
  item.findings.forEach((f, at) => {
    if ((f.kind === "missing" || f.kind === "new") && f.label === null && !out.some((m) => samePlace(m.first.box, f.box)))
      add({ kind: "gap", at, label: f.to, box: f.box, score: f.score }, "out");
  });
  left.forEach((l, at) => {
    const box = l.slice(1, 5);
    out.push({
      key: `added${at}`, kind: "added", at, label: l[0], box, state: "in", open: false, first: { label: l[0], box, state: "out" },
      oneOf: null, was: null, score: null, original: false,
    }); // prettier-ignore
  });
  return out;
}

const rounded = (box: number[]) => box.map((v) => Math.round(v * 1e6) / 1e6);

/** The marks as they are kept, or null when all is as the run left it. ``said``: a person settled something that was
 * open, which counts also when it comes out as the run had it. */
export function decisionOf(item: ResultItem, marks: Mark[], said = false): Decision | null {
  if (!said && !marks.some(touched)) return null;
  const own = (item.row.hide ?? []).filter((h) => !marks.some((m) => samePlace(m.first.box, h)));
  const open = marks.filter((m) => needsName(m) && m.state === "hide").map((m) => m.at);
  return {
    labels: marks.filter((m) => m.state === "in" && m.label !== null).map((m) => [m.label as number, ...rounded(m.box)]),
    hide: [...own, ...marks.filter((m) => m.state === "hide").map((m) => rounded(m.first.box))],
    ...(open.length ? { open } : {}),
  };
}

/** The places to hide the run asked for itself, which no mark stands for. */
export const ownHides = (item: ResultItem, marks: Mark[]): number[][] =>
  (item.decision ? item.decision.hide : (item.row.hide ?? [])).filter((h) => !marks.some((m) => samePlace(m.first.box, h)));

/** The mark a finding is about. */
export const markOf = (f: Finding, marks: Mark[]) =>
  marks.find((m) => (f.label !== null ? m.kind === "label" && m.at === f.label : samePlace(m.first.box, f.box)));

/** What a finding proposes, as a change of its mark; null: a person has to pick the label. */
export function fixOf(f: Finding, mark: Mark): Partial<Mark> | null {
  if (f.kind === "missing" || f.kind === "new") {
    const label = f.to ?? (mark.oneOf ? null : mark.label);
    return label === null ? null : { state: "in", label };
  }
  if (f.kind === "class" && f.to !== null) return { state: "in", label: f.to };
  if (f.kind === "shift") return { state: "in", box: f.box };
  return { state: "out" };
}
