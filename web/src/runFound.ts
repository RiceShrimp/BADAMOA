/**
 * What an 오토라벨 run found on one image, while a person goes through it in 검수: which of it the labels settle by now,
 * and what each answer does to them. The Hub judges the same on what is saved (``findings.judge``); this follows the
 * labels being fixed. It imports nothing at run time, so node can try it alone.
 */

export type RunCheck = "extra" | "missed" | "reclass" | "shifted" | "boxes" | "fresh" | "unsure";

export interface RunFinding {
  key: string; // names it within the run's answer for this image
  check: RunCheck;
  kind: string; // missing · ghost · class · shift · double · size · fresh · unsure · name
  s: number; // how doubtful, 0 to 1
  at: number | null; // which of the image's labels it is about; null: a place without one
  box: number[]; // [cx, cy, w, h]; for ``shift`` the one the models draw
  name: string | null; // the label's class, or the proposed one
  to?: string | null;
  word?: string; // what the models see there, when it is none of the classes
  p?: number | null; // how sure the model was
  was?: string;
  cls: number | null; // the names' numbers among this version's classes; null: it has no such class
  to_cls: number | null;
  among_cls: (number | null)[];
  among?: string[];
}

/** Where a label is now, and whether it is as it was (``followLabels``). */
interface Followed {
  at: number;
  same: boolean;
}

const COVER = 0.5; // a label over a place by this much is a label for it
const SAME = 0.97; // one place

export function overlap([ax, ay, aw, ah]: number[], [bx, by, bw, bh]: number[]): number {
  const w = Math.min(ax + aw / 2, bx + bw / 2) - Math.max(ax - aw / 2, bx - bw / 2);
  const h = Math.min(ay + ah / 2, by + bh / 2) - Math.max(ay - ah / 2, by - bh / 2);
  return w > 0 && h > 0 ? (w * h) / (aw * ah + bw * bh - w * h) : 0;
}
const place = (b: number[]) => b.slice(1, 5);

/** The labels being fixed, as this file needs them: ``boxes`` holds labels and places to hide side by side. */
export interface Now {
  boxes: number[][];
  follow: Followed[]; // each label the run's findings were given for, among ``boxes``
  hidden: number[][]; // the places that were hidden then, [cx, cy, w, h]
  isPlace: (box: number[]) => boolean;
}

/** The label a finding is about, among those there now (-1: it is gone, or there was none). */
export const labelAt = (f: RunFinding, now: Now): number => (f.at === null ? -1 : (now.follow[f.at]?.at ?? -1));

/** The hidden place a finding without a label lies on, among ``boxes`` (-1: none). */
export const placeAt = (f: RunFinding, now: Now): number => now.boxes.findIndex((b) => now.isPlace(b) && overlap(place(b), f.box) >= SAME);

/** Whether the labels as they are now leave a finding open. */
export function isOpen(f: RunFinding, now: Now): boolean {
  if (f.at !== null) {
    const mine = now.follow[f.at];
    if (!mine || mine.at < 0 || !mine.same) return false; // deleted, hidden, moved or given another class
    if (f.kind !== "double") return true;
    const box = place(now.boxes[mine.at]);
    return now.boxes.some((b, i) => i !== mine.at && b.length >= 5 && !now.isPlace(b) && overlap(place(b), box) >= COVER);
  }
  const untouched = new Set(now.follow.filter((g) => g.same).map((g) => g.at));
  const was = now.hidden.some((h) => overlap(h, f.box) >= SAME);
  if (was !== placeAt(f, now) >= 0) return false; // hidden since, or no longer
  return !now.boxes.some(
    (b, i) => b.length >= 5 && !now.isPlace(b) && overlap(place(b), f.box) >= COVER && (b[0] === f.cls || !untouched.has(i)),
  );
}

/** What can be answered: put in (as a class), leave out, hide, take the models' box, or leave as it is by a word. */
export type Answer = { act: "in"; cls: number } | { act: "out" } | { act: "hide" } | { act: "box" } | { act: "keep" };

/** What an answer does: other labels (``boxes``; null: they stay) and whether the finding is settled by a word. */
export function answered(f: RunFinding, answer: Answer, now: Now, hide: (box: number[]) => number[]): { boxes: number[][] | null; said: boolean } {
  const at = labelAt(f, now);
  const swap = (label: number[]) => ({ boxes: now.boxes.map((b, i) => (i === at ? label : b)), said: false });
  const lies = placeAt(f, now);
  const bare = now.boxes.filter((_, i) => i !== lies); // what is there without the place hidden for it
  if (answer.act === "keep") return { boxes: null, said: true };
  if (at >= 0) {
    const label = now.boxes[at];
    if (answer.act === "in") return label[0] === answer.cls ? { boxes: null, said: true } : swap([answer.cls, ...label.slice(1)]);
    if (answer.act === "out") return { boxes: now.boxes.filter((_, i) => i !== at), said: false };
    if (answer.act === "hide") return { boxes: [...now.boxes.filter((_, i) => i !== at), hide(label)], said: false };
    return swap([label[0], ...f.box]);
  }
  if (answer.act === "in") return { boxes: [...bare, [answer.cls, ...f.box]], said: false };
  if (answer.act === "hide") return lies >= 0 ? { boxes: null, said: true } : { boxes: [...now.boxes, hide([f.cls ?? -1, ...f.box])], said: false };
  return lies >= 0 ? { boxes: bare, said: true } : { boxes: null, said: true };
}

/** Those a single key answers together: places without a label. To be put in they need a class of the dataset. */
export const together = (found: RunFinding[], now: Now, to: "in" | "out") =>
  found.filter((f) => f.at === null && isOpen(f, now) && (to === "out" || f.cls !== null));

/** The smallest finding under a point of the picture (shares of it). ``near``: how far beside a box still counts. */
export function under(found: RunFinding[], now: Now, x: number, y: number, near: [number, number]): RunFinding | undefined {
  const boxOf = (f: RunFinding) => {
    const at = labelAt(f, now);
    return at >= 0 ? place(now.boxes[at]) : f.box;
  };
  return found
    .map((f) => ({ f, box: boxOf(f) }))
    .filter(({ box }) => Math.abs(x - box[0]) <= box[2] / 2 + near[0] && Math.abs(y - box[1]) <= box[3] / 2 + near[1])
    .sort((a, b) => a.box[2] * a.box[3] - b.box[2] * b.box[3])[0]?.f;
}

/** 의심 높음 · 보통 · 낮음, as the labelers' own scores are read. */
export const doubt = (s: number) => (s >= 0.8 ? "높음" : s >= 0.5 ? "보통" : "낮음");
