/**
 * 모델 박스로: a label takes the box a model drew for the same object. Which prediction is of which label the Hub says
 * (``checks``: the pairs its checks count by); here they are followed to the labels as they are now, and a label drawn
 * since is given the free prediction it overlaps. It imports nothing at run time, so node can try it alone.
 */
type Iou = (a: number[], b: number[]) => number;

/** A model's box offered for one of the labels shown. */
export interface Offer {
  at: number; // the label, among those there now
  box: number[]; // the prediction: [class, cx, cy, w, h, …]
  score: number | null;
  who: string; // the model's name
  over: number; // how far the two overlap (1: the label has it)
  covers: boolean; // it takes in a neighbour as well: no box for this label alone
}

export interface Predicted {
  who: string;
  labels: number[][];
  scores: (number | null)[];
  pairs: [number, number, number][]; // (prediction, the label it was compared with, 1: it takes in a neighbour too)
}

const HAS = 0.99; // from here on the label has the model's box already
const MATCH = 0.5;

export const hasIt = (o: Offer) => o.over >= HAS;

/** ``now``: the labels there now; ``where``: for each label the predictions were compared with, its place among them
 * (-1: gone); ``usable``: a label that can take a box (no place to hide); ``least``: from how sure on. */
export function offersOf(p: Predicted, now: number[][], where: number[], least: number, usable: (box: number[]) => boolean, iou: Iou): Offer[] {
  const out: Offer[] = [];
  const taken = new Set<number>();
  const known = new Set(where.filter((at) => at >= 0));
  const sure = (i: number) => p.scores[i] == null || (p.scores[i] as number) >= least;
  const add = (i: number, at: number, covers: boolean) => {
    taken.add(i);
    out.push({ at, box: p.labels[i], score: p.scores[i] ?? null, who: p.who, over: iou(now[at], p.labels[i]), covers });
  };
  for (const [i, j, covers] of p.pairs) {
    const at = where[j] ?? -1;
    if (at < 0 || !p.labels[i] || p.labels[i].length < 5 || !now[at] || !usable(now[at])) taken.add(i);
    else if (sure(i)) add(i, at, covers === 1);
  }
  // labels drawn here: the free prediction that overlaps each most
  now.forEach((label, at) => {
    if (known.has(at) || label.length < 5 || !usable(label)) return;
    let [best, over] = [-1, MATCH];
    p.labels.forEach((b, i) => {
      if (taken.has(i) || b.length < 5 || !sure(i)) return;
      const v = iou(label, b);
      if (v >= over) [best, over] = [i, v];
    });
    if (best >= 0) add(best, at, false);
  });
  return out.sort((a, b) => a.at - b.at);
}

/** One offer for each label: of several models the first one's that has any. */
export function firstOffers(all: Offer[][]): Map<number, Offer> {
  const out = new Map<number, Offer>();
  for (const offers of all) for (const o of offers) if (!out.has(o.at)) out.set(o.at, o);
  return out;
}

/** The label with the model's box: its class stays, and what the prediction has beside the box comes with it. */
export const withBox = (label: number[], o: { box: number[] }) => [label[0], ...o.box.slice(1)];

/** Those one press takes together: not the boxes around two objects, nor what the label has already. */
export const allOffers = (offers: Iterable<Offer>, off: (at: number) => boolean) => [...offers].filter((o) => !o.covers && !hasIt(o) && !off(o.at));

/** How far each side of a label is from the models' box, in pixels: which way it is wrong. */
export function sidesOff(label: number[], model: number[], w: number, h: number): string[] {
  const edges = (b: number[]) => [(b[1] - b[3] / 2) * w, (b[2] - b[4] / 2) * h, (b[1] + b[3] / 2) * w, (b[2] + b[4] / 2) * h];
  const [mine, theirs] = [edges(label), edges(model)];
  return ["왼쪽", "위", "오른쪽", "아래"].flatMap((name, n) => {
    const out = Math.round((mine[n] - theirs[n]) * (n < 2 ? -1 : 1)); // over 0: the label reaches further out
    return Math.abs(out) < 1 ? [] : [`${name} ${Math.abs(out)}px ${out > 0 ? "넘침" : "모자람"}`];
  });
}
