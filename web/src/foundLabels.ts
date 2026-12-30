/**
 * What 검수 found on an image is kept as "the labels number 3 and 7". Once a label is deleted, moved or added those
 * numbers belong to other labels. Here the labels the checks saw are followed among the labels as they are now, and
 * each finding is judged again on those: still open, or dealt with (deleted, changed, or solved with its partner).
 */
import { isPlace } from "./Hidden";

/** Where a label is now (-1: deleted), and whether it is just as it was. */
export interface Followed {
  at: number;
  same: boolean;
}
export type FoundState = "open" | "gone" | "changed" | "solved";

const SAME = 1e-4; // saved labels are rounded: under a pixel
const MATCH = 0.5; // a label moved or resized is still the one that overlaps this much
const ROUNDING = 0.002; // what rounding can make of an overlap that was just at the limit

/** Overlap of two boxes [class, cx, cy, w, h, …] (intersection over union). */
export function iou(a: number[], b: number[]): number {
  const [, ax, ay, aw, ah] = a;
  const [, bx, by, bw, bh] = b;
  const w = Math.min(ax + aw / 2, bx + bw / 2) - Math.max(ax - aw / 2, bx - bw / 2);
  const h = Math.min(ay + ah / 2, by + bh / 2) - Math.max(ay - ah / 2, by - bh / 2);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (aw * ah + bw * bh - w * h);
}

const sameLabel = (a: number[] | undefined, b: number[] | undefined) =>
  Boolean(a && b && a.length === b.length && a[0] === b[0] && a.every((v, i) => i === 0 || Math.abs(v - b[i]) < SAME));

/** Each label of ``before`` among the labels ``after``: no two of them on the same one, so of two equal labels of
 * which one was deleted, one is gone. */
export function followLabels(before: number[][], after: number[][]): Followed[] {
  const out: Followed[] = before.map(() => ({ at: -1, same: false }));
  const used = new Set<number>();
  const take = (i: number, at: number, same: boolean) => {
    out[i] = { at, same };
    used.add(at);
  };
  // what was not touched: at its old number (nearly always), or moved up when one before it was deleted
  before.forEach((b, i) => sameLabel(b, after[i]) && take(i, i, true));
  before.forEach((b, i) => {
    if (out[i].at >= 0) return;
    const at = after.findIndex((a, j) => !used.has(j) && sameLabel(b, a));
    if (at >= 0) take(i, at, true);
  });
  // what was changed: the label that overlaps it most, of those that are no other label's
  const left = before.map((_, i) => i).filter((i) => out[i].at < 0);
  const free = after.map((_, j) => j).filter((j) => !used.has(j));
  const pairs: [number, number, number][] = [];
  for (const i of left)
    for (const j of free) if (before[i].length >= 5 && after[j].length >= 5) pairs.push([iou(before[i], after[j]), i, j]);
  pairs.sort((p, q) => q[0] - p[0]);
  for (const [overlap, i, j] of pairs) {
    if (overlap < MATCH) break;
    if (out[i].at < 0 && !used.has(j)) take(i, j, false);
  }
  // an image's class (no box): another one in its place
  for (const i of left) {
    if (before[i].length >= 5) continue;
    const j = free.find((k) => !used.has(k) && after[k].length < 5);
    if (j !== undefined) take(i, j, false);
  }
  return out;
}

/** What became of a label a check flagged. The box checks (``limit``: the threshold they were asked for) are judged
 * again on the labels as they are now; the others only say whether the label is still as it was. */
export function foundState(
  check: string,
  limit: number | undefined,
  now: Followed | undefined,
  labels: number[][],
  width: number,
  height: number,
): FoundState {
  if (!now || now.at < 0) return "gone";
  const mine = labels[now.at];
  if (isPlace(mine)) return "changed"; // hidden from trainings: no label any more
  if (limit !== undefined && mine.length >= 5) {
    const partner = (other: (cls: number) => boolean) =>
      labels.some((b, k) => k !== now.at && b.length >= 5 && !isPlace(b) && other(b[0]) && iou(mine, b) >= limit - ROUNDING);
    const open =
      check === "duplicate"
        ? partner((cls) => cls === mine[0])
        : check === "class_overlap"
          ? partner((cls) => cls !== mine[0])
          : check === "tiny"
            ? Math.min(mine[3] * width, mine[4] * height) < limit
            : check === "huge"
              ? mine[3] * mine[4] >= limit
              : now.same;
    if (open) return "open";
    return now.same ? (check === "tiny" || check === "huge" ? "open" : "solved") : "changed";
  }
  return now.same ? "open" : "changed";
}

/** A model's box no label had: a label drawn or taken there since has it now. */
export function nowLabelled(box: number[], labels: number[][], followed: Followed[]): boolean {
  const untouched = new Set(followed.filter((f) => f.same).map((f) => f.at));
  if (box.length < 5) return labels.some((b, j) => !untouched.has(j) && b[0] === box[0]);
  return labels.some((b, j) => !untouched.has(j) && b.length >= 5 && iou(box, b) >= MATCH && (isPlace(b) || b[0] === box[0]));
}
