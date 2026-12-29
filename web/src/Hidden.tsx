import { useId } from "react";

/**
 * Places to hide ("가릴 곳"): something is there nobody could tell for sure, so trainings get the image with the
 * place painted grey. Here they are hatched grey over the image, so one still sees what is under them.
 */

/** While fixing, a place is kept among the labels as a box of class ``PLACE + its class`` (``PLACE - 1``: of none). */
const PLACE = -1_000_000;
export const NO_CLASS = PLACE - 1;
export const isPlace = (box: number[]) => box[0] < PLACE / 2;
export const toPlace = (box: number[], cls = box[0]) => [PLACE + cls, ...box.slice(1, 5)];
/** The class a place was thought to be of (-1: none). */
export const placeClass = (box: number[]) => box[0] - PLACE;
export const PLACE_COLOR = "#8b929c";
export const PLACE_NAME = "가릴 곳";

/** Labels and places as the screen that fixes them holds them, and apart as they are saved. */
export const together = (labels: number[][], hidden: number[][]) => [...labels, ...hidden.map((b) => toPlace(b))];
export const labelsOf = (boxes: number[][]) => boxes.filter((b) => !isPlace(b));
export const placesOf = (boxes: number[][]) => boxes.filter(isPlace).map((b) => [placeClass(b), ...b.slice(1, 5)]);

/** How many places came and went from ``before`` to ``after`` (the same place in both is neither). */
export function placeChanges(before: number[][], after: number[][]): { added: number; removed: number } {
  const left = [...after];
  let removed = 0;
  for (const old of before) {
    const at = left.findIndex((b) => b[0] === old[0] && b.slice(1, 5).every((v, i) => Math.abs(v - old[i + 1]) < 1e-4));
    if (at < 0) removed += 1;
    else left.splice(at, 1);
  }
  return { added: left.length, removed };
}

/** The hatching, for an svg whose units are the image's pixels. ``line``: its stroke, in those. */
export function Places({ places, width, height, line, lit }: { places: number[][]; width: number; height: number; line: number; lit?: number | null }) {
  const id = useId();
  if (places.length === 0) return null;
  const gap = line * 5;
  return (
    <g className="hidden-places">
      <defs>
        <pattern id={id} width={gap} height={gap} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={gap} height={gap} fill="rgb(124 116 104 / 0.55)" />
          <line x1={0} y1={0} x2={0} y2={gap} stroke="rgb(255 255 255 / 0.65)" strokeWidth={line * 1.4} />
        </pattern>
      </defs>
      {places.map((b, i) => (
        <rect
          key={i}
          x={(b[1] - b[3] / 2) * width}
          y={(b[2] - b[4] / 2) * height}
          width={b[3] * width}
          height={b[4] * height}
          fill={`url(#${id})`}
          stroke={lit === i ? "#fff" : "rgb(60 56 50 / 0.9)"}
          strokeWidth={lit === i ? line * 2 : line}
        />
      ))}
    </g>
  );
}
