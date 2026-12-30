import { inkOn } from "./InferPicture";
import { classColor } from "./catalogTypes";
import type { ResultItem } from "./engine";

export const ASK = "#d63ad6"; // a label that was there and needs a name: like no class

export interface Drawn {
  key: string;
  box: number[]; // [cx, cy, w, h], shares of the picture
  label: number | null;
  tag?: string;
  dashed?: boolean;
  colour?: string;
  lit?: boolean;
}

/** Boxes over a picture. ``line``: a stroke's width in the picture's pixels; ``cover``: the picture is cut to its frame. */
export function Boxes({ width, height, boxes, line, cover = false }: { width: number; height: number; boxes: Drawn[]; line: number; cover?: boolean }) {
  const font = line * 7;
  return (
    <svg className="engine-boxes" viewBox={`0 0 ${width || 1} ${height || 1}`} preserveAspectRatio={cover ? "xMidYMid slice" : "none"} aria-hidden="true">
      {boxes.map((b) => {
        const colour = b.colour ?? classColor(b.label ?? 0);
        const [x, y, w, h] = [(b.box[0] - b.box[2] / 2) * width, (b.box[1] - b.box[3] / 2) * height, b.box[2] * width, b.box[3] * height];
        const wide = [...(b.tag ?? "")].reduce((t, c) => t + (c.charCodeAt(0) > 0x2e80 ? 1 : 0.58), 0) * font + font * 0.6;
        const top = y >= font * 1.35 ? y - font * 1.35 : y;
        const left = Math.max(0, Math.min(x, width - wide));
        return (
          <g key={b.key}>
            <rect x={x} y={y} width={w} height={h} fill={colour} fillOpacity={b.lit ? 0.18 : 0} stroke={colour} strokeWidth={line * (b.lit ? 2.6 : 1.7)} strokeDasharray={b.dashed ? `${line * 5} ${line * 3.4}` : undefined} />
            {b.tag && (
              <>
                <rect x={left} y={top} width={wide} height={font * 1.35} fill={colour} />
                <text x={left + font * 0.3} y={top + font} fontSize={font} fill={inkOn(colour)}>
                  {b.tag}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** What a run found on an image, to be drawn: its labels (as a person decided them, where one did), and dashed the boxes
 * it was not sure of. ``names``: with the names and how sure it was on each box. */
export function drawnOf(item: ResultItem, names?: string[]): Drawn[] {
  const { row, decision } = item;
  const sure = (v: number | null | undefined) => (v != null && v > 0 ? ` ${Math.round(v * 100)}%` : "");
  const labels = (decision?.labels ?? row.labels ?? []).map((b, i): Drawn => {
    return { key: `l${i}`, box: b.slice(1, 5), label: b[0], tag: names && `${names[b[0]] ?? ""}${decision ? "" : sure(row.scores?.[i])}` };
  });
  const open = (row.unsure ?? []).map((b, i) => ({ b, i })).filter(({ i }) => !decision || decision.open?.includes(i));
  return [
    ...labels,
    ...open.map(({ b, i }): Drawn => {
      const was = row.was?.[i];
      return { key: `u${i}`, box: b.slice(1, 5), label: b[0], dashed: true, colour: was ? ASK : undefined, tag: names && (was ? `${was}?` : `${names[b[0]] ?? ""}?${sure(b[5])}`) };
    }),
  ];
}
