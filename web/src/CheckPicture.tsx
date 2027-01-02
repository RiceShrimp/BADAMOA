import type { ReactNode } from "react";

/*
 * What a check of 검수 picks, drawn: a row of made-up examples over the settings, each marked 걸림 or 안 걸림 at the values
 * chosen, so moving a slider shows what it means. No picture of the dataset is needed. Colours are those of the image view:
 * a label a yellow line, a model's box a blue dashed one.
 */

const LABEL = "var(--pic-label)";
const MODEL = "var(--pic-model)";
const W = 150;
const H = 100;

type Box = [x: number, y: number, w: number, h: number]; // by its centre

const line = ([x, y, w, h]: Box, model = false, word = "", second = false) => (
  <g key={`${x}-${y}-${w}-${model}-${second}`}>
    <rect
      x={x - w / 2}
      y={y - h / 2}
      width={w}
      height={h}
      fill="none"
      stroke={model ? MODEL : LABEL}
      strokeWidth={second ? 1.8 : 2.6}
      strokeDasharray={model ? "6 4" : undefined}
    />
    {word && (
      <text x={model ? x + w / 2 : x - w / 2} y={model ? y + h / 2 + 12 : y - h / 2 - 5} textAnchor={model ? "end" : "start"} fill={model ? MODEL : LABEL}>
        {word}
      </text>
    )}
  </g>
);
const ball = (x: number, y: number, r: number) => <circle cx={x} cy={y} r={r} className="pic-thing" />;
const cube = (x: number, y: number, s: number) => <rect x={x - s / 2} y={y - s / 2} width={s} height={s} rx="4" className="pic-thing" />;

/** How far a box of width ``w`` is moved sideways to overlap the one it was by ``iou``. */
const aside = (w: number, iou: number) => (w * (1 - iou)) / (1 + iou);
const two = (v: number) => v.toFixed(2);

interface Example {
  picture: ReactNode;
  words: string; // the values of this example
  on: boolean;
}

/** The checks with a picture: a model's, by its kind; a rule's, by its id; ``fit``. */
export type Drawn = "extra" | "reclass" | "missed" | "shifted" | "fit" | "duplicate" | "class_overlap" | "tiny" | "huge";

/** ``value`` · ``second``: the settings as they stand (what each is depends on the check). */
function examples(check: Drawn, value: number, second = 0): Example[] {
  const at = (v: number) => Math.round(v * 1000);
  switch (check) {
    case "extra": // how sure
      return [0.98, 0.92, 0.75, 0.45].map((sure) => ({
        picture: [ball(75, 48, 24), line([75, 48, 52, 52], true, two(sure))],
        words: `신뢰도 ${two(sure)}`,
        on: at(sure) >= at(value),
      }));
    case "reclass": // how sure, and how much the two boxes overlap
      return ([[0.97, 0.98], [0.97, 0.8], [0.82, 0.98], [0.6, 0.98]] as const).map(([iou, sure]) => ({
        picture: [cube(80, 50, 44), line([80 - aside(50, iou), 50, 50, 50], false, "동그라미"), line([80, 50, 50, 50], true, "네모")],
        words: `신뢰도 ${two(sure)} · IoU ${two(iou)}`,
        on: at(sure) >= at(value) && at(iou) >= at(second),
      }));
    case "missed": // the most any of the model's boxes overlaps it
      return [0, 0.08, 0.25, 0.45].map((iou) => ({
        picture: iou
          ? [ball(92, 52, 20), line([92 - aside(46, iou), 50, 46, 46]), line([92, 52, 46, 46], true)]
          : [ball(116, 60, 17), line([44, 48, 46, 46]), line([116, 60, 38, 38], true)],
        words: iou ? `가장 가까운 모델 박스 IoU ${two(iou)}` : "모델 박스가 없음",
        on: at(iou) < at(value),
      }));
    case "shifted": // how much the two overlap, and how sure the model is of its own
      return ([[0.45, 0.95], [0.62, 0.86], [0.62, 0.55], [0.78, 0.92], [0.92, 0.97]] as const).map(([iou, sure]) => ({
        picture: [ball(84, 48, 26), line([84 - aside(54, iou), 48, 54, 54]), line([84, 48, 54, 54], true, two(sure))],
        words: `IoU ${two(iou)} · 신뢰도 ${two(sure)}`,
        on: at(iou) < at(value) && at(sure) >= at(second),
      }));
    case "fit": // how far one side is off, a share of the object
      return [0.03, 0.08, 0.16, 0.32].map((off) => ({
        picture: [ball(70, 50, 27), line([70, 50, 56, 56], true), line([70.8, 50.6, 57, 56], true, "", true), line([70 + 28 * off, 50, 56 * (1 + off), 56])],
        words: `오른쪽 변이 ${Math.round(off * 100)}% 어긋남`,
        on: at(off) > at(value),
      }));
    case "duplicate":
    case "class_overlap":
      return [0.98, 0.93, 0.85, 0.6].map((iou) => ({
        picture: [
          ball(80, 52, 25),
          line([80, 52, 54, 54], false, check === "class_overlap" ? "동그라미" : ""),
          <g key="other" className="pic-other">
            {line([80 - aside(54, iou), 52, 54, 54])}
          </g>,
          ...(check === "class_overlap" ? [<text key="name" x="107" y="92" textAnchor="end" fill={LABEL}>네모</text>] : []),
        ],
        words: `IoU ${two(iou)}`,
        on: at(iou) >= at(value),
      }));
    case "tiny": // pixels
      return [1.5, 2.5, 4.5, 9, 20].map((side) => ({
        picture: [line([75, 50, 46, Math.max(3, side * 2.4)]), <text key="px" x="75" y={50 + Math.max(3, side * 2.4) / 2 + 15} textAnchor="middle" fill="currentColor">{side}px</text>],
        words: `세로 ${side}픽셀`,
        on: side < value,
      }));
    case "huge": // a share of the image
      return [0.995, 0.97, 0.88, 0.5].map((share) => ({
        picture: [line([W / 2, H / 2, W * Math.sqrt(share) - 4, H * Math.sqrt(share) - 4])],
        words: `이미지의 ${+(share * 100).toFixed(1)}%`,
        on: at(share) >= at(value),
      }));
  }
}

export function CheckPicture({ check, value, second }: { check: Drawn; value: number; second?: number }) {
  const rows = examples(check, value, second);
  const byModel = ["extra", "reclass", "missed", "shifted", "fit"].includes(check);
  return (
    <figure className="check-picture">
      <figcaption className="muted small">
        <span className="pic-key label">라벨</span>
        {byModel && <span className="pic-key model">모델 박스</span>}
        <span>기준을 바꾸면 예시도 함께 바뀝니다</span>
      </figcaption>
      <div className="pic-row">
        {rows.map((one) => (
          <div key={one.words} className={`pic-one ${one.on ? "on" : ""}`}>
            <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
              {one.picture}
            </svg>
            <span className="small num">{one.words}</span>
            <span className="tag">{one.on ? "걸림" : "안 걸림"}</span>
          </div>
        ))}
      </div>
    </figure>
  );
}
