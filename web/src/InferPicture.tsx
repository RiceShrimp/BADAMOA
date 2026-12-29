import { type PointerEvent as ReactPointerEvent, type ReactNode, type RefObject, useCallback, useEffect, useRef, useState } from "react";
import { classColor, keypointsOf, sameTask } from "./catalogTypes";
import { Places } from "./Hidden";
import { type Found, type InferModel, type Shown, nameOf } from "./inferTypes";

/** Where every picture side by side is looked at: how far in, and which point of the picture is in the middle. */
export interface View {
  zoom: number;
  x: number; // 0..1 of the picture
  y: number;
}
export const WHOLE: View = { zoom: 1, x: 0.5, y: 0.5 };
const MAX_ZOOM = 24;

const inside = (v: View): View => {
  const half = 0.5 / v.zoom;
  return { zoom: v.zoom, x: Math.min(1 - half, Math.max(half, v.x)), y: Math.min(1 - half, Math.max(half, v.y)) };
};

/**
 * A picture (or a video's canvas) with what a model found over it. The wheel zooms at the pointer, a drag moves; the
 * view is the caller's, so pictures side by side move together.
 */
export function Stage({
  width,
  height,
  view,
  onView,
  children,
  overlay,
  label,
}: {
  width: number;
  height: number;
  view: View;
  onView: (v: View) => void;
  children: ReactNode; // the picture itself, filling the frame
  overlay: (px: number) => ReactNode; // px: picture pixels one screen pixel covers
  label: string;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(0);
  const latest = useRef(view);
  latest.current = view;
  useEffect(() => {
    const el = frame.current;
    if (!el) return;
    const watch = new ResizeObserver(() => setWide(el.clientWidth));
    watch.observe(el);
    const wheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.shiftKey && latest.current.zoom === 1 && e.deltaY > 0) return; // nothing to zoom out of: the page scrolls
      e.preventDefault();
      const box = el.getBoundingClientRect();
      const now = latest.current;
      const zoom = Math.min(MAX_ZOOM, Math.max(1, now.zoom * Math.exp(-e.deltaY * 0.0018)));
      const px = (e.clientX - box.left) / box.width - 0.5;
      const py = (e.clientY - box.top) / box.height - 0.5;
      onView(inside({ zoom, x: now.x + px / now.zoom - px / zoom, y: now.y + py / now.zoom - py / zoom }));
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => {
      watch.disconnect();
      el.removeEventListener("wheel", wheel);
    };
  }, [onView]);

  const grab = useRef<{ x: number; y: number; from: View } | null>(null);
  const down = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (view.zoom === 1 || e.button !== 0) return;
    grab.current = { x: e.clientX, y: e.clientY, from: view };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: ReactPointerEvent<HTMLDivElement>) => {
    const g = grab.current;
    const box = frame.current?.getBoundingClientRect();
    if (!g || !box) return;
    onView(inside({ zoom: g.from.zoom, x: g.from.x - (e.clientX - g.x) / box.width / g.from.zoom, y: g.from.y - (e.clientY - g.y) / box.height / g.from.zoom }));
  };
  const up = () => {
    grab.current = null;
  };
  const shift = `translate(${(0.5 - view.x * view.zoom) * 100}%, ${(0.5 - view.y * view.zoom) * 100}%) scale(${view.zoom})`;
  return (
    <div
      ref={frame}
      className={`infer-stage ${view.zoom > 1 ? "zoomed" : ""}`}
      style={{ aspectRatio: `${width || 16} / ${height || 9}`, maxWidth: height ? `calc(68vh * ${width / height})` : undefined }}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onDoubleClick={() => onView(WHOLE)}
      role="group"
      aria-label={label}
    >
      <div className="infer-canvas" style={{ transform: shift }}>
        {children}
        {wide > 0 && width > 0 && overlay(width / wide / view.zoom)}
      </div>
    </div>
  );
}

/** Which colour a class of a model is: its number in the model. The same name in another model keeps the first's. */
export function useColours(models: InferModel[]): (model: InferModel, id: number) => string {
  const first = models[0];
  return useCallback(
    (model: InferModel, id: number) => {
      const same = first && first !== model ? first.classes.indexOf(model.classes[id] ?? "") : -1;
      return classColor(same >= 0 ? same : first && first !== model ? first.classes.length + id : id);
    },
    [first],
  );
}

const FONT = 13; // screen pixels, whatever the zoom

/** A class's colour (``hsl(h s% l%)`` or ``#rrggbb``) as red, green, blue from 0 to 1. */
export function rgbOf(colour: string): number[] {
  const hsl = /^hsl\(([\d.]+)[ ,]+([\d.]+)%[ ,]+([\d.]+)%/.exec(colour);
  if (!hsl) return [0, 2, 4].map((i) => parseInt(colour.slice(1 + i, 3 + i), 16) / 255);
  const [h, s, l] = [Number(hsl[1]), Number(hsl[2]) / 100, Number(hsl[3]) / 100];
  return [0, 8, 4].map((n) => {
    const k = (n + h / 30) % 12;
    return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  });
}

/** Black or white, whichever reads better on a class's colour. */
export function inkOn(colour: string): string {
  const [r, g, b] = rgbOf(colour).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.32 ? "#10161f" : "#fff";
}

/** The found objects: boxes, outlines or keypoints with their name tags; the labels of the dataset dashed white. */
export function Shapes({
  width,
  height,
  px,
  model,
  found,
  shown,
  colour,
  truth,
  lit,
}: {
  width: number;
  height: number;
  px: number;
  model: InferModel;
  found: Found[];
  shown: Shown;
  colour: (id: number) => string;
  truth?: { labels: number[][]; task: string; hidden?: number[][] } | null;
  lit?: number | null;
}) {
  const box = (b: number[]) => ({ x: (b[1] - b[3] / 2) * width, y: (b[2] - b[4] / 2) * height, width: b[3] * width, height: b[4] * height });
  const outline = (b: number[]) => {
    const points: string[] = [];
    for (let i = 5; i + 1 < b.length; i += 2) points.push(`${b[i] * width},${b[i + 1] * height}`);
    return points.join(" ");
  };
  const segment = sameTask(model.task, "segment");
  const pose = sameTask(model.task, "pose");
  const font = FONT * px;
  const order = [...found.keys()].reverse();
  const dim = (i: number) => (lit !== null && lit !== undefined && lit !== i ? 0.25 : 1);
  return (
    <svg className="infer-shapes" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      {truth?.hidden && <Places places={truth.hidden} width={width} height={height} line={1.6 * px} />}
      {truth?.labels.map((b, i) => {
        const traced = sameTask(truth.task, "segment") && b.length >= 11;
        const line = { fill: "none" };
        const dashes = `${6 * px} ${4 * px}`;
        return (
          <g key={`t${i}`} className="infer-truth">
            {traced ? (
              <>
                <polygon points={outline(b)} {...line} stroke="rgb(0 0 0 / 0.6)" strokeWidth={4 * px} />
                <polygon points={outline(b)} {...line} stroke="#fff" strokeWidth={2 * px} strokeDasharray={dashes} />
              </>
            ) : (
              <>
                <rect {...box(b)} {...line} stroke="rgb(0 0 0 / 0.6)" strokeWidth={4 * px} />
                <rect {...box(b)} {...line} stroke="#fff" strokeWidth={2 * px} strokeDasharray={dashes} />
              </>
            )}
          </g>
        );
      })}
      {/* the least sure first, so the surest lie on top; every name tag over every box, or a filled box hides it */}
      {order.map((i) => {
        const { label } = found[i];
        const c = colour(label[0]);
        const traced = segment && label.length >= 11;
        return (
          <g key={i} opacity={dim(i)}>
            {traced ? (
              <polygon points={outline(label)} fill={c} fillOpacity={shown.fill ? 0.35 : 0} stroke={c} strokeWidth={2.5 * px} />
            ) : (
              <rect {...box(label)} fill={c} fillOpacity={shown.fill ? 0.22 : 0} stroke={c} strokeWidth={2.5 * px} />
            )}
            {pose &&
              keypointsOf(label).map(([x, y, seen], k) =>
                seen ? <circle key={k} cx={x * width} cy={y * height} r={3.5 * px} fill={c} stroke="#fff" strokeWidth={1.2 * px} /> : null,
              )}
          </g>
        );
      })}
      {order.map((i) => {
        const { label, score } = found[i];
        const c = colour(label[0]);
        const r = box(label);
        const text = shown.tag === "none" ? "" : `${nameOf(model, label[0])}${shown.tag === "both" && score !== null ? ` ${Math.round(score * 100)}%` : ""}`;
        const wide = [...text].reduce((w, ch) => w + (ch.charCodeAt(0) > 0x2e80 ? 1 : 0.58), 0) * font + font * 0.6;
        const tall = font * 1.35;
        const top = r.y >= tall ? r.y - tall : Math.min(r.y, height - tall); // no room above: inside the box
        const left = Math.max(0, Math.min(r.x, width - wide));
        return (
          <g key={i} opacity={dim(i)} data-box={i}>
            <rect {...r} fill="none" />
            {text && (
              <>
                <rect x={left} y={top} width={wide} height={tall} fill={c} />
                <text x={left + font * 0.3} y={top + font * 1.02} fontSize={font} fill={inkOn(c)}>
                  {text}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** The same drawing on a canvas at the picture's own size, to download ("그림 받기"). */
export function paint(
  canvas: HTMLCanvasElement,
  picture: CanvasImageSource,
  width: number,
  height: number,
  model: InferModel,
  found: Found[],
  shown: Shown,
  colour: (id: number) => string,
): void {
  canvas.width = width;
  canvas.height = height;
  const pen = canvas.getContext("2d");
  if (!pen) return;
  pen.drawImage(picture, 0, 0, width, height);
  const line = Math.max(2, Math.round(Math.max(width, height) / 500));
  const font = Math.max(12, Math.round(Math.max(width, height) / 70));
  pen.font = `600 ${font}px "Pretendard", system-ui, "Malgun Gothic", sans-serif`;
  pen.textBaseline = "middle";
  const least = [...found].reverse();
  for (const { label } of least) {
    const c = colour(label[0]);
    const x = (label[1] - label[3] / 2) * width;
    const y = (label[2] - label[4] / 2) * height;
    pen.strokeStyle = pen.fillStyle = c;
    pen.lineWidth = line;
    pen.beginPath();
    if (sameTask(model.task, "segment") && label.length >= 11) {
      for (let i = 5; i + 1 < label.length; i += 2) pen.lineTo(label[i] * width, label[i + 1] * height);
      pen.closePath();
    } else pen.rect(x, y, label[3] * width, label[4] * height);
    if (shown.fill) {
      pen.globalAlpha = 0.25;
      pen.fill();
      pen.globalAlpha = 1;
    }
    pen.stroke();
    if (sameTask(model.task, "pose")) {
      for (const [px, py, seen] of keypointsOf(label)) {
        if (!seen) continue;
        pen.beginPath();
        pen.arc(px * width, py * height, line * 1.6, 0, 7);
        pen.fill();
      }
    }
  }
  for (const { label, score } of shown.tag === "none" ? [] : least) {
    // every name tag over every box
    const c = colour(label[0]);
    const x = (label[1] - label[3] / 2) * width;
    const y = (label[2] - label[4] / 2) * height;
    pen.fillStyle = c;
    const text = `${nameOf(model, label[0])}${shown.tag === "both" && score !== null ? ` ${Math.round(score * 100)}%` : ""}`;
    const wide = pen.measureText(text).width + font * 0.6;
    const tall = font * 1.4;
    const top = y >= tall ? y - tall : y;
    const left = Math.max(0, Math.min(x, width - wide));
    pen.fillRect(left, top, wide, tall);
    pen.fillStyle = inkOn(c);
    pen.fillText(text, left + font * 0.3, top + tall / 2);
  }
}

export type PictureRef = RefObject<HTMLImageElement | null>;
