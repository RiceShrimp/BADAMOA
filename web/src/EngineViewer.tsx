import { type PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { Places } from "./Hidden";
import { inkOn } from "./InferPicture";
import { classColor } from "./catalogTypes";
import { type Decision, FINDING, type Finding, type ResultItem, count, message } from "./engine";
import { type Mark, decisionOf, fixOf, markOf, marksOf, needsName, ownHides, touched } from "./engineMarks";
import { Icon } from "./ui";

export const ASK = "#d63ad6"; // a label that was there and needs a name: like no class
const OFF = "#9aa4b2";
const MAX_ZOOM = 16;
const FONT = 13; // screen pixels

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

/**
 * One image of a result, large: what the run found and is not sure of, the labels that were there and what may be wrong
 * with them, each to be put in, taken out, hidden from trainings or given another name. A decision is kept at once.
 */
export function EngineViewer({
  at,
  total,
  items,
  names,
  hides,
  need,
  onAt,
  onDecide,
  problem,
  onClose,
}: {
  at: number;
  total: number;
  items: Record<number, ResultItem>;
  names: string[];
  hides: boolean;
  need: (at: number) => Promise<ResultItem | undefined>;
  onAt: (at: number) => void;
  onDecide: (at: number, decision: Decision | null) => void;
  problem: string;
  onClose: () => void;
}) {
  const item = items[at];
  const marks = useMemo(() => (item ? marksOf(item, hides) : []), [item, hides]);
  const [hot, setHot] = useState("");
  const [asking, setAsking] = useState(""); // the mark whose label is to be picked in the list
  const [note, setNote] = useState("");
  const undo = useRef<{ at: number; decision: Decision | null }[]>([]);
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    setHot("");
    setAsking("");
    if (!items[at]) need(at).catch((e) => setNote(message(e)));
    const next = items[at + 1];
    if (next?.url) new Image().src = next.url;
  }, [at, item?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- decisions
  const keep = (next: Mark[], said: boolean) => {
    undo.current.push({ at, decision: item.decision });
    onDecide(at, decisionOf(item, next, said));
    setAsking("");
    setNote("");
  };
  const set = (mark: Mark, to: Partial<Mark>) => keep(
      marks.map((m) => (m === mark ? { ...m, ...to, open: false } : m)),
      mark.open,
    );
  const show = (key: string) => {
    setHot(key);
    window.requestAnimationFrame(() => list.current?.querySelector(".hot")?.scrollIntoView({ block: "nearest" }));
  };
  const putIn = (mark: Mark) => {
    if (mark.oneOf || mark.label === null) {
      setAsking(mark.key);
      setNote("어느 라벨인지 목록에서 고르세요.");
      show(mark.key);
    } else set(mark, { state: "in" });
  };
  const takeOut = (mark: Mark) =>
    set(mark, mark.state === "out" && mark.first.state !== "out" ? { state: mark.first.state, label: mark.first.label, box: mark.first.box } : { state: "out" });
  /** All that is unsure at once; labels that need a name are left for a person. */
  const every = (state: "in" | "out") => {
    const open = marks.filter((m) => m.open && !m.oneOf && !(state === "in" && m.label === null));
    const left = marks.filter((m) => m.open).length - open.length;
    if (open.length === 0) return setNote(left ? `이름을 골라야 하는 ${left}개만 남았습니다. 하나씩 고르세요.` : "정하지 않은 애매한 박스가 없습니다.");
    keep(
      marks.map((m) => (open.includes(m) ? { ...m, state, open: false } : m)),
      true,
    );
    if (left) setNote(`이름을 골라야 하는 ${left}개는 남겨 두었습니다.`);
  };
  const fix = (f: Finding, mark: Mark) => {
    const to = fixOf(f, mark);
    if (to) set(mark, to);
    else putIn(mark);
  };
  const back = () => {
    const last = undo.current.pop();
    if (!last) return setNote("되돌릴 것이 없습니다.");
    onDecide(last.at, last.decision);
    setNote("");
    if (last.at !== at) onAt(last.at);
  };
  const step = (by: number) => {
    const to = at + by;
    if (to < 0) return setNote("첫 이미지입니다.");
    if (to >= total) return setNote("마지막 이미지입니다.");
    setNote("");
    onAt(to);
  };

  // ---- the picture: fitted, the wheel zooms at the pointer, a drag moves it
  const stage = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const [room, setRoom] = useState({ w: 0, h: 0 });
  const [view, setView] = useState({ zoom: 1, x: 0, y: 0 });
  useEffect(() => setView({ zoom: 1, x: 0, y: 0 }), [item?.id]);
  useEffect(() => {
    const el = stage.current;
    if (!el) return;
    const measure = () => setRoom({ w: el.clientWidth - 32, h: el.clientHeight - 84 });
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  const [w, h] = [item?.w || 16, item?.h || 9];
  const wide = Math.max(0, Math.min(room.w, (room.h * w) / h));
  const tall = (wide * h) / w;
  const px = wide > 0 ? w / wide / view.zoom : 1; // picture pixels under one of the screen's
  const inside = (zoom: number, x: number, y: number) => ({ zoom, x: Math.min(0, Math.max(wide - wide * zoom, x)), y: Math.min(0, Math.max(tall - tall * zoom, y)) });
  const wheel = useRef<(e: WheelEvent) => void>(() => undefined);
  wheel.current = (e) => {
    const box = frame.current?.getBoundingClientRect();
    if (!box) return;
    e.preventDefault();
    const zoom = Math.min(MAX_ZOOM, Math.max(1, view.zoom * Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015))));
    const [mx, my] = [e.clientX - box.left, e.clientY - box.top];
    setView(inside(zoom, mx - ((mx - view.x) * zoom) / view.zoom, my - ((my - view.y) * zoom) / view.zoom));
  };
  useEffect(() => {
    const el = stage.current;
    const heard = (e: WheelEvent) => wheel.current(e);
    el?.addEventListener("wheel", heard, { passive: false });
    return () => el?.removeEventListener("wheel", heard);
  }, []);
  const under = (e: { clientX: number; clientY: number }): Mark | undefined => {
    const box = frame.current?.getBoundingClientRect();
    if (!box || !wide) return undefined;
    const x = (e.clientX - box.left - view.x) / view.zoom / wide;
    const y = (e.clientY - box.top - view.y) / view.zoom / tall;
    const near = 4 / view.zoom;
    return marks
      .filter((m) => Math.abs(x - m.box[0]) <= m.box[2] / 2 + near / wide && Math.abs(y - m.box[1]) <= m.box[3] / 2 + near / tall)
      .sort((a, b) => a.box[2] * a.box[3] - b.box[2] * b.box[3])[0];
  };
  const drag = useRef<{ x: number; y: number; from: typeof view; moved: boolean } | null>(null);
  const press = (e: ReactPointerEvent) => {
    if (e.button !== 0) return;
    drag.current = { x: e.clientX, y: e.clientY, from: view, moved: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: ReactPointerEvent) => {
    const d = drag.current;
    if (!d) {
      const key = under(e)?.key ?? "";
      if (key !== hot) show(key);
      return;
    }
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) d.moved = true;
    if (d.moved && view.zoom > 1) setView(inside(view.zoom, d.from.x + e.clientX - d.x, d.from.y + e.clientY - d.y));
  };
  const release = (e: ReactPointerEvent) => {
    const d = drag.current;
    drag.current = null;
    const mark = d && !d.moved ? under(e) : undefined;
    if (!mark) return;
    if (mark.state === "in") {
      setAsking(asking === mark.key ? "" : mark.key); // its other names
      show(mark.key);
    } else putIn(mark);
  };

  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    const on = e.target;
    if (on instanceof HTMLSelectElement || on instanceof HTMLInputElement || e.altKey) return;
    const undoing = (e.ctrlKey || e.metaKey) && e.code === "KeyZ";
    if ((e.ctrlKey || e.metaKey) && !undoing) return;
    if (e.key === "Escape") onClose();
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "ArrowLeft") step(-1);
    else if (undoing || e.code === "KeyZ") back();
    else if (!item) return;
    else if (e.code === "KeyA") every("in");
    else if (e.code === "KeyX") {
      const mark = marks.find((m) => m.key === hot);
      if (mark) takeOut(mark);
      else every("out");
    } else return;
    e.preventDefault();
  };
  useEffect(() => {
    const heard = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", heard);
    return () => window.removeEventListener("keydown", heard);
  }, []);

  // ---- the list: what needs a name first, then what may be wrong, what is unsure, the rest
  const findings = (item?.findings ?? []).map((f) => ({ f, mark: markOf(f, marks) })).filter((x): x is { f: Finding; mark: Mark } => Boolean(x.mark && !touched(x.mark)));
  const rows: { mark: Mark; f?: Finding }[] = [...findings, ...marks.filter((m) => !findings.some((x) => x.mark === m)).map((mark) => ({ mark }))];
  const rank = (r: { mark: Mark; f?: Finding }) => (needsName(r.mark) ? 0 : r.f ? 1 : r.mark.open ? 2 : 3);
  rows.sort((a, b) => rank(a) - rank(b));
  const nameOf = (m: Mark) => (needsName(m) ? (m.was ?? "기존 라벨") : m.label === null ? "라벨 없음" : (names[m.label] ?? "라벨 없음"));
  const stateOf = (m: Mark) => {
    if (needsName(m)) return "이름을 골라야 하는 기존 라벨";
    if (m.open) return "애매한 박스";
    if (m.state === "hide") return "학습할 때 가림";
    if (m.state === "out") return m.kind === "gap" && !touched(m) ? "라벨이 없는 곳" : "뺌";
    if (m.kind === "label" && !touched(m)) return m.original ? "있던 라벨" : "모델이 찾음";
    return "직접 정함";
  };
  const unsure = marks.filter((m) => m.open && !m.oneOf).length;
  const ask = marks.filter(needsName).length;
  const fileName = item?.name.split(/[\\/]/).pop() ?? "";
  return (
    <div className="viewer engine-viewer" role="dialog" aria-modal="true" aria-label="결과 이미지 보기">
      <div className="viewer-stage" ref={stage}>
        {!item && <span className="viewer-note">불러오는 중…</span>}
        {item && (
          <div
            ref={frame}
            className="viewer-frame"
            style={{ width: wide, height: tall, cursor: hot ? "pointer" : view.zoom > 1 ? "grab" : "default", touchAction: "none" }}
            onPointerDown={press}
            onPointerMove={move}
            onPointerUp={release}
            onPointerCancel={() => (drag.current = null)}
            onContextMenu={(e) => {
              e.preventDefault();
              const mark = under(e);
              if (mark) takeOut(mark);
            }}
          >
            <div className="viewer-canvas" style={{ width: "100%", height: "100%", transform: `translate(${view.x}px, ${view.y}px) scale(${view.zoom})` }}>
              {item.thumb && <img src={item.thumb} alt="" className="placeholder" draggable={false} />}
              {item.url && <img key={item.url} src={item.url} alt={fileName} draggable={false} />}
              <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden="true">
                <Places places={[...ownHides(item, marks), ...marks.filter((m) => m.state === "hide" && !m.open).map((m) => m.box)].map((b) => [-1, ...b])} width={w} height={h} line={1.6 * px} />
              </svg>
              <Boxes
                width={w}
                height={h}
                line={(FONT / 7) * px}
                boxes={marks.map((m) => ({
                  key: m.key,
                  box: m.box,
                  label: m.label,
                  dashed: m.open || m.state !== "in",
                  colour: needsName(m) ? ASK : m.state === "in" || m.open ? undefined : OFF,
                  lit: m.key === hot,
                  tag: m.key === hot ? `${nameOf(m)}${m.score !== null && m.score > 0 ? ` ${Math.round(m.score * 100)}%` : ""}` : "",
                }))}
              />
            </div>
          </div>
        )}
        <div className="viewer-nav">
          <button className="icon-btn" onClick={() => step(-1)} disabled={at === 0} aria-label="이전 이미지">
            ‹
          </button>
          <span className="num">
            {count(at + 1)} / {count(total)}
          </span>
          <button className="icon-btn" onClick={() => step(1)} disabled={at >= total - 1} aria-label="다음 이미지">
            ›
          </button>
        </div>
      </div>
      <aside className="viewer-panel">
        <header>
          <strong title={item?.name}>{fileName}</strong>
          <button className="icon-btn" onClick={onClose} aria-label="닫기" title="닫기 (Esc)">
            <Icon name="x" />
          </button>
        </header>
        <p className="muted small engine-hint">
          박스를 누르면 라벨로 넣거나 이름을 고르고, 오른쪽 버튼으로 뺍니다. 휠로 확대하고 ← →로 넘깁니다. 정한 것은 바로 보관됩니다.
        </p>
        <div className="engine-acts">
          <button className="small" onClick={() => every("in")} disabled={!item || unsure === 0} title="애매한 박스를 모두 라벨로 넣습니다">
            모두 넣기 <kbd>A</kbd>
          </button>
          <button className="small" onClick={() => every("out")} disabled={!item || unsure === 0} title="애매한 박스를 모두 뺍니다">
            모두 빼기 <kbd>X</kbd>
          </button>
          <button className="small" onClick={back} title="마지막으로 한 일을 되돌립니다">
            되돌리기 <kbd>Z</kbd>
          </button>
        </div>
        {(note || problem) && (
          <div className={problem ? "error" : "notice compact"} role="status">
            {problem || note}
          </div>
        )}
        {item?.row.error && <div className="error">이 이미지를 읽지 못했습니다: {item.row.error}</div>}
        {item && !item.row.error && (
          <div className="engine-sum small">
            {item.decision ? (
              <span>
                <strong>정한 이미지</strong>{" "}
                <button
                  className="link"
                  onClick={() => {
                    undo.current.push({ at, decision: item.decision });
                    onDecide(at, null);
                    setNote("");
                  }}
                >
                  처음대로
                </button>
              </span>
            ) : (
              <span className="muted">
                라벨 {marks.filter((m) => m.state === "in").length}개{unsure > 0 && ` · 애매한 박스 ${unsure}개`}
              </span>
            )}
            {ask > 0 && <span className="engine-ask-text">이름을 골라야 하는 기존 라벨 {ask}개</span>}
          </div>
        )}
        <div className="engine-marks" ref={list}>
          {item && !item.row.error && rows.length === 0 && <p className="muted small">찾은 것이 없습니다.</p>}
          {rows.map(({ mark: m, f }) => {
            const choices = m.oneOf ?? names.map((_, i) => i);
            const choosing = m.oneOf !== null || asking === m.key || (m.label === null && m.state === "in");
            const about = f ? FINDING[f.kind] : undefined;
            const seen = f?.kind === "class" && f.to !== null ? `모델은 ${names[f.to]}(으)로 봅니다` : f?.word ? `모델은 ${f.word}(으)로 봅니다` : about?.about;
            return (
              <div key={m.key} className={`engine-mark ${m.key === hot ? "hot" : ""}`} onMouseEnter={() => setHot(m.key)} onContextMenu={(e) => (e.preventDefault(), takeOut(m))}>
                <i style={{ background: needsName(m) ? ASK : m.state === "in" || m.open ? classColor(m.label ?? 0) : OFF }} />
                <div>
                  <strong>{nameOf(m)}</strong>{" "}
                  <span className="muted small">
                    {stateOf(m)}
                    {m.score !== null && m.score > 0 && !f && ` · ${Math.round(m.score * 100)}%`}
                  </span>
                  {f && about && (
                    <div className="small engine-finding">
                      <strong>{about.title}</strong> <span className="muted">{`${seen} · 의심 ${Math.round(f.score * 100)}%`}</span>
                    </div>
                  )}
                  {choosing &&
                    (choices.length <= 5 ? (
                      <div className="engine-names" role="group" aria-label="라벨 고르기">
                        {choices.map((c) => (
                          <button key={c} className={`small ${m.state === "in" && m.label === c ? "active" : ""}`} aria-pressed={m.state === "in" && m.label === c} onClick={() => set(m, { state: "in", label: c })}>
                            {names[c]}
                          </button>
                        ))}
                      </div>
                    ) : (
                      <select value={m.state === "in" ? (m.label ?? "") : ""} onChange={(e) => e.target.value !== "" && set(m, { state: "in", label: Number(e.target.value) })} aria-label="라벨 고르기">
                        <option value="">라벨 고르기</option>
                        {choices.map((c) => (
                          <option key={c} value={c}>
                            {names[c]}
                          </option>
                        ))}
                      </select>
                    ))}
                  <div className="engine-mark-acts">
                    {f && about && !needsName(m) && !(m.state === "in" && (f.kind === "missing" || f.kind === "new")) && (
                      <button className="small" onClick={() => fix(f, m)}>
                        {f.kind === "class" ? (f.to === null ? "라벨 빼기" : `${names[f.to]}(으)로 바꾸기`) : about.fix}
                      </button>
                    )}
                    {!f && m.state !== "in" && !m.oneOf && m.label !== null && (
                      <button className="small" onClick={() => putIn(m)}>
                        넣기
                      </button>
                    )}
                    {m.state === "in" && !choosing && (
                      <button className="link small" onClick={() => setAsking(m.key)}>
                        이름 바꾸기
                      </button>
                    )}
                    {m.state === "out" && touched(m) ? (
                      <button className="link small" onClick={() => takeOut(m)}>
                        되돌리기
                      </button>
                    ) : (
                      (m.state !== "out" || m.open) && (
                        <button className="link small" onClick={() => takeOut(m)}>
                          빼기
                        </button>
                      )
                    )}
                    {(m.state !== "hide" || m.open) && m.kind !== "added" && (
                      <button className="link small" onClick={() => set(m, { state: "hide" })} title="학습 이미지에서 이 자리를 회색으로 칠합니다">
                        가리기
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </aside>
    </div>
  );
}
