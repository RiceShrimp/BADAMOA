import { type KeyboardEvent, type PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { api } from "./api";
import { TaskNote } from "./Infer";
import { Copy, canPlay } from "./inferCopy";
import { Shapes, Stage, type View } from "./InferPicture";
import { type InferInput, type InferModel, type InferResult, type InferTask, type LookModel, type Shown, type VideoNow, nameOf, title, visible } from "./inferTypes";
import { Icon, usePolling } from "./ui";
import { keyOf } from "./keys";

const ROWS = 100; // samples in one answer of the Hub's
const EVERY = [0, 15, 10, 5, 2, 1];

/** [number, time, labels, scores] of a sample ([…, [], [], top] of a classifier). */
type Row = [number, number, number[][], (number | null)[], [number, number][]?];
type Bars = { bin_s: number; samples: Record<string, number>; found: Record<string, number> };

const resultOf = (row: Row | undefined): InferResult | undefined => (row ? (row[4] ? { top: row[4] } : { labels: row[2], scores: row[3] }) : undefined);

export function clockOf(seconds: number): string {
  const whole = Math.floor(seconds);
  const tenth = Math.floor((seconds - whole) * 10);
  return `${whole >= 3600 ? `${Math.floor(whole / 3600)}:` : ""}${String(Math.floor(whole / 60) % 60).padStart(whole >= 3600 ? 2 : 1, "0")}:${String(whole % 60).padStart(2, "0")}.${tenth}`;
}

export const about = (s: number) => (s < 60 ? `약 ${Math.max(1, Math.round(s))}초` : s < 3600 ? `약 ${Math.round(s / 60)}분` : `약 ${(s / 3600).toFixed(1)}시간`);

/** A video's answers, a hundred samples at a time, asked for as they are needed and again while they grow. */
class Rows {
  private chunks = new Map<number, Row[]>();
  private asked = new Set<number>();
  frames = 0;
  constructor(
    private task: number,
    private onCome: () => void,
  ) {}
  get(n: number): Row | undefined {
    const chunk = Math.floor(n / ROWS);
    const rows = this.chunks.get(chunk);
    const row = rows?.[n % ROWS];
    if (!row && n < this.frames) this.want(chunk);
    if (n % ROWS > ROWS / 2 && (chunk + 1) * ROWS < this.frames) this.want(chunk + 1);
    return row;
  }
  private want(chunk: number) {
    if (this.asked.has(chunk) || (this.chunks.get(chunk)?.length ?? 0) >= Math.min(ROWS, this.frames - chunk * ROWS)) return;
    this.asked.add(chunk);
    api<Row[]>(`/infer/tasks/${this.task}/rows/${chunk}`).then(
      (rows) => {
        this.chunks.set(chunk, rows);
        this.asked.delete(chunk);
        this.onCome();
      },
      () => this.asked.delete(chunk),
    );
  }
}

/**
 * A video with what one to three models found in it. It can be watched as far as it is done; the boxes on screen are
 * always those of the picture on screen (``inferCopy``), and the pictures of all models are one picture.
 */
export function VideoStage({
  input,
  answers,
  copies,
  every,
  shown,
  colour,
  view,
  onView,
  onEvery,
  onAgain,
  onNow,
}: {
  input: InferInput;
  answers: { model: LookModel; task: InferTask | undefined }[];
  copies: InferTask[]; // every answer to this video asked the same way: one of them made the copy to play
  every: number;
  shown: Shown;
  colour: (m: InferModel, id: number) => string;
  view: View;
  onView: (v: View) => void;
  onEvery: (every: number) => void;
  onAgain: () => void;
  onNow: (now: VideoNow) => void;
}) {
  const making = copies.reduce<InferTask | undefined>((best, t) => ((t.result.video?.parts ?? 0) > (best?.result.video?.parts ?? 0) ? t : best), undefined);
  const info = making?.result.video ?? answers.find((a) => a.task?.result.video)?.task?.result.video;
  const [copy, setCopy] = useState<Copy | null>(null);
  const [time, setTime] = useState(0);
  const [sample, setSample] = useState(-1);
  const [playing, setPlaying] = useState(false); // what the person asked for; it may be waiting for more
  const [held, setHeld] = useState(false);
  const [speed, setSpeed] = useState(1);
  const canvases = useRef<(HTMLCanvasElement | null)[]>([]);
  const [, come] = useState(0);

  // ---- the player: one for the copy, whichever models are looked at
  const makingId = making && info?.tick ? making.id : 0;
  useEffect(() => {
    if (!makingId || !info || !canPlay()) return;
    const made = new Copy(makingId, info);
    setCopy(made);
    return () => {
      made.close();
      setCopy(null);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [makingId]);
  useEffect(() => {
    if (info) copy?.update(info);
  }, [copy, info]);

  // each picture as it is presented: painted and its boxes set in the same moment, so they never part
  useEffect(() => {
    if (!copy) return;
    const { video } = copy;
    let going = true;
    let handle = 0;
    const present = (at: number) => {
      const n = copy.sampleAt(at);
      if (n < 0) return;
      for (const canvas of canvases.current) {
        if (!canvas || !video.videoWidth) continue;
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }
        canvas.getContext("2d")?.drawImage(video, 0, 0);
      }
      flushSync(() => {
        setSample(n);
        setTime(at);
      });
      copy.want(at);
    };
    const frames = typeof video.requestVideoFrameCallback === "function";
    const next = () => {
      if (!going) return;
      if (frames) handle = video.requestVideoFrameCallback((_, meta) => (present(meta.mediaTime), next()));
      else handle = requestAnimationFrame(() => (video.readyState >= 2 && present(video.currentTime), next()));
    };
    next();
    return () => {
      going = false;
      if (frames) video.cancelVideoFrameCallback(handle);
      else cancelAnimationFrame(handle);
    };
  }, [copy]);

  // the canvases of a model that was added are empty until the next picture: show this one again
  const count = answers.length;
  useEffect(() => {
    const video = copy?.video;
    if (!video || !video.videoWidth) return;
    for (const canvas of canvases.current) {
      if (!canvas || canvas.width === video.videoWidth) continue;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d")?.drawImage(video, 0, 0);
    }
  }, [count, copy]);

  // ---- how far it can be played: what is answered (by the model furthest along) and made
  const upto = Math.max(0, ...answers.map((a) => (a.task?.state === "done" ? Infinity : (a.task?.result.video?.upto ?? 0))));
  const end = info ? Math.min(info.duration || Infinity, info.parts * info.segment) : 0;
  const limit = Math.min(upto, end);
  const whole = Boolean(info?.whole) && upto === Infinity;
  useEffect(() => {
    const video = copy?.video;
    if (!video) return;
    if (!playing) return video.pause();
    const near = !whole && time > limit - 0.12;
    if (near) {
      video.pause();
      setHeld(true);
    } else if (video.paused && (!held || limit - time > 0.6)) {
      setHeld(false);
      video.playbackRate = speed;
      void video.play().catch(() => undefined);
    }
  }, [copy, playing, held, time, limit, whole, speed]);
  useEffect(() => {
    if (copy) copy.video.playbackRate = speed;
  }, [copy, speed]);
  useEffect(() => {
    const video = copy?.video;
    if (!video) return;
    const over = () => setPlaying(false);
    video.addEventListener("ended", over);
    return () => video.removeEventListener("ended", over);
  }, [copy]);
  useEffect(() => {
    const atEnd = whole && info && time >= info.duration - 1.5 / info.tick;
    if (atEnd && playing) setPlaying(false);
  }, [time, whole, info, playing]);

  const seek = useCallback(
    (to: number) => {
      if (!copy || !info) return;
      const last = Math.max(0, limit - 1 / info.tick);
      const tick = Math.round(Math.min(Math.max(0, to), last) * info.tick);
      copy.want(tick / info.tick);
      copy.video.currentTime = (tick + 0.25) / info.tick; // within the picture, not on its edge
    },
    [copy, info, limit],
  );
  const toggle = () => {
    if (!playing && whole && info && time >= info.duration - 2 / info.tick) seek(0);
    setPlaying(!playing);
  };
  const step = (by: number) => {
    setPlaying(false);
    if (info) seek((Math.round(time * info.tick - 0.25) + by) / info.tick);
  };
  const keys = (e: KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName === "SELECT") return;
    if (keyOf(e.nativeEvent) === " ") toggle();
    else if (e.key === "ArrowRight") step(e.shiftKey ? (info?.tick ?? 10) : 1);
    else if (e.key === "ArrowLeft") step(e.shiftKey ? -(info?.tick ?? 10) : -1);
    else return;
    e.preventDefault();
  };

  // ---- the answers at this moment
  const stores = useRef(new Map<number, Rows>());
  const rows = answers.map(({ task }) => {
    if (!task) return undefined;
    let store = stores.current.get(task.id);
    if (!store || store.frames > (task.result.video?.frames ?? 0)) {
      store = new Rows(task.id, () => come((n) => n + 1));
      stores.current.set(task.id, store);
    }
    store.frames = task.result.video?.frames ?? 0;
    return sample >= 0 ? store.get(sample) : undefined;
  });

  // ---- how many there are over the length of it
  const busy = answers.some((a) => a.task?.state === "running" || a.task?.state === "queued");
  const ids = answers.map((a) => a.task?.id ?? 0).join(",");
  const { data: bars } = usePolling(
    () => Promise.all(answers.map((a) => (a.task?.result.video?.frames ? api<Bars>(`/infer/tasks/${a.task.id}/bars`) : Promise.resolve(null)))),
    busy ? 1500 : 0,
    [ids, busy],
  );
  const seen = useMemo(
    () => (bars ?? []).map((b) => (b ? [...new Set(Object.keys(b.found).map((k) => Number(k.split(":")[1])))] : [])),
    [bars],
  );

  // the panel beside it follows, not at every picture: numbers that change 30 times a second cannot be read
  const told = useRef(0);
  const row0 = rows.map((r) => r?.[0] ?? -1).join(",");
  useEffect(() => {
    const send = () => {
      told.current = Date.now();
      const now: VideoNow = { time, results: {}, seen: {} };
      answers.forEach((a, i) => {
        if (!a.task) return;
        const result = resultOf(rows[i]);
        if (result) now.results[a.task.id] = result;
        now.seen[a.task.id] = seen[i] ?? [];
      });
      onNow(now);
    };
    const wait = 150 - (Date.now() - told.current);
    if (wait <= 0) return send();
    const timer = setTimeout(send, wait);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [row0, seen, ids]);

  const width = info?.width ?? 0;
  const height = info?.height ?? 0;
  const running = answers.find((a) => a.task?.state === "running")?.task?.result.video;
  if (!canPlay()) return <p className="notice">이 브라우저는 영상을 보여 주지 못합니다. 크롬, 엣지, 파이어폭스의 새 버전에서 여세요. 결과는 받을 수 있습니다.</p>;
  return (
    <div className="infer-video" onKeyDown={keys}>
      <div className={`infer-sides n${answers.length}`}>
        {answers.map(({ model, task }, i) => {
          const result = resultOf(rows[i]);
          const found = visible(model, result, shown);
          return (
            <figure className="infer-side" key={`${model.what}|${model.asked}`}>
              {answers.length > 1 && (
                <figcaption>
                  <b>{title(model)}</b>
                  <span className="muted small">{result && !result.top ? `${found.length}개` : ""}</span>
                </figcaption>
              )}
              <Stage
                width={width || 16}
                height={height || 9}
                view={view}
                onView={onView}
                label={`${input.name}, ${title(model)}`}
                overlay={(px) => (width ? <Shapes width={width} height={height} px={px} model={model} found={found} shown={shown} colour={(id) => colour(model, id)} /> : null)}
              >
                <canvas
                  ref={(el) => {
                    canvases.current[i] = el;
                  }}
                  data-sample={sample}
                />
              </Stage>
              {!info?.frames && <TaskNote task={task} model={model} onAgain={onAgain} />}
              {(info?.frames ?? 0) > 0 && task?.state !== "running" && <TaskNote task={task} model={model} onAgain={onAgain} />}
              {result?.top && (
                <p className="infer-now">
                  {result.top.slice(0, 3).map(([id, p]) => (
                    <span key={id}>
                      {nameOf(model, id)} <b>{Math.round(p * 100)}%</b>
                    </span>
                  ))}
                </p>
              )}
            </figure>
          );
        })}
      </div>
      {info && (
        <>
          <div className="infer-row infer-play">
            <button onClick={toggle} disabled={!limit}>
              {playing ? "멈춤" : "재생"}
            </button>
            <button className="icon-btn" onClick={() => step(-1)} aria-label="한 화면 앞으로" title="한 화면 앞으로 (←)">
              <span className="infer-back">
                <Icon name="arrow" size={14} />
              </span>
            </button>
            <button className="icon-btn" onClick={() => step(1)} aria-label="한 화면 뒤로" title="한 화면 뒤로 (→)">
              <Icon name="arrow" size={14} />
            </button>
            <span className="num" aria-live="off">
              {clockOf(time)} / {info.duration ? clockOf(info.duration) : "–"}
            </span>
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="빠르기">
              {[0.25, 0.5, 1, 2, 4].map((v) => (
                <option key={v} value={v}>
                  {v}배
                </option>
              ))}
            </select>
            <span className="spacer" />
            <select value={every} onChange={(e) => onEvery(Number(e.target.value))} aria-label="몇 장씩 볼지" title="바꾸면 처음부터 다시 봅니다">
              {(EVERY.includes(every) ? EVERY : [every, ...EVERY]).map((v) => (
                <option key={v} value={v}>
                  {v ? `초당 ${v}장` : "모든 화면"}
                </option>
              ))}
            </select>
          </div>
          <div className="infer-tracks">
            {answers.map(({ model, task }, i) => (
              <Track
                key={`${model.what}|${model.asked}`}
                bars={bars?.[i] ?? null}
                model={model}
                shown={shown}
                duration={info.duration || end}
                upto={task?.state === "done" ? Infinity : (task?.result.video?.upto ?? 0)}
                time={time}
                several={answers.length > 1}
                onSeek={seek}
              />
            ))}
          </div>
          <div className="muted small infer-far">
            <span>막대: 그 시각에 찾은 개수. 누르면 그때로 갑니다.</span>
            {held && playing && <span>여기까지 보았습니다. 이어서 나오면 계속 재생합니다.</span>}
            {running && (
              <span>
                {running.total ? `${Math.min(99, Math.floor((running.frames / running.total) * 100))}% ` : ""}
                {running.frames.toLocaleString()}화면 봄{running.left_s ? ` · ${about(running.left_s)} 남음` : ""}
                {(running.left_s ?? 0) > 120 && !every && " · 오래 걸리면 초당 몇 장만 보세요"}
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}

/** How many are found over the length of the video, at the confidence and classes on screen. */
function Track({
  bars,
  model,
  shown,
  duration,
  upto,
  time,
  several,
  onSeek,
}: {
  bars: Bars | null;
  model: InferModel;
  shown: Shown;
  duration: number;
  upto: number;
  time: number;
  several: boolean;
  onSeek: (t: number) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const columns = useMemo(() => {
    if (!bars) return [];
    const sums = new Map<number, number>();
    const from = Math.floor(shown.conf * 20 + 1e-9);
    for (const [key, n] of Object.entries(bars.found)) {
      const [place, id, step] = key.split(":").map(Number);
      if (step < from || shown.off.has(nameOf(model, id))) continue;
      sums.set(place, (sums.get(place) ?? 0) + n);
    }
    return Object.entries(bars.samples).map(([place, n]) => ({ at: Number(place) * bars.bin_s, n: (sums.get(Number(place)) ?? 0) / n }));
  }, [bars, shown.conf, shown.off, model]);
  const most = Math.max(1, ...columns.map((c) => c.n));
  const go = (e: PointerEvent<HTMLDivElement>) => {
    const r = box.current?.getBoundingClientRect();
    if (r) onSeek(((e.clientX - r.left) / r.width) * duration);
  };
  const share = (t: number) => `${Math.min(100, (t / (duration || 1)) * 100)}%`;
  return (
    <div className="infer-track-row">
      {several && <span className="small muted">{title(model)}</span>}
      <div
        className="infer-track"
        ref={box}
        role="slider"
        tabIndex={0}
        aria-label={`${title(model)}: 시각별 개수`}
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(time)}
        aria-valuetext={clockOf(time)}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          go(e);
        }}
        onPointerMove={(e) => e.buttons & 1 && go(e)}
      >
        {columns.map((c) => (
          <i key={c.at} style={{ left: share(c.at), width: `max(1px, calc(${share(bars?.bin_s ?? 1)} - 1px))`, height: `${(c.n / most) * 100}%` }} title={`${clockOf(c.at)} · 평균 ${c.n.toFixed(1)}개`} />
        ))}
        {upto < duration && <u style={{ left: share(upto) }} />}
        <b style={{ left: share(time) }} />
      </div>
    </div>
  );
}
