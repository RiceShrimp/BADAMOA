import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { type CameInSaid, CameInShort } from "./CameIn";
import type { HiddenListed, InfoListed } from "./catalogTypes";
import { HiddenProblems, hiddenWords } from "./HiddenList";
import { InfoProblems } from "./ImageInfo";
import { Icon, timeAgo } from "./ui";

/** A dataset import, as the Hub tracks it: it keeps going whatever screen is open. */
export interface ImportInfo {
  job_id: string;
  status: "queued" | "running" | "done" | "failed" | "canceled" | "paused"; // paused: its version kept to go on from
  project: { id: string; name: string };
  dataset: string;
  version: string;
  release_id: string | null;
  node: string;
  /** Of the step it is on: images found (find, no total), label files read (labels), files looked up (same:
   * which the project holds unchanged), images sent (read). */
  done: number;
  total: number;
  skipped: number;
  /** "" while waiting or once ended. */
  step: "" | "find" | "labels" | "same" | "read" | "probe" | "video";
  /** A folder of videos: videos done of how many, how far those under way are together, images taken; ended: how
   * many were left out, and (the first 20) why. */
  video?: {
    done: number;
    total: number;
    part: number;
    frames: number;
    left_out?: number;
    skipped?: { name: string; reason: string }[];
  } | null;
  /** Ended: the places to hide it put in, and what of the folder's list it did not. */
  hidden?: HiddenListed | null;
  /** Ended: what the folder's list of cameras, sites … gave, and what of it did not fit. */
  info?: InfoListed | null;
  /** Ended: label states and splits, and what could not be read. */
  came_in?: CameInSaid | null;
  step_started_at: string | null;
  /** Of the images read and sent so far. */
  bytes: number;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  error: string;
  /** Started by whoever looks; a failed one of someone else's is not told. */
  mine?: boolean;
  /** It failed, and the same version came in since. */
  again?: boolean;
  /** Asked to stop, its server not done yet: "stop" (what it read goes) or "pause" (it stays to go on from). */
  stopping?: "" | "stop" | "pause";
}

const DISMISSED_KEY = "badamoa.importsSeen";

function dismissed(): string[] {
  try {
    return JSON.parse(localStorage.getItem(DISMISSED_KEY) ?? "[]");
  } catch {
    return [];
  }
}

/** Imports under way and just ended; asks often while one runs, rarely otherwise. */
export function useImports(): ImportInfo[] {
  const [list, setList] = useState<ImportInfo[]>([]);
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      let busy = false;
      try {
        const got = await api<ImportInfo[]>("/imports");
        if (!alive) return;
        setList(got);
        busy = got.some((i) => i.status === "queued" || i.status === "running");
      } catch {
        /* the next tick tries again */
      }
      if (alive) timer = setTimeout(tick, busy ? 2000 : 15000);
    };
    void tick();
    const kick = () => {
      clearTimeout(timer);
      void tick();
    };
    window.addEventListener("badamoa:import-started", kick);
    return () => {
      alive = false;
      clearTimeout(timer);
      window.removeEventListener("badamoa:import-started", kick);
    };
  }, []);
  return list;
}

/** Tell every screen an import was just started (they look again at once instead of waiting). */
export function announceImport() {
  window.dispatchEvent(new Event("badamoa:import-started"));
}

/** Seconds the step it is on has run. */
function elapsed(info: ImportInfo): number {
  const since = info.step_started_at ?? info.started_at;
  return since ? Math.max(1, (Date.now() - new Date(since).getTime()) / 1000) : 0;
}

/** What each running import's step was seen at, for its pace over the last minute (screens poll every 2 s). */
const seen = new Map<string, { step: string; points: { t: number; done: number; bytes: number }[] }>();
const PACE_WINDOW_MS = 60_000;

/** How fast the step goes now: items and bytes a second over the last minute, or since the step began
 * until a minute has been seen (0 for the first few seconds). */
function pace(info: ImportInfo): { items: number; bytes: number } {
  const now = Date.now();
  let mine = seen.get(info.job_id);
  if (!mine || mine.step !== info.step) {
    mine = { step: info.step, points: [] };
    seen.set(info.job_id, mine);
  }
  const last = mine.points[mine.points.length - 1];
  if (!last || last.done !== info.done || last.bytes !== info.bytes) mine.points.push({ t: now, done: info.done, bytes: info.bytes });
  mine.points = mine.points.filter((p) => now - p.t <= PACE_WINDOW_MS);
  const first = mine.points[0];
  const newest = mine.points[mine.points.length - 1];
  if (first && newest && newest.t - first.t >= 15_000) {
    const span = (newest.t - first.t) / 1000;
    return { items: (newest.done - first.done) / span, bytes: (newest.bytes - first.bytes) / span };
  }
  const seconds = elapsed(info);
  return seconds >= 5 ? { items: info.done / seconds, bytes: info.bytes / seconds } : { items: 0, bytes: 0 };
}

function perSecond(value: number, unit: string): string {
  return `초당 ${value.toLocaleString(undefined, { maximumFractionDigits: value < 10 ? 1 : 0 })}${unit}`;
}

/** Time left in this step, at its pace now. */
function left(info: ImportInfo): string {
  const speed = pace(info).items;
  if (speed <= 0 || info.total <= info.done || elapsed(info) < 10) return "";
  const rest = (info.total - info.done) / speed;
  if (rest < 60) return "1분 안에";
  if (rest < 3600) return `약 ${Math.round(rest / 60)}분 남음`;
  return `약 ${(rest / 3600).toFixed(1)}시간 남음`;
}

function size(bytes: number): string {
  const gb = bytes / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(gb >= 100 ? 0 : 1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

const STEPS = { find: "이미지 찾는 중", labels: "라벨 읽는 중", same: "바뀌지 않은 파일 찾는 중", read: "이미지 읽고 등록", probe: "영상 살펴보는 중", video: "영상에서 이미지 뽑는 중" } as const;
// "same" (only when the project may hold files of this folder unchanged) belongs to the third step: what to read
const STEP_NO = { find: 1, labels: 2, same: 3, read: 3, probe: 0, video: 0 } as const;

/** How far a folder of videos got, 0 to 1: the videos done and the parts of those under way. */
const videoShare = (v: NonNullable<ImportInfo["video"]>) => (v.total ? Math.min(1, (v.done + v.part) / v.total) : 0);

/** 영상에서 이미지 뽑는 중 · 영상 3 / 10 · 35% · 이미지 312장 · 약 4분 남음 */
function videoWords(info: ImportInfo): string {
  const v = info.video;
  if (info.step !== "video" || !v) return `${STEPS.probe} · ${info.done.toLocaleString()} / ${info.total.toLocaleString()}`;
  const share = videoShare(v);
  const parts = [STEPS.video, `영상 ${v.done.toLocaleString()} / ${v.total.toLocaleString()}`, `${Math.floor(share * 100)}%`];
  if (v.frames > 0) parts.push(`이미지 ${v.frames.toLocaleString()}장`);
  const seconds = elapsed(info);
  if (share > 0.02 && share < 1 && seconds >= 10) {
    const rest = (seconds * (1 - share)) / share;
    parts.push(rest < 60 ? "1분 안에" : rest < 3600 ? `약 ${Math.round(rest / 60)}분 남음` : `약 ${(rest / 3600).toFixed(1)}시간 남음`);
  }
  return parts.join(" · ");
}

/** What a running import is doing and how fast, e.g. 이미지 읽고 등록 (3/3) · 12,000 / 600,000장 · 2% · 15 GB 읽음 ·
 * 초당 34장 · 21 MB/s · 약 4.7시간 남음. */
function runningWords(info: ImportInfo, pct: number): string {
  const step = info.step || (info.total > 0 ? "read" : "find");
  if (step === "probe" || step === "video") return videoWords(info);
  const head = `${STEPS[step]} (${STEP_NO[step]}/3)`;
  const speed = pace(info);
  if (step === "find") {
    const parts = [head];
    if (info.done > 0) parts.push(`${info.done.toLocaleString()}장 찾음`);
    if (speed.items > 0) parts.push(perSecond(speed.items, "장"));
    return parts.join(" · ");
  }
  const parts = [head, `${info.done.toLocaleString()} / ${info.total.toLocaleString()}${step === "read" ? "장" : ""}`];
  parts.push(`${Math.floor(pct)}%`);
  if (step === "read" && info.bytes > 0) parts.push(`${size(info.bytes)} 읽음`);
  if (speed.items > 0) parts.push(perSecond(speed.items, step === "read" ? "장" : "개"));
  if (step === "read" && speed.bytes > 0) parts.push(`${Math.round(speed.bytes / 1024 ** 2).toLocaleString()} MB/s`);
  if (left(info)) parts.push(left(info));
  return parts.join(" · ");
}

/** The tray's short word for the first running import: its step and %. */
function shortWords(info: ImportInfo): string {
  if (info.status === "queued") return "대기";
  if (info.step === "find" || (!info.step && !info.total)) return "찾는 중";
  if (info.step === "probe") return "영상 확인";
  if (info.step === "video" && info.video) return `영상 ${info.video.done} / ${info.video.total}`;
  const pct = info.total ? Math.floor((info.done / info.total) * 100) : 0;
  return info.step === "labels" ? `라벨 ${pct}%` : info.step === "same" ? `확인 ${pct}%` : `${pct}%`;
}

/** One import's bar and words: n / total, speed-based time left, or how it ended. */
export function ImportProgress({ info, compact = false }: { info: ImportInfo; compact?: boolean }) {
  const films = info.video && info.status !== "done" ? info.video : null;
  const pct = films ? videoShare(films) * 100 : info.total > 0 ? Math.min(100, (info.done / info.total) * 100) : 0;
  const words =
    info.status === "queued"
      ? "차례를 기다리는 중"
      : info.status === "failed"
        ? `실패${info.error && compact ? ` — ${info.error}` : ""}`
        : info.status === "canceled"
          ? "중지함 · 남긴 것 없음"
          : info.status === "paused" && films
            ? `일시정지 · 영상 ${films.done.toLocaleString()} / ${films.total.toLocaleString()} · 이미지 ${films.frames.toLocaleString()}장 등록함 · 이어서 하면 나머지 영상만 읽습니다`
          : info.status === "paused"
            ? `일시정지 · ${info.done.toLocaleString()} / ${info.total.toLocaleString()}장 등록함 (${Math.floor(pct)}%) · 이어서 하면 나머지만 읽습니다`
          : info.status === "done" && info.video
            ? `완료 · 영상 ${info.video.done.toLocaleString()}개에서 이미지 ${info.total.toLocaleString()}장${info.video.left_out ? ` · 뺀 영상 ${info.video.left_out.toLocaleString()}개` : ""}`
          : info.status === "done"
            ? `완료 · ${info.total.toLocaleString()}장${info.skipped && !info.came_in ? ` (읽지 못한 파일 ${info.skipped}개 건너뜀)` : ""}${hiddenWords(info.hidden) ? ` · ${hiddenWords(info.hidden)}` : ""}`
            : info.stopping === "pause"
              ? `일시정지하는 중… · ${info.done.toLocaleString()}장까지 등록한 것은 남깁니다`
              : info.stopping === "stop"
                ? "중지하는 중… · 서버가 멈추면 지금까지 읽은 것을 지웁니다"
                : runningWords(info, pct);
  // Finding images has no end known yet: the bar moves without a %.
  const searching = info.status === "running" && (info.step === "find" || (!info.step && !info.total));
  return (
    <div className={`import-progress ${info.status}${compact ? " compact" : ""}${searching ? " searching" : ""}`}>
      <div className="bar">
        <i style={{ width: searching ? undefined : `${info.status === "done" ? 100 : pct}%` }} />
      </div>
      <div className="import-progress-line">
        <span className="small">{words}</span>
        {info.status === "running" && (info.step === "read" || info.step === "video") && !info.stopping && <PauseImport info={info} />}
        {(info.status === "queued" || info.status === "running") && !info.stopping && <StopImport info={info} />}
        {info.status === "paused" && <PausedActions info={info} />}
      </div>
      {info.status === "done" && compact && <CameInShort said={info.came_in} />}
      {info.status === "done" && <HiddenProblems said={info.hidden} />}
      {info.status === "done" && <InfoProblems said={info.info} />}
      {info.status === "done" && (info.video?.skipped?.length ?? 0) > 0 && (
        <details className="video-bad small">
          <summary>뺀 영상과 이유</summary>
          <ul>
            {info.video?.skipped?.map((v) => (
              <li key={v.name}>
                {v.name} <span className="muted">— {v.reason}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

/** Stop an import: one waiting goes at once; one under way stops on its server, and what it read so far goes. */
export function StopImport({ info }: { info: Pick<ImportInfo, "job_id" | "status" | "dataset" | "version"> }) {
  const [stopping, setStopping] = useState(false);
  const stop = async (e: { preventDefault: () => void; stopPropagation: () => void }) => {
    e.preventDefault(); // it may sit inside a card that is a link
    e.stopPropagation();
    const name = `${info.dataset} ${info.version}`;
    const ask =
      info.status === "queued"
        ? `기다리는 ${name} 등록을 취소할까요?`
        : `${name} 등록을 멈출까요?\n지금까지 읽은 것은 남지 않고, 같은 이름으로 다시 가져올 수 있습니다.\n(나중에 이어서 하려면 "일시정지")`;
    if (!window.confirm(ask)) return;
    setStopping(true);
    try {
      await api(`/jobs/${info.job_id}/cancel`, { method: "POST" });
      announceImport();
    } catch (err) {
      window.alert(err instanceof Error ? err.message : String(err));
      setStopping(false);
    }
  };
  return (
    <button className="link small import-stop" onClick={(e) => void stop(e)} disabled={stopping}>
      {stopping ? "멈추는 중…" : info.status === "queued" ? "취소" : "중지"}
    </button>
  );
}

/** Pause an import under way: what it registered stays, and going on reads only the files not in it yet. */
export function PauseImport({ info }: { info: Pick<ImportInfo, "job_id" | "dataset" | "version"> }) {
  const [pausing, setPausing] = useState(false);
  const pause = async (e: { preventDefault: () => void; stopPropagation: () => void }) => {
    e.preventDefault(); // it may sit inside a card that is a link
    e.stopPropagation();
    setPausing(true);
    try {
      await api(`/imports/${info.job_id}/pause`, { method: "POST" });
      announceImport();
    } catch (err) {
      window.alert(err instanceof Error ? err.message : String(err));
      setPausing(false);
    }
  };
  return (
    <button
      className="link small import-pause"
      onClick={(e) => void pause(e)}
      disabled={pausing}
      title="지금까지 등록한 것은 남기고 멈춥니다. 이어서 하면 아직 안 읽은 파일만 읽습니다"
    >
      {pausing ? "멈추는 중…" : "일시정지"}
    </button>
  );
}

/** A paused import: go on with it (on the same server, only the files not registered yet), or throw it away. */
function PausedActions({ info }: { info: ImportInfo }) {
  const [busy, setBusy] = useState(false);
  const act = async (e: { preventDefault: () => void; stopPropagation: () => void }, what: "resume" | "discard") => {
    e.preventDefault();
    e.stopPropagation();
    if (what === "discard" && !window.confirm(`${info.dataset} ${info.version} 등록을 버릴까요?\n지금까지 등록한 ${info.done.toLocaleString()}장이 함께 지워집니다.`)) return;
    setBusy(true);
    try {
      await api(`/imports/${info.job_id}/${what}`, { method: "POST" });
      announceImport();
    } catch (err) {
      window.alert(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };
  return (
    <span className="import-paused-actions">
      <button className="link small" disabled={busy} onClick={(e) => void act(e, "resume")} title={`${info.node || "같은 서버"}에서 나머지만 읽어 이어 갑니다`}>
        이어하기
      </button>
      <button className="link small import-stop" disabled={busy} onClick={(e) => void act(e, "discard")}>
        버리기
      </button>
    </span>
  );
}

/** Top bar: imports under way (from any screen), the ones just finished until looked at. */
export function ImportTray() {
  const all = useImports();
  const [seen, setSeen] = useState<string[]>(dismissed);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  // paused ones stay until gone on with or thrown away
  const [looked, setLooked] = useState<string[]>([]); // failed ones being looked at: gone from the bar once closed
  const shown = all.filter((i) =>
    i.status === "failed" ? i.mine !== false && !i.again && (!seen.includes(i.job_id) || (open && looked.includes(i.job_id))) : i.status === "queued" || i.status === "running" || i.status === "paused" || !seen.includes(i.job_id),
  );
  const running = shown.filter((i) => i.status === "queued" || i.status === "running");
  const failed = shown.filter((i) => i.status === "failed");
  const paused = shown.filter((i) => i.status === "paused");

  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => box.current && !box.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, [open]);

  if (shown.length === 0) return null;
  const forget = (ids: string[]) => {
    const next = [...new Set([...seen, ...ids])].slice(-100);
    setSeen(next);
    try {
      localStorage.setItem(DISMISSED_KEY, JSON.stringify(next));
    } catch {
      /* not remembered */
    }
  };
  const first = running[0];
  const label = running.length
    ? `등록 중 ${running.length}${first ? ` · ${shortWords(first)}` : ""}`
    : failed.length
      ? `등록 실패 ${failed.length}`
      : paused.length
        ? `등록 일시정지 ${paused.length}`
        : shown.some((i) => i.status === "done")
        ? `등록 완료 ${shown.filter((i) => i.status === "done").length}`
        : `등록 중지 ${shown.length}`;
  return (
    <div className="import-tray" ref={box}>
      <button
        className={`pill ${running.length ? "busy" : failed.length ? "bad" : "ok"}`}
        onClick={() => {
          if (!open && failed.length) {
            setLooked(failed.map((i) => i.job_id));
            forget(failed.map((i) => i.job_id));
          }
          setOpen(!open);
        }}
      >
        {running.length > 0 ? <span className="spinner" /> : <Icon name="database" size={13} />}
        {label}
      </button>
      {open && (
        <div className="import-panel">
          <div className="import-panel-head">
            <strong>데이터셋 등록</strong>
            <span className="muted small">다른 화면에서 일해도 등록은 계속됩니다</span>
          </div>
          {shown.map((i) => (
            <div key={i.job_id} className="import-row">
              <div className="import-row-head">
                <strong>
                  {i.dataset} {i.version}
                </strong>
                <span className="muted small">
                  {i.project.name} · {i.node} · {timeAgo(i.created_at)}
                </span>
              </div>
              <ImportProgress info={i} compact />
              <div className="row-links">
                {i.release_id && (i.status === "done" || i.status === "running" || i.status === "paused") && (
                  <a className="small" href={`#/datasets/${i.release_id}`} onClick={() => setOpen(false)}>
                    {i.status === "done" ? "열기" : "지금까지 본 것 보기"}
                  </a>
                )}
                {i.status === "failed" && (
                  <a className="small" href="#/jobs" onClick={() => setOpen(false)}>
                    로그 보기
                  </a>
                )}
              </div>
            </div>
          ))}
          {shown.some((i) => ["done", "failed", "canceled"].includes(i.status)) && (
            <button className="link small" onClick={() => forget(shown.filter((i) => ["done", "failed", "canceled"].includes(i.status)).map((i) => i.job_id))}>
              끝난 것 지우기
            </button>
          )}
        </div>
      )}
    </div>
  );
}
