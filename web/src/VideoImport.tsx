import { useEffect, useRef, useState } from "react";
import { type Job, api } from "./api";
import { type ReleaseStats, bytesLabel } from "./catalogTypes";
import { Icon } from "./ui";
import "./video.css";

/** How pictures are taken from videos, as the import takes it (``badamoa.video.DEFAULTS``). Times as typed. */
export interface VideoSettings {
  every: number;
  skip_same: boolean;
  max_frames: number; // from one video; 0: no limit
  start: number | string; // seconds, or "1:30"
  end: number | string; // 0 or "": to the end
}

export const VIDEO_DEFAULTS: VideoSettings = { every: 2, skip_same: true, max_frames: 200, start: 0, end: 0 };

/** What a folder on a node holds, below it too. */
export interface FolderSurvey {
  path: string;
  videos: number;
  bytes: number;
  images: number;
  partial: boolean; // it took too long to count all: at least this many
  info?: { images?: number; fields?: string[]; bad?: number; error?: string }; // its image_info.csv: cameras, sites …
  hidden?: { images?: number; places?: number; bad?: number; error?: string }; // its hidden.json: places to hide
  gone?: boolean; // there is no such folder on the server
}

/** What a node measured of a folder's videos. */
interface VideoLook {
  path: string;
  videos: number;
  bytes: number;
  measured: number;
  seconds: number;
  lengths: [number, number][]; // each readable video: its length in seconds, the bytes of a picture of it
  bad: { name: string; reason: string }[];
  bad_count: number;
  folder: string;
  free: number;
}

/** 83.4 → "1:23", 3723 → "1:02:03". */
export function clock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  const two = (n: number) => String(n).padStart(2, "0");
  const [h, m, s] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60];
  return h ? `${h}:${two(m)}:${two(s)}` : `${m}:${two(s)}`;
}

/** 3,723 s → "1시간 2분", 57 s → "57초". */
function lasting(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}초`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes}분` : `${Math.floor(minutes / 60).toLocaleString()}시간${minutes % 60 ? ` ${minutes % 60}분` : ""}`;
}

/** "1:30" → 90; NaN for what is no time. */
function toSeconds(value: number | string): number {
  if (typeof value === "number") return value;
  if (!value.trim()) return 0;
  const parts = value.trim().split(":");
  if (parts.length > 3 || parts.some((p) => !/^\d+(\.\d+)?$/.test(p.trim()))) return NaN;
  return parts.reduce((total, p) => total * 60 + Number(p), 0);
}

/** Why the settings cannot be used ("" when they can), said before the Hub would. */
export function videoProblem(s: VideoSettings): string {
  if (!(s.every >= 0.04)) return "몇 초마다 뽑을지 0.04초 이상으로 적으세요.";
  if (!Number.isInteger(s.max_frames) || s.max_frames < 0) return "영상 하나에서 최대 몇 장인지 0 이상의 정수로 적으세요.";
  const [start, end] = [toSeconds(s.start), toSeconds(s.end)];
  if (Number.isNaN(start) || Number.isNaN(end)) return "시각은 초(90)나 분:초(1:30)로 적으세요.";
  if (end && end <= start) return "끝 시각은 시작 시각보다 뒤여야 합니다.";
  return "";
}

/** The most pictures (and bytes) these settings give of the measured videos; as ``frames.expected`` on the Hub. */
function expected(look: VideoLook, s: VideoSettings): { images: number; bytes: number } {
  const [start, end] = [toSeconds(s.start), toSeconds(s.end)];
  let images = 0;
  let bytes = 0;
  for (const [length, picture] of look.lengths) {
    let n = s.max_frames || 1000; // a file that does not say how long it is
    if (length) {
      const until = end ? Math.min(length, end) : length;
      n = until <= start ? 0 : Math.floor((until - start) / s.every - 1e-6) + 1;
      if (s.max_frames) n = Math.min(n, s.max_frames);
    }
    images += n;
    bytes += n * picture;
  }
  const more = Math.max(1, look.videos / Math.max(1, look.measured));
  return { images: Math.round(images * more), bytes: Math.round(bytes * more) };
}

/** How many videos and images the folder has, asked of the node a moment after the path stops changing. */
export function useSurvey(nodeId: string, path: string, on: boolean): FolderSurvey | null {
  const [found, setFound] = useState<FolderSurvey | null>(null);
  useEffect(() => {
    setFound(null);
    if (!on || !nodeId || !path.trim()) return;
    let live = true;
    const timer = setTimeout(() => {
      api<FolderSurvey>(`/nodes/${nodeId}/videos?path=${encodeURIComponent(path.trim())}`)
        .then((f) => live && setFound(f))
        .catch((e) => {
          // said at once, not by an import that fails; anything else (an older node, one that is away) the import says
          if (live && /폴더가 아니거나 없습니다/.test(String(e?.message))) setFound({ path, videos: 0, bytes: 0, images: 0, partial: false, gone: true });
        });
    }, 500);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [nodeId, path, on]);
  return found;
}

/** The settings themselves, for the import window and a pipeline's import step. */
export function VideoFields({ value, onChange }: { value: VideoSettings; onChange: (next: VideoSettings) => void }) {
  const set = (more: Partial<VideoSettings>) => onChange({ ...value, ...more });
  const number = (text: string) => (text === "" ? NaN : Number(text));
  const shown = (n: number) => (Number.isNaN(n) ? "" : n);
  const problem = videoProblem(value);
  return (
    <>
      <div className="form-row">
        <label>
          몇 초마다 한 장
          <input type="number" min={0.04} step="any" value={shown(value.every)} onChange={(e) => set({ every: number(e.target.value) })} required />
        </label>
        <label>
          영상 하나에서 최대 <span className="muted small">(0 = 제한 없음)</span>
          <input type="number" min={0} step={1} value={shown(value.max_frames)} onChange={(e) => set({ max_frames: number(e.target.value) })} required />
        </label>
      </div>
      <label className="check inline-check">
        <input type="checkbox" checked={value.skip_same} onChange={(e) => set({ skip_same: e.target.checked })} />
        직전에 뽑은 화면과 거의 같으면 건너뛰기
      </label>
      <details className="advanced" open={Boolean(toSeconds(value.start)) || Boolean(toSeconds(value.end))}>
        <summary>
          일부만 뽑기 <span className="muted">(시작과 끝 시각)</span>
        </summary>
        <div className="form-row">
          <label>
            시작
            <input value={value.start || ""} onChange={(e) => set({ start: e.target.value })} placeholder="처음부터 (예: 1:30)" />
          </label>
          <label>
            끝
            <input value={value.end || ""} onChange={(e) => set({ end: e.target.value })} placeholder="끝까지 (예: 1:02:00)" />
          </label>
        </div>
      </details>
      {problem && <div className="small bad-text">{problem}</div>}
    </>
  );
}

/** The import window's part for a folder of videos: the settings, and how many images they come to. The node measures
 * the videos once a folder (the first time on a server, it installs what reads them). */
export function VideoImport({
  nodeId,
  path,
  survey,
  value,
  onChange,
}: {
  nodeId: string;
  path: string;
  survey: FolderSurvey | null;
  value: VideoSettings;
  onChange: (next: VideoSettings) => void;
}) {
  const [look, setLook] = useState<VideoLook | null>(null);
  const [error, setError] = useState("");
  const [step, setStep] = useState("");
  const count = survey?.videos ?? 0;
  const asked = useRef("");
  useEffect(() => {
    setLook(null);
    setError("");
    setStep("");
    asked.current = "";
    if (!count) return;
    const mine = `${nodeId} ${path}`;
    asked.current = mine;
    const live = () => asked.current === mine;
    let timer: ReturnType<typeof setTimeout>;
    const follow = async (job: Job) => {
      if (!live()) return;
      if (job.status === "succeeded") {
        setLook(job.result as unknown as VideoLook);
        return;
      }
      if (job.status === "failed" || job.status === "canceled") {
        const logs = await api<{ text: string }[]>(`/jobs/${job.id}/logs?after=${Math.max(0, job.log_count - 1)}`).catch(() => []);
        if (live()) setError(logs[logs.length - 1]?.text || job.error || "영상을 살펴보지 못했습니다.");
        return;
      }
      if (job.log_count > 1) {
        const logs = await api<{ text: string }[]>(`/jobs/${job.id}/logs?after=${job.log_count - 1}`).catch(() => []);
        if (live() && logs.length) setStep(logs[logs.length - 1].text);
      }
      timer = setTimeout(() => void api<Job>(`/jobs/${job.id}`).then(follow).catch(() => undefined), 1000);
    };
    api<Job>(`/nodes/${nodeId}/videos`, { body: { path: path.trim() } })
      .then(follow)
      .catch((e) => live() && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      asked.current = "";
      clearTimeout(timer);
    };
  }, [nodeId, path, count]);

  const ready = look && !videoProblem(value);
  const sum = ready ? expected(look, value) : null;
  const short = sum && look ? sum.bytes > look.free - 2 * 1024 ** 3 : false;
  return (
    <div className="video-import">
      <p className="muted small">
        영상에서 화면을 뽑아 이미지로 등록합니다. 영상은 읽기만 하고, 뽑은 이미지는 "아직 안 함"(라벨할 이미지)이 됩니다. 그 뒤로는 이미지
        데이터셋과 똑같이 씁니다.
      </p>
      <VideoFields value={value} onChange={onChange} />
      <div className={short ? "video-sum short" : "video-sum"}>
        {!survey ? (
          "폴더의 영상을 세는 중…"
        ) : !count ? (
          "이 폴더에는 영상이 없습니다."
        ) : (
          <>
            <div>
              <Icon name="images" size={13} /> 영상 {count.toLocaleString()}개{survey.partial ? " 이상" : ""} · {bytesLabel(survey.bytes)}
              {look && ` · 모두 ${lasting(look.seconds)}`}
            </div>
            {error ? (
              <div className="bad-text">길이를 재지 못했습니다: {error}</div>
            ) : !look ? (
              <div className="muted small">길이를 재는 중… {step}</div>
            ) : (
              sum && (
                <>
                  <div>
                    <strong>
                      이미지 {value.skip_same ? "많으면 " : "약 "}
                      {sum.images.toLocaleString()}장 · {bytesLabel(sum.bytes)}
                    </strong>
                    {value.skip_same && <span className="muted small"> (거의 같은 화면을 빼면 더 적습니다)</span>}
                  </div>
                  <div className="muted small">
                    두는 곳 <code className="mono">{look.folder}</code> · 남은 {bytesLabel(look.free)}
                  </div>
                </>
              )
            )}
            {short && (
              <div className="bad-text">
                남은 공간이 모자랍니다. 간격을 늘리거나 최대 장수를 줄이거나, 노드 설정에서 영상에서 뽑은 이미지 위치를 바꾸세요. 이미 뽑아 둔
                영상은 새로 자리를 쓰지 않습니다.
              </div>
            )}
            {look && look.bad_count > 0 && (
              <details className="video-bad">
                <summary>읽을 수 없는 영상 {look.bad_count.toLocaleString()}개는 뺍니다</summary>
                <ul>
                  {look.bad.map((b) => (
                    <li key={b.name}>
                      {b.name} <span className="muted">— {b.reason}</span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}
      </div>
    </div>
  );
}

/** Class names for images nobody has labelled: typed, or those of one of the project's class lists. */
export function ClassNames({
  projectId,
  value,
  onChange,
  inherits,
  inheritsSpace,
}: {
  projectId: string;
  value: string;
  onChange: (text: string) => void;
  inherits: string; // the dataset whose classes are used when left empty ("" for a new one)
  inheritsSpace?: string; // the class list its newest version has
}) {
  const [spaces, setSpaces] = useState<{ id: string; name: string; classes: string[] }[]>([]);
  useEffect(() => {
    void api<typeof spaces>(`/projects/${projectId}/label-spaces`).then(setSpaces).catch(() => undefined);
  }, [projectId]);
  const offered = spaces.filter((s) => s.classes.length > 0);
  // left empty it comes to a version without a class: said here, not kept from anyone
  const none = !value.trim() && (!inherits || spaces.some((s) => s.name === inheritsSpace && s.classes.length === 0));
  return (
    <label>
      클래스 이름 <span className="muted small">(쉼표로 나눔)</span>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={inherits ? `비우면 ${inherits}의 클래스` : "예: car, person, bike"}
      />
      {offered.length > 0 && (
        <span className="class-lists">
          <span className="muted small">이 프로젝트의 것:</span>
          {offered.slice(0, 6).map((s) => (
            <button key={s.id} type="button" className="link small" title={s.classes.join(", ")} onClick={() => onChange(s.classes.join(", "))}>
              {s.classes.slice(0, 3).join(", ")}
              {s.classes.length > 3 ? ` 외 ${s.classes.length - 3}개` : ""}
            </button>
          ))}
        </span>
      )}
      {none && (
        <span className="notice compact no-class-names">
          비워 두면 클래스가 없는 버전이 되어, 클래스를 더할 때까지 라벨을 달거나 배경으로 정할 수 없습니다. 나중에 라벨 고치기나 버전 화면의
          클래스 탭에서 더할 수 있고, 오토라벨 결과를 새 버전으로 만들면 그 라벨 이름이 클래스가 됩니다.
        </span>
      )}
    </label>
  );
}

/** On a version made from videos: what was taken from each, what was left out and why. Picking one narrows the images. */
export function VideoRecord({ stats, picked, onPick }: { stats: ReleaseStats; picked: string[]; onPick: (names: string[]) => void }) {
  const made = stats.video;
  if (!made) return null;
  const s = made.settings;
  const parts = [
    `${s.every}초마다 한 장`,
    s.max_frames ? `영상마다 최대 ${s.max_frames.toLocaleString()}장` : "장수 제한 없음",
    ...(s.skip_same ? ["거의 같은 화면은 건너뜀"] : []),
    ...(s.start || s.end ? [`${clock(Number(s.start))}부터 ${s.end ? clock(Number(s.end)) : "끝"}까지`] : []),
  ];
  return (
    <details className="card fold video-record">
      <summary>
        영상 {made.used.toLocaleString()}개에서 뽑음{made.left_out > 0 ? ` · 뺀 영상 ${made.left_out.toLocaleString()}개` : ""}
      </summary>
      <p className="muted small">
        {parts.join(" · ")} · 영상 폴더 <code className="mono">{made.source}</code>
      </p>
      <ul>
        {made.videos.map((v) => (
          <li key={v.name}>
            <button type="button" className={`link small ${picked.includes(v.name) ? "active" : ""}`} onClick={() => onPick(picked.includes(v.name) ? picked.filter((p) => p !== v.name) : [...picked, v.name])}>
              {v.name}
            </button>
            <span className="muted small">
              {clock(v.seconds)} · {v.frames.toLocaleString()}장{v.same ? ` · 거의 같은 화면 ${v.same.toLocaleString()}번 건너뜀` : ""}
              {v.note ? ` · ${v.note}` : ""}
            </span>
          </li>
        ))}
        {made.skipped.map((v) => (
          <li key={`x${v.name}`} className="left-out">
            <span className="small">{v.name}</span>
            <span className="small bad-text">뺌 — {v.reason}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}
