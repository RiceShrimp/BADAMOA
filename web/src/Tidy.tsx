import { useEffect, useState } from "react";
import { api } from "./api";
import { Icon, Modal, timeAgo, usePolling } from "./ui";

/**
 * 검수's fixes for everything a check lists, at once (the Hub's ``tidy``): looked at first, the least certain ones, some
 * left out; saved into the work in progress; put back as a whole.
 * - ``duplicate`` 한 번에 정리: of the boxes lying on one object one stays and the rest are deleted.
 * - ``fit`` 한 번에 바꾸기: labels take the box several models draw alike.
 * - ``checks`` 한 번에 고치기: what the checks picked found, one or several, each put right in its way.
 */
export type TidyKind = "duplicate" | "fit" | "checks";
/** What each check's findings become when they are put right at once (the Hub's ``tidy.ACTS``): the others need someone to
 * say which is right. */
export const BULK: Record<string, { act: string; careful?: string; takes?: boolean }> = {
  "model:extra": { act: "모델 박스를 라벨로 넣기" },
  "model:reclass": { act: "모델의 클래스로 바꾸기" },
  "model:missed": { act: "라벨 빼기", careful: "모델이 놓친 진짜 물체가 많이 섞입니다. 아래 그림을 꼭 확인하세요", takes: true },
  "model:shifted": { act: "모델 박스로 바꾸기", careful: "라벨이 맞고 모델이 틀린 것도 섞입니다" },
  "model:fit": { act: "여러 모델이 같게 그린 박스로 바꾸기" },
  "rule:duplicate": { act: "겹친 박스 중 큰 것만 남기기" },
  "rule:tiny": { act: "라벨 빼기", careful: "멀리 있는 진짜 물체도 섞입니다", takes: true },
};
interface Sample {
  id: number;
  file_name: string;
  width: number;
  height: number;
  thumb_url: string | null;
  image_url: string | null;
  overlap?: number;
  pairs?: { gone: number[]; kept: number[]; overlap: number }[];
  off?: number; // the furthest a side of its labels is off
  swaps?: { label: number[]; box: number[]; level: number; off: number }[];
  sure?: number; // the least sure of its changes
  changes?: { check: string; gone: number[] | null; kept: number[] | null; sure: number }[];
}
interface Plan {
  limit?: number;
  images: number;
  boxes: number;
  solved: number; // found in this version, put right in the work in progress already
  fixed: number; // ... of those: a person fixed them there, they are left alone
  samples: Sample[];
  by?: Record<string, number>; // several checks: the labels each is on
  why: string;
}
export interface TidyRun {
  run: string;
  kind: TidyKind;
  by: string;
  at: string;
  images: number;
  boxes: number;
  release_id: string; // the work in progress
}
type Keep = "large" | "small";
const CLOSE = 0.9; // under this, boxes on each other may well be two objects

const percent = (v: number) => `${Math.floor(v * 1000) / 10}%`;

/** What becomes of a sample's labels: the box each has now (gone) and the one there will be (kept), the least certain
 * first. */
function becomes(s: Sample): { gone: number[] | null; kept: number[] | null }[] {
  if (s.changes) return s.changes;
  if (s.swaps) return s.swaps.map((x) => ({ gone: x.label, kept: x.box }));
  return [...(s.pairs ?? [])].sort((a, b) => a.overlap - b.overlap);
}

/** The place on the image it is about: the box that will be there, and those that go. */
function Before({ sample }: { sample: Sample }) {
  const { width: w, height: h } = sample;
  const pairs = becomes(sample);
  const all = [pairs[0].gone, pairs[0].kept].filter((b): b is number[] => b !== null);
  const x1 = Math.min(...all.map((b) => (b[1] - b[3] / 2) * w));
  const y1 = Math.min(...all.map((b) => (b[2] - b[4] / 2) * h));
  const x2 = Math.max(...all.map((b) => (b[1] + b[3] / 2) * w));
  const y2 = Math.max(...all.map((b) => (b[2] + b[4] / 2) * h));
  const tall = Math.max(y2 - y1, ((x2 - x1) * 3) / 4) * 1.5;
  const wide = (tall * 4) / 3;
  const view = [(x1 + x2) / 2 - wide / 2, (y1 + y2) / 2 - tall / 2, wide, tall];
  const line = wide / 90;
  const box = (b: number[], key: string, cls: string) => (
    <rect
      key={key}
      className={cls}
      x={(b[1] - b[3] / 2) * w}
      y={(b[2] - b[4] / 2) * h}
      width={b[3] * w}
      height={b[4] * h}
      strokeWidth={line}
      strokeDasharray={cls === "gone" ? `${line * 3} ${line * 2.4}` : undefined}
    />
  );
  return (
    <svg className="tidy-shot" viewBox={view.join(" ")} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      {sample.thumb_url && <image href={sample.thumb_url} width={w} height={h} preserveAspectRatio="none" />}
      {sample.image_url && <image href={sample.image_url} width={w} height={h} preserveAspectRatio="none" />}
      {pairs.map((p, i) => p.kept && box(p.kept, `k${i}`, "kept"))}
      {pairs.map((p, i) => p.gone && box(p.gone, `g${i}`, "gone"))}
    </svg>
  );
}

export function TidyDialog({
  kind,
  picks = [],
  names = {},
  releaseId,
  query,
  inDraft,
  onClose,
  onDone,
}: {
  kind: TidyKind;
  picks?: string[]; // ``checks``: those that can be put right at once
  names?: Record<string, string>; // … and what they are called
  releaseId: string;
  query: string; // the list's conditions
  inDraft: boolean;
  onClose: () => void;
  onDone: (images: number, boxes: number) => void;
}) {
  const fit = kind === "fit";
  const [keep, setKeep] = useState<Keep>("large");
  const [level, setLevel] = useState<"3" | "32">("3"); // 확실 only, or 유력 as well
  const [apart, setApart] = useState(false); // also what the check sets apart
  const many = kind === "checks";
  // ``checks``: these of them. Those that take labels away are not on by themselves beside others
  const [only, setOnly] = useState<string[]>(() => (picks.length > 1 && picks.some((k) => !BULK[k].takes) ? picks.filter((k) => !BULK[k].takes) : picks));
  const [hide, setHide] = useState(true); // … and leave a place to hide where they were
  const [byHand, setByHand] = useState(false); // … and also in images a person fixed
  const how = many ? { only, by_hand: byHand, hide, level, keep } : fit ? { level, apart } : { keep };
  const asked = new URLSearchParams({ kind, ...Object.fromEntries(Object.entries(how).map(([k, v]) => [k, String(v)])) }).toString();
  const [plan, setPlan] = useState<Plan | null>(null);
  const [skip, setSkip] = useState<Set<number>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    setError(null);
    if (many && only.length === 0) return setPlan(null);
    api<Plan>(`/releases/${releaseId}/tidy?${query}&${asked}`)
      .then((p) => live && setPlan(p))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [releaseId, query, asked]);
  const left = plan?.samples.filter((s) => skip.has(s.id)) ?? [];
  const images = (plan?.images ?? 0) - left.length;
  const boxes = (plan?.boxes ?? 0) - left.reduce((n, s) => n + becomes(s).length, 0);
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const done = await api<{ images: number; boxes: number }>(`/releases/${releaseId}/tidy?${query}`, { body: { kind, ...how, skip: [...skip] } });
      onDone(done.images, done.boxes);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };
  const toggle = (id: number) =>
    setSkip((was) => {
      const next = new Set(was);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  return (
    <Modal title={many ? "걸린 것 한 번에 고치기" : fit ? "모델 박스로 한 번에 바꾸기" : "겹친 박스 한 번에 정리"} onClose={onClose}>
      {!plan && !error && (!many || only.length > 0) && <p className="muted">{many ? "고칠 라벨을 세는 중…" : fit ? "바꿀 라벨을 세는 중…" : "겹친 박스를 세는 중…"}</p>}
      {many && (
        <>
          <ul className="bulk-picks">
            {picks.map((key) => (
              <li key={key}>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={only.includes(key)}
                    disabled={picks.length === 1}
                    onChange={() => setOnly(only.includes(key) ? only.filter((k) => k !== key) : [...only, key])}
                  />
                  <span>
                    {names[key] ?? key} <span className="muted">→ {BULK[key].act}</span>
                    {BULK[key].careful && only.includes(key) && <span className="bulk-careful small"> {BULK[key].careful}</span>}
                  </span>
                  <span className="num muted small">{plan?.by?.[key] != null && only.includes(key) ? `라벨 ${plan.by[key].toLocaleString()}개` : ""}</span>
                </label>
              </li>
            ))}
          </ul>
          {only.some((k) => BULK[k].takes) && (
            <div className="tidy-options">
              <span className="small">뺀 자리는</span>
              <span className="segmented">
                {[true, false].map((v) => (
                  <button key={String(v)} type="button" className={hide === v ? "active" : ""} aria-pressed={hide === v} onClick={() => setHide(v)}>
                    {v ? "가릴 곳으로 두기" : "그냥 지우기"}
                  </button>
                ))}
              </span>
              <span className="muted small">{hide ? "학습할 때 회색으로 칠해, 진짜 물체였어도 배경으로 배우지 않습니다" : "학습할 때 그 자리를 배경으로 배웁니다"}</span>
            </div>
          )}
          <label className="check small" title="사람이 고친 라벨은 모델과 달라도 사람의 판단입니다">
            <input type="checkbox" checked={byHand} onChange={(e) => setByHand(e.target.checked)} />
            <span>
              사람이 직접 고친 이미지도 고치기
              {!byHand && (plan?.fixed ?? 0) > 0 && <span className="muted"> · 지금은 {plan!.fixed.toLocaleString()}장을 그대로 둡니다</span>}
            </span>
          </label>
        </>
      )}
      {many && plan && plan.images === 0 && only.length > 0 && <p>한 번에 고칠 것이 없습니다.</p>}
      {!many && plan && plan.images === 0 && (
        <p>
          {fit ? `${level === "3" ? "확실한" : "확실하거나 유력한"} 것 가운데 바꿀 라벨이 없습니다.` : "지울 겹친 박스가 없습니다."}
          {plan.solved > 0 && ` 이 버전에서 찾은 ${plan.solved.toLocaleString()}장은 모두 작업 중에서 ${fit ? "바꿨거나 사람이 고쳤습니다" : "정리됐습니다"}.`}
          {fit && level === "3" && plan.solved === 0 && (
            <span className="muted"> 세 종류의 모델이 같은 박스를 그려야 확실한 것이 됩니다. &quot;유력한 것도&quot;를 누르면 나머지도 그림으로 보고 고를 수 있습니다.</span>
          )}
        </p>
      )}
      {fit && plan && (
        <div className="tidy-options">
          <span className="small">바꿀 것</span>
          <span className="segmented">
            {(["3", "32"] as const).map((v) => (
              <button
                key={v}
                type="button"
                className={level === v ? "active" : ""}
                aria-pressed={level === v}
                onClick={() => setLevel(v)}
                title={v === "3" ? "세 종류의 모델이 같은 박스를 그린 것만" : "두 종류의 모델이(또는 같은 종류 둘이 확신하며) 같은 박스를 그린 것도"}
              >
                {v === "3" ? "확실한 것만" : "유력한 것도"}
              </button>
            ))}
          </span>
          <label className="check inline-check small" title="다른 라벨과 겹친 물체, 가릴 곳이나 이미지 가장자리에 걸친 물체, 모델 박스가 옆 물체까지 덮은 것. 지금 라벨이 맞을 수도 있습니다">
            <input type="checkbox" checked={apart} onChange={(e) => setApart(e.target.checked)} />
            따로 둔 것도
          </label>
          <span className="muted small">모델 하나만 본 것(참고)은 한 번에 바꾸지 않습니다</span>
        </div>
      )}
      {plan && plan.images > 0 && (
        <>
          {many ? (
            <p>
              이미지 <strong>{images.toLocaleString()}장</strong>에서 라벨 <strong>{boxes.toLocaleString()}개</strong>를 고칩니다. 문제 없음으로 둔 것은 건드리지 않습니다.
            </p>
          ) : fit ? (
            <p>
              이미지 <strong>{images.toLocaleString()}장</strong>에서 라벨 <strong>{boxes.toLocaleString()}개</strong>의 박스를 여러 모델이 같게
              그린 박스로 바꿉니다. 클래스는 그대로입니다.
              {plan.solved > plan.fixed && <span className="muted"> 이미 바뀐 {(plan.solved - plan.fixed).toLocaleString()}장은 그대로 둡니다.</span>}
              {plan.fixed > 0 && <span className="muted"> 작업 중에서 사람이 고친 {plan.fixed.toLocaleString()}장은 건드리지 않습니다.</span>}
            </p>
          ) : (
          <p>
            같은 물체에 겹친 박스 중 하나만 남기고, 이미지 <strong>{images.toLocaleString()}장</strong>에서 박스{" "}
            <strong>{boxes.toLocaleString()}개</strong>를 지웁니다.
            {plan.solved > 0 && <span className="muted"> 이미 정리된 {plan.solved.toLocaleString()}장은 그대로 둡니다.</span>}
          </p>
          )}
          {!fit && !many && (
          <div className="tidy-options">
            <span className="small">남길 박스</span>
            <span className="segmented">
              {(["large", "small"] as Keep[]).map((k) => (
                <button key={k} type="button" className={keep === k ? "active" : ""} aria-pressed={keep === k} onClick={() => setKeep(k)}>
                  {k === "large" ? "큰 것" : "작은 것"}
                </button>
              ))}
            </span>
            <span className="muted small">같은 클래스 박스가 {percent(plan.limit ?? 0)} 이상 겹친 것 (카드의 톱니에서 바꿈)</span>
          </div>
          )}
          {plan.limit != null && plan.limit < CLOSE && (
            <p className="tidy-warn small">
              <Icon name="alert" size={13} /> 기준이 {percent(plan.limit)}라서, 나란히 붙어 있는 다른 물체의 박스도 지워질 수 있습니다. 아래 그림을 꼭
              확인하세요.
            </p>
          )}
          <p className="muted small">
            {fit || many ? "덜 확실한" : "덜 겹친"} 것부터 {plan.samples.length}장입니다. <span className="tidy-key kept">{many ? "고친 뒤" : fit ? "바뀔 박스" : "남길 박스"}</span>{" "}
            <span className="tidy-key gone">{fit || many ? "지금 라벨" : "지울 박스"}</span> {fit || many ? "지금 라벨이 맞다면" : "서로 다른 물체라면"} 그림을 눌러 빼세요.
          </p>
          <div className="tidy-samples">
            {plan.samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`tidy-sample ${skip.has(s.id) ? "skipped" : ""}`}
                aria-pressed={skip.has(s.id)}
                onClick={() => toggle(s.id)}
                title={skip.has(s.id) ? "다시 넣기" : "이 이미지는 건드리지 않기"}
              >
                <Before sample={s} />
                <span className="small">
                  <span className="ellipsis">{s.file_name}</span>
                  <span className="muted num">{skip.has(s.id) ? "뺌" : many ? `${becomes(s).length}개` : fit ? `${Math.round((s.off ?? 0) * 100)}% 어긋남` : percent(s.overlap ?? 0)}</span>
                </span>
              </button>
            ))}
          </div>
          {!plan.why && (
            <p className="muted small">
              {inDraft ? "작업 중에 저장합니다." : "작업 중에 저장합니다. 이 버전은 그대로입니다."} {many ? "고친" : fit ? "바꾼" : "정리한"} 뒤에도 버전으로 확정하기 전까지 한 번에 되돌릴
              수 있습니다.
            </p>
          )}
        </>
      )}
      {plan?.why && plan.images > 0 && <div className="error">{plan.why}</div>}
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button type="button" onClick={onClose} disabled={busy}>
          {plan?.images ? "취소" : "닫기"}
        </button>
        {plan && plan.images > 0 && (
          <button type="button" className="primary" onClick={() => void run()} disabled={busy || boxes <= 0 || !!plan.why || (many && only.length === 0)}>
            {busy ? (many ? "고치는 중…" : fit ? "바꾸는 중…" : "정리하는 중…") : `${boxes.toLocaleString()}개 ${many ? "고치기" : fit ? "바꾸기" : "지우기"}`}
          </button>
        )}
      </div>
    </Modal>
  );
}

/** What was put right at once in the work in progress, each run with its way back. */
export function TidyRuns({ kind, releaseId, inDraft, nudge, onUndone }: { kind: TidyKind; releaseId: string; inDraft: boolean; nudge: unknown; onUndone: () => void }) {
  const { data: all, refresh } = usePolling(() => api<TidyRun[]>(`/releases/${releaseId}/tidied`), 0, [releaseId, nudge]);
  const runs = all?.filter((r) => r.kind === kind);
  const word = kind === "checks" ? "고치기" : kind === "fit" ? "바꾸기" : "정리";
  const [busy, setBusy] = useState("");
  const [said, setSaid] = useState<string | null>(null);
  useEffect(() => setSaid(null), [releaseId, nudge, kind]);
  const undo = async (r: TidyRun) => {
    if (!window.confirm(`이미지 ${r.images.toLocaleString()}장을 ${word} 전 라벨로 되돌릴까요?\n그 뒤에 따로 고친 이미지는 그대로 둡니다.`)) return;
    setBusy(r.run);
    try {
      const back = await api<{ images: number }>(`/releases/${releaseId}/tidied/undo`, { body: { run: r.run } });
      setSaid(`이미지 ${back.images.toLocaleString()}장을 ${word} 전으로 되돌렸습니다.`);
      void refresh();
      onUndone();
    } catch (e) {
      setSaid(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };
  if (!runs?.length && !said) return null;
  return (
    <div className="tidy-runs small">
      {said && <div>{said}</div>}
      {(runs ?? []).map((r) => (
        <div key={r.run}>
          <Icon name="check" size={13} />
          <span>
            {kind === "checks" ? "한 번에 고침" : kind === "fit" ? "모델 박스로 한 번에 바꿈" : "한 번에 정리함"}: 이미지 {r.images.toLocaleString()}장에서{" "}
            {kind === "duplicate" ? "겹친 박스" : "라벨"} {r.boxes.toLocaleString()}개{" "}
            <span className="muted">
              · {r.by} · {timeAgo(r.at)}
            </span>
          </span>
          {!inDraft && (
            <a className="small" href={`#/review/${r.release_id}`}>
              작업 중 보기
            </a>
          )}
          <button className="link small" onClick={() => void undo(r)} disabled={!!busy}>
            {busy === r.run ? "되돌리는 중…" : "되돌리기"}
          </button>
        </div>
      ))}
    </div>
  );
}
