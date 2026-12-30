import { useEffect, useState } from "react";
import { api } from "./api";
import { Icon, Modal, timeAgo, usePolling } from "./ui";

/**
 * 검수의 한 번에 정리: of the boxes lying on one object one stays and the rest are deleted, in every image the list
 * holds. Looked at first (the ones that overlap least, where two objects may have been taken for one), saved into the
 * work in progress, and put back as a whole.
 */
interface Sample {
  id: number;
  file_name: string;
  width: number;
  height: number;
  thumb_url: string | null;
  image_url: string | null;
  overlap: number;
  pairs: { gone: number[]; kept: number[]; overlap: number }[];
}
interface Plan {
  limit: number;
  images: number;
  boxes: number;
  solved: number; // found in this version, put right in the work in progress already
  samples: Sample[];
  why: string;
}
export interface TidyRun {
  run: string;
  by: string;
  at: string;
  images: number;
  boxes: number;
  release_id: string; // the work in progress
}
type Keep = "large" | "small";
const CLOSE = 0.9; // under this, boxes on each other may well be two objects

const percent = (v: number) => `${Math.floor(v * 1000) / 10}%`;

/** The place on the image where the boxes lie on each other: the one that stays, and those deleted. */
function Overlap({ sample }: { sample: Sample }) {
  const { width: w, height: h, pairs } = sample;
  const worst = pairs.reduce((a, b) => (b.overlap < a.overlap ? b : a));
  const all = [worst.gone, worst.kept];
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
      {pairs.map((p, i) => box(p.kept, `k${i}`, "kept"))}
      {pairs.map((p, i) => box(p.gone, `g${i}`, "gone"))}
    </svg>
  );
}

export function TidyDialog({
  releaseId,
  query,
  inDraft,
  onClose,
  onDone,
}: {
  releaseId: string;
  query: string; // the list's conditions
  inDraft: boolean;
  onClose: () => void;
  onDone: (images: number, boxes: number) => void;
}) {
  const [keep, setKeep] = useState<Keep>("large");
  const [plan, setPlan] = useState<Plan | null>(null);
  const [skip, setSkip] = useState<Set<number>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    api<Plan>(`/releases/${releaseId}/tidy?${query}&keep=${keep}`)
      .then((p) => live && setPlan(p))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [releaseId, query, keep]);
  const left = plan?.samples.filter((s) => skip.has(s.id)) ?? [];
  const images = (plan?.images ?? 0) - left.length;
  const boxes = (plan?.boxes ?? 0) - left.reduce((n, s) => n + s.pairs.length, 0);
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const done = await api<{ images: number; boxes: number }>(`/releases/${releaseId}/tidy?${query}`, { body: { keep, skip: [...skip] } });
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
    <Modal title="겹친 박스 한 번에 정리" onClose={onClose}>
      {!plan && !error && <p className="muted">겹친 박스를 세는 중…</p>}
      {plan && plan.images === 0 && (
        <p>
          지울 겹친 박스가 없습니다.
          {plan.solved > 0 && ` 이 버전에서 찾은 ${plan.solved.toLocaleString()}장은 모두 작업 중에서 정리됐습니다.`}
        </p>
      )}
      {plan && plan.images > 0 && (
        <>
          <p>
            같은 물체에 겹친 박스 중 하나만 남기고, 이미지 <strong>{images.toLocaleString()}장</strong>에서 박스{" "}
            <strong>{boxes.toLocaleString()}개</strong>를 지웁니다.
            {plan.solved > 0 && <span className="muted"> 이미 정리된 {plan.solved.toLocaleString()}장은 그대로 둡니다.</span>}
          </p>
          <div className="tidy-options">
            <span className="small">남길 박스</span>
            <span className="segmented">
              {(["large", "small"] as Keep[]).map((k) => (
                <button key={k} type="button" className={keep === k ? "active" : ""} aria-pressed={keep === k} onClick={() => setKeep(k)}>
                  {k === "large" ? "큰 것" : "작은 것"}
                </button>
              ))}
            </span>
            <span className="muted small">같은 클래스 박스가 {percent(plan.limit)} 이상 겹친 것 (카드의 톱니에서 바꿈)</span>
          </div>
          {plan.limit < CLOSE && (
            <p className="tidy-warn small">
              <Icon name="alert" size={13} /> 기준이 {percent(plan.limit)}라서, 나란히 붙어 있는 다른 물체의 박스도 지워질 수 있습니다. 아래 그림을 꼭
              확인하세요.
            </p>
          )}
          <p className="muted small">
            덜 겹친 것부터 {plan.samples.length}장입니다. <span className="tidy-key kept">남길 박스</span>{" "}
            <span className="tidy-key gone">지울 박스</span> 서로 다른 물체라면 그림을 눌러 빼세요.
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
                <Overlap sample={s} />
                <span className="small">
                  <span className="ellipsis">{s.file_name}</span>
                  <span className="muted num">{skip.has(s.id) ? "뺌" : percent(s.overlap)}</span>
                </span>
              </button>
            ))}
          </div>
          {!plan.why && (
            <p className="muted small">
              {inDraft ? "작업 중에 저장합니다." : "작업 중에 저장합니다. 이 버전은 그대로입니다."} 정리한 뒤에도 버전으로 확정하기 전까지 한 번에 되돌릴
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
          <button type="button" className="primary" onClick={() => void run()} disabled={busy || boxes <= 0 || !!plan.why}>
            {busy ? "정리하는 중…" : `${boxes.toLocaleString()}개 지우기`}
          </button>
        )}
      </div>
    </Modal>
  );
}

/** What was put right at once in the work in progress, each run with its way back. */
export function TidyRuns({ releaseId, inDraft, nudge, onUndone }: { releaseId: string; inDraft: boolean; nudge: unknown; onUndone: () => void }) {
  const { data: runs, refresh } = usePolling(() => api<TidyRun[]>(`/releases/${releaseId}/tidied`), 0, [releaseId, nudge]);
  const [busy, setBusy] = useState("");
  const [said, setSaid] = useState<string | null>(null);
  useEffect(() => setSaid(null), [releaseId, nudge]);
  const undo = async (r: TidyRun) => {
    if (!window.confirm(`이미지 ${r.images.toLocaleString()}장을 정리 전 라벨로 되돌릴까요?\n정리한 뒤에 따로 고친 이미지는 그대로 둡니다.`)) return;
    setBusy(r.run);
    try {
      const back = await api<{ images: number }>(`/releases/${releaseId}/tidied/undo`, { body: { run: r.run } });
      setSaid(`이미지 ${back.images.toLocaleString()}장을 정리 전으로 되돌렸습니다.`);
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
            한 번에 정리함: 이미지 {r.images.toLocaleString()}장에서 겹친 박스 {r.boxes.toLocaleString()}개{" "}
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
