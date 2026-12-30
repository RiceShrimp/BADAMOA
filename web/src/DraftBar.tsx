import { type FormEvent, useState } from "react";
import { api } from "./api";
import type { ChangeFilter, ChangeKind, DraftChanges, DraftInfo, ReleaseInfo } from "./catalogTypes";
import { withWa } from "./josa";
import { CHANGE_LABEL } from "./labelDiff";
import { type ReviewRecord, ReviewSummary, unapprovedWords } from "./ReviewRecord";
import { freeVersion, useTakenVersions } from "./ReleaseMaker";
import { type DivisionView, NO_SPLIT, type SplitChoice, SplitPicker, UndividedNotice, mostlyUndivided, splitReady, toDivide } from "./SplitPicker";
import { Icon, Modal, timeAgo, usePolling } from "./ui";
import "./cameIn.css";

const KINDS: ChangeKind[] = ["added", "removed", "moved", "reclassed"];
const STATE_WORD: Record<string, string> = { labelled: "라벨 있음", background: "배경", unlabelled: "아직 안 함" };

/** What the work in progress changed, like a commit's summary: labels added, removed, moved and reclassed,
 * class changes, state changes, who fixed. ``onPick`` filters the grid to the images changed that way. */
export function ChangeSummary({
  changes,
  picked,
  onPick,
}: {
  changes: DraftChanges;
  picked?: ChangeFilter;
  onPick?: (kind: ChangeFilter) => void;
}) {
  const sign: Record<ChangeKind, string> = { added: "+", removed: "−", moved: "", reclassed: "" };
  return (
    <div className="change-summary">
      <div className="change-chips">
        {KINDS.map((kind) => (
          <button
            key={kind}
            type="button"
            className={`change-chip change-${kind} ${picked === kind ? "active" : ""}`}
            disabled={!onPick || changes.boxes[kind] === 0}
            onClick={() => onPick?.(picked === kind ? "" : kind)}
            title={onPick ? `${CHANGE_LABEL[kind]} 라벨이 있는 이미지 ${changes.images_by_kind[kind].toLocaleString()}장만 보기` : undefined}
          >
            <strong>
              {sign[kind]}
              {changes.boxes[kind].toLocaleString()}
            </strong>{" "}
            {CHANGE_LABEL[kind]}
            <span className="muted"> · {changes.images_by_kind[kind].toLocaleString()}장</span>
          </button>
        ))}
        {(
          [
            ["in", "들어온 이미지", "+"],
            ["out", "빠진 이미지", "−"],
            ["split", "split이 바뀐 이미지", ""],
          ] as const
        ).map(
          ([kind, label, mark]) =>
            (changes.items?.[kind] ?? 0) > 0 && (
              <button key={kind} type="button" className={`change-chip ${picked === kind ? "active" : ""}`} disabled={!onPick} onClick={() => onPick?.(picked === kind ? "" : kind)} title={onPick ? `${label}만 보기` : undefined}>
                <strong>
                  {mark}
                  {changes.items?.[kind].toLocaleString()}
                </strong>{" "}
                {label}
              </button>
            ),
        )}
        {changes.hidden.images > 0 && (
          <button
            type="button"
            className={`change-chip ${picked === "hidden" ? "active" : ""}`}
            disabled={!onPick}
            onClick={() => onPick?.(picked === "hidden" ? "" : "hidden")}
            title={onPick ? `가릴 곳이 바뀐 이미지 ${changes.hidden.images.toLocaleString()}장만 보기` : undefined}
          >
            <strong>
              +{changes.hidden.added.toLocaleString()} −{changes.hidden.removed.toLocaleString()}
            </strong>{" "}
            가릴 곳<span className="muted"> · {changes.hidden.images.toLocaleString()}장</span>
          </button>
        )}
      </div>
      {(changes.classes?.added.length ?? 0) + (changes.classes?.removed.length ?? 0) > 0 && (
        <div className="small">
          <span className="muted">클래스 목록: </span>
          {[...(changes.classes?.added ?? []).slice(0, 8).map((c) => `+${c}`), ...(changes.classes?.removed ?? []).slice(0, 8).map((c) => `−${c}`)].join(" · ")}
          {(changes.classes?.added.length ?? 0) > 8 || (changes.classes?.removed.length ?? 0) > 8 ? " …" : ""}
        </div>
      )}
      {changes.class_changes.length > 0 && (
        <div className="small">
          <span className="muted">클래스 바뀜: </span>
          {changes.class_changes.map((c, n) => (
            <span key={n}>
              {n > 0 && " · "}
              {c.from} → {c.to} <span className="muted">{c.count}</span>
            </span>
          ))}
        </div>
      )}
      {changes.states.length > 0 && (
        <div className="small">
          <span className="muted">상태 바뀜: </span>
          {changes.states.map((c, n) => (
            <span key={n}>
              {n > 0 && " · "}
              {STATE_WORD[c.from] ?? c.from} → {STATE_WORD[c.to] ?? c.to} <span className="muted">{c.count}장</span>
            </span>
          ))}
        </div>
      )}
      {changes.editors.length > 0 && (
        <div className="small muted">고친 사람: {changes.editors.map((e) => `${e.name} ${e.images}장`).join(" · ")}</div>
      )}
      {(changes.modules?.length ?? 0) > 0 && (
        <div className="small muted">모듈이 라벨 (사람이 정하지 않음): {changes.modules?.map((m) => `${m.name} ${m.images}장`).join(" · ")}</div>
      )}
    </div>
  );
}

/** Who fixed labels in it, and the modules that labelled images nobody decided about. */
const whose = (draft: DraftInfo) => [...draft.editors, ...(draft.modules ?? []).map((m) => `모듈 ${m}`)].join(", ");

interface Rebased {
  base: string;
  kept: number;
  overlapping: number[];
  dropped: number;
}

/** " · 더한 클래스 truck, bus" ("" when none). */
const more = (draft: { added_classes?: string[] }) => (draft.added_classes?.length ? ` · 더한 클래스 ${draft.added_classes.join(", ")}` : "");

/** On a version screen: the dataset has fixed labels that are not a version yet. */
export function DraftNotice({ release }: { release: ReleaseInfo }) {
  const draft = release.draft;
  if (!draft || release.status === "draft") return null;
  const here = draft.base?.id === release.id;
  return (
    <a className="card draft-notice" href={`#/datasets/${draft.id}`}>
      <Icon name="edit" size={15} />
      <span>
        <strong>작업 중</strong> · 고친 이미지 {draft.edited.toLocaleString()}장{more(draft)}
        {draft.base && !here && ` (바탕 ${draft.base.version})`}
        {whose(draft) && ` · ${whose(draft)}`} — 아직 버전이 아닙니다
      </span>
      <span className="link">
        열기 <Icon name="arrow" size={12} />
      </span>
    </a>
  );
}

/** On the work in progress itself: what it is based on, and making it a version or throwing it away. */
export function DraftActions({ release, onChanged }: { release: ReleaseInfo; onChanged: () => void }) {
  const draft = release.draft;
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  if (!draft) return null;

  const discard = async () => {
    const text = `작업 중에서 고친 이미지 ${draft.edited.toLocaleString()}장${draft.added_classes?.length ? `과 더한 클래스(${draft.added_classes.join(", ")})` : ""}을 모두 되돌릴까요?\n고친 라벨은 각 이미지의 라벨 기록에 남지만, 새 버전에는 들어가지 않습니다.`;
    if (!window.confirm(text)) return;
    setBusy(true);
    try {
      const done = await api<{ latest_id: string | null }>(`/releases/${release.id}/discard`, { method: "POST" });
      window.location.hash = done.latest_id ? `#/datasets/${done.latest_id}` : `#/datasets/project/${release.project_id}`;
    } catch (e) {
      setMessage({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };
  const rebase = async () => {
    if (!draft.behind) return;
    setBusy(true);
    try {
      const done = await api<Rebased>(`/releases/${release.id}/rebase`, { method: "POST" });
      const parts = [`바탕을 ${done.base}(으)로 옮겼습니다 · 고친 이미지 ${done.kept.toLocaleString()}장`];
      if (done.overlapping.length) parts.push(`${done.overlapping.length.toLocaleString()}장은 ${done.base}에서도 라벨이 바뀌어 고친 쪽을 남겼습니다`);
      if (done.dropped) parts.push(`${done.dropped.toLocaleString()}장은 ${done.base}에 없어 뺐습니다`);
      setMessage({ ok: true, text: parts.join(" · ") });
      onChanged();
    } catch (e) {
      setMessage({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {draft.behind && (
        <div className="notice draft-behind">
          작업 중을 시작한 뒤 새 버전 {draft.behind.version}이(가) 들어왔습니다. 고친 라벨을 {draft.behind.version}에 얹으려면 바탕을 옮기세요.
          <button className="small" onClick={() => void rebase()} disabled={busy}>
            바탕을 {draft.behind.version}(으)로 옮기기
          </button>
        </div>
      )}
      {message && <div className={message.ok ? "notice ok" : "error"}>{message.text}</div>}
      <div className="head-actions">
        <button className="danger" onClick={() => void discard()} disabled={busy}>
          모두 되돌리기
        </button>
        <a className="btn" href={`#/review/${release.id}`} title="작업 중의 라벨에서 확인할 것을 찾아보고 고칩니다">
          검수하기
        </a>
        <button className="primary" onClick={() => setConfirming(true)} disabled={busy || (draft.edited === 0 && !draft.added_classes?.length)}>
          버전으로 확정
        </button>
      </div>
      {confirming && (
        <ConfirmDraft
          release={release}
          onClose={() => setConfirming(false)}
          onDone={() => {
            setConfirming(false);
            onChanged();
          }}
        />
      )}
    </>
  );
}

/** The work in progress's line under its title. */
export function DraftLine({ release }: { release: ReleaseInfo }) {
  const draft = release.draft;
  if (!draft) return null;
  return (
    <p className="muted">
      {draft.base && (
        <>
          바탕 <a href={`#/datasets/${draft.base.id}`}>{draft.base.version}</a> ·{" "}
        </>
      )}
      고친 이미지 {draft.edited.toLocaleString()}장{more(draft)}{whose(draft) && ` · ${whose(draft)}`} · {timeAgo(draft.created_at)} 시작 ·
      아직 버전이 아니라 학습 · 내려받기에는 쓸 수 없습니다
    </p>
  );
}

/** 버전으로 확정: a name, a note, train · val · test, and what is in it. Opened from 작업 중 and from 검수; ``onDone``
 * gets the version it made. */
export function ConfirmDraft({ release, onClose, onDone }: { release: ReleaseInfo; onClose: () => void; onDone: (releaseId: string) => void }) {
  const { data: changes } = usePolling(() => api<DraftChanges>(`/releases/${release.id}/changes`), 0, [release.id]);
  const { data: review } = usePolling(() => api<ReviewRecord>(`/releases/${release.id}/review`), 0, [release.id]);
  const draft = release.draft!;
  const [typed, setVersion] = useState<string | null>(null); // null: the next free name
  const taken = useTakenVersions(release, release.dataset.name);
  const version = typed ?? freeVersion(draft.base?.version ?? "v1", taken);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [split, setSplit] = useState<SplitChoice>(NO_SPLIT);
  const [division, setDivision] = useState<DivisionView | null>(null);
  const [asking, setAsking] = useState(false); // most images have no split: said, not passed over
  const look = (view: DivisionView | null) => {
    if (!division && view && mostlyUndivided(view) && !view.last.left) {
      setAsking(true);
      setSplit({ ...NO_SPLIT, mode: "" });
    }
    setDivision(view);
  };
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const divide = toDivide(split, division) ?? (asking ? { left: true } : null);
      const made = await api<{ release_id: string }>(`/releases/${release.id}/confirm`, { body: { version, note, divide } });
      onDone(made.release_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };
  return (
    <Modal title="버전으로 확정" onClose={onClose}>
      <form onSubmit={submit}>
        <p className="muted">
          {draft.base ? `${draft.base.version}에 ` : ""}고친 이미지 {draft.edited.toLocaleString()}장의 라벨{draft.added_classes?.length ? `과 새 클래스 ${draft.added_classes.join(", ")}` : ""}을 얹어 {release.dataset.name}의 새 버전으로
          만듭니다. 확정한 버전은 바뀌지 않고, 학습 · 내려받기에 쓸 수 있습니다.
        </p>
        {(review?.unapproved?.images ?? 0) > 0 && (
          <div className="notice warn unapproved">
            라벨링 묶음에서 아직 확인이 끝나지 않은 이미지 <strong>{review?.unapproved?.images.toLocaleString()}장</strong>의 라벨도 이 버전에
            들어갑니다. 먼저 확인하려면 묶음을 여세요.
            <ul className="unapproved-sets">
              {review?.unapproved?.sets.map((s) => (
                <li key={s.id}>
                  <a href={`#/labeling/${s.id}`}>{s.name}</a> <span className="muted">{unapprovedWords(s)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        <label>
          버전 이름
          <input value={version} onChange={(e) => setVersion(e.target.value)} autoFocus required />
        </label>
        <label>
          메모
          <textarea value={note} onChange={(e) => setNote(e.target.value)} rows={3} placeholder={draft.added_classes?.length ? "비우면 더한 클래스와 고친 이미지 수" : `비우면 "이미지 ${draft.edited.toLocaleString()}장의 라벨을 고침"`} />
        </label>
        <div className="field-label">
          train · val · test
          {asking && <UndividedNotice view={division} />}
          <SplitPicker about={release.id} load={(divide) => api<DivisionView>(`/releases/${release.id}/division`, { body: divide })} choice={split} onChange={setSplit} onView={look} />
        </div>
        <div className="field-label">
          바뀐 내용 <span className="muted small">({withWa(draft.base?.version ?? "바탕")} 비교)</span>
          {changes ? <ChangeSummary changes={changes} /> : <span className="muted small">세는 중…</span>}
        </div>
        <div className="field-label">
          검수 기록 <span className="muted small">(버전에 함께 남음 · 걸린 이미지 {draft.base?.version ?? "바탕"} → 이 버전)</span>
          {review ? <ReviewSummary record={review} /> : <span className="muted small">세는 중…</span>}
        </div>
        <p className="muted small">클래스 이름을 바꾸고 합치거나 이미지를 일부만 담으려면, 확정한 뒤 그 버전에서 "새 버전"을 쓰세요.</p>
        {!splitReady(split) && <p className="muted small">train · val · test를 어떻게 할지 고르면 확정할 수 있습니다.</p>}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button className="primary" disabled={saving || !version.trim() || !splitReady(split)}>
            {saving ? "확정하는 중…" : "확정"}
          </button>
        </div>
      </form>
    </Modal>
  );
}
