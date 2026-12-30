import { type FormEvent, type ReactNode, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { DraftChanges, DraftInfo, ReleaseInfo } from "./catalogTypes";
import { withWa } from "./josa";
import { splitWords } from "./PickData";
import { Icon, Modal, timeAgo, usePolling } from "./ui";
import "./versionStory.css";

type Brief = Pick<DraftChanges, "images" | "boxes" | "images_by_kind" | "hidden" | "items" | "classes">;

/** A version in the dataset's story (``versions.story``). */
export interface VersionRow {
  id: string;
  version: string;
  created_at: string;
  by: string;
  note: string;
  how: { id: string; name: string }[];
  from: { id: string; version: string } | null; // started again from this one
  for_training: boolean; // only collects images of other datasets for a training
  before: { id: string; version: string; gone: boolean } | null;
  changes: Brief | null; // not worked out yet
  items: number;
  states: Record<string, number>;
  splits: Record<string, number>;
  classes: number;
  label_space: string;
  used: { runs: number; models: number; run_names: { id: string; name: string }[]; model_names: { id: string; name: string; aliases: string[] }[] };
  review: { recorded: boolean; open: number | null } | null;
  came_in?: string;
}

interface Story {
  dataset: { id: string; name: string };
  project_id: string;
  draft: DraftInfo | null;
  versions: VersionRow[];
}

const n = (v: number | undefined) => (v ?? 0).toLocaleString();

/** 라벨 +40 −3 · 옮김 12 · 클래스 바뀜 2 · 이미지 +100. "" when nothing changed. */
export function changeWords(c: Brief): string {
  const labels = [c.boxes.added && `+${n(c.boxes.added)}`, c.boxes.removed && `−${n(c.boxes.removed)}`].filter(Boolean).join(" ");
  const images = [c.items?.in && `+${n(c.items.in)}`, c.items?.out && `−${n(c.items.out)}`].filter(Boolean).join(" ");
  const classes = [c.classes?.added.length && `+${c.classes.added.length}`, c.classes?.removed.length && `−${c.classes.removed.length}`].filter(Boolean).join(" ");
  return [
    images && `이미지 ${images}장`,
    labels && `라벨 ${labels}`,
    c.boxes.moved && `옮김 ${n(c.boxes.moved)}`,
    c.boxes.reclassed && `클래스 바뀜 ${n(c.boxes.reclassed)}`,
    c.items?.split && `split 바뀜 ${n(c.items.split)}장`,
    c.hidden.images && `가릴 곳 바뀜 ${n(c.hidden.images)}장`,
    classes && `클래스 목록 ${classes}`,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The dataset's versions, the newest first, each told as what it is: how it came to be, what changed, who, what used it. */
export function VersionStory({ release, onCompare }: { release: ReleaseInfo; onCompare: (otherId: string) => void }) {
  const { data, error, refresh } = usePolling(() => api<Story>(`/datasets/${release.dataset.id}/versions`), 30000, [release.dataset.id]);
  const [found, setFound] = useState<Record<string, Brief>>({}); // worked out since the list was read
  const [showing, setShowing] = useState(""); // "": all · labels · training
  const [starting, setStarting] = useState<VersionRow | null>(null);
  const asking = useRef("");
  const missing = data?.versions.find((v) => v.before && !v.changes && !found[v.id]);
  // the numbers not kept yet, one version after another: the Hub counts each once
  useEffect(() => {
    if (!missing || asking.current === missing.id) return;
    asking.current = missing.id;
    api<Brief>(`/releases/${missing.id}/what-changed`)
      .then((changes) => setFound((now) => ({ ...now, [missing.id]: changes })))
      .catch(() => undefined);
  }, [missing]);
  if (error && !data) return <div className="error">{error}</div>;
  if (!data) return <p className="muted">불러오는 중…</p>;
  const training = data.versions.filter((v) => v.for_training).length;
  const both = training > 0 && training < data.versions.length;
  const shown = data.versions.filter((v) => !both || !showing || (showing === "training") === v.for_training);
  return (
    <>
    <section className="card version-story">
      {both && (
        <div className="segmented" role="group" aria-label="보일 버전">
          {[
            ["", `모두 ${data.versions.length}`],
            ["labels", `라벨 버전 ${data.versions.length - training}`],
            ["training", `학습용으로 모은 것 ${training}`],
          ].map(([id, label]) => (
            <button key={id} type="button" className={showing === id ? "active" : ""} aria-pressed={showing === id} onClick={() => setShowing(id)}>
              {label}
            </button>
          ))}
        </div>
      )}
      <ol>
        {data.draft && (
          <li className="working">
            <div className="version-main">
              <div className="version-title">
                <a href={`#/datasets/${data.draft.id}`}>
                  <strong>작업 중</strong>
                </a>
                <span className="tag accent">아직 버전 아님</span>
              </div>
              <div className="small">
                고친 이미지 {n(data.draft.edited)}장{data.draft.base && ` · 바탕 ${data.draft.base.version}`}
              </div>
            </div>
            <a className="btn small" href={`#/datasets/${data.draft.id}`}>
              열기
            </a>
          </li>
        )}
        {shown.map((v) => (
          <Row
            key={v.id}
            v={v}
            changes={v.changes ?? found[v.id] ?? null}
            here={v.id === release.id}
            newest={v.id === data.versions[0].id}
            onCompare={v.id === release.id ? undefined : () => onCompare(v.id)}
            compareWith={release.status === "draft" ? "작업 중" : release.version}
            onRestart={() => setStarting(v)}
          />
        ))}
      </ol>
      <p className="muted small">버전은 만든 뒤 바뀌지 않습니다. 고친 라벨은 작업 중에 모였다가 &quot;버전으로 확정&quot;하면 새 버전이 됩니다.</p>
    </section>
      {starting && (
        <RestartDialog
          from={starting}
          onClose={() => setStarting(null)}
          onDone={(id) => {
            setStarting(null);
            void refresh();
            window.location.hash = `#/datasets/${id}/releases`;
          }}
        />
      )}
    </>
  );
}

function Row({
  v,
  changes,
  here,
  newest,
  onCompare,
  compareWith,
  onRestart,
}: {
  v: VersionRow;
  changes: Brief | null;
  here: boolean;
  newest: boolean;
  onCompare?: () => void;
  compareWith: string;
  onRestart: () => void;
}) {
  const words = changes ? changeWords(changes) : "";
  return (
    <li className={`${here ? "here" : ""} ${v.for_training ? "for-training" : ""}`}>
      <div className="version-main">
        <div className="version-title">
          <a href={`#/datasets/${v.id}`} title={v.version}>
            <strong>{v.version}</strong>
          </a>
          {v.how.map((h) => (
            <span key={h.id} className="tag">
              {h.id === "restart" && v.from ? `${v.from.version}에서 다시 시작` : h.name}
            </span>
          ))}
          {newest && <span className="tag ok">최신</span>}
          {here && <span className="muted small">지금 보는 버전</span>}
        </div>
        <div className="small version-changes">
          {!v.before ? (
            <>
              첫 버전 · 이미지 {n(v.items)}장{v.came_in ? ` · ${v.came_in}` : ""}
            </>
          ) : !changes ? (
            <span className="muted">{withWa(v.before.version)} 비교해 바뀐 것을 세는 중…</span>
          ) : words ? (
            <a href={`#/datasets/${v.id}/images?versus=${v.before.id}`} title="바뀐 이미지 보기">
              <span className="muted">{withWa(v.before.version)} 비교해</span> {words}
            </a>
          ) : (
            <span className="muted">{withWa(v.before.version)} 내용이 같습니다</span>
          )}
        </div>
        {v.note && (
          <div className="small version-note" title={v.note}>
            {v.note}
          </div>
        )}
        <div className="muted small">
          {v.by && `${v.by} · `}
          {timeAgo(v.created_at)} · 이미지 {n(v.items)}장 · {splitWords({ ...v.splits, "": v.splits.none ?? 0 })} · 클래스 {n(v.classes)}개
          {v.review && (v.review.recorded || v.review.open != null) && (
            <>
              {" · "}
              <a href={`#/review/${v.id}`} title="검수 화면에서 보기">
                {v.review.open ? `검수에 남은 이미지 ${n(v.review.open)}장` : v.review.recorded ? "검수 기록" : "검수에 걸린 것 없음"}
              </a>
            </>
          )}
        </div>
        <Used used={v.used} />
      </div>
      <div className="version-acts">
        {onCompare && (
          <button type="button" className="small" onClick={onCompare}>
            {withWa(compareWith)} 비교
          </button>
        )}
        {!newest && !v.for_training && (
          <button type="button" className="small" onClick={onRestart} title={`${withWa(v.version)} 똑같은 새 버전을 최신으로 만들어 거기서 이어 갑니다. 다른 버전은 그대로 남습니다`}>
            이 버전에서 다시 시작
          </button>
        )}
      </div>
    </li>
  );
}

function Used({ used }: { used: VersionRow["used"] }) {
  if (!used.runs && !used.models) return null;
  const list = (items: ReactNode[], all: number) => (
    <>
      {items.map((item, i) => (
        <span key={i}>
          {i > 0 && ", "}
          {item}
        </span>
      ))}
      {all > items.length && ` 외 ${n(all - items.length)}개`}
    </>
  );
  return (
    <div className="small version-used">
      {used.runs > 0 && (
        <span>
          <Icon name="flow" size={12} /> 학습{" "}
          {list(
            used.run_names.map((r) => (
              <a key={r.id} href={`#/training/${r.id}`}>
                {r.name}
              </a>
            )),
            used.runs,
          )}
        </span>
      )}
      {used.models > 0 && (
        <span>
          <Icon name="box" size={12} /> 모델{" "}
          {list(
            used.model_names.map((m) => (
              <a key={m.id} href={`#/models/${m.id}`}>
                {m.name}
                {m.aliases.map((a) => (
                  <span key={a} className="tag">
                    {a}
                  </span>
                ))}
              </a>
            )),
            used.models,
          )}
        </span>
      )}
    </div>
  );
}

interface Restarting {
  newest: { id: string; version: string };
  version: string;
  draft: { id: string; edited: number; missing: number; fits: boolean } | null;
  changes: Brief;
}

/** 이 버전에서 다시 시작: what it does, what of the newest version is then not in it, and what becomes of 작업 중. */
function RestartDialog({ from, onClose, onDone }: { from: VersionRow; onClose: () => void; onDone: (releaseId: string) => void }) {
  const { data: seen, error: failed } = usePolling(() => api<Restarting>(`/releases/${from.id}/restart`, { body: { dry_run: true } }), 0, [from.id]);
  const [typed, setTyped] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const version = typed ?? seen?.version ?? "";
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError("");
    try {
      const made = await api<{ release_id: string }>(`/releases/${from.id}/restart`, { body: { version, note } });
      onDone(made.release_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };
  const words = seen ? changeWords(seen.changes) : "";
  return (
    <Modal title={`${from.version}에서 다시 시작`} onClose={onClose}>
      <form onSubmit={submit}>
        <p>
          <strong>{from.version}</strong>의 이미지 · 라벨 · 클래스 · split을 그대로 담은 새 버전을 만들어 최신으로 삼습니다. 앞으로 라벨은 이 새 버전에서 고칩니다.
        </p>
        {failed && <div className="error">{failed}</div>}
        {seen && (
          <ul className="small restart-says">
            <li>
              지금 최신인 {seen.newest.version}도, 다른 버전도 모두 그대로 남습니다. 언제든 {seen.newest.version}에서 다시 시작할 수도 있습니다.
            </li>
            <li>{words ? `새 버전은 ${withWa(seen.newest.version)} 비교해 ${words}입니다.` : `${withWa(seen.newest.version)} 내용이 같습니다.`}</li>
            {seen.draft && (
              <li>
                <strong>작업 중(고친 이미지 {n(seen.draft.edited)}장)도 그대로 남습니다.</strong> 고친 것을 버전으로 남기려면 먼저 작업 중을 확정하고 다시 시작하는 것이 가장
                쉽습니다. 나중에 확정하면 {seen.newest.version}에서 이어진 그 버전이 다시 최신이 됩니다.{" "}
                {seen.draft.fits
                  ? `새 버전으로 바탕을 옮겨 고친 라벨을 가져갈 수도 있습니다${seen.draft.missing ? ` (${from.version}에 없는 이미지 ${n(seen.draft.missing)}장은 빠집니다)` : ""}.`
                  : "클래스 목록이 달라 새 버전으로 옮길 수는 없습니다."}{" "}
                그 전까지 새 버전에서는 라벨을 고칠 수 없습니다.
              </li>
            )}
          </ul>
        )}
        <label>
          새 버전 이름
          <input value={version} onChange={(e) => setTyped(e.target.value)} required />
        </label>
        <label>
          메모 (선택)
          <input value={note} onChange={(e) => setNote(e.target.value)} placeholder={`비우면 "${from.version}에서 다시 시작"`} />
        </label>
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button className="primary" disabled={saving || !seen || !version.trim()}>
            {saving ? "만드는 중…" : `${from.version}에서 다시 시작`}
          </button>
        </div>
      </form>
    </Modal>
  );
}
