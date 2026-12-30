import { useEffect, useMemo, useState } from "react";
import { useDebounced } from "./Annotate";
import { api } from "./api";
import { type MixOutcome, SPLIT_LABEL, type TreeDataset, taskLabel } from "./catalogTypes";
import { Icon } from "./ui";

/**
 * What a new training learns from: one version, or versions of several datasets at once. Several are put together into
 * one version by the Hub when the training starts (no image is copied), and the same choice uses that version again.
 */
export interface DataPick {
  dataset: string;
  release: string;
  images: string; // at most this many of its train ("": all)
}
export interface PickedData {
  release_id?: string; // the version there is already for these
  again?: boolean;
  items: number | null;
  splits?: Record<string, number>;
  sources: MixOutcome["sources"];
  notes?: string[];
  dataset?: string;
  version?: string;
}
const n = (v: number) => v.toLocaleString();
const readyOf = (d: TreeDataset) => d.releases.filter((r) => r.status === "ready" && !r.deleted_at);
/** More than one whole version: the Hub puts them together. */
export const isCombined = (picks: DataPick[]) => picks.length > 1 || picks.some((p) => Number(p.images) > 0);
const bodyOf = (picks: DataPick[]) => picks.map((p) => ({ release: p.release, ...(Number(p.images) > 0 ? { images: Number(p.images) } : {}) }));

/** The version to train on for these picks: made now, unless it is there. */
export const combine = (projectId: string, picks: DataPick[]) =>
  api<PickedData & { release_id: string }>(`/projects/${projectId}/training-data`, { body: { picks: bodyOf(picks) } });

/** What these picks come to, asked as one picks (nothing is made). */
export function usePickedData(projectId: string, picks: DataPick[]) {
  const [found, setFound] = useState<PickedData | null>(null);
  const [error, setError] = useState("");
  const [counting, setCounting] = useState(false);
  const asked = useDebounced(isCombined(picks) ? JSON.stringify(bodyOf(picks)) : "", 350);
  useEffect(() => {
    setError("");
    if (!asked) return setFound(null);
    let live = true;
    setCounting(true);
    api<PickedData>(`/projects/${projectId}/training-data`, { body: { picks: JSON.parse(asked), dry_run: true } })
      .then((got) => live && setFound(got))
      .catch((e) => {
        if (!live) return;
        setFound(null);
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => live && setCounting(false));
    return () => {
      live = false;
    };
  }, [asked, projectId]);
  return { found, error, counting };
}

export function TrainData({
  tree,
  picks,
  onChange,
  data,
}: {
  tree: TreeDataset[];
  picks: DataPick[];
  onChange: (picks: DataPick[]) => void;
  data: ReturnType<typeof usePickedData>;
}) {
  const usable = useMemo(() => tree.filter((d) => readyOf(d).length > 0), [tree]);
  const [several, setSeveral] = useState(isCombined(picks));
  const [text, setText] = useState("");
  const first = usable.find((d) => d.id === picks[0]?.dataset);
  const spaceOf = (d: TreeDataset, release?: string) => (readyOf(d).find((r) => r.id === release) ?? readyOf(d)[0]).label_space;
  const fits = (d: TreeDataset) => !first || (d.task === first.task && readyOf(d).some((r) => r.label_space === spaceOf(first, picks[0].release)));
  const pickOf = (d: TreeDataset) => picks.find((p) => p.dataset === d.id);
  const set = (d: TreeDataset, change: Partial<DataPick>) => onChange(picks.map((p) => (p.dataset === d.id ? { ...p, ...change } : p)));
  const toggle = (d: TreeDataset) => {
    if (pickOf(d)) return onChange(picks.filter((p) => p.dataset !== d.id));
    // its newest version with the classes of those picked
    const release = readyOf(d).find((r) => !first || r.label_space === spaceOf(first, picks[0].release)) ?? readyOf(d)[0];
    onChange([...picks, { dataset: d.id, release: release.id, images: "" }]);
  };

  if (!several)
    return (
      <div className="train-data">
        <label>
          학습 데이터
          <select
            value={picks[0]?.release ?? ""}
            onChange={(e) => {
              const of = usable.find((d) => d.releases.some((r) => r.id === e.target.value));
              if (of) onChange([{ dataset: of.id, release: e.target.value, images: "" }]);
            }}
            required
          >
            {usable.map((d) => (
              <optgroup key={d.id} label={`${d.name} · ${taskLabel(d.task)}`}>
                {readyOf(d).map((r) => (
                  <option key={r.id} value={r.id}>
                    {d.name} {r.version} · {n(r.items)}장
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        {usable.length > 1 && (
          <button type="button" className="link small" onClick={() => setSeveral(true)}>
            <Icon name="plus" size={12} /> 여러 데이터셋을 함께 학습
          </button>
        )}
      </div>
    );

  // the ones picked first, then those that go with them; the rest cannot be ticked
  const shown = usable
    .filter((d) => pickOf(d) || d.name.toLowerCase().includes(text.trim().toLowerCase()))
    .sort((a, b) => Number(Boolean(pickOf(b))) - Number(Boolean(pickOf(a))) || Number(fits(b)) - Number(fits(a)));
  const splits = Object.entries(data.found?.splits ?? {}).filter(([, count]) => count > 0);
  return (
    <div className="train-data">
      <div className="train-data-head">
        <span className="train-data-title">
          학습 데이터 <span className="muted">데이터셋 {picks.length}개</span>
        </span>
        <input type="search" value={text} onChange={(e) => setText(e.target.value)} placeholder="데이터셋 찾기" aria-label="데이터셋 찾기" />
        <button
          type="button"
          className="link small"
          onClick={() => {
            onChange(picks.slice(0, 1).map((p) => ({ ...p, images: "" })));
            setSeveral(false);
          }}
        >
          하나만 고르기
        </button>
      </div>
      <div className="train-data-list" role="group" aria-label="함께 학습할 데이터셋">
        {shown.map((d) => {
          const pick = pickOf(d);
          const other = !pick && !fits(d);
          const versions = readyOf(d);
          const now = versions.find((r) => r.id === pick?.release) ?? versions[0];
          return (
            <div key={d.id} className={`train-data-row ${pick ? "on" : ""} ${other ? "off" : ""}`}>
              <label className="check" title={other ? "클래스 목록이나 태스크가 달라 함께 학습할 수 없습니다" : d.name}>
                <input type="checkbox" checked={Boolean(pick)} disabled={other} onChange={() => toggle(d)} />
                <span className="ellipsis">{d.name}</span>
              </label>
              {pick ? (
                <>
                  <select value={pick.release} onChange={(e) => set(d, { release: e.target.value })} aria-label={`${d.name} 버전`}>
                    {versions.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.version} · {n(r.items)}장
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    min={0}
                    value={pick.images}
                    onChange={(e) => set(d, { images: e.target.value })}
                    placeholder="train 모두"
                    aria-label={`${d.name} train 최대 장수`}
                    title="train에서 최대 몇 장. 비우면 모두 씁니다. 카메라마다 고르게 고릅니다"
                  />
                </>
              ) : (
                <span className="muted small">{other ? "클래스가 달라 함께 못 씀" : `${now.version} · ${n(now.items)}장`}</span>
              )}
            </div>
          );
        })}
        {shown.length === 0 && <div className="muted small train-data-none">찾는 데이터셋이 없습니다.</div>}
      </div>
      <div className="small train-data-sum" aria-live="polite">
        {picks.length === 0 ? (
          <span className="muted">학습할 데이터셋을 하나 이상 고르세요.</span>
        ) : data.error ? (
          <span className="err-text">{data.error}</span>
        ) : isCombined(picks) && data.found ? (
          <>
            <strong>합쳐서 {n(data.found.items ?? 0)}장</strong>
            {splits.length > 0 && <span className="muted"> · {splits.map(([split, count]) => `${SPLIT_LABEL[split] ?? split} ${n(count)}`).join(" · ")}</span>}
            <span className="muted">
              {data.found.again
                ? ` · 전에 합친 ${data.found.dataset} ${data.found.version}을 그대로 씁니다`
                : " · 시작할 때 한 버전으로 합칩니다(이미지는 복사하지 않음, test는 넣지 않음)"}
            </span>
            {(data.found.notes ?? []).map((note) => (
              <div key={note} className="muted">
                {note}
              </div>
            ))}
          </>
        ) : isCombined(picks) ? (
          <span className="muted">세는 중…</span>
        ) : (
          <span className="muted">train 최대를 적지 않으면 모두 씁니다. 여기서 더 고르세요.</span>
        )}
      </div>
    </div>
  );
}
