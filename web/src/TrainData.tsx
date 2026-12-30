import { type ReactNode, useEffect, useMemo, useState } from "react";
import { useDebounced } from "./Annotate";
import { api } from "./api";
import { type MixOutcome, type TreeDataset, taskLabel } from "./catalogTypes";
import type { StartData } from "./trainTypes";
import { PickRows, PickSummary, type Row, SeedBar, fresh, isDrawn, isWhole, n, readyOf, rowOf, ruleOf, splitWords, usePickFrom } from "./PickData";
import { Icon } from "./ui";

/**
 * What a new training learns from: one version, or as much as one likes of several datasets (chosen as in 학습 데이터
 * 고르기: ``PickData``). Those are put together into one version by the Hub when the training starts (no image is
 * copied), and the same choice uses that version again.
 */
export interface DataPick extends Row {
  dataset: string;
}
export interface PickedData extends Partial<Omit<MixOutcome, "items">> {
  again?: boolean; // the version there is already for these (``release_id``)
  items: number | null;
  sources: MixOutcome["sources"];
  dataset?: string;
  version?: string;
}
export const wholeVersion = (dataset: string, release: string): DataPick => ({ ...fresh(release), on: true, dataset });
/** The choice someone made before, as the Hub tells it. */
export const picksOf = (data: StartData | null): DataPick[] => (data?.picks ?? []).map((rule) => ({ ...rowOf(rule), dataset: rule.dataset }));
/** Anything but one whole version: the Hub puts it together. */
export const isCombined = (picks: DataPick[]) => picks.length > 1 || picks.some((p) => !isWhole(p));
const bodyOf = (picks: DataPick[], seed: string) => ({ picks: picks.map((p) => ruleOf(p.dataset, p)), seed: Number(seed) || 0 });

/** The version to train on for these picks: made now, unless it is there. */
export const combine = (projectId: string, picks: DataPick[], seed: string) =>
  api<PickedData & { release_id: string }>(`/projects/${projectId}/training-data`, { body: bodyOf(picks, seed) });

/** What these picks come to, asked as one picks (nothing is made). */
export function usePickedData(projectId: string, picks: DataPick[], seed: string) {
  const [found, setFound] = useState<PickedData | null>(null);
  const [error, setError] = useState("");
  const [counting, setCounting] = useState(false);
  const asked = useDebounced(isCombined(picks) ? JSON.stringify(bodyOf(picks, seed)) : "", 350);
  useEffect(() => {
    setError("");
    if (!asked) return setFound(null);
    let live = true;
    setCounting(true);
    api<PickedData>(`/projects/${projectId}/training-data`, { body: { ...JSON.parse(asked), dry_run: true } })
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
  projectId,
  tree,
  picks,
  onChange,
  seed,
  onSeed,
  data,
  hint,
}: {
  projectId: string;
  tree: TreeDataset[];
  picks: DataPick[];
  onChange: (picks: DataPick[]) => void;
  seed: string;
  onSeed: (seed: string) => void;
  data: ReturnType<typeof usePickedData>;
  hint?: ReactNode; // why this one is picked already
}) {
  const usable = useMemo(() => tree.filter((d) => readyOf(d).length > 0), [tree]);
  const [several, setSeveral] = useState(isCombined(picks));

  if (!several)
    return (
      <div className="train-data">
        <label>
          학습 데이터
          <select
            value={picks[0]?.release ?? ""}
            onChange={(e) => {
              const of = usable.find((d) => d.releases.some((r) => r.id === e.target.value));
              if (of) onChange([wholeVersion(of.id, e.target.value)]);
            }}
            required
          >
            {picks.length === 0 && <option value="">버전을 고르세요</option>}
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
          {hint && <span className="muted small train-data-hint">{hint}</span>}
        </label>
        <button type="button" className="link small" onClick={() => setSeveral(true)}>
          <Icon name="plus" size={12} /> 여러 데이터셋을 함께, 또는 일부만 학습
        </button>
      </div>
    );
  return <Several {...{ projectId, picks, onChange, seed, onSeed, data, hint }} tree={usable} onOne={() => setSeveral(false)} />;
}

function Several({
  projectId,
  tree,
  picks,
  onChange,
  seed,
  onSeed,
  data,
  hint,
  onOne,
}: Parameters<typeof TrainData>[0] & { onOne: () => void }) {
  const offers = usePickFrom(projectId);
  const rows: Record<string, Row> = Object.fromEntries(picks.map((p) => [p.dataset, p]));
  // the first one picked stays the first: the rest of the form goes by it
  const put = (next: Record<string, Row>) => {
    const on = Object.entries(next).filter(([, row]) => row.on);
    const place = (id: string) => (picks.findIndex((p) => p.dataset === id) + 1 || picks.length + 1);
    onChange(on.map(([dataset, row]) => ({ ...row, dataset })).sort((a, b) => place(a.dataset) - place(b.dataset)));
  };
  const { found } = data;
  const combined = isCombined(picks);
  return (
    <div className="train-data">
      <div className="train-data-head">
        <span className="train-data-title">학습 데이터</span>
        <button
          type="button"
          className="link small"
          onClick={() => {
            onChange(picks.slice(0, 1).map((p) => wholeVersion(p.dataset, p.release)));
            onOne();
          }}
        >
          버전 하나만 고르기
        </button>
      </div>
      {hint && <p className="muted small train-data-hint">{hint}</p>}
      <SeedBar seed={seed} onChange={onSeed} idle={picks.length > 0 && !picks.some(isDrawn)} />
      <PickRows tree={tree} offers={offers} rows={rows} onChange={put} preview={combined ? found : null} counting={data.counting} pinned />
      <div className="pick-result small" aria-live="polite">
        {picks.length === 0 ? (
          <span className="muted">학습할 데이터셋을 하나 이상 고르세요.</span>
        ) : data.error ? (
          <span className="err-text">{data.error}</span>
        ) : combined && found ? (
          <>
            <PickSummary
              preview={found}
              rows={rows}
              names={(id) => tree.find((d) => d.id === id)?.name ?? ""}
              head={
                <>
                  <strong>합쳐서 {n(found.items)}장</strong>
                  {found.splits && ` · ${splitWords(found.splits)}`}
                </>
              }
            />
            <div className="muted">
              {found.again
                ? `전에 만들어 둔 버전(${found.dataset} ${found.version})을 그대로 씁니다.`
                : `시작할 때 한 버전으로 합칩니다. 이미지는 복사하지 않습니다${found.splits?.test ? "" : ". test는 넣지 않습니다"}.`}
            </div>
            {(found.notes ?? [])
              .filter((note) => !found.capped?.includes(note)) // (the dataset's row says those)
              .map((note) => (
                <div key={note} className="muted">
                  {note}
                </div>
              ))}
          </>
        ) : combined ? (
          <span className="muted">세는 중…</span>
        ) : (
          <span className="muted">버전 하나를 그대로 씁니다. 양을 줄이거나 데이터셋을 더 고르세요.</span>
        )}
      </div>
    </div>
  );
}
