import { useEffect, useMemo, useState } from "react";
import { useDebounced } from "./Annotate";
import { SPLIT_LABEL } from "./catalogTypes";
import "./splitPicker.css";

const SPLITS = ["train", "val", "test"] as const;
type Side = (typeof SPLITS)[number];

/** How images are divided, as the Hub takes it (``Divide``): a ratio, groups chosen by hand, or both. */
export interface Divide {
  ratios?: Record<string, number>;
  by?: string; // camera (a video, of images from videos) · site · folder · "" image by image
  groups?: Record<string, string>;
  keep?: boolean; // images that have a split stay in it
  left?: boolean; // asked about it, and left as they are
}

interface Group {
  name: string;
  images: number;
  labelled: number;
  now: Record<string, number>;
  to: string; // the split it goes to, "" none, "mixed" more than one
}

/** What dividing this way comes to (``division.work_out``). */
export interface DivisionView {
  by: string;
  films: boolean;
  kinds: { by: string; groups: number; images: number }[];
  images: number;
  undivided: number;
  splits: Record<string, number>;
  shares: Record<string, number>;
  asked: Record<string, number>;
  moved: number;
  held_out: { images: number; here: number; where: { dataset: string; version: string; images: number }[]; versions: number } | null;
  groups: Group[];
  group_count: number;
  ungrouped: number;
  notes: string[];
  last: { by?: string; ratios?: Record<string, number>; left?: boolean }; // how the version it comes from was divided
}

/** What is chosen in the picker. ``mode`` "" : nobody has said yet. */
export interface SplitChoice {
  mode: "" | "keep" | "ratio" | "hand";
  ratios: Record<Side, number>;
  by?: string; // not chosen: what the Hub finds fit
  groups: Record<string, string>;
  keep: boolean;
}

export const NO_SPLIT: SplitChoice = { mode: "keep", ratios: { train: 80, val: 10, test: 10 }, groups: {}, keep: true };

/** As the Hub takes it; null: nothing to divide. */
export function toDivide(choice: SplitChoice, view?: DivisionView | null): Divide | null {
  const by = choice.by ?? view?.by;
  if (choice.mode === "ratio") {
    const some = view ? view.undivided > 0 && view.undivided < view.images : true;
    return { ratios: choice.ratios, ...(by != null ? { by } : {}), ...(by ? { groups: choice.groups } : {}), keep: some && choice.keep };
  }
  // (nothing chosen by hand yet: nothing to divide)
  if (choice.mode === "hand" && by && Object.keys(choice.groups).length > 0) return { by, groups: choice.groups };
  return null;
}

export const splitReady = (choice: SplitChoice) =>
  choice.mode !== "" && (choice.mode !== "ratio" || SPLITS.reduce((sum, s) => sum + (choice.ratios[s] || 0), 0) > 0);

const n = (v: number | undefined) => (v ?? 0).toLocaleString();

export function groupWord(by: string, films: boolean): string {
  return by === "camera" ? (films ? "영상" : "카메라") : by === "site" ? "사이트" : by === "folder" ? "폴더" : "이미지";
}

/**
 * Dividing into train · val · test, the same wherever it is done: left as it is, by a ratio, or by hand — the videos,
 * cameras, sites or folders the images really have. The ratio fills the list and any of it can be changed.
 * ``load`` asks the Hub what a way of dividing comes to; ``about`` changes when the images do.
 */
export function SplitPicker({
  load,
  about,
  choice,
  onChange,
  onView,
}: {
  load: (divide: Divide) => Promise<DivisionView | undefined>;
  about: string;
  choice: SplitChoice;
  onChange: (choice: SplitChoice) => void;
  onView?: (view: DivisionView | null) => void;
}) {
  const [view, setView] = useState<DivisionView | null>(null);
  const [error, setError] = useState("");
  const [ticked, setTicked] = useState<Set<string>>(new Set());
  const [find, setFind] = useState("");
  const wanted: Divide = toDivide(choice, view) ?? (choice.by != null ? { by: choice.by } : {});
  const asked = useDebounced(JSON.stringify([about, wanted]), 250);
  useEffect(() => {
    let live = true;
    load(JSON.parse(asked)[1])
      .then((got) => {
        if (!live || !got) return;
        setView(got);
        onView?.(got);
        setError("");
      })
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [asked]); // eslint-disable-line react-hooks/exhaustive-deps

  const by = choice.by ?? view?.by ?? "";
  const word = groupWord(by, view?.films ?? false);
  const set = (more: Partial<SplitChoice>) => onChange({ ...choice, ...more });
  const kinds = view?.kinds ?? [];
  const pickBy = (next: string) => {
    setTicked(new Set());
    set({ by: next, groups: {} });
  };
  const start = (mode: SplitChoice["mode"]) => {
    setTicked(new Set());
    const known = (one?: string) => (one != null && (one === "" || kinds.some((kind) => kind.by === one)) ? one : undefined);
    const last = known(view?.last.by);
    if (mode === "ratio") {
      const ratios = view?.last.ratios;
      const same = ratios ? { ratios: { train: ratios.train ?? 0, val: ratios.val ?? 0, test: ratios.test ?? 0 } } : {};
      set({ mode, groups: {}, by: last ?? (view?.films && known("camera") ? "camera" : ""), ...same });
    } else if (mode === "hand") set({ mode, groups: {}, by: last || by || kinds[0]?.by });
    else set({ mode, groups: {} });
  };
  const send = (names: string[], split: string) => {
    set({ groups: { ...choice.groups, ...Object.fromEntries(names.map((name) => [name, split])) } });
    setTicked(new Set());
  };
  const shown = useMemo(() => {
    const needle = find.trim().toLowerCase();
    return (view?.groups ?? []).filter((g) => !needle || g.name.toLowerCase().includes(needle));
  }, [view, find]);

  if (!view) return error ? <div className="error">{error}</div> : <p className="muted small">나뉜 모습을 세는 중…</p>;
  const some = view.undivided > 0 && view.undivided < view.images;
  const listing = choice.mode === "hand" || (choice.mode === "ratio" && Boolean(by));
  const allTicked = shown.length > 0 && shown.every((g) => ticked.has(g.name));
  const unsure = choice.mode === "ratio" && SPLITS.reduce((sum, s) => sum + (choice.ratios[s] || 0), 0) !== 100;
  return (
    <div className="split-picker">
      <div className="segmented" role="radiogroup" aria-label="train · val · test">
        {(
          [
            ["keep", "그대로 두기"],
            ["ratio", "비율로 나누기"],
            ["hand", "직접 고르기"],
          ] as const
        ).map(([mode, label]) => (
          <button
            key={mode}
            type="button"
            role="radio"
            aria-checked={choice.mode === mode}
            className={choice.mode === mode ? "active" : ""}
            disabled={mode === "hand" && kinds.length === 0}
            title={mode === "hand" && kinds.length === 0 ? "이미지를 묶을 영상 · 카메라 · 사이트 · 폴더가 없어 직접 고를 수 없습니다" : undefined}
            onClick={() => start(mode)}
          >
            {label}
          </button>
        ))}
      </div>

      {choice.mode === "ratio" && (
        <div className="split-ratio">
          {SPLITS.map((name) => (
            <label key={name}>
              {name} %
              <input type="number" min={0} max={100} value={choice.ratios[name]} onChange={(e) => set({ ratios: { ...choice.ratios, [name]: Math.max(0, Number(e.target.value)) } })} />
            </label>
          ))}
          <label>
            묶어서 나누기
            <select value={by} onChange={(e) => pickBy(e.target.value)}>
              {kinds.map((kind) => (
                <option key={kind.by} value={kind.by}>
                  {groupWord(kind.by, view.films)}째 ({n(kind.groups)}개)
                </option>
              ))}
              <option value="">이미지마다</option>
            </select>
          </label>
        </div>
      )}
      {choice.mode === "hand" && kinds.length > 1 && (
        <label className="split-by">
          무엇으로 고를까요
          <select value={by} onChange={(e) => pickBy(e.target.value)}>
            {kinds.map((kind) => (
              <option key={kind.by} value={kind.by}>
                {groupWord(kind.by, view.films)} ({n(kind.groups)}개)
              </option>
            ))}
          </select>
        </label>
      )}
      {unsure && <p className="muted small">합이 100이 아니어도 됩니다. 서로의 비로 나눕니다.</p>}
      {choice.mode === "ratio" && some && (
        <label className="check inline-check">
          <input type="checkbox" checked={choice.keep} onChange={(e) => set({ keep: e.target.checked })} />
          이미 나뉜 {n(view.images - view.undivided)}장은 두고, 미분할 {n(view.undivided)}장만 나누기
        </label>
      )}
      {listing && by && (
        <p className="muted small">
          {by === "camera" || by === "site"
            ? `같은 ${word}의 이미지는 서로 거의 같습니다. train과 val에 나뉘어 들어가면 점수가 실제보다 높게 나와, ${word}째로 넣습니다.`
            : "같은 폴더의 이미지는 한쪽에만 넣습니다."}{" "}
          나중에 같은 {word}에서 들어오는 이미지도 여기서 정한 쪽으로 갑니다.
        </p>
      )}
      {choice.mode === "ratio" && !by && view.films && (
        <p className="bad-text small">같은 영상의 거의 같은 화면이 train과 val에 섞여, 점수가 실제보다 높게 나옵니다.</p>
      )}

      {listing && view.groups.length > 0 && (
        <div className="split-groups">
          <div className="split-tools">
            <label className="check inline-check">
              <input
                type="checkbox"
                checked={allTicked}
                onChange={(e) => setTicked(e.target.checked ? new Set([...ticked, ...shown.map((g) => g.name)]) : new Set())}
              />
              {ticked.size > 0 ? `${n(ticked.size)}개 고름` : `모두 고르기`}
            </label>
            {ticked.size > 0 && (
              <span className="split-send">
                {[...SPLITS].map((name) => (
                  <button key={name} type="button" className="small" onClick={() => send([...ticked], name)}>
                    {name === "train" ? "train으로" : `${name}로`}
                  </button>
                ))}
              </span>
            )}
            <span className="spacer" />
            {view.groups.length > 8 && <input type="search" value={find} onChange={(e) => setFind(e.target.value)} placeholder={`${word} 찾기`} aria-label={`${word} 찾기`} />}
          </div>
          <ul>
            {shown.map((g) => {
              const byHand = g.name in choice.groups;
              return (
                <li key={g.name} className={ticked.has(g.name) ? "picked" : ""}>
                  <label title={g.name}>
                    <input
                      type="checkbox"
                      checked={ticked.has(g.name)}
                      onChange={(e) => {
                        const next = new Set(ticked);
                        if (e.target.checked) next.add(g.name);
                        else next.delete(g.name);
                        setTicked(next);
                      }}
                    />
                    <span className="split-name">{g.name === "." ? "(맨 위 폴더)" : g.name}</span>
                  </label>
                  <span className="muted small num">
                    {n(g.images)}장 · 라벨 {n(g.labelled)}
                  </span>
                  <span className="split-sides" role="group" aria-label={`${g.name}의 split`}>
                    {SPLITS.map((name) => (
                      <button
                        key={name}
                        type="button"
                        className={`${name} ${g.to === name ? "on" : ""}`}
                        aria-pressed={g.to === name}
                        onClick={() => {
                          if (byHand && g.to === name) {
                            const { [g.name]: _, ...rest } = choice.groups; // pressed again: as it was
                            set({ groups: rest });
                          } else send([g.name], name);
                        }}
                      >
                        {name}
                      </button>
                    ))}
                  </span>
                  <span className="muted small split-mark">{byHand ? "직접" : g.to === "mixed" ? "섞임" : g.to === "" ? "미분할" : ""}</span>
                </li>
              );
            })}
            {shown.length === 0 && <li className="muted small">찾는 {word}이(가) 없습니다.</li>}
          </ul>
          {view.group_count > view.groups.length && (
            <p className="muted small">
              {word} {n(view.group_count)}개 중 {n(view.groups.length)}개만 보입니다. 나머지도 비율에는 들어갑니다.
            </p>
          )}
          {view.ungrouped > 0 && (
            <p className="muted small">
              어느 {word}인지 모르는 {n(view.ungrouped)}장은 {choice.mode === "ratio" ? "한 장씩 비율에 맞춰 나눕니다." : "그대로 둡니다."}
            </p>
          )}
        </div>
      )}

      <SplitTotals view={view} />
      {(choice.mode === "ratio" || choice.mode === "hand") && (
        <>
          {view.notes.map((note) => (
            <p key={note} className="small">
              {note}
            </p>
          ))}
          {view.held_out && (
            <div className="notice compact warn">
              val이나 test였던 이미지 {n(view.held_out.images)}장이 train으로 갑니다. 이 이미지로 잰 점수와는 견줄 수 없게 됩니다.
              {view.held_out.where.length > 0 && (
                <span className="small">
                  {" "}
                  ({view.held_out.where
                    .slice(0, 3)
                    .map((w) => `${w.dataset} ${w.version} ${n(w.images)}장`)
                    .join(", ")}
                  {view.held_out.versions > 3 && ` 외 버전 ${n(view.held_out.versions - 3)}개`})
                </span>
              )}
            </div>
          )}
        </>
      )}
      {error && <div className="error">{error}</div>}
    </div>
  );
}

/** One bar of what goes where, and the numbers. */
function SplitTotals({ view }: { view: DivisionView }) {
  const parts = [...SPLITS, ""].filter((name) => (view.splits[name] ?? 0) > 0);
  return (
    <div className="split-totals" aria-live="polite">
      <div className="split-bar" aria-hidden="true">
        {parts.map((name) => (
          <i key={name} className={name || "none"} style={{ width: `${((view.splits[name] ?? 0) / Math.max(1, view.images)) * 100}%` }} />
        ))}
      </div>
      <div className="split-legend-line small">
        {parts.map((name) => (
          <span key={name}>
            <i className={name || "none"} />
            {SPLIT_LABEL[name]} <strong>{n(view.splits[name])}</strong>
            <span className="muted"> {view.images ? (Math.round(((view.splits[name] ?? 0) * 1000) / view.images) / 10).toLocaleString() : 0}%</span>
          </span>
        ))}
        {view.moved > 0 && <span className="muted">· 다른 split으로 옮기는 이미지 {n(view.moved)}장</span>}
      </div>
    </div>
  );
}

/** "이미지 120장이 모두 미분할입니다…": over the picker when most images have no split, so nobody finds out in training. */
export function UndividedNotice({ view }: { view: DivisionView | null }) {
  if (!view || view.undivided === 0) return null;
  return (
    <div className="notice compact split-asked">
      이미지 {n(view.images)}장 {view.undivided === view.images ? "모두" : `중 ${n(view.undivided)}장이`} train · val · test로 나뉘지 않았습니다. 지금 나누거나, 그대로 둘 수
      있습니다(그대로 두면 학습할 때 일부를 떼어 검증합니다).
    </div>
  );
}

/** Images enough of which have no split to be asked about it. */
export const mostlyUndivided = (view: DivisionView) => view.undivided * 2 > view.images;
