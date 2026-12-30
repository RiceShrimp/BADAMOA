import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { type MixLimit, type MixOutcome, type MixRule, type MixSource, type PickBy, type PickFrom, type PickGroups, SPLIT_LABEL, type TreeDataset } from "./catalogTypes";
import { NameFilter, type NameOption, namesLabel } from "./NameFilter";
import { Icon, usePolling } from "./ui";
import "./mixes.css";

/**
 * How much of which dataset, and how it is picked: a row for each with its amount (% or images), the finer settings
 * under 세부, the seed, and what will come of it. 학습 데이터 고르기 and 새 학습 both choose with this.
 */

export const n = (v: number | undefined | null) => (v ?? 0).toLocaleString();
export const SPLITS = ["train", "val", "test"] as const;
const ORDER = ["train", "val", "test", ""];
export const splitWords = (counts: Record<string, number>) =>
  Object.entries(counts)
    .filter(([, count]) => count > 0)
    .sort(([a], [b]) => ORDER.indexOf(a) - ORDER.indexOf(b))
    .map(([split, count]) => `${SPLIT_LABEL[split] ?? split} ${n(count)}`)
    .join(" · ");

/** "배경 1,500장 (10%)" of the images for training. */
export function emptyWords(images: number | undefined, of: number): string {
  if (images == null || of === 0) return "";
  const share = (images / of) * 100;
  return `배경 ${n(images)}장 (${share > 0 && share < 0.1 ? "0.1% 미만" : `${+share.toFixed(1)}%`})`;
}
export const trainOf = (counts: Record<string, number> | undefined) => (counts?.train ?? 0) + (counts?.[""] ?? 0);

const LEFT: Record<string, string> = {
  limit: "뽑히지 않음",
  unlabelled: "아직 라벨 안 함",
  elsewhere: "위 데이터셋에서 이미 고름",
  held_back: "다른 데이터셋의 val · test에 있음",
  split_train: "train은 안 씀",
  split_val: "val은 안 씀",
  split_test: "test는 안 씀",
  split_none: "미분할은 안 씀",
};
export const leftWords = (left: Record<string, number>) =>
  Object.entries(left)
    .map(([why, count]) => `${LEFT[why] ?? why} ${n(count)}`)
    .join(" · ");

// ---- one dataset's settings ---------------------------------------------------------------------------

export type Unit = "%" | "장";
export interface Row {
  on: boolean;
  release: string; // "" the newest
  unit: Unit;
  amount: number; // of its images for training: 100% is all of them
  how: PickBy | ""; // "": a rule of before there was a choice, evenly over cameras
  perGroup: string; // of one group at most
  valImages: string;
  background: string; // %
  takes: Record<string, string>; // a split left out: not in it
  filter: Record<string, string | string[]>;
  rest: Record<string, MixLimit>; // limits this screen has no box for
}

export const TAKES: Record<string, string> = { train: "train", val: "val", "": "" };
export const fresh = (release = ""): Row => ({
  on: false, release, unit: "%", amount: 100, how: "random", perGroup: "", valImages: "", background: "", takes: TAKES, filter: {}, rest: {},
}); // prettier-ignore

export function rowOf(rule: MixRule): Row {
  const { train, val, ...rest } = rule.limits ?? {};
  const { images: valImages, ...valRest } = val ?? {};
  const drawn = rule.background != null || Object.keys(rule.limits ?? {}).length > 0;
  return {
    on: true,
    release: rule.release ?? "",
    unit: train?.images ? "장" : "%",
    amount: train?.images ?? (train?.share ? +(train.share * 100).toFixed(4) : 100),
    how: rule.pick ?? (drawn ? "" : "random"),
    perGroup: String(train?.per_group ?? train?.per_camera ?? ""),
    valImages: String(valImages ?? ""),
    background: rule.background == null ? "" : String(+(rule.background * 100).toFixed(2)),
    takes: rule.takes ?? TAKES,
    filter: rule.filter ?? {},
    rest: { ...rest, ...(Object.keys(valRest).length ? { val: valRest } : {}) },
  };
}

const whole = (text: string) => (Number(text) > 0 ? Math.floor(Number(text)) : undefined);

export function ruleOf(dataset: string, row: Row): MixRule {
  // so many of one group: by the name the way of picking knows it by, none when picked at random
  const limit = ({ per_group, per_camera, ...said }: MixLimit): MixLimit => {
    const most = per_group ?? per_camera;
    return { ...said, ...(most && row.how !== "random" ? (row.how === "" ? { per_camera: most } : { per_group: most }) : {}) };
  };
  const train: MixLimit = { per_group: whole(row.perGroup), ...(row.unit === "장" ? { images: row.amount } : row.amount < 100 ? { share: row.amount / 100 } : {}) };
  const limits: Record<string, MixLimit> = { ...row.rest, train };
  if (whole(row.valImages)) limits.val = { ...row.rest.val, share: undefined, images: whole(row.valImages) };
  return {
    dataset,
    release: row.release,
    ...(row.how ? { pick: row.how } : {}),
    takes: row.takes,
    filter: row.filter,
    limits: Object.fromEntries(Object.entries(limits).map(([split, one]) => [split, limit(one)])),
    ...(row.background.trim() !== "" ? { background: Math.min(100, Math.max(0, Number(row.background) || 0)) / 100 } : {}),
  };
}

const sameTakes = (row: Row) => JSON.stringify(Object.entries(row.takes).sort()) === JSON.stringify(Object.entries(TAKES).sort());
/** Something of it is left behind by a draw: the seed counts. */
export const isDrawn = (row: Row) =>
  row.unit === "장" || row.amount < 100 || row.background.trim() !== "" || Boolean(whole(row.perGroup) || whole(row.valImages)) || Object.keys(row.rest).length > 0;
/** The version as it is (but for its test images). */
export const isWhole = (row: Row) => !isDrawn(row) && Object.keys(row.filter).length === 0 && sameTakes(row);

// ---- in words -----------------------------------------------------------------------------------------

export const groupWord = (by: string, films?: boolean) => ({ camera: films ? "영상" : "카메라", site: "사이트", folder: "폴더", label_source: "라벨 출처" })[by] ?? by;
const percent = (share: number) => `${+(share * 100).toFixed(2)}%`;

/** What a rule asks of one dataset, in short. */
export function ruleWords(rule: MixRule, said?: MixSource): string {
  const parts: string[] = [];
  const by = rule.pick ?? "camera";
  const unit = groupWord(by, said?.films);
  for (const split of SPLITS) {
    const limit = rule.limits?.[split];
    if (limit?.share) parts.push(`${split} ${percent(limit.share)}`);
    if (limit?.images) parts.push(`${split} 최대 ${n(limit.images)}장`);
    const most = limit?.per_group ?? limit?.per_camera;
    if (most) parts.push(`${split} ${unit}마다 최대 ${n(most)}장`);
  }
  if (rule.background != null) parts.push(`배경 최대 ${percent(rule.background)}`);
  if (parts.length && (rule.pick || said?.cameras)) parts.push(rule.pick === "random" ? "무작위" : `${unit}마다 고르게`);
  const { camera, site, label_source: source, ...others } = rule.filter ?? {};
  const names = (v: string | string[] | undefined) => (v == null ? [] : Array.isArray(v) ? v : [v]);
  if (names(camera).length) parts.push(`${groupWord("camera", said?.films)} ${namesLabel("", names(camera))}`);
  if (names(site).length) parts.push(`사이트 ${namesLabel("", names(site))}`);
  if (names(source).length) parts.push(`라벨 출처 ${namesLabel("", names(source))}`);
  if (Object.keys(others).length) parts.push(`그 밖의 거르기 ${Object.keys(others).length}개`);
  if (rule.takes) {
    const moved = Object.entries(rule.takes).map(([from, to]) => (from === to ? SPLIT_LABEL[from] : `${SPLIT_LABEL[from]}→${SPLIT_LABEL[to]}`));
    parts.push(`split ${moved.join(", ")}`);
  }
  return parts.join(" · ") || "train · val 모두";
}

/** What will be done with one dataset's images for training: "87,532장 중 30%인 26,260장을 무작위로 뽑습니다". */
function pickWords(row: Row, said: MixSource): string {
  const there = trainOf(said.from);
  const taken = trainOf(said.taken);
  if (there === 0) return splitWords(said.taken) ? `${splitWords(said.taken)}장만 씁니다 (train 없음)` : "쓸 이미지가 없습니다";
  if (taken === there) return `${n(there)}장을 모두 씁니다`;
  const part = row.unit === "%" && row.amount < 100 && !said.asked?.train ? `${row.amount}%인 ` : "";
  const unit = groupWord(said.pick ?? "camera", said.films);
  const way = !said.pick || said.pick === "random" ? "무작위로" : `${unit}${said.groups ? ` ${n(said.groups)}개` : ""}에서 골고루`;
  const most = whole(row.perGroup) && way !== "무작위로" ? `, ${unit}마다 최대 ${n(whole(row.perGroup))}장씩` : "";
  return `${n(there)}장 중 ${part}${n(taken)}장을 ${way}${most} 뽑습니다`;
}

// ---- the seed -----------------------------------------------------------------------------------------

/** ``moves``: some dataset is taken at its newest version, whichever that is by then. ``idle``: all of every one picked. */
export function SeedBar({ seed, onChange, idle, moves }: { seed: string; onChange: (seed: string) => void; idle: boolean; moves?: boolean }) {
  return (
    <div className="pick-seed">
      <label className="inline-select">
        <span>시드</span>
        <input type="number" min={0} step={1} value={seed} onChange={(e) => onChange(e.target.value)} aria-label="시드" />
      </label>
      <button type="button" className="small" data-edits disabled={idle} onClick={() => onChange(String(1 + Math.floor(Math.random() * 9999)))} title="시드를 바꿔 다른 이미지를 뽑습니다">
        <Icon name="refresh" size={13} /> 다시 뽑기
      </button>
      <span className="muted small">
        {idle ? "지금은 모두 쓰므로 시드가 달라도 같습니다." : "같은 시드, 같은 버전이면 언제나 같은 이미지가 뽑힙니다."}
        {moves && ' "최신"으로 둔 데이터셋은 새 버전이 생기면 그 버전에서 뽑으므로 이미지가 달라질 수 있습니다.'}
      </span>
    </div>
  );
}

// ---- how much ----------------------------------------------------------------------------------------

// (as the Hub counts them)
const toImages = (amount: number, there: number) => Math.max(1, Math.floor((amount / 100) * there + 0.5));

/** So many images or a share of them, never more than there are (``there`` 0: not known yet). */
function Amount({ unit, amount, there, label, onChange }: { unit: Unit; amount: number; there: number; label: string; onChange: (unit: Unit, amount: number) => void }) {
  const [text, setText] = useState(String(amount));
  const [said, setSaid] = useState("");
  useEffect(() => setText((now) => (Number(now) === amount && now !== "" ? now : String(amount))), [amount]);
  const most = unit === "%" ? 100 : there;
  const type = (value: string) => {
    setText(value);
    setSaid("");
    const typed = unit === "장" ? Math.floor(Number(value)) : +Number(value).toFixed(2);
    if (value === "" || !(typed > 0)) return; // still typing: settled when the box is left
    if (most && typed > most) {
      setText(String(most));
      setSaid(unit === "%" ? "100%까지입니다" : `있는 만큼인 ${n(most)}장으로 맞췄습니다`);
      return onChange(unit, most);
    }
    onChange(unit, typed);
  };
  const leave = () => {
    if (!(Number(text) > 0)) setSaid("0보다 큰 수를 적으세요");
    setText(String(amount));
  };
  const turn = (to: Unit) => {
    if (to === unit) return;
    setSaid("");
    if (to === "장") onChange(to, there ? toImages(amount, there) : 1);
    else onChange(to, there ? Math.min(100, Math.max(0.01, +((amount / there) * 100).toFixed(there > 1000 ? 1 : 0))) : 100);
  };
  return (
    <div className="pick-amount">
      <input type="number" min={0} max={most || undefined} step="any" value={text} onChange={(e) => type(e.target.value)} onBlur={leave} aria-label={`${label} 뽑을 양 (${unit})`} />
      <div className="segmented pick-unit" role="group" aria-label={`${label} 단위`}>
        {(["%", "장"] as const).map((one) => (
          <button key={one} type="button" className={unit === one ? "active" : ""} aria-pressed={unit === one} disabled={one === "장" && !there} onClick={() => turn(one)}>
            {one}
          </button>
        ))}
      </div>
      {said && (
        <span className="pick-said small" role="status">
          {said}
        </span>
      )}
    </div>
  );
}

/** A number of images at most, none written: no limit. Never more than there are (``there``). */
function Most({ value, onChange, label, there, unit = "장", hint = "제한 없음" }: { value: string; onChange: (v: string) => void; label: string; there?: number; unit?: string; hint?: string }) {
  const most = unit === "%" ? 100 : there;
  const [said, setSaid] = useState(false); // corrected to what there is
  return (
    <span className="pick-most">
      <input
        type="number"
        min={0}
        max={most}
        value={value}
        placeholder={hint}
        aria-label={label}
        onChange={(e) => {
          const over = most != null && Number(e.target.value) > most;
          setSaid(over);
          onChange(over ? String(most) : e.target.value);
        }}
      />
      {unit}
      {said && (
        <span className="pick-said small" role="status">
          {unit === "%" ? "100%까지입니다" : `있는 만큼인 ${n(most)}장으로 맞췄습니다`}
        </span>
      )}
    </span>
  );
}

// ---- the finer settings ----------------------------------------------------------------------------------

const listOf = (v: string | string[] | undefined) => (v == null ? [] : Array.isArray(v) ? v : [v]);

function HowSelect({ how, groups, onChange, label }: { how: Row["how"]; groups: PickGroups | undefined; onChange: (how: Row["how"]) => void; label: string }) {
  const offered = groups?.groups ?? [];
  const now = how === "" ? (offered.some((g) => g.by === "camera") ? "camera" : "random") : how;
  const kept = now !== "random" && !offered.some((g) => g.by === now); // asked for by the rule, though there is none (or not known yet)
  return (
    <select value={now} onChange={(e) => onChange(e.target.value as PickBy)} aria-label={label}>
      <option value="random">무작위</option>
      {offered.map((g) => (
        <option key={g.by} value={g.by}>
          골고루: {groupWord(g.by, groups?.films)} {n(g.groups)}개
        </option>
      ))}
      {kept && <option value={now}>골고루: {groupWord(now, groups?.films)}</option>}
    </select>
  );
}

/** One dataset's finer settings: how it is picked, limits, which splits go where, and only some of its images. */
function RowDetails({ name, row, release, groups, trains, vals, splits, onChange }: { name: string; row: Row; release: string; groups: PickGroups | undefined; trains: number; vals: number; splits: Record<string, number>; onChange: (row: Row) => void }) {
  const [names, setNames] = useState<{ cameras: boolean; sites: string[]; sources: Record<string, number> } | null>(null);
  const { data: info } = usePolling(() => api<{ stats: { cameras?: string[]; sites?: string[]; label_sources?: Record<string, number> } }>(`/releases/${release}`), 0, [release]);
  useEffect(() => {
    if (info) setNames({ cameras: (info.stats.cameras?.length ?? 0) > 0, sites: info.stats.sites ?? [], sources: info.stats.label_sources ?? {} });
  }, [info]);
  const setFilter = (key: string, picked: string[]) => {
    const { [key]: _, ...others } = row.filter;
    onChange({ ...row, filter: picked.length ? { ...others, [key]: picked } : others });
  };
  const options = (list: string[]): NameOption[] => list.map((one) => ({ name: one }));
  const camera = groupWord("camera", groups?.films);
  const none = groups && groups.groups.length === 0 && (row.how === "random" || row.how === "");
  const by = row.how || (groups?.groups.some((g) => g.by === "camera") ? "camera" : "random");
  const nothingKnown = names && !names.cameras && !names.sites.length && !Object.keys(names.sources).length;
  return (
    <div className="mix-details">
      <div className="mix-takes">
        <span className="pick-label">뽑는 방법</span>
        {none ? (
          <span>
            무작위 <span className="muted small">이 버전에는 골고루 나눠 뽑을 묶음이 없습니다</span>
          </span>
        ) : (
          <HowSelect how={row.how} groups={groups} label={`${name} 뽑는 방법`} onChange={(how) => onChange({ ...row, how })} />
        )}
        {by !== "random" && (
          <>
            <label className="inline-select">
              <span>{groupWord(by, groups?.films)}마다 최대</span>
              <Most value={row.perGroup} onChange={(perGroup) => onChange({ ...row, perGroup })} label={`${name} ${groupWord(by, groups?.films)}마다 최대`} />
            </label>
            <span className="muted small">한 장씩 돌아가며 뽑고, 적은 쪽은 모두 들어갑니다</span>
          </>
        )}
      </div>
      <div className="mix-takes" hidden={!trains && !vals && row.valImages === ""}>
        <span className="pick-label">한도</span>
        {(vals > 0 || row.valImages !== "") && (
          <label className="inline-select">
            <span>val 최대</span>
            <Most value={row.valImages} there={vals || undefined} onChange={(valImages) => onChange({ ...row, valImages })} label={`${name} val 최대`} hint={`모두 ${n(vals)}`} />
          </label>
        )}
        {trains > 0 && (
          <label className="inline-select" title="train에서 찾을 물체가 없는 이미지의 비율">
            <span>배경 최대</span>
            <Most value={row.background} unit="%" onChange={(background) => onChange({ ...row, background })} label={`${name} 배경 최대 %`} />
          </label>
        )}
      </div>
      <div className="mix-takes">
        <span className="pick-label">넣을 split</span>
        {[...SPLITS, ""]
          .filter((split) => (splits[split] ?? 0) > 0 || (split in row.takes && split !== "" && row.takes[split] !== TAKES[split]))
          .map((split) => (
            <label key={split || "none"} className="inline-select">
              <span>{SPLIT_LABEL[split]}</span>→
              <select
                value={split in row.takes ? row.takes[split] || "none" : "out"}
                aria-label={`${name} ${SPLIT_LABEL[split]}을 넣을 곳`}
                onChange={(e) => {
                  const { [split]: _, ...others } = row.takes;
                  onChange({ ...row, takes: e.target.value === "out" ? others : { ...others, [split]: e.target.value === "none" ? "" : e.target.value } });
                }}
              >
                <option value="out">안 씀</option>
                {SPLITS.map((to) => (
                  <option key={to} value={to}>
                    {to}
                  </option>
                ))}
                {split === "" && <option value="none">미분할 (train으로 학습)</option>}
              </select>
            </label>
          ))}
      </div>
      <div className="mix-takes">
        <span className="pick-label">일부만 쓰기</span>
        {names?.cameras && (
          <NameFilter label={camera} all={`모든 ${camera}`} picked={listOf(row.filter.camera)} onChange={(picked) => setFilter("camera", picked)} load={() => api<NameOption[]>(`/releases/${release}/cameras`)} />
        )}
        {names && names.sites.length > 0 && <NameFilter label="사이트" all="모든 사이트" picked={listOf(row.filter.site)} onChange={(picked) => setFilter("site", picked)} options={options(names.sites)} />}
        {names && Object.keys(names.sources).length > 0 && (
          <NameFilter
            label="라벨 출처"
            all="모든 라벨 출처"
            picked={listOf(row.filter.label_source)}
            onChange={(picked) => setFilter("label_source", picked)}
            options={Object.entries(names.sources).map(([one, images]) => ({ name: one, images }))}
          />
        )}
        {nothingKnown && <span className="muted small">이 버전의 이미지에는 찍은 곳이나 라벨 출처가 적혀 있지 않습니다. 버전 화면의 "이미지 정보 넣기"로 넣으면 나눠 쓸 수 있습니다.</span>}
      </div>
    </div>
  );
}

// ---- the datasets -----------------------------------------------------------------------------------------

export const readyOf = (d: TreeDataset) => d.releases.filter((r) => r.status === "ready" && !r.deleted_at);

/** What every dataset of a project has to pick from. */
export function usePickFrom(projectId: string): Map<string, PickFrom> | null {
  const { data } = usePolling(() => api<PickFrom[]>(`/projects/${projectId}/pick-from`), 0, [projectId]);
  return useMemo(() => (data ? new Map(data.map((d) => [d.dataset, d])) : null), [data]);
}

export function PickRows({
  tree,
  offers,
  rows,
  onChange,
  preview,
  counting,
  pinned = false,
}: {
  tree: TreeDataset[]; // with a finished version, by name
  offers: Map<string, PickFrom> | null;
  rows: Record<string, Row>;
  onChange: (rows: Record<string, Row>) => void;
  preview: { sources: MixSource[] } | null;
  counting: boolean;
  pinned?: boolean; // versions by name only: there is no "최신"
}) {
  const [opened, setOpened] = useState("");
  const [text, setText] = useState("");
  const [groups, setGroups] = useState<Record<string, PickGroups>>({});
  const asked = useRef(new Set<string>());
  const [everyOpen, setEveryOpen] = useState(false);
  const rowFor = (d: TreeDataset): Row => rows[d.id] ?? fresh(pinned ? readyOf(d)[0].id : "");
  const releaseOf = (d: TreeDataset) => rowFor(d).release || readyOf(d)[0].id;
  const set = (d: TreeDataset, row: Row) => onChange({ ...rows, [d.id]: row });
  const picked = tree.filter((d) => rowFor(d).on);
  const said = new Map((preview?.sources ?? []).map((s) => [s.dataset, s]));

  const spaceOf = (d: TreeDataset, release?: string) => (readyOf(d).find((r) => r.id === release) ?? readyOf(d)[0]).label_space;
  const base = picked[0];
  const fits = (d: TreeDataset, to = base) => !to || (d.task === to.task && readyOf(d).some((r) => r.label_space === spaceOf(to, releaseOf(to))));
  const splitsOf = (d: TreeDataset, release = releaseOf(d)) => offers?.get(d.id)?.releases.find((r) => r.id === release)?.splits;
  const barren = (d: TreeDataset) => {
    const splits = splitsOf(d);
    if (!splits || trainOf(splits) + (splits.val ?? 0) > 0) return "";
    return splits.test ? "학습에 쓸 이미지가 없습니다 (모두 test)" : "학습에 쓸 이미지가 없습니다 (아직 라벨을 안 함)";
  };
  const copied = (d: TreeDataset) => Boolean(readyOf(d)[0].mixed) || Boolean(offers?.get(d.id)?.copy);
  const first = base ?? tree.find((d) => !copied(d) && !barren(d));
  const all = tree.filter((d) => first && fits(d, first) && !copied(d) && !barren(d));
  const turnOn = (d: TreeDataset, more: Partial<Row> = {}): Row => {
    const row = rowFor(d);
    // of several versions the newest one with the classes of those picked
    const fit = pinned && base && spaceOf(d, row.release) !== spaceOf(base, releaseOf(base)) ? readyOf(d).find((r) => r.label_space === spaceOf(base, releaseOf(base)))?.id : undefined;
    return { ...row, ...(fit ? { release: fit } : {}), on: true, ...more };
  };

  const ask = (release: string) => {
    if (asked.current.has(release)) return;
    asked.current.add(release);
    api<PickGroups>(`/releases/${release}/pick-groups`)
      .then((got) => setGroups((now) => ({ ...now, [release]: got })))
      .catch(() => asked.current.delete(release));
  };
  const openedDataset = tree.find((d) => d.id === opened);
  const wanted = [...(openedDataset ? [releaseOf(openedDataset)] : []), ...(everyOpen ? picked.map(releaseOf) : [])].join(" ");
  useEffect(() => {
    for (const release of wanted.split(" ").filter(Boolean)) ask(release);
  }, [wanted]);

  /** Images for training there are to pick from: as the Hub counted them with this rule, else all of the version's. */
  const thereOf = (d: TreeDataset) => {
    const got = said.get(d.id);
    if (rowFor(d).on && got && got.release === releaseOf(d)) return trainOf(got.from);
    const splits = splitsOf(d) ?? {};
    const takes = rowFor(d).takes;
    return Object.entries(splits).reduce((sum, [split, count]) => sum + (takes[split] === "train" || takes[split] === "" ? count : 0), 0);
  };

  const needle = text.trim().toLowerCase();
  const useless = (d: TreeDataset) => !rowFor(d).on && (Boolean(barren(d)) || !fits(d));
  const shown = tree
    .filter((d) => rowFor(d).on || d.name.toLowerCase().includes(needle))
    .sort((a, b) => Number(useless(a)) - Number(useless(b))); // those that cannot be ticked last
  return (
    <div className="pick-data">
      <div className="pick-head">
        <label className="check">
          <input
            type="checkbox"
            checked={all.length > 0 && all.every((d) => rowFor(d).on)}
            disabled={all.length === 0}
            onChange={(e) => onChange({ ...rows, ...Object.fromEntries(all.map((d) => [d.id, e.target.checked ? turnOn(d) : { ...rowFor(d), on: false }])) })}
          />
          모두
        </label>
        <span className="muted small">
          데이터셋 {n(tree.length)}개 중 {n(picked.length)}개 고름
        </span>
        {tree.length > 5 && <input type="search" value={text} onChange={(e) => setText(e.target.value)} placeholder="데이터셋 찾기" aria-label="데이터셋 찾기" />}
        {picked.length > 1 && (
          <button type="button" className="small pick-every-open" aria-expanded={everyOpen} onClick={() => setEveryOpen(!everyOpen)}>
            한 번에 정하기
          </button>
        )}
      </div>
      {everyOpen && picked.length > 1 && (
        <Every
          count={picked.length}
          groups={picked.map((d) => groups[releaseOf(d)]).filter(Boolean)}
          onSet={(every) =>
            onChange({
              ...rows,
              ...Object.fromEntries(
                picked.map((d) => {
                  const there = thereOf(d);
                  const how = every.how === "random" || groups[releaseOf(d)]?.groups.some((g) => g.by === every.how) ? every.how : "random";
                  const amount = every.unit === "장" && there ? Math.min(there, every.amount) : every.amount;
                  return [d.id, { ...rowFor(d), ...every, how, amount, perGroup: how === "random" ? "" : every.perGroup }];
                }),
              ),
            })
          }
        />
      )}
      <div className="pick-list" role="group" aria-label="데이터셋">
        {shown.map((d) => {
          const row = rowFor(d);
          const release = releaseOf(d);
          const versions = readyOf(d);
          const got = row.on ? said.get(d.id) : undefined;
          const fresh_ = got && got.release === release ? got : undefined;
          const why = !row.on && !fits(d) ? "클래스 목록이나 태스크가 달라 함께 쓸 수 없습니다" : row.on ? "" : barren(d);
          const there = thereOf(d);
          const splits = splitsOf(d);
          // as typed until the Hub has counted, but where other limits come in: those only the Hub knows
          const plain = !whole(row.perGroup) && row.background.trim() === "";
          const typed = row.unit === "%" ? (row.amount >= 100 ? there : toImages(row.amount, there)) : Math.min(row.amount, there);
          const taken = fresh_ && !plain ? trainOf(fresh_.taken) : typed;
          const short = fresh_?.asked?.train;
          const narrowed = Object.keys(row.filter).length > 0 || !sameTakes(row) || row.how !== "random" || row.background.trim() !== "" || row.valImages !== "" || row.perGroup !== "";
          const { limit: _limit, ...left } = fresh_?.left ?? {};
          const groupless = fresh_ && row.how !== "random" && row.how !== "" && fresh_.pick === "random" && there > 0;
          return (
            <div key={d.id} className={`pick-row ${row.on ? "on" : ""} ${why ? "off" : ""}`}>
              <div className="pick-line">
                <label className="check pick-name" title={d.name}>
                  <input type="checkbox" checked={row.on} disabled={Boolean(why)} aria-label={`${d.name} 쓰기`} onChange={(e) => set(d, e.target.checked ? turnOn(d) : { ...row, on: false })} />
                  <strong>{d.name}</strong>
                </label>
                {row.on ? (
                  <select className="pick-version" value={row.release} aria-label={`${d.name} 버전`} onChange={(e) => set(d, { ...row, release: e.target.value })}>
                    {!pinned && <option value="">최신 ({versions[0].version})</option>}
                    {versions.map((r) => (
                      <option key={r.id} value={r.id}>
                        {pinned ? r.version : `${r.version}로 고정`}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="muted small pick-version">{versions[0].version}</span>
                )}
                {!row.on ? (
                  <span className="muted small pick-rest">
                    {why || (splits ? splitWords(splits) : `${n(versions[0].items)}장`)}
                    {!why && copied(d) && " · 다른 데이터셋의 이미지로 만든 것"}
                    {why && fits(d) && (splits?.test ?? 0) > 0 && (
                      <button
                        type="button"
                        className="link small"
                        data-edits
                        title="test 이미지를 어느 split에 넣을지 직접 정합니다"
                        onClick={() => {
                          set(d, turnOn(d, { takes: { test: "test" } }));
                          setOpened(d.id);
                        }}
                      >
                        그래도 고르기
                      </button>
                    )}
                  </span>
                ) : there === 0 && (fresh_ || splits) ? (
                  <span className="muted small pick-none">train에 쓸 이미지가 없습니다</span>
                ) : (
                  <>
                    <Amount unit={row.unit} amount={row.amount} there={there} label={d.name} onChange={(unit, amount) => set(d, { ...row, unit, amount })} />
                    <div className="pick-count">
                      <strong>{n(taken)}장</strong> <span className="muted">/ {n(there)}</span>
                      <div className="pick-share" aria-hidden="true">
                        <i style={{ width: `${there ? Math.min(100, (taken / there) * 100) : 0}%` }} />
                      </div>
                    </div>
                  </>
                )}
                {row.on && (
                  <button type="button" className="small pick-more-open" onClick={() => setOpened(opened === d.id ? "" : d.id)} aria-expanded={opened === d.id}>
                    세부{narrowed ? " (정함)" : ""}
                  </button>
                )}
              </div>
              {fresh_ && (
                <div className="muted small pick-got">
                  {splitWords(fresh_.taken) || "고른 이미지 없음"}
                  {fresh_.cameras > 0 && ` · ${groupWord("camera", fresh_.films)} ${n(fresh_.cameras)}개`}
                  {trainOf(fresh_.taken) > 0 && fresh_.background != null && ` · train의 ${emptyWords(fresh_.background, trainOf(fresh_.taken))}`}
                  {Object.keys(left).length > 0 && ` · 뺀 것: ${leftWords(left)}`}
                  {fresh_.no_camera ? ` · ${groupWord("camera", fresh_.films)}를 모르는 ${n(fresh_.no_camera)}장은 한도에 들지 않음` : ""}
                  {fresh_.no_group ? ` · 어느 묶음인지 모르는 ${n(fresh_.no_group)}장은 한도에 들지 않음` : ""}
                </div>
              )}
              {short != null && !counting && fresh_ && (
                <div className="pick-said small">
                  {short > there ? `뽑을 수 있는 이미지가 ${n(there)}장이라` : "묶음마다 최대나 배경 비율에 걸려"} {n(short)}장 대신 {n(trainOf(fresh_.taken))}장을 뽑습니다
                </div>
              )}
              {groupless && <div className="pick-said small">이 이미지에는 {groupWord(row.how)} 정보가 없어 무작위로 뽑습니다</div>}
              {row.on && copied(d) && picked.length > 1 && <div className="muted small pick-got">다른 데이터셋의 이미지로 만든 것이라, 함께 고르면 같은 이미지는 한 번만 들어갑니다</div>}
              {row.on && opened === d.id && (
                <RowDetails name={d.name} row={row} release={release} groups={groups[release]} trains={there} vals={fresh_ ? (fresh_.from.val ?? 0) : (splits?.val ?? 0)} splits={splits ?? {}} onChange={(next) => set(d, next)} />
              )}
            </div>
          );
        })}
        {shown.length === 0 && <div className="muted small pick-nothing">{needle ? "찾는 데이터셋이 없습니다." : "끝난 버전이 있는 데이터셋이 없습니다."}</div>}
      </div>
    </div>
  );
}

type EveryValues = Pick<Row, "unit" | "amount" | "how" | "perGroup" | "valImages" | "background">;

/** The same values for all the datasets picked. */
function Every({ count, groups, onSet }: { count: number; groups: PickGroups[]; onSet: (values: EveryValues) => void }) {
  const [every, setEvery] = useState<EveryValues>({ unit: "%", amount: 100, how: "random", perGroup: "", valImages: "", background: "" });
  const kinds = [...new Set(groups.flatMap((one) => one.groups.map((g) => g.by)))];
  const having = (by: string) => groups.filter((one) => one.groups.some((g) => g.by === by));
  const word = (by: string) => groupWord(by, having(by).length > 0 && having(by).every((one) => one.films));
  const how = every.how === "random" || kinds.some((by) => by === every.how) ? every.how : "random";
  return (
    <div className="pick-every">
      <span className="pick-label">고른 {n(count)}개에 같은 값</span>
      <Amount unit={every.unit} amount={every.amount} there={1e9} label="모두" onChange={(unit, amount) => setEvery({ ...every, unit, amount: unit === every.unit ? amount : unit === "%" ? 100 : 1000 })} />
      {kinds.length > 0 && (
        <label className="inline-select">
          <span>뽑는 방법</span>
          <select value={how} onChange={(e) => setEvery({ ...every, how: e.target.value as PickBy })} aria-label="모두: 뽑는 방법">
            <option value="random">무작위</option>
            {kinds.map((by) => (
              <option key={by} value={by}>
                골고루: {word(by)} ({having(by).length === count ? "모두" : `${having(by).length}개만, 나머지는 무작위`})
              </option>
            ))}
          </select>
        </label>
      )}
      {how !== "random" && (
        <label className="inline-select">
          <span>{word(how)}마다 최대</span>
          <Most value={every.perGroup} onChange={(perGroup) => setEvery({ ...every, perGroup })} label="모두: 묶음마다 최대" />
        </label>
      )}
      <label className="inline-select">
        <span>val 최대</span>
        <Most value={every.valImages} onChange={(valImages) => setEvery({ ...every, valImages })} label="모두: val 최대" />
      </label>
      <label className="inline-select">
        <span>배경 최대</span>
        <Most value={every.background} unit="%" onChange={(background) => setEvery({ ...every, background })} label="모두: 배경 최대 %" />
      </label>
      <button type="button" className="small" data-edits onClick={() => onSet({ ...every, how })}>
        모두 이 값으로
      </button>
    </div>
  );
}

// ---- what will come of it ----------------------------------------------------------------------------------

const TOLD = 6; // datasets said one by one

/** In words what is going to be picked, and some of it to look at. ``head``: the numbers, as the screen says them. */
export function PickSummary({ preview, rows, names, head }: { preview: Pick<MixOutcome, "sources" | "sample">; rows: Record<string, Row>; names: (dataset: string) => string; head: ReactNode }) {
  const told = preview.sources.filter((s) => rows[s.dataset]);
  const sample = preview.sample ?? [];
  return (
    <div className="pick-summary" aria-live="polite">
      <div>{head}</div>
      <ul className="small">
        {told.slice(0, TOLD).map((s) => (
          <li key={s.dataset}>
            <strong>
              {names(s.dataset) || s.name} {s.version}
            </strong>{" "}
            {pickWords(rows[s.dataset], s)}
          </li>
        ))}
        {told.length > TOLD && <li className="muted">그 밖의 데이터셋 {n(told.length - TOLD)}개</li>}
      </ul>
      {sample.length > 0 && (
        <figure className="pick-sample">
          <figcaption className="muted small">뽑힌 이미지 가운데 {n(sample.length)}장</figcaption>
          <div>
            {sample.map((one) => (
              <img key={one.id} src={one.thumb_url} alt={one.file_name} title={`${one.dataset} · ${one.file_name}`} loading="lazy" />
            ))}
          </div>
        </figure>
      )}
    </div>
  );
}
