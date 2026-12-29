import { type FormEvent, Fragment, useEffect, useMemo, useState } from "react";
import { useDebounced } from "./Annotate";
import { api } from "./api";
import {
  type MixAgainst,
  type MixEdits,
  type MixOutcome,
  type MixRule,
  type MixSource,
  type Project,
  type ReleaseInfo,
  SPLIT_LABEL,
  type TreeDataset,
} from "./catalogTypes";
import { NameFilter, type NameOption, namesLabel } from "./NameFilter";
import { freeVersion } from "./ReleaseMaker";
import { Badge, Icon, Modal, usePolling } from "./ui";
import "./mixes.css";

/**
 * 학습 재료: a version picked from several datasets by a rule (which datasets, at most how many images of each and of a
 * camera). The rule stays with the version, so it is applied again once labels were fixed in those datasets.
 * ``#/datasets/mix/<project>`` makes one; ``?from=<version>`` starts from that version's rule.
 */

const n = (v: number | undefined | null) => (v ?? 0).toLocaleString();
const SPLITS = ["train", "val", "test"] as const;
const ORDER = ["train", "val", "test", ""];
const splitWords = (counts: Record<string, number>) =>
  Object.entries(counts)
    .sort(([a], [b]) => ORDER.indexOf(a) - ORDER.indexOf(b))
    .map(([split, count]) => `${SPLIT_LABEL[split] ?? split} ${n(count)}`)
    .join(" · ");

/** "배경 1,500장 (10%)" of the images for training. */
function emptyWords(images: number | undefined, of: number): string {
  if (images == null || of === 0) return "";
  const share = (images / of) * 100;
  return `배경 ${n(images)}장 (${share > 0 && share < 0.1 ? "0.1% 미만" : `${+share.toFixed(1)}%`})`;
}
const trainOf = (taken: Record<string, number>) => (taken.train ?? 0) + (taken[""] ?? 0);

const LEFT: Record<string, string> = {
  limit: "한도를 넘음",
  unlabelled: "아직 라벨 안 함",
  elsewhere: "위 데이터셋에서 이미 고름",
  held_back: "다른 재료의 val · test에 있음",
  split_train: "train은 안 씀",
  split_val: "val은 안 씀",
  split_test: "test는 안 씀",
  split_none: "미분할은 안 씀",
};
const leftWords = (left: Record<string, number>) =>
  Object.entries(left)
    .map(([why, count]) => `${LEFT[why] ?? why} ${n(count)}`)
    .join(" · ");

function againstWords(a: MixAgainst): string {
  if (!a.added && !a.removed && !a.relabelled) return `${a.version}과 이미지도 라벨도 같습니다.`;
  return `${a.version}과 비교: 새 이미지 ${n(a.added)} · 빠지는 이미지 ${n(a.removed)} · 라벨이 바뀐 이미지 ${n(a.relabelled)}`;
}

/** What a rule asks of one dataset, in words. */
function ruleWords(rule: MixRule): string {
  const parts: string[] = [];
  for (const split of SPLITS) {
    const limit = rule.limits?.[split];
    if (limit?.images) parts.push(`${split} 최대 ${n(limit.images)}장`);
    if (limit?.per_camera) parts.push(`${split} 카메라마다 최대 ${n(limit.per_camera)}장`);
  }
  if (rule.background != null) parts.push(`배경 최대 ${+(rule.background * 100).toFixed(1)}%`);
  const { camera, site, label_source: source, ...others } = rule.filter ?? {};
  const names = (v: string | string[] | undefined) => (v == null ? [] : Array.isArray(v) ? v : [v]);
  if (names(camera).length) parts.push(`카메라 ${namesLabel("", names(camera))}`);
  if (names(site).length) parts.push(`사이트 ${namesLabel("", names(site))}`);
  if (names(source).length) parts.push(`라벨 출처 ${namesLabel("", names(source))}`);
  if (Object.keys(others).length) parts.push(`그 밖의 거르기 ${Object.keys(others).length}개`);
  if (rule.takes) {
    const moved = Object.entries(rule.takes).map(([from, to]) => (from === to ? SPLIT_LABEL[from]  : `${SPLIT_LABEL[from] }→${SPLIT_LABEL[to] }`));
    parts.push(`split ${moved.join(", ")}`);
  }
  return parts.join(" · ") || "train · val 모두";
}

interface Row {
  on: boolean;
  release: string; // "" the newest
  images: string;
  perCamera: string;
  valImages: string;
  background: string; // %
  takes: Record<string, string>; // a split left out: not in it
  filter: Record<string, string | string[]>;
  rest: MixRule["limits"]; // limits this screen has no box for
}

const TAKES: Record<string, string> = { train: "train", val: "val", "": "" };
const fresh = (): Row => ({ on: false, release: "", images: "", perCamera: "", valImages: "", background: "", takes: TAKES, filter: {}, rest: {} });

function rowOf(rule: MixRule): Row {
  const { train, val, ...rest } = rule.limits ?? {};
  return {
    on: true,
    release: rule.release ?? "",
    images: String(train?.images ?? ""),
    perCamera: String(train?.per_camera ?? ""),
    valImages: String(val?.images ?? ""),
    background: rule.background == null ? "" : String(+(rule.background * 100).toFixed(2)),
    takes: rule.takes ?? TAKES,
    filter: rule.filter ?? {},
    rest: { ...rest, ...(val?.per_camera ? { val: { per_camera: val.per_camera } } : {}) },
  };
}

function ruleOf(dataset: string, row: Row): MixRule {
  const number = (text: string) => (Number(text) > 0 ? Math.floor(Number(text)) : undefined);
  const val = { ...row.rest?.val, ...(number(row.valImages) ? { images: number(row.valImages) } : {}) };
  return {
    dataset,
    release: row.release,
    takes: row.takes,
    filter: row.filter,
    limits: { ...row.rest, train: { images: number(row.images), per_camera: number(row.perCamera) }, val },
    ...(row.background.trim() !== "" ? { background: Math.min(100, Math.max(0, Number(row.background) || 0)) / 100 } : {}),
  };
}

const listOf = (v: string | string[] | undefined) => (v == null ? [] : Array.isArray(v) ? v : [v]);

/** One dataset's finer settings: which splits go where, and only some cameras, sites or label sources. */
function RowDetails({ row, release, onChange }: { row: Row; release: string; onChange: (row: Row) => void }) {
  const { data: info } = usePolling(() => api<ReleaseInfo>(`/releases/${release}`), 0, [release]);
  const setFilter = (key: string, names: string[]) => {
    const { [key]: _, ...others } = row.filter;
    onChange({ ...row, filter: names.length ? { ...others, [key]: names } : others });
  };
  const names = (list: string[] | undefined): NameOption[] => (list ?? []).map((name) => ({ name }));
  const stats = info?.stats;
  return (
    <div className="mix-details">
      <div className="mix-takes">
        <span className="muted small">이 데이터셋의 split을 어디에 넣을지</span>
        {[...SPLITS, ...((stats?.splits?.[""]?.items ?? 0) > 0 ? [""] : [])].map((split) => (
          <label key={split || "none"} className="inline-select">
            <span>{SPLIT_LABEL[split] }</span>→
            <select
              value={split in row.takes ? row.takes[split] || "none" : "out"}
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
        <span className="muted small">일부만 쓰기</span>
        {(stats?.cameras?.length ?? 0) > 0 && (
          <NameFilter
            label="카메라"
            all="모든 카메라"
            picked={listOf(row.filter.camera)}
            onChange={(picked) => setFilter("camera", picked)}
            load={() => api<NameOption[]>(`/releases/${release}/cameras`)}
          />
        )}
        {(stats?.sites?.length ?? 0) > 0 && (
          <NameFilter label="사이트" all="모든 사이트" picked={listOf(row.filter.site)} onChange={(picked) => setFilter("site", picked)} options={names(stats?.sites)} />
        )}
        {stats?.label_sources && (
          <NameFilter
            label="라벨 출처"
            all="모든 라벨 출처"
            picked={listOf(row.filter.label_source)}
            onChange={(picked) => setFilter("label_source", picked)}
            options={Object.entries(stats.label_sources).map(([name, images]) => ({ name, images }))}
          />
        )}
        {info && !stats?.cameras?.length && !stats?.sites?.length && !stats?.label_sources && (
          <span className="muted small">이 버전에는 카메라 · 사이트 정보가 없습니다. 버전 화면의 "이미지 정보 넣기"로 넣을 수 있습니다.</span>
        )}
      </div>
    </div>
  );
}

const Outcome = ({ got }: { got: MixOutcome }) => (
  <>
    <strong>이미지 {n(got.items)}장</strong> · {splitWords(got.splits)} · 라벨 {n(got.boxes)}개
    {got.background && got.background.of > 0 && ` · train의 ${emptyWords(got.background.images, got.background.of)}`}
    {got.against && <div className="small">{againstWords(got.against)}</div>}
  </>
);

interface EditsHow {
  edits: "sources" | "keep" | "drop";
  overlaps: "here" | "sources" | "put";
}
const LOSE_NOTHING: EditsHow = { edits: "sources", overlaps: "here" };

/** Labels someone fixed in the versions picked before: how many, what becomes of them, and choosing otherwise. */
function FixedLabels({ said, how, onChange }: { said: MixEdits; how: EditsHow; onChange: (how: EditsHow) => void }) {
  return (
    <div className="notice compact mix-fixes">
      <strong>
        고른 버전에서 고친 이미지 {n(said.images)}장 ({said.version})
      </strong>
      <label className="inline-select">
        <span>고친 라벨</span>
        <select value={how.edits} onChange={(e) => onChange({ ...how, edits: e.target.value as EditsHow["edits"] })} aria-label="고친 라벨을 어떻게 할지">
          <option value="sources">재료에도 넣기</option>
          <option value="keep">그대로 두기 (이 데이터셋에만)</option>
          <option value="drop">쓰지 않기 (재료의 라벨로)</option>
        </select>
      </label>
      {said.overlap > 0 && how.edits !== "drop" && (
        <label className="inline-select">
          <span>겹친 {n(said.overlap)}장</span>
          <select value={how.overlaps} onChange={(e) => onChange({ ...how, overlaps: e.target.value as EditsHow["overlaps"] })} aria-label="겹친 이미지를 어떻게 할지">
            <option value="here">새 버전에만 여기서 고친 것 쓰기</option>
            <option value="sources">재료의 라벨 쓰기</option>
            {how.edits === "sources" && <option value="put">여기서 고친 것을 재료에도 넣기</option>}
          </select>
        </label>
      )}
      <ul className="small">
        {said.words.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </div>
  );
}

/** Where labels are fixed (검수, 라벨링, the work in progress): this version was picked from other datasets. */
export function MixNotice({ release }: { release: ReleaseInfo | null | undefined }) {
  if (!release?.recipe) return null;
  const names = [...new Set(release.recipe.sources.map((s) => s.name))];
  return (
    <p className="notice small mix-notice">
      <strong>학습 재료로 고른 버전입니다.</strong> 라벨은 재료의 데이터셋({names.slice(0, 5).join(", ")}
      {names.length > 5 ? ` 외 ${names.length - 5}개` : ""})에서 고치는 것이 좋습니다. 여기서 고쳐도 됩니다. 확정한 뒤 "같은 규칙으로 다시"를 할 때 고친
      라벨을 재료에도 넣습니다.
    </p>
  );
}

export function MixPage({ projectId, query, projects }: { projectId: string; query: string; projects: Project[] }) {
  const from = new URLSearchParams(query).get("from") ?? "";
  const { data: tree } = usePolling(() => api<TreeDataset[]>(`/projects/${projectId}/datasets?trash=true`), 0, [projectId]);
  const [rows, setRows] = useState<Record<string, Row>>({});
  const [opened, setOpened] = useState<string>(""); // the dataset whose finer settings are open
  const [dataset, setDataset] = useState("");
  const [typed, setVersion] = useState<string | null>(null);
  const [seed, setSeed] = useState("0");
  const [note, setNote] = useState("");
  const [every, setEvery] = useState({ images: "", perCamera: "", valImages: "", background: "" });
  const [preview, setPreview] = useState<MixOutcome | null>(null);
  const [counting, setCounting] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [how, setHow] = useState<EditsHow>(LOSE_NOTHING); // labels fixed in this dataset's versions
  const [gone, setGone] = useState<string[]>([]); // datasets of the rule started from that are no more

  useEffect(() => {
    if (!from) return;
    void api<ReleaseInfo>(`/releases/${from}`)
      .then((made) => {
        if (!made.recipe) return;
        setDataset(made.dataset.name);
        setSeed(String(made.recipe.seed));
        setGone(made.recipe.sources.filter((s) => s.gone).map((s) => s.name));
        setRows(Object.fromEntries(made.recipe.sources.filter((s) => !s.gone).map((s) => [s.rule.dataset, rowOf(s.rule)])));
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [from]);

  const usable = useMemo(
    () =>
      (tree ?? [])
        .map((d) => ({ ...d, releases: d.releases.filter((r) => r.status === "ready" && !r.deleted_at) }))
        .filter((d) => d.releases.length > 0),
    [tree],
  );
  const rowFor = (id: string) => rows[id] ?? fresh();
  const setRow = (id: string, row: Row) => setRows((all) => ({ ...all, [id]: row }));
  const picked = usable.filter((d) => rowFor(d.id).on);
  const space = picked[0]?.releases[0].label_space;
  const fits = (d: TreeDataset) => !space || (d.releases[0].label_space === space && d.task === picked[0].task);
  const made = (d: TreeDataset) => Boolean(d.releases[0].mixed); // itself picked from others: not taken with "모두"
  const all = usable.filter((d) => fits(d) && !made(d) && (space || d.releases[0].label_space === usable.find((x) => !made(x))?.releases[0].label_space));

  const versions = (tree ?? []).find((d) => d.name === dataset.trim())?.releases ?? [];
  const taken = new Set(versions.map((r) => r.version));
  const last = versions.find((r) => r.status === "ready")?.version;
  const version = typed ?? (last ? freeVersion(last, taken) : "v1");

  const recipe = { seed: Number(seed) || 0, sources: picked.map((d) => ruleOf(d.id, rowFor(d.id))) };
  const asked = useDebounced(JSON.stringify({ recipe, dataset: dataset.trim(), based_on: from, ...how }), 500);
  useEffect(() => {
    const body = JSON.parse(asked);
    if (body.recipe.sources.length === 0) {
      setPreview(null);
      setCounting(false);
      return;
    }
    let live = true;
    setCounting(true);
    api<MixOutcome>(`/projects/${projectId}/mixes`, { body: { ...body, dry_run: true } })
      .then((got) => live && (setPreview(got), setError("")))
      .catch((e) => live && (setPreview(null), setError(e instanceof Error ? e.message : String(e))))
      .finally(() => live && setCounting(false));
    return () => {
      live = false;
    };
  }, [asked, projectId]);
  const said = new Map<string, MixSource>((preview?.sources ?? []).map((s) => [s.dataset, s]));

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const got = await api<MixOutcome>(`/projects/${projectId}/mixes`, { body: { recipe, dataset: dataset.trim(), version: version.trim(), note, based_on: from, ...how } });
      window.location.hash = `#/datasets/${got.release_id}`;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  };
  const box = (value: string, onChange: (v: string) => void, label: string, off: boolean, hint = "제한 없음") => (
    <input type="number" min={0} value={value} disabled={off} placeholder={hint} aria-label={label} onChange={(e) => onChange(e.target.value)} />
  );

  if (!tree) return <div className="muted">불러오는 중…</div>;
  const project = projects.find((p) => p.id === projectId);
  return (
    <form onSubmit={submit}>
      <nav className="page-crumbs">
        <a href="#/datasets">데이터셋</a>
        <a href={`#/datasets/project/${projectId}`}>{project?.name ?? "프로젝트"}</a>
        <strong>학습 재료 고르기</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>학습 재료 고르기</h1>
          <p className="muted">
            여러 데이터셋에서 정한 만큼 골라 학습할 버전 하나를 만듭니다. 규칙이 버전에 남아, 라벨을 고친 뒤 같은 규칙으로 다시 만들 수 있습니다. 이미지는 옮기거나
            복사하지 않습니다.
          </p>
        </div>
      </div>
      {gone.length > 0 && <div className="notice">이 프로젝트에 없는 데이터셋은 뺐습니다: {gone.join(", ")}</div>}

      <div className="card mix-card">
        <div className="table-wrap">
          <table className="plain mix-table">
            <thead>
              <tr>
                <th>
                  <input
                    type="checkbox"
                    aria-label="모두 고르기"
                    checked={all.length > 0 && all.every((d) => rowFor(d.id).on)}
                    onChange={(e) => setRows({ ...rows, ...Object.fromEntries(all.map((d) => [d.id, { ...rowFor(d.id), on: e.target.checked }])) })}
                  />
                </th>
                <th>데이터셋</th>
                <th>버전</th>
                <th title="카메라마다 고르게 고릅니다">train 최대</th>
                <th title="카메라를 모르는 이미지는 이 한도에 들지 않습니다">카메라마다 최대</th>
                <th>val 최대</th>
                <th title="train에서 찾을 물체가 없는 이미지의 비율">배경 최대 %</th>
                <th>고른 이미지</th>
                <th aria-label="세부" />
              </tr>
              {picked.length > 1 && (
                <tr className="mix-every">
                  <td />
                  <td colSpan={2} className="muted small">
                    고른 데이터셋에 한 번에
                  </td>
                  <td>{box(every.images, (images) => setEvery({ ...every, images }), "모두: train 최대", false)}</td>
                  <td>{box(every.perCamera, (perCamera) => setEvery({ ...every, perCamera }), "모두: 카메라마다 최대", false)}</td>
                  <td>{box(every.valImages, (valImages) => setEvery({ ...every, valImages }), "모두: val 최대", false)}</td>
                  <td>{box(every.background, (background) => setEvery({ ...every, background }), "모두: 배경 최대 %", false)}</td>
                  <td colSpan={2}>
                    <button
                      type="button"
                      className="small"
                      onClick={() => setRows({ ...rows, ...Object.fromEntries(picked.map((d) => [d.id, { ...rowFor(d.id), ...every }])) })}
                    >
                      모두 이 값으로
                    </button>
                  </td>
                </tr>
              )}
            </thead>
            <tbody>
              {usable.map((d) => {
                const row = rowFor(d.id);
                const off = !row.on;
                const other = !row.on && !fits(d);
                const release = row.release || d.releases[0].id;
                const got = row.on ? said.get(d.id) : undefined;
                const narrowed = Object.keys(row.filter).length > 0 || JSON.stringify(Object.entries(row.takes).sort()) !== JSON.stringify(Object.entries(TAKES).sort());
                return (
                  <Fragment key={d.id}>
                    <tr className={off ? "off" : ""}>
                      <td>
                        <input type="checkbox" checked={row.on} disabled={other} aria-label={`${d.name} 쓰기`} onChange={(e) => setRow(d.id, { ...row, on: e.target.checked })} />
                      </td>
                      <td>
                        <strong>{d.name}</strong>
                        <div className="muted small">
                          {n(d.releases.find((r) => r.id === release)?.items)}장
                          {made(d) ? " · 다른 데이터셋에서 고른 것" : ""}
                          {other ? " · 클래스 목록이 달라 함께 쓸 수 없음" : ""}
                        </div>
                      </td>
                      <td>
                        <select value={row.release} disabled={off} aria-label={`${d.name} 버전`} onChange={(e) => setRow(d.id, { ...row, release: e.target.value })}>
                          <option value="">최신 ({d.releases[0].version})</option>
                          {d.releases.map((r) => (
                            <option key={r.id} value={r.id}>
                              {r.version}로 고정
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>{box(row.images, (images) => setRow(d.id, { ...row, images }), `${d.name} train 최대`, off)}</td>
                      <td>{box(row.perCamera, (perCamera) => setRow(d.id, { ...row, perCamera }), `${d.name} 카메라마다 최대`, off)}</td>
                      <td>{box(row.valImages, (valImages) => setRow(d.id, { ...row, valImages }), `${d.name} val 최대`, off)}</td>
                      <td>{box(row.background, (background) => setRow(d.id, { ...row, background }), `${d.name} 배경 최대 %`, off)}</td>
                      <td className="mix-got">
                        {got ? (
                          <>
                            {splitWords(got.taken) || "없음"}
                            {got.cameras > 0 && ` · 카메라 ${n(got.cameras)}대`}
                            {trainOf(got.taken) > 0 && got.background != null && <div className="small">train의 {emptyWords(got.background, trainOf(got.taken))}</div>}
                            <div className="muted small">
                              {leftWords(got.left) && `뺀 것: ${leftWords(got.left)}`}
                              {got.no_camera ? `${leftWords(got.left) ? " · " : ""}카메라를 모르는 ${n(got.no_camera)}장은 카메라 한도에 들지 않음` : ""}
                            </div>
                          </>
                        ) : row.on && counting ? (
                          <span className="muted small">세는 중…</span>
                        ) : null}
                      </td>
                      <td>
                        {row.on && (
                          <button type="button" className="link small" onClick={() => setOpened(opened === d.id ? "" : d.id)} aria-expanded={opened === d.id}>
                            세부{narrowed ? " (정함)" : ""}
                          </button>
                        )}
                      </td>
                    </tr>
                    {row.on && opened === d.id && (
                      <tr className="mix-more">
                        <td />
                        <td colSpan={8}>
                          <RowDetails row={row} release={release} onChange={(next) => setRow(d.id, next)} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
        {usable.length === 0 && <div className="empty">이 프로젝트에 끝난 버전이 없습니다. 먼저 데이터셋을 가져오세요.</div>}
      </div>

      <div className="card mix-into">
        <div className="form-row">
          <label>
            담을 데이터셋
            <input value={dataset} onChange={(e) => setDataset(e.target.value)} placeholder="예: train-mix" required />
          </label>
          <label>
            버전
            <input value={version} onChange={(e) => setVersion(e.target.value)} required />
          </label>
          <label title="같은 시드는 언제나 같은 이미지를 고릅니다. 바꾸면 다른 이미지를 고릅니다.">
            시드
            <input type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </label>
          <label>
            메모 (선택)
            <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="비우면 무엇을 몇 장 골랐는지 적습니다" />
          </label>
        </div>
        <div className="notice">
          {picked.length === 0 ? "위에서 재료로 쓸 데이터셋을 고르세요." : preview ? <Outcome got={preview} /> : error ? "만들 수 없습니다." : "세는 중…"}
          {preview && counting && <span className="muted small"> · 다시 세는 중…</span>}
        </div>
        {preview?.edits && <FixedLabels said={preview.edits} how={how} onChange={setHow} />}
        {(preview?.notes ?? []).map((text) => (
          <div key={text} className="notice compact mix-note">
            {text}
          </div>
        ))}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <a className="btn" href={from ? `#/datasets/${from}` : `#/datasets/project/${projectId}`}>
            취소
          </a>
          <button className="primary" disabled={saving || counting || !preview?.items || Boolean(preview.edits?.cannot && how.edits !== "drop")}>
            {saving ? "만드는 중…" : "버전 만들기"}
          </button>
        </div>
      </div>
    </form>
  );
}

/** On a version made by a rule: the rule, what came of it, and making the next one from the labels there are now. */
export function RecipeCard({ release }: { release: ReleaseInfo }) {
  const [again, setAgain] = useState(false);
  const recipe = release.recipe;
  if (!recipe || release.status !== "ready") return null;
  const newer = recipe.sources.filter((s) => s.newer);
  return (
    <details className="card fold recipe-card" open={newer.length > 0}>
      <summary>
        학습 재료: 데이터셋 {recipe.sources.length}개에서 규칙으로 고름
        {recipe.from && ` · ${recipe.from.version}에서 이어진 버전`}
        {(recipe.fixed ?? 0) > 0 && ` · 여기서 고친 이미지 ${n(recipe.fixed)}장`}
        {newer.length > 0 && <Badge kind="queued">재료의 새 버전 {newer.length}개</Badge>}
      </summary>
      <p className="muted small">
        라벨은 재료의 데이터셋에서 고치는 것이 좋습니다. 고친 것을 버전으로 확정한 뒤 "같은 규칙으로 다시"를 누르면 새 라벨이 들어옵니다. 이 데이터셋에서 고친
        라벨은 그때 재료에도 넣습니다.
        {recipe.from && (
          <>
            {" "}
            이 버전은 규칙으로 고른{" "}
            {recipe.from.gone ? recipe.from.version : <a href={`#/datasets/${recipe.from.release}`}>{recipe.from.version}</a>}에서 이어진 것이고(라벨 고치기 · 모듈 결과 · 가져오기 등), 아래는 그때 고른
            것입니다.
          </>
        )}
      </p>
      <div className="table-wrap">
        <table className="plain">
          <thead>
            <tr>
              <th>데이터셋</th>
              <th>규칙</th>
              <th>고른 이미지</th>
            </tr>
          </thead>
          <tbody>
            {recipe.sources.map((s) => (
              <tr key={`${s.dataset}-${JSON.stringify(s.rule.filter ?? "")}`}>
                <td>
                  {s.gone ? s.name : <a href={`#/datasets/${s.release}`}>{s.name} {s.version}</a>}
                  <div className="muted small">
                    {s.gone ? "이 프로젝트에 없음" : s.newer ? <a href={`#/datasets/${s.newer.id}`}>새 버전 {s.newer.version} 있음</a> : s.newest ? "최신" : "이 버전으로 고정"}
                  </div>
                </td>
                <td className="small">{ruleWords(s.rule)}</td>
                <td>
                  {splitWords(s.taken) || "없음"}
                  {s.cameras > 0 && ` · 카메라 ${n(s.cameras)}대`}
                  {trainOf(s.taken) > 0 && s.background != null && ` · train의 ${emptyWords(s.background, trainOf(s.taken))}`}
                  {leftWords(s.left) && <div className="muted small">뺀 것: {leftWords(s.left)}</div>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        시드 {recipe.seed}
        {recipe.against ? ` · ${againstWords(recipe.against)}` : ""}
      </p>
      <div className="recipe-actions">
        <button type="button" className={newer.length > 0 ? "primary" : ""} onClick={() => setAgain(true)} disabled={recipe.sources.some((s) => s.gone)}>
          <Icon name="refresh" size={14} /> 같은 규칙으로 다시
        </button>
        <a className="btn" href={`#/datasets/mix/${release.project_id}?from=${release.id}`}>
          규칙을 고쳐서 만들기
        </a>
        {recipe.sources.some((s) => s.gone) && <span className="muted small">지웠거나 다른 프로젝트로 옮긴 데이터셋이 있어 같은 규칙으로는 만들 수 없습니다.</span>}
      </div>
      {again && <AgainDialog release={release} onClose={() => setAgain(false)} />}
    </details>
  );
}

interface PutInto {
  dataset: string;
  name: string;
  images: number;
  draft: string; // its work in progress
}

function AgainDialog({ release, onClose }: { release: ReleaseInfo; onClose: () => void }) {
  const [seen, setSeen] = useState<MixOutcome | null>(null);
  const [version, setVersion] = useState("");
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [how, setHow] = useState<EditsHow>(LOSE_NOTHING);
  const [counting, setCounting] = useState(true);
  const [put, setPut] = useState<PutInto[] | null>(null); // the fixed labels went into the datasets, no version made
  useEffect(() => {
    let live = true;
    setCounting(true);
    void api<MixOutcome>(`/releases/${release.id}/again`, { body: { dry_run: true, ...how } })
      .then((got) => live && (setSeen(got), setError("")))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)))
      .finally(() => live && setCounting(false));
    return () => {
      live = false;
    };
  }, [release.id, how]);
  const onlyPut = async () => {
    setSaving(true);
    setError("");
    try {
      setPut((await api<{ put_into: PutInto[] }>(`/releases/${release.id}/put-back`, { body: { overlaps: how.overlaps } })).put_into);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };
  const make = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const got = await api<MixOutcome>(`/releases/${release.id}/again`, { body: { version, note, ...how } });
      onClose();
      window.location.hash = `#/datasets/${got.release_id}`;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  };
  const same = seen?.against && !seen.against.added && !seen.against.removed && !seen.against.relabelled;
  if (put)
    return (
      <Modal title="재료에 넣었습니다" onClose={onClose}>
        <p>고친 라벨을 재료의 작업 중에 넣었습니다. 거기서 버전으로 확정하면 재료의 라벨이 됩니다.</p>
        <ul>
          {put.map((d) => (
            <li key={d.dataset}>
              <a href={`#/datasets/${d.draft}`} onClick={onClose}>
                {d.name}의 작업 중
              </a>{" "}
              · 이미지 {n(d.images)}장
            </li>
          ))}
        </ul>
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            닫기
          </button>
        </div>
      </Modal>
    );
  return (
    <Modal title="같은 규칙으로 다시" onClose={onClose}>
      <form onSubmit={make}>
        <p className="muted">재료의 지금 최신 버전에 이 버전의 규칙을 그대로 적용해 {release.dataset.name}의 새 버전을 만듭니다. 같은 시드라 같은 이미지를 고르고, 라벨만 새것이 됩니다.</p>
        {seen ? (
          <>
            <div className="notice">
              <Outcome got={seen} />
            </div>
            {seen.edits && <FixedLabels said={seen.edits} how={how} onChange={setHow} />}
            <ul className="small">
              {seen.sources.map((s) => (
                <li key={`${s.dataset}-${s.release}-${JSON.stringify(s.taken)}`}>
                  {s.name} {s.version}: {splitWords(s.taken) || "없음"}
                </li>
              ))}
            </ul>
            {(seen.notes ?? []).map((text) => (
              <div key={text} className="notice compact mix-note">
                {text}
              </div>
            ))}
            {same && <p className="muted small">바뀐 것이 없습니다. 재료의 라벨을 고쳤다면 먼저 그 데이터셋에서 "버전으로 확정"하세요.</p>}
          </>
        ) : (
          !error && <div className="notice">세는 중…</div>
        )}
        <div className="form-row">
          <label>
            버전
            <input value={version} onChange={(e) => setVersion(e.target.value)} placeholder="비우면 다음 번호" />
          </label>
          <label>
            메모 (선택)
            <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="이 버전에서 달라진 점" />
          </label>
        </div>
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          {(seen?.edits?.going ?? 0) > 0 && (
            <button type="button" onClick={() => void onlyPut()} disabled={saving || counting} title="새 버전은 만들지 않고, 고친 라벨을 재료의 작업 중에만 넣습니다">
              재료에 넣기만
            </button>
          )}
          <button className="primary" disabled={saving || counting || !seen?.items || Boolean(seen.edits?.cannot && how.edits !== "drop")}>
            {saving ? "만드는 중…" : "만들기"}
          </button>
        </div>
      </form>
    </Modal>
  );
}
