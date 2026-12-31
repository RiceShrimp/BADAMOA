import { type FormEvent, useEffect, useMemo, useState } from "react";
import { useDebounced } from "./Annotate";
import { api } from "./api";
import type { MixAgainst, MixEdits, MixOutcome, Project, ReleaseInfo, TreeDataset } from "./catalogTypes";
import { PickRows, PickSummary, type Row, SeedBar, emptyWords, groupWord, isDrawn, leftWords, n, readyOf, rowOf, ruleOf, ruleWords, splitWords, trainOf, usePickFrom } from "./PickData";
import { freeVersion } from "./ReleaseMaker";
import { Badge, Icon, Modal, usePolling, useTyped, useUnsaved } from "./ui";
import "./mixes.css";

/**
 * 학습 데이터 고르기: a version picked from several datasets by a rule (which datasets, how much of each and how it is
 * picked: ``PickData``). The rule stays with the version, so it is applied again once labels were fixed in those datasets.
 * ``#/datasets/mix/<project>`` makes one; ``?from=<version>`` starts from that version's rule.
 */

function againstWords(a: MixAgainst): string {
  if (!a.added && !a.removed && !a.relabelled) return `${a.version}과 이미지도 라벨도 같습니다.`;
  return `${a.version}과 비교: 새 이미지 ${n(a.added)} · 빠지는 이미지 ${n(a.removed)} · 라벨이 바뀐 이미지 ${n(a.relabelled)}`;
}

const Outcome = ({ got }: { got: MixOutcome }) => (
  <>
    <strong>이미지 {n(got.items)}장</strong> · {splitWords(got.splits)}{got.boxes != null && ` · 라벨 ${n(got.boxes)}개`}
    {got.background && got.background.of > 0 && ` · train의 ${emptyWords(got.background.images, got.background.of)}`}
    {got.against && <div className="small">{againstWords(got.against)}</div>}
  </>
);

interface EditsHow {
  edits: "sources" | "keep" | "drop";
  overlaps: "here" | "sources" | "put";
}
const LOSE_NOTHING: EditsHow = { edits: "keep", overlaps: "here" };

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
          <option value="keep">이 데이터셋에만 쓰기</option>
          <option value="sources">원래 데이터셋에도 넣기</option>
          <option value="drop">쓰지 않기 (원래 데이터셋의 라벨로)</option>
        </select>
      </label>
      {said.overlap > 0 && how.edits !== "drop" && (
        <label className="inline-select">
          <span>겹친 {n(said.overlap)}장</span>
          <select value={how.overlaps} onChange={(e) => onChange({ ...how, overlaps: e.target.value as EditsHow["overlaps"] })} aria-label="겹친 이미지를 어떻게 할지">
            <option value="here">새 버전에만 여기서 고친 것 쓰기</option>
            <option value="sources">원래 데이터셋의 라벨 쓰기</option>
            {how.edits === "sources" && <option value="put">여기서 고친 것을 원래 데이터셋에도 넣기</option>}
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
      <strong>여러 데이터셋에서 골라 만든 버전입니다.</strong> 라벨은 원래 데이터셋({names.slice(0, 5).join(", ")}
      {names.length > 5 ? ` 외 ${names.length - 5}개` : ""})에서 고치면 여기로 가져올 수 있습니다. 여기서
      고친 라벨은 이 데이터셋에만 있고, 원래 데이터셋에는 저절로 들어가지 않습니다.
    </p>
  );
}

export function MixPage({ projectId, query, projects }: { projectId: string; query: string; projects: Project[] }) {
  const from = new URLSearchParams(query).get("from") ?? "";
  const { data: tree } = usePolling(() => api<TreeDataset[]>(`/projects/${projectId}/datasets?trash=true`), 0, [projectId]);
  const offers = usePickFrom(projectId);
  const [rows, setRows] = useState<Record<string, Row>>({});
  const [dataset, setDataset] = useState("");
  const [typed, setVersion] = useState<string | null>(null);
  const [seed, setSeed] = useState("0");
  const [note, setNote] = useState("");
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

  const usable = useMemo(() => (tree ?? []).filter((d) => readyOf(d).length > 0), [tree]);
  const picked = usable.filter((d) => rows[d.id]?.on);

  const versions = (tree ?? []).find((d) => d.name === dataset.trim())?.releases ?? [];
  const taken = new Set(versions.map((r) => r.version));
  const last = versions.find((r) => r.status === "ready")?.version;
  const version = typed ?? (last ? freeVersion(last, taken) : "v1");

  const recipe = { seed: Number(seed) || 0, sources: picked.map((d) => ruleOf(d.id, rows[d.id])) };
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

  const { typed: changed, reset, form } = useTyped();
  useUnsaved(changed, undefined, reset);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const got = await api<MixOutcome>(`/projects/${projectId}/mixes`, { body: { recipe, dataset: dataset.trim(), version: version.trim(), note, based_on: from, ...how } });
      reset();
      window.location.hash = `#/datasets/${got.release_id}`;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  };
  if (!tree) return <div className="muted">불러오는 중…</div>;
  const project = projects.find((p) => p.id === projectId);
  return (
    <form onSubmit={submit} {...form}>
      <nav className="page-crumbs">
        <a href="#/datasets">데이터셋</a>
        <a href={`#/datasets/project/${projectId}`}>{project?.name ?? "프로젝트"}</a>
        <strong>학습 데이터 고르기</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>학습 데이터 고르기</h1>
          <p className="muted">
            여러 데이터셋에서 정한 만큼 뽑아 학습할 버전 하나를 만듭니다. 규칙이 버전에 남아, 라벨을 고친 뒤 같은 규칙으로 다시 만들 수 있습니다. 이미지는 옮기거나
            복사하지 않습니다.
          </p>
        </div>
      </div>
      {gone.length > 0 && <div className="notice">이 프로젝트에 없는 데이터셋은 뺐습니다: {gone.join(", ")}</div>}

      <div className="card mix-card">
        {usable.length > 0 && (
          <SeedBar seed={seed} onChange={setSeed} idle={picked.length > 0 && !picked.some((d) => isDrawn(rows[d.id]))} moves={picked.some((d) => rows[d.id].release === "")} />
        )}
        {usable.length === 0 ? (
          <div className="empty">이 프로젝트에 끝난 버전이 없습니다. 먼저 데이터셋을 가져오세요.</div>
        ) : (
          <PickRows tree={usable} offers={offers} rows={rows} onChange={setRows} preview={preview} counting={counting} />
        )}
        <div className="pick-result" hidden={usable.length === 0}>
          {picked.length === 0 ? (
            "위에서 학습 데이터로 쓸 데이터셋을 고르세요."
          ) : preview ? (
            <PickSummary preview={preview} rows={rows} names={(id) => usable.find((d) => d.id === id)?.name ?? ""} head={<Outcome got={preview} />} />
          ) : error ? (
            "만들 수 없습니다."
          ) : (
            "세는 중…"
          )}
          {preview && counting && <span className="muted small">다시 세는 중…</span>}
        </div>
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
          <label>
            메모 (선택)
            <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="비우면 무엇을 몇 장 골랐는지 적습니다" />
          </label>
        </div>
        {preview?.edits && <FixedLabels said={preview.edits} how={how} onChange={setHow} />}
        {(preview?.notes ?? [])
          .filter((text) => !preview?.capped?.includes(text)) // (the dataset's row says those)
          .map((text) => (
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
        학습 데이터: 데이터셋 {recipe.sources.length}개에서 규칙으로 고름
        {recipe.from && ` · ${recipe.from.version}에서 이어진 버전`}
        {(recipe.fixed ?? 0) > 0 && ` · 여기서 고친 이미지 ${n(recipe.fixed)}장`}
        {newer.length > 0 && <Badge kind="queued">원래 데이터셋의 새 버전 {newer.length}개</Badge>}
      </summary>
      <p className="muted small">
        원래 데이터셋에서 라벨을 고쳐 버전으로 확정한 뒤 "같은 규칙으로 다시"를 누르면 이미지를 다시 고르고 새 라벨이 들어옵니다. 이미지는 그대로 두고 라벨만
        받으려면 위의 "원본에서 가져오기"를 쓰세요. 이 데이터셋에서 고친 라벨은 새 버전에도 이어지고, 원래 데이터셋에는 들어가지 않습니다.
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
                <td className="small">{ruleWords(s.rule, s)}</td>
                <td>
                  {splitWords(s.taken) || "없음"}
                  {s.cameras > 0 && ` · ${groupWord("camera", s.films)} ${n(s.cameras)}개`}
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
      <Modal title="원래 데이터셋에 넣었습니다" onClose={onClose}>
        <p>고친 라벨을 원래 데이터셋의 작업 중에 넣었습니다. 거기서 버전으로 확정하면 그 데이터셋의 라벨이 됩니다.</p>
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
        <p className="muted">원래 데이터셋의 지금 최신 버전에 이 버전의 규칙을 그대로 적용해 {release.dataset.name}의 새 버전을 만듭니다. 같은 시드라 이미지가 그대로면 같은 이미지를 뽑고 라벨만 새것이 됩니다. 이미지가 늘었으면 새 이미지도 섞여 뽑힙니다.</p>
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
            {same && <p className="muted small">바뀐 것이 없습니다. 원래 데이터셋의 라벨을 고쳤다면 먼저 그 데이터셋에서 "버전으로 확정"하세요.</p>}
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
            <button type="button" onClick={() => void onlyPut()} disabled={saving || counting} title="새 버전은 만들지 않고, 고친 라벨을 원래 데이터셋의 작업 중에만 넣습니다">
              원래 데이터셋에 넣기만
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
