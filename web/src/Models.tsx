import { LineageGraph } from "./Lineage";
import { AliasChip, AliasEditor, Annotations, ListFilter, TagList, useDebounced } from "./Annotate";
import { type FormEvent, useEffect, useState } from "react";
import { EvalBoardPage, EvalView } from "./EvalView";
import { ModelCompare } from "./ModelCompare";
import { ModelOps, splitsOf } from "./ModelOps";
import { UploadModel } from "./ModelUpload";
import { ModelsBoard } from "./Boards";
import { AllProjects, useInProject, useProject } from "./ProjectPicker";
import { ClassTable } from "./Training";
import { api } from "./api";
import { announceTrash, bytesLabel, taskLabel } from "./catalogTypes";
import {
  METRIC_LABEL,
  type ModelDetail,
  type ModelInfo,
  type ModelOp,
  type ProjectTags,
  classScore,
  delta,
  keyMetrics,
  metric,
  valName,
} from "./trainTypes";
import { Icon, Modal, Stat, timeAgo, usePolling, openRow } from "./ui";

export function Models({ modelId, arg, isAdmin }: { modelId?: string; arg?: string; isAdmin: boolean }) {
  const { projects } = useProject();
  const routed = modelId === "project" ? (arg ?? "") : ""; // #/models/project/<id>: that project's models
  if (routed)
    return (
      <ModelList
        projects={projects}
        projectId={projects?.some((p) => p.id === routed) ? routed : ""}
      />
    );
  if (modelId === "eval" && arg) return <EvalView key={arg} opId={arg} />; // #/models/eval/<op>: one evaluation
  if (modelId === "compare") return <ModelCompare ids={(arg ?? "").split(",").filter(Boolean)} />; // any projects' models
  if (modelId === "evals" && arg) return <EvalBoardPage key={arg} releaseId={arg} />; // a version's evaluations side by side
  if (modelId) return <ModelView key={modelId} modelId={modelId} isAdmin={isAdmin} />;
  return <ModelsBoard />;
}


function ModelList({
  projects,
  projectId,
}: {
  projects: ReturnType<typeof useProject>["projects"];
  projectId: string;
}) {
  const [typed, setTyped] = useState("");
  const [tag, setTag] = useState("");
  const query = useDebounced(typed.trim());
  const filtered = query !== "" || tag !== "";
  const { data: models } = usePolling(
    () =>
      projectId
        ? api<ModelInfo[]>(`/projects/${projectId}/models?${new URLSearchParams({ q: query, tag }).toString()}`)
        : Promise.resolve([]),
    10000,
    [projectId, query, tag],
  );
  const { data: projectTags } = usePolling(
    () => (projectId ? api<ProjectTags>(`/projects/${projectId}/tags`) : Promise.resolve({ runs: [], models: [] })),
    30000,
    [projectId, models?.length],
  );
  const [picked, setPicked] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const metricKeys = keyMetrics(projects?.find((p) => p.id === projectId)?.tasks?.[0]);
  const primary = metricKeys[0];
  useEffect(() => {
    setPicked([]);
    setTag("");
    setTyped("");
  }, [projectId]);

  const toggle = (id: string) => setPicked(picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id].slice(-6));
  const families = new Set(models?.map((m) => m.name)).size;
  const best = [...(models ?? [])].sort((a, b) => (b.metrics[primary] ?? 0) - (a.metrics[primary] ?? 0))[0];
  const sota = models?.find((m) => m.aliases.includes("SOTA"));
  const project = projects?.find((p) => p.id === projectId);

  return (
    <>
      <nav className="page-crumbs">
        <AllProjects page="models">모델</AllProjects>
        <strong>{project?.name ?? "…"}</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>모델</h1>
          <p className="muted">
            학습이 끝나면 가중치가 여기에 버전으로 등록됩니다. 밖에서 학습한 가중치는 "모델 올리기"로 클래스 yaml과 함께 올립니다. 두
            버전을 체크하면 지표를 나란히 비교하고, "비교 화면"에서 다른 프로젝트의 모델까지 더해 6개까지 비교합니다.
          </p>
        </div>
        <div className="head-actions">
          <button className="btn" onClick={() => setUploading(true)} disabled={!projectId}>
            <Icon name="upload" size={14} /> 모델 올리기
          </button>
        </div>
      </div>
      {uploading && <UploadModel projects={projects} projectId={projectId} onClose={() => setUploading(false)} />}

      <div className="stats three metrics">
        <Stat icon="box" label="모델 버전" value={models?.length ?? 0} sub={`모델 ${families}종`} />
        <Stat
          icon="chart"
          label={`최고 ${METRIC_LABEL[primary]}`}
          value={best ? metric(best.metrics[primary]) : "–"}
          sub={best ? `학습할 때 val · ${best.name} v${best.version}` : "등록된 모델 없음"}
        />
        <Stat
          icon="check"
          label="SOTA"
          value={sota ? `v${sota.version}` : "–"}
          sub={`지금 가장 좋은 모델 · ${sota ? sota.name : "아직 지정하지 않음"}`}
        />
      </div>

      {picked.length >= 1 && (
        <div className="compare-bar">
          <span className="muted small">{picked.length}개 골랐습니다</span>
          <a className="btn" href={`#/models/compare/${picked.join(",")}`}>
            비교 화면에서 보기 (다른 프로젝트 모델도 더함)
          </a>
          <button className="link small" onClick={() => setPicked([])}>
            고르기 취소
          </button>
        </div>
      )}
      {picked.length === 2 && <CompareModels ids={picked} onClose={() => setPicked([])} />}

      {(filtered || (models?.length ?? 0) > 5 || (projectTags?.models.length ?? 0) > 0) && (
        <ListFilter
          query={typed}
          onQuery={setTyped}
          tags={projectTags?.models ?? []}
          tag={tag}
          onTag={setTag}
          placeholder="이름 · 설명 · 태그로 찾기"
        />
      )}

      <div className="card flush table-wrap">
        <table className="runs">
          <thead>
            <tr>
              <th aria-label="비교" />
              <th>모델</th>
              {metricKeys.map((k) => (
                <th key={k} className="right" title="학습할 때 그 버전의 val로 잰 값입니다. 평가 화면의 값과 다를 수 있습니다">
                  {METRIC_LABEL[k]}
                </th>
              ))}
              <th className="right">크기</th>
              <th>학습 데이터</th>
              <th className="right">등록</th>
            </tr>
          </thead>
          <tbody>
            {models?.length === 0 && (
              <tr>
                <td colSpan={9} className="empty">
                  {filtered ? (
                    "찾는 모델이 없습니다."
                  ) : (
                    <>
                      아직 등록된 모델이 없습니다. <a href="#/training">학습</a>을 실행하면 끝날 때 자동으로 등록되고, 밖에서 학습한
                      가중치는 "모델 올리기"로 올립니다.
                    </>
                  )}
                </td>
              </tr>
            )}
            {models?.map((m) => (
              <tr key={m.id} {...openRow(() => (window.location.hash = `#/models/${m.id}`))}>
                <td onClick={(e) => e.stopPropagation()} className="pick">
                  <label title="비교할 두 버전 고르기">
                    <input
                      type="checkbox"
                      checked={picked.includes(m.id)}
                      onChange={() => toggle(m.id)}
                      aria-label={`${m.name} v${m.version} 비교에 넣기`}
                    />
                  </label>
                </td>
                <td>
                  <strong>
                    {m.name} <span className="version">v{m.version}</span>
                  </strong>{" "}
                  {m.aliases.map((a) => (
                    <AliasChip key={a} alias={a} />
                  ))}{" "}
                  <TagList tags={m.tags} />
                  <div className="muted small">
                    {m.arch} · {m.class_count}개 클래스 · {m.input || `${m.imgsz}px`}
                  </div>
                  {m.note && <div className="note-line">{m.note}</div>}
                </td>
                {metricKeys.map((k) => (
                  <td key={k} className="num right">
                    {metric(m.metrics[k])}
                  </td>
                ))}
                <td className="num right">{bytesLabel(m.bytes)}</td>
                <td>
                  {m.release ? (
                    `${m.release.dataset} ${m.release.version}`
                  ) : m.source === "upload" ? (
                    <span className="tag" title="밖에서 학습해 올린 가중치">
                      올린 모델
                    </span>
                  ) : (
                    <span className="muted">–</span>
                  )}
                </td>
                <td className="muted right">{timeAgo(m.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function CompareModels({ ids, onClose }: { ids: string[]; onClose: () => void }) {
  const [pair, setPair] = useState<ModelDetail[] | null>(null);
  const key = ids.join(",");
  useEffect(() => {
    let alive = true;
    setPair(null);
    void Promise.all(ids.map((id) => api<ModelDetail>(`/models/${id}`))).then((data) => {
      // Older first, so the difference reads as "what the newer one gained".
      if (alive) setPair(data.sort((a, b) => a.created_at.localeCompare(b.created_at)));
    });
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (!pair) return <div className="card muted">비교할 모델을 불러오는 중…</div>;
  const [a, b] = pair;
  const metricKeys = keyMetrics(b.task);
  const label = (m: ModelDetail) => `${m.name} v${m.version}`;
  const byName = new Map(a.class_metrics.map((c) => [c.name, c]));
  const classRows = b.class_metrics
    .filter((c) => byName.has(c.name))
    .map((c) => ({ name: c.name, a: classScore(byName.get(c.name)!), b: classScore(c) }))
    .sort((x, y) => Math.abs(y.b - y.a) - Math.abs(x.b - x.a));
  const sameData = a.release?.id === b.release?.id;

  return (
    <section className="card compare-models">
      <div className="card-head">
        <h3>
          {label(a)} → {label(b)}
        </h3>
        <button className="ghost-btn" onClick={onClose}>
          닫기
        </button>
      </div>
      {!sameData && (
        <div className="notice">
          두 모델은 서로 다른 버전으로 학습·검증했습니다. 검증 데이터가 다르면 지표를 그대로 비교할 수 없습니다.
        </div>
      )}
      <table>
        <thead>
          <tr>
            <th>
              지표 <span className="muted small">학습할 때 val</span>
            </th>
            <th className="right">{label(a)}</th>
            <th className="right">{label(b)}</th>
            <th className="right">차이</th>
          </tr>
        </thead>
        <tbody>
          {metricKeys.map((k) => (
            <tr key={k}>
              <td>{METRIC_LABEL[k]}</td>
              <td className="num right">{metric(a.metrics[k])}</td>
              <td className="num right">{metric(b.metrics[k])}</td>
              <td className={`num right ${sign(b.metrics[k], a.metrics[k])}`}>{delta(b.metrics[k], a.metrics[k])}</td>
            </tr>
          ))}
          <tr>
            <td>학습 데이터</td>
            <td className="right">{a.release ? `${a.release.dataset} ${a.release.version}` : "–"}</td>
            <td className="right">{b.release ? `${b.release.dataset} ${b.release.version}` : "–"}</td>
            <td className="right muted">{sameData ? "같음" : "다름"}</td>
          </tr>
          <tr>
            <td>구조 · epoch · 이미지 크기</td>
            <td className="right">
              {a.arch} · {String(a.config.epochs ?? "–")} · {a.input || a.imgsz || "–"}
            </td>
            <td className="right">
              {b.arch} · {String(b.config.epochs ?? "–")} · {b.input || b.imgsz || "–"}
            </td>
            <td />
          </tr>
        </tbody>
      </table>
      <SharedEvaluations a={a} b={b} metricKeys={metricKeys} />
      {classRows.length > 0 && (
        <details className="fold inner">
          <summary>
            클래스별 {b.task === "classify" ? "F1" : "mAP50-95"} 차이 <span className="muted">(차이가 큰 순)</span>
          </summary>
          <div className="table-wrap class-table">
            <table>
              <thead>
                <tr>
                  <th>클래스</th>
                  <th className="right">{label(a)}</th>
                  <th className="right">{label(b)}</th>
                  <th className="right">차이</th>
                </tr>
              </thead>
              <tbody>
                {classRows.map((c) => (
                  <tr key={c.name}>
                    <td>{c.name}</td>
                    <td className="num right">{metric(c.a)}</td>
                    <td className="num right">{metric(c.b)}</td>
                    <td className={`num right ${sign(c.b, c.a)}`}>{delta(c.b, c.a)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </section>
  );
}

/** Evaluations both models have on the same release and split: the fair comparison. */
function SharedEvaluations({ a, b, metricKeys }: { a: ModelDetail; b: ModelDetail; metricKeys: string[] }) {
  const [rows, setRows] = useState<{ key: string; title: string; a: Record<string, number>; b: Record<string, number> }[] | null>(null);
  useEffect(() => {
    let alive = true;
    const latest = (ops: ModelOp[]) => {
      const found = new Map<string, { title: string; metrics: Record<string, number> }>();
      for (const op of ops) {
        if (op.kind !== "eval" || op.status !== "succeeded" || !op.release) continue;
        const splits = splitsOf(op);
        for (const split of splits) {
          const key = `${op.release.id}:${split}`;
          const metrics = splits.length > 1 ? op.result.splits?.[split] : op.result.metrics;
          // newest first
          if (metrics && !found.has(key)) found.set(key, { title: `${op.release.dataset} ${op.release.version} · ${split}`, metrics });
        }
      }
      return found;
    };
    void Promise.all([a, b].map((m) => api<ModelOp[]>(`/models/${m.id}/ops`))).then(([first, second]) => {
      if (!alive) return;
      const ours = latest(first);
      const theirs = latest(second);
      setRows(
        [...ours.keys()]
          .filter((key) => theirs.has(key))
          .map((key) => {
            const { title, metrics } = ours.get(key)!;
            return { key, title, a: metrics, b: theirs.get(key)!.metrics };
          }),
      );
    });
    return () => {
      alive = false;
    };
  }, [a, b]);

  if (rows == null) return null;
  if (rows.length === 0) {
    return (
      <p className="muted small">
        두 모델을 같은 버전으로 평가한 기록이 없습니다. 각 모델 화면의 "평가"에서 같은 버전과 같은 부분으로 평가하면 여기에 나란히
        나옵니다.
      </p>
    );
  }
  return (
    <>
      <div className="eyebrow op-head">같은 데이터로 평가한 결과</div>
      <table>
        <thead>
          <tr>
            <th>버전 · 부분 / 지표</th>
            <th className="right">
              {a.name} v{a.version}
            </th>
            <th className="right">
              {b.name} v{b.version}
            </th>
            <th className="right">차이</th>
          </tr>
        </thead>
        <tbody>
          {rows.flatMap((row) =>
            metricKeys.map((k, i) => (
              <tr key={`${row.key}.${k}`}>
                <td>
                  {i === 0 && <strong>{row.title}</strong>} <span className="muted">{METRIC_LABEL[k] ?? k}</span>
                </td>
                <td className="num right">{metric(row.a[k])}</td>
                <td className="num right">{metric(row.b[k])}</td>
                <td className={`num right ${sign(row.b[k], row.a[k])}`}>
                  {delta(row.b[k], row.a[k])}
                </td>
              </tr>
            )),
          )}
        </tbody>
      </table>
    </>
  );
}

function sign(now: number | undefined, before: number | undefined): string {
  if (now == null || before == null || Math.abs(now - before) < 0.0005) return "";
  return now > before ? "up" : "down";
}

function ModelView({ modelId, isAdmin }: { modelId: string; isAdmin: boolean }) {
  const { data: model, error, refresh } = usePolling(() => api<ModelDetail>(`/models/${modelId}`), 30000, [modelId]);
  const [failure, setFailure] = useState<string | null>(null);
  const [renaming, setRenaming] = useState(false);
  const projectOf = model?.project_id ?? "";
  useInProject(projectOf);
  const { data: projectTags } = usePolling(
    () => (projectOf ? api<ProjectTags>(`/projects/${projectOf}/tags`) : Promise.resolve({ runs: [], models: [] })),
    60000,
    [projectOf],
  );
  const { data: suggested } = usePolling(() => api<string[]>("/model-aliases"), 600000);

  if (error && !model) return <div className="error">{error}</div>;
  if (!model) return <div className="muted">불러오는 중…</div>;

  const change = async (work: () => Promise<unknown>) => {
    try {
      setFailure(null);
      await work();
      await refresh();
    } catch (e) {
      setFailure(e instanceof Error ? e.message : String(e));
    }
  };
  const remove = async () => {
    if (!window.confirm(`${model.name} v${model.version} 모델을 휴지통으로 옮길까요? 휴지통에서 되살릴 수 있습니다. 별칭은 떼어집니다.`))
      return;
    await api(`/models/${model.id}`, { method: "DELETE" });
    announceTrash();
    window.location.hash = `#/models/project/${model.project_id}`;
  };
  const classRows = [...model.class_metrics].sort((a, b) => classScore(b) - classScore(a));
  const info = model.info as { ultralytics?: string; rfdetr?: string; torch?: string };
  const metricKeys = keyMetrics(model.task);

  return (
    <>
      <a className="link back" href={`#/models/project/${model.project_id}`}>
        ← 모델 목록
      </a>
      <div className="page-head">
        <div>
          <h1 className="with-badge">
            {model.name} <span className="version">v{model.version}</span>
            <button className="icon-btn title-edit" onClick={() => setRenaming(true)} title="모델 이름 · 버전 바꾸기" aria-label="이름 바꾸기">
              <Icon name="edit" size={15} />
            </button>
          </h1>
          <p className="muted">
            {model.source === "upload" && (
              <span className="tag" title="밖에서 학습해 클래스 yaml과 함께 올린 가중치">
                올린 모델
              </span>
            )}{" "}
            {model.arch} · {taskLabel(model.task)} · 클래스 {model.class_count}개 · 입력 {model.input || `${model.imgsz}px`} · {timeAgo(model.created_at)}{" "}
            {model.source === "upload" ? "올림" : "등록"}
          </p>
        </div>
        <div className="head-actions">
          <a className="btn" href={`#/models/compare/${model.id}`} title="다른 프로젝트 · 다른 모델과 나란히">
            다른 모델과 비교
          </a>
          <a className="btn" href={model.download_url} download>
            가중치 받기 ({bytesLabel(model.bytes)})
          </a>
          {isAdmin && (
            <button className="danger" onClick={remove}>
              휴지통으로
            </button>
          )}
        </div>
      </div>
      {renaming && (
        <RenameModel
          model={model}
          onClose={() => setRenaming(false)}
          onDone={() => {
            setRenaming(false);
            void refresh();
          }}
        />
      )}
      <div className="model-marks">
        <AliasEditor
          aliases={model.aliases}
          suggestions={suggested ?? []}
          onAdd={(alias) => change(() => api(`/models/${model.id}/alias`, { body: { alias } }))}
          onRemove={(alias) =>
            change(() => api(`/models/${model.id}/alias/${encodeURIComponent(alias)}`, { method: "DELETE" }))
          }
        />
      </div>
      <Annotations
        note={model.note}
        tags={model.tags}
        noteLabel="설명"
        known={(projectTags?.models ?? []).map((t) => t.name)}
        onSave={(fields) => change(() => api(`/models/${model.id}`, { method: "PATCH", body: fields }))}
      />
      {failure && <div className="error">{failure}</div>}

      {model.source === "upload" && Object.keys(model.metrics).length === 0 ? (
        <div className="notice">
          올린 모델은 여기서 잰 지표가 없습니다. 아래 "평가"로 이 프로젝트의 데이터셋 버전에서 재면, 평가 결과와 비교 화면에 나옵니다.
        </div>
      ) : (
        <div className="stats metrics">
          {metricKeys.map((k) => (
            <Stat key={k} icon="chart" label={METRIC_LABEL[k]} value={metric(model.metrics[k])} sub={`${valName(model.export?.val_source)} · 학습할 때`} />
          ))}
        </div>
      )}

      <ModelOps model={model} />

      <section className="card">
        <h3>계보</h3>
        <LineageGraph path={`/models/${model.id}/lineage`} />
        <dl className="kv compact">
          {model.upload && (
            <>
              <dt>올린 파일</dt>
              <dd className="small">
                {model.upload.file_name} · 클래스 {model.upload.yaml || "yaml"}
                {model.upload.ultralytics ? ` · ultralytics ${model.upload.ultralytics}로 저장된 가중치` : ""}
              </dd>
              <dt>돌리는 코드</dt>
              <dd className="small">
                {model.template.title} {model.template.version}
                {model.upload.kind_chosen === "auto" ? " (자동으로 고름)" : ""}
              </dd>
              {(model.upload.renamed ?? 0) > 0 && (
                <>
                  <dt>클래스 이름</dt>
                  <dd className="small">
                    가중치에 적힌 이름 {model.upload.renamed}개를 yaml의 이름으로 씁니다 (예:{" "}
                    {model.upload.weights_classes
                      ?.map((w, i) => [w, model.classes[i]] as const)
                      .filter(([w, c]) => w !== c)
                      .slice(0, 3)
                      .map(([w, c]) => `${w} → ${c}`)
                      .join(", ")}
                    )
                  </dd>
                </>
              )}
            </>
          )}
          <dt>sha256</dt>
          <dd className="mono small">{model.sha256}</dd>
          {(info.ultralytics || info.rfdetr) && (
            <>
              <dt>환경</dt>
              <dd className="mono small">
                {info.ultralytics ? `ultralytics ${info.ultralytics}` : `rfdetr ${info.rfdetr}`} · torch {info.torch}
              </dd>
            </>
          )}
        </dl>
      </section>

      {classRows.length > 0 && (
        <details className="card fold" open={classRows.length <= 12}>
          <summary>
            클래스별 지표{" "}
            <span className="muted">
              ({classRows.length}) · {valName(model.export?.val_source)} · 학습할 때
            </span>
          </summary>
          <ClassTable rows={classRows} />
        </details>
      )}
    </>
  );
}

/**
 * Rename the model (every version of it goes by the new name) or give this version another number. Lineage, runs,
 * evaluations and 검수 show the new name; the records that kept a copy of it follow.
 */
function RenameModel({ model, onClose, onDone }: { model: ModelDetail; onClose: () => void; onDone: () => void }) {
  const [name, setName] = useState(model.name);
  const [version, setVersion] = useState(String(model.version));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const number = Number(version);
  const valid = name.trim() !== "" && Number.isInteger(number) && number >= 1;
  const changed = name.trim() !== model.name || number !== model.version;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body: { name?: string; version?: number } = {};
      if (name.trim() !== model.name) body.name = name.trim();
      if (number !== model.version) body.version = number;
      await api(`/models/${model.id}`, { method: "PATCH", body });
      onDone();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <Modal title="모델 이름 바꾸기" onClose={onClose}>
      <form onSubmit={submit}>
        <label>
          모델 이름
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={128} required autoFocus />
          <span className="muted small">이 이름의 모든 버전(v1, v2 …)이 함께 바뀝니다. 띄어쓰기와 기호는 -로 바뀝니다(학습이 붙이는 이름과 같은 규칙). 다시 실행하거나 이어 학습해도 새 이름으로 등록됩니다.</span>
        </label>
        <label>
          이 버전의 번호
          <input type="number" min={1} step={1} value={version} onChange={(e) => setVersion(e.target.value)} required />
        </label>
        <p className="muted small">
          계보 · 학습 · 평가 · 검수 화면은 새 이름으로 보입니다. 같은 프로젝트에 같은 이름의 모델(같은 모델에 같은 번호)이 있으면 바꿀 수
          없습니다(휴지통 포함). 별칭(SOTA 등)은 그대로 따라갑니다.
        </p>
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button className="primary" disabled={busy || !changed || !valid}>
            바꾸기
          </button>
        </div>
      </form>
    </Modal>
  );
}
