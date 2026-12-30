import { useEffect, useState } from "react";
import { type BoardProject, useBoardFilter } from "./Boards";
import { AutolabelNew } from "./AutolabelNew";
import { type AutolabelResult, type AutolabelRun, GOING, Outcome, RunPage, RunsTable, StatusBadge, modelName, targetName } from "./AutolabelRuns";
import { TaskTags, rememberProject } from "./DataBoard";
import { InstallHere, PrepareServer } from "./EngineSetup";
import { type Order, OrderReset, SortHandle, SortItem, Sortable, useOrder } from "./Order";
import { ProjectPicker, useProject } from "./ProjectPicker";
import { api } from "./api";
import type { AutolabelStatus } from "./catalogTypes";
import { type EngineModel, count as n, useEngines } from "./engine";
import { Badge, Icon, Stat, duration, timeAgo, usePolling } from "./ui";
import "./autolabel.css";

// ---- what the Hub sends ------------------------------------------------------------------

interface ProjectCard {
  project: BoardProject;
  runs: number;
  going: number;
  succeeded: number;
  failed: number;
  images: number;
  labels: number;
  accepted: number;
  recent: AutolabelRun[];
  last_at: string | null;
  sets: { id: string; name: string; dataset: string; todo: number; autolabeled: boolean }[];
  sets_waiting: number;
  todo: number;
  models: number; // the project's models that can label
}

type Totals = Record<"runs" | "going" | "succeeded" | "failed" | "images" | "labels" | "accepted" | "sets_waiting" | "todo", number>;

interface BoardInfo {
  models: { total: number; newest: { id: string; name: string; version: number; project: string }[] };
  going: AutolabelRun[];
  projects: ProjectCard[];
  totals: Totals;
}

export interface TargetSet {
  id: string;
  name: string;
  dataset: { id: string; name: string } | null;
  review: boolean;
  todo: number;
  items: number;
  autolabel: AutolabelStatus | null;
}

export interface TargetDataset {
  id: string;
  name: string;
  task: string;
  release: { id: string; version: string; draft: boolean };
  counts: Record<string, Record<string, number>>; // split → label state → images
}

export interface Targets {
  sets: TargetSet[];
  datasets: TargetDataset[];
}

// ---- the screen --------------------------------------------------------------------------

/** 오토라벨: projects at a glance, then a project's runs and sets, then one run; and starting one. */
export function Autolabel({ sub, arg, isAdmin }: { sub?: string; arg?: string; user: string; isAdmin: boolean }) {
  // a labeler's tab of before: its models are part of the screen now (its own page: 설정 → 모듈)
  const old = sub === "module";
  useEffect(() => {
    if (old) window.location.replace("#/autolabel");
  }, [old]);
  if (sub === "new") return <AutolabelNew key={window.location.hash} isAdmin={isAdmin} />;
  if (sub === "project" && arg) return <ProjectRuns key={arg} projectId={arg} />;
  if (sub === "run" && arg) return <RunPage key={arg} opId={arg} />;
  return <AutolabelBoard isAdmin={isAdmin} />;
}

const NAMED = 5; // models named on a card

/** Names of models, the first few, and how many more. */
function Names({ names, total = names.length }: { names: { key: string; name: string; note?: string }[]; total?: number }) {
  return (
    <div className="al-names">
      {names.slice(0, NAMED).map((m) => (
        <span key={m.key} className="tag" title={m.note}>
          {m.name}
        </span>
      ))}
      {total > NAMED && <span className="muted small">외 {total - NAMED}개</span>}
    </div>
  );
}

/** The two ways: models with fixed classes (Closed-Voca: those registered here, and an installed labeler's), and models
 * told in words what to find (Open-Voca: an installed labeler's). */
function Ways({ models, isAdmin }: { models: BoardInfo["models"] | null; isAdmin: boolean }) {
  const [soon, setSoon] = useState(false); // a server is being asked: look more often
  const { engines, refresh } = useEngines(soon ? 3000 : 30000);
  useEffect(() => setSoon(!!engines?.some((e) => e.asking.length > 0)), [engines]);
  const of = (kind: EngineModel["kind"]) => (engines ?? []).flatMap((e) => e.models.filter((m) => m.kind === kind).map((m) => ({ key: `${e.name}/${m.id}`, name: m.name, note: m.about })));
  const [fixed, text] = [of("fixed"), of("text")];
  const closed = [...(models?.newest ?? []).map((m) => ({ key: m.id, name: `${m.name} v${m.version}`, note: "이 Hub에 등록한 모델" })), ...fixed];
  const unknown = (engines ?? []).filter((e) => e.models.length === 0);
  return (
    <div className="al-ways">
      <div className="card al-way">
        <div className="al-way-head">
          <Icon name="box" />
          <strong>Closed-Voca</strong>
          <span className="muted small">클래스가 정해진 모델로 찾음</span>
        </div>
        <p className="muted small">학습해 등록한 모델처럼 정해진 클래스만 찾습니다. 빠르고, 배운 것은 잘 찾습니다.</p>
        {models && closed.length === 0 ? (
          <p className="small">
            아직 등록한 모델이 없습니다. <a href="#/training">학습</a>하거나 <a href="#/models">모델</a> 화면에서 가중치를 올리세요.
          </p>
        ) : (
          <Names names={closed} total={(models?.total ?? 0) + fixed.length} />
        )}
        {closed.length > 0 && (
          <div className="al-way-foot">
            <a className="btn primary small" href="#/autolabel/new/fixed">
              <Icon name="plus" size={13} /> 새 오토라벨
            </a>
          </div>
        )}
      </div>
      <div className="card al-way">
        <div className="al-way-head">
          <Icon name="wand" />
          <strong>Open-Voca</strong>
          <span className="muted small">찾을 것을 글로 적으면 찾음</span>
        </div>
        <p className="muted small">학습하지 않은 것도 이름을 적으면 찾습니다. 여러 모델을 함께 돌리면 서로 확인해 줍니다.</p>
        {engines && engines.length === 0 && <InstallHere isAdmin={isAdmin} onInstalled={() => void refresh()} />}
        {unknown.map((e) => (
          <PrepareServer key={e.name} engine={e} onReady={() => void refresh()} />
        ))}
        {engines && engines.length > 0 && unknown.length === 0 && text.length === 0 && (
          <p className="small">설치한 {engines.map((e) => e.title).join(", ")}에 글로 찾는 모델이 없습니다.</p>
        )}
        {text.length > 0 && (
          <>
            <Names names={text} />
            <div className="al-way-foot">
              <a className="btn primary small" href="#/autolabel/new/text">
                <Icon name="plus" size={13} /> 새 오토라벨
              </a>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

const cardProject = (c: ProjectCard) => c.project;
const cardId = (c: ProjectCard) => c.project.id;

function AutolabelBoard({ isAdmin }: { isAdmin: boolean }) {
  const [going, setGoing] = useState(false);
  const { data: board, error } = usePolling(() => api<BoardInfo>("/autolabel/board"), going ? 4000 : 15000);
  useEffect(() => setGoing((board?.going.length ?? 0) > 0), [board]);
  const order = useOrder("autolabel.projects", board?.projects, cardId);
  const { shown, tools, layout } = useBoardFilter(board ? order.ordered : null, cardProject, "autolabel");
  if (error && !board) return <div className="error">{error}</div>;
  const t = board?.totals;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>오토라벨</h1>
          <p className="muted">
            모델이 라벨을 먼저 그리고 사람은 고치기만 합니다. 데이터셋이나 라벨링 묶음에 돌리고, 돌린 기록과 결과를 프로젝트별로 봅니다. 프로젝트
            카드는 끌어서 순서를 바꿀 수 있습니다.
          </p>
        </div>
        <div className="head-actions">
          <OrderReset order={order as Order<unknown>} />
          <a className="btn primary" href="#/autolabel/new">
            <Icon name="plus" />새 오토라벨
          </a>
        </div>
      </div>
      <div className="stats five">
        <Stat icon="bot" label="오토라벨" value={t?.runs ?? "–"} sub={t?.going ? `도는 중 ${t.going}` : "도는 것 없음"} />
        <Stat icon="images" label="예측한 이미지" value={n(t?.images)} sub={`라벨 ${n(t?.labels)}개`} />
        <Stat icon="check" label="자동 승인" value={n(t?.accepted)} sub="확신도가 높아 바로 저장한 이미지" />
        <Stat icon="edit" label="라벨링 기다림" value={n(t?.todo)} sub={`묶음 ${t?.sets_waiting ?? 0}개의 라벨 안 한 이미지`} />
        <Stat icon="x" label="실패" value={t?.failed ?? "–"} sub="기록에서 로그를 봅니다" />
      </div>

      <section className="board-section">
        <h2>방식</h2>
        <Ways models={board?.models ?? null} isAdmin={isAdmin} />
      </section>

      {board && board.going.length > 0 && (
        <section className="board-section">
          <h2>
            지금 도는 오토라벨 <span className="muted">{board.going.length}</span>
          </h2>
          <div className="going-list">
            {board.going.map((r) => (
              <a key={r.id} className="card going-run" href={`#/autolabel/run/${r.id}`}>
                <div className="going-title">
                  <StatusBadge status={r.status} />
                  <strong>{modelName(r)}</strong>
                  <span className="muted small">
                    → {targetName(r)} · {r.project?.name}
                    {r.set && r.dataset ? ` · ${r.dataset.name}` : ""}
                  </span>
                </div>
                <div className="going-meta small">
                  <Outcome run={r} />
                  <span className="muted">
                    {r.node_name ?? "서버 ?"} · {r.gpus ? "GPU" : "CPU"}
                    {r.duration_s != null ? ` · ${duration(r.duration_s)} 지남` : ""}
                  </span>
                </div>
              </a>
            ))}
          </div>
        </section>
      )}

      <section className="board-section">
        <h2>프로젝트</h2>
        {tools}
        {!board && <p className="muted">불러오는 중…</p>}
        {board && board.projects.length === 0 && (
          <div className="card empty">
            오토라벨할 데이터셋이 있는 프로젝트가 없습니다. 먼저 <a href="#/datasets">데이터셋</a>을 가져오세요.
          </div>
        )}
        <Sortable ids={shown.map(cardId)} onMove={order.move}>
          <div className={`card-grid board-grid${layout}`}>
            {shown.map((c) => (
              <SortItem key={c.project.id} id={c.project.id}>
                <ProjectBoardCard card={c} />
              </SortItem>
            ))}
          </div>
        </Sortable>
      </section>
    </>
  );
}

function ProjectBoardCard({ card: c }: { card: ProjectCard }) {
  return (
    <div className={`data-card${c.runs === 0 && c.models === 0 ? " board-quiet" : ""}`}>
      <a className="data-card-link" href={`#/autolabel/project/${c.project.id}`} onClick={() => rememberProject(c.project.id)}>
        <div className="data-card-body">
          <div className="data-card-title">
            <span className="with-grip">
              <SortHandle />
              <strong>{c.project.name}</strong>
            </span>
            {c.going > 0 && <Badge kind="running">도는 중 {c.going}</Badge>}
          </div>
          {c.project.tasks.length > 0 && (
            <div className="task-tags">
              <TaskTags tasks={c.project.tasks} />
            </div>
          )}
          {c.runs === 0 ? (
            <p className="muted small">아직 오토라벨을 돌리지 않았습니다.</p>
          ) : (
            <>
              <div className="small">
                오토라벨 {c.runs} · 성공 {c.succeeded}
                {c.failed > 0 && <span className="bad-text"> · 실패 {c.failed}</span>}
              </div>
              <div className="card-sums">
                <span>
                  <strong className="num">{n(c.images)}</strong> 예측한 이미지
                </span>
                <span>
                  <strong className="num">{n(c.labels)}</strong> 라벨
                </span>
                <span>
                  <strong className="num">{n(c.accepted)}</strong> 자동 승인
                </span>
              </div>
            </>
          )}
          <div className="small muted">{c.models ? `등록한 모델 ${c.models}개로 할 수 있음` : "등록한 모델 없음"}</div>
        </div>
      </a>
      {(c.recent.length > 0 || c.sets.length > 0) && (
        <div className="board-lines">
          {c.recent.map((r) => (
            <a key={r.id} href={`#/autolabel/run/${r.id}`} className="board-line">
              <StatusBadge status={r.status} />
              <span className="ellipsis">
                {modelName(r)} <span className="muted">→ {targetName(r)}</span>
              </span>
              <span className="num muted" title="예측한 이미지 · 라벨">
                {r.result ? `${n(r.result.images)} · ${n(r.result.labels)}` : ""}
              </span>
            </a>
          ))}
          {c.sets.length > 0 && <div className="eyebrow al-lines-head">라벨링 기다리는 묶음</div>}
          {c.sets.map((s) => (
            <a key={s.id} href={`#/labeling/${s.id}`} className="board-line">
              <Icon name="edit" size={12} />
              <span className="ellipsis">
                {s.name} <span className="muted">{s.dataset}</span>
              </span>
              <span className="num" title="라벨 안 한 이미지">
                {n(s.todo)}장{s.autolabeled ? "" : " · 오토라벨 전"}
              </span>
            </a>
          ))}
          {c.sets_waiting > c.sets.length && <div className="muted small board-foot">묶음 {c.sets_waiting - c.sets.length}개 더</div>}
          {c.last_at && <div className="muted small board-foot">마지막 오토라벨 {timeAgo(c.last_at)}</div>}
        </div>
      )}
    </div>
  );
}

// ---- a project's runs and sets -----------------------------------------------------------

function ProjectRuns({ projectId }: { projectId: string }) {
  const { projects, choose } = useProject();
  useEffect(() => rememberProject(projectId), [projectId]);
  const [going, setGoing] = useState(false);
  const { data: runs, error } = usePolling(
    () => api<AutolabelRun[]>(`/autolabel/runs?engines=true&project_id=${projectId}`),
    going ? 4000 : 15000,
    [projectId],
  );
  useEffect(() => setGoing(!!runs?.some((r) => GOING.includes(r.status))), [runs]);
  const { data: targets } = usePolling(
    () => api<Targets>(`/autolabel/targets?project_id=${projectId}`),
    30000,
    [projectId, runs?.length, going],
  );
  const project = projects?.find((p) => p.id === projectId);
  const done = (runs ?? []).filter((r) => r.status === "succeeded" && r.result);
  const sum = (key: keyof AutolabelResult) => done.reduce((total, r) => total + (r.result?.[key] ?? 0), 0);
  const waiting = targets?.sets ?? [];
  const going_ = (runs ?? []).filter((r) => GOING.includes(r.status)).length;
  return (
    <>
      <nav className="page-crumbs">
        <a href="#/autolabel">오토라벨</a>
        {project?.folder && <span>{project.folder}</span>}
        <strong>{project?.name ?? "…"}</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>오토라벨</h1>
          <p className="muted">
            이 프로젝트에서 돌린 오토라벨입니다. 기록을 누르면 결과 · 설정 · 로그를 봅니다.
          </p>
        </div>
        <div className="head-actions">
          <ProjectPicker
            projects={projects}
            projectId={projectId}
            onChange={(id) => {
              choose(id);
              window.location.hash = `#/autolabel/project/${id}`;
            }}
          />
          <a className="btn primary" href="#/autolabel/new">
            <Icon name="plus" />새 오토라벨
          </a>
        </div>
      </div>
      <div className="stats five">
        <Stat icon="bot" label="오토라벨" value={runs?.length ?? "–"} sub={going_ ? `도는 중 ${going_}` : "도는 것 없음"} />
        <Stat icon="images" label="예측한 이미지" value={n(sum("images"))} sub={`라벨 ${n(sum("labels"))}개`} />
        <Stat icon="check" label="자동 승인" value={n(sum("accepted"))} sub="바로 저장한 이미지" />
        <Stat icon="alert" label="예측 없음" value={n(sum("empty"))} sub="모델이 아무것도 찾지 못한 이미지" />
        <Stat icon="edit" label="라벨링 기다림" value={n(waiting.reduce((t, s) => t + s.todo, 0))} sub={`묶음 ${waiting.length}개`} />
      </div>
      {error && !runs && <div className="error">{error}</div>}

      <section className="board-section">
        <h2>
          기록 <span className="muted">{runs?.length ?? ""}</span>
        </h2>
        <RunsTable runs={runs ?? null} />
      </section>

      {waiting.length > 0 && (
      <section className="board-section">
        <h2>
          라벨링 묶음 <span className="muted small">라벨 안 한 이미지가 있는 묶음입니다. 모델이 그린 뒤 라벨링에서 열면 거기서 시작합니다</span>
        </h2>
          <div className="card flush table-wrap">
            <table className="al-table">
              <thead>
                <tr>
                  <th>묶음</th>
                  <th>데이터셋</th>
                  <th className="right">라벨 안 한 이미지</th>
                  <th>마지막 오토라벨</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {waiting.map((s) => (
                  <tr key={s.id}>
                    <td>
                      <a href={`#/labeling/${s.id}`}>
                        <strong>{s.name}</strong>
                      </a>
                      <span className="muted small"> · {s.review ? "검수함" : "검수 없음"}</span>
                    </td>
                    <td>{s.dataset?.name ?? "–"}</td>
                    <td className="right num">
                      {n(s.todo)} <span className="muted small">/ {n(s.items)}</span>
                    </td>
                    <td>
                      {s.autolabel ? (
                        <span className="al-last">
                          <StatusBadge status={s.autolabel.status} />
                          <span className="small">{s.autolabel.model ? `${s.autolabel.model.name} v${s.autolabel.model.version}` : "모델"}</span>
                          <span className="muted small">{timeAgo(s.autolabel.started_at)}</span>
                        </span>
                      ) : (
                        <span className="muted small">아직 없음</span>
                      )}
                    </td>
                    <td className="right">
                      {!GOING.includes(s.autolabel?.status ?? "") && (
                        <a className="btn small" href={`#/autolabel/new/set/${s.id}`}>
                          <Icon name="bot" size={12} /> 오토라벨
                        </a>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
      </section>
      )}

    </>
  );
}
