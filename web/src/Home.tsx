import { useState } from "react";
import { ImportDialog, NewProject } from "./Datasets";
import { AddNode } from "./Nodes";
import { NewRun } from "./Training";
import { useChosenProject } from "./ProjectPicker";
import { projectHref } from "./projectRoute";
import { LayoutSwitch, layoutClass, useCardLayout } from "./CardLayout";
import { type ApiTokenInfo, type JobPage, type NodeInfo, type User, api } from "./api";
import { bytesLabel } from "./catalogTypes";
import { METRIC_NAME, ProjectCard, type ProjectCardInfo } from "./DataBoard";
import { Badge, Icon, STATUS_LABEL, Stat, VIA_LABEL, duration, gb, timeAgo, usePolling, openRow } from "./ui";

/** A line of 최근 활동: a sentence for what was done, what to, and how often in a row. */
interface Activity {
  id: number;
  ts: string;
  username: string | null;
  via: string;
  text: string;
  object: string;
  others: number;
  count: number;
}

interface HomeInfo {
  totals: Record<"projects" | "folders" | "datasets" | "releases" | "items" | "boxes" | "runs" | "models", number>;
  projects: ProjectCardInfo[];
  start: StartInfo;
  runs: {
    id: string;
    name: string;
    project: { id: string; name: string };
    status: string;
    epoch: number;
    epochs: number;
    metric: string;
    value: number | null;
    created_at: string;
  }[];
}

interface StartInfo {
  data: boolean; // someone brought in a dataset of their own (the samples are not)
  train: boolean; // … and trained on one
  tried: boolean; // a trained model was tried on pictures
  project: { id: string; name: string; template: string } | null; // where the next step is taken (none: one is made first)
  model: string | null; // the newest there is to try
}

interface StorageInfo {
  bytes: number;
  free: number;
  disk: number;
}

const n = (value?: number) => value?.toLocaleString() ?? "–"; // a dash until it is counted: a 0 would be said wrongly

const CLOSED = "badamoa.first-steps-closed"; // this browser's

/** 시작하기: a dataset of one's own, a training on it, the model tried; each opens where it is done. Out of the way once
 * the three are done, or closed by hand. What may come later stands under them. */
function FirstSteps({ start, isAdmin, agents, servers }: { start: StartInfo; isAdmin: boolean; agents: number; servers: number }) {
  const [closed, setClosed] = useState(() => {
    try {
      return localStorage.getItem(CLOSED) === "1";
    } catch {
      return false;
    }
  });
  const [open, setOpen] = useState<"project" | "import" | "train" | "node" | null>(null);
  const [made, setMade] = useState(""); // the project made on the way to the first dataset
  const [folders, setFolders] = useState<string[]>([]);
  const project = made || start.project?.id || "";
  const steps = [
    {
      done: start.data,
      title: "내 데이터 가져오기",
      text: "서버에 있는 이미지 폴더를 데이터셋으로 등록합니다. 복사하지 않습니다. 딸려 온 샘플은 연습용입니다.",
      button: "가져오기",
      go: () => {
        if (project) return setOpen("import");
        void api<{ name: string }[]>("/folders")
          .then((list) => setFolders(list.map((f) => f.name)))
          .catch(() => setFolders([]));
        setOpen("project");
      },
    },
    { done: start.train, title: "첫 학습", text: "가져온 데이터셋으로 모델을 학습합니다. 끝나면 모델이 저절로 등록됩니다.", button: "학습 시작", go: () => setOpen("train"), wait: start.data ? "" : "데이터를 먼저 가져오세요" },
    {
      done: start.tried,
      title: "모델 써 보기",
      text: "학습한 모델에 이미지나 영상을 넣어 무엇을 찾는지 봅니다.",
      button: "써 보기",
      go: () => (window.location.hash = `#/infer/model/${start.model ?? ""}`),
      wait: start.model ? "" : start.train ? "학습이 끝나면 할 수 있습니다" : "학습을 먼저 하세요",
    },
  ];
  const shown = !closed && steps.some((s) => !s.done);
  const close = () => {
    setClosed(true);
    try {
      localStorage.setItem(CLOSED, "1");
    } catch {
      /* closed until the page is opened again */
    }
  };
  const next = steps.findIndex((s) => !s.done);
  return (
    <>
      {shown && (
        <section className="card first-steps">
          <div className="card-head">
            <h3>시작하기</h3>
            <span className="muted small">
              {steps.filter((s) => s.done).length} / {steps.length} 완료
            </span>
            <span className="spacer" />
            <button type="button" className="icon-btn" onClick={close} title="시작하기 닫기" aria-label="시작하기 닫기">
              <Icon name="x" size={14} />
            </button>
          </div>
          <ol className="steps">
            {steps.map((s, i) => (
              <li key={s.title} className={s.done ? "done" : ""}>
                <span className="step-mark">{s.done && <Icon name="check" size={14} />}</span>
                <div>
                  <strong>{s.title}</strong>
                  <p>{s.text}</p>
                </div>
                {!s.done && s.wait ? (
                  <span className="muted small">{s.wait}</span>
                ) : (
                  <button type="button" className={i === next ? "primary" : ""} onClick={s.go}>
                    {s.done ? "하나 더" : s.button}
                  </button>
                )}
              </li>
            ))}
          </ol>
          {(agents === 0 || (isAdmin && servers < 2)) && (
            <p className="muted small first-steps-more">
              나중에 해도 되는 것:{" "}
              {agents === 0 && (
                <a className="link small" href="#/agents" title="Claude Code 같은 에이전트가 MCP로 Hub를 조작할 수 있습니다">
                  에이전트 연결
                </a>
              )}
              {agents === 0 && isAdmin && servers < 2 && " · "}
              {isAdmin && servers < 2 && (
                <button type="button" className="link small" onClick={() => setOpen("node")} title="다른 서버의 GPU나 데이터를 쓰려면 한 줄 명령으로 연결합니다. 서버 한 대로도 모두 할 수 있습니다">
                  서버 추가 (선택)
                </button>
              )}
            </p>
          )}
        </section>
      )}
      {open === "project" && (
        <NewProject
          folders={folders}
          onClose={() => setOpen(null)}
          onCreated={(id) => {
            setMade(id);
            setOpen("import");
          }}
        />
      )}
      {open === "import" && project && <ImportDialog projectId={project} onClose={() => setOpen(null)} />}
      {open === "train" && project && (
        <NewRun
          projectId={project}
          task=""
          defaultTemplate={start.project?.template || undefined}
          onClose={() => setOpen(null)}
          onStarted={(id) => (window.location.hash = `#/training/${id}`)}
          onSweep={(id) => (window.location.hash = `#/training/sweep/${id}`)}
        />
      )}
      {open === "node" && <AddNode onClose={() => setOpen(null)} />}
    </>
  );
}

export function Home({ user, nodes }: { user: User; nodes: NodeInfo[] | null }) {
  const { data: home } = usePolling(() => api<HomeInfo>("/home"), 15000);
  const [layout, setLayout] = useCardLayout("home");
  const project = useChosenProject(); // the two buttons open where the menu does
  const { data: storage } = usePolling(() => api<StorageInfo>("/storage"), 60000);
  const { data: jobs } = usePolling(() => api<JobPage>("/jobs/page?page_size=5"), 5000);
  const { data: tokens } = usePolling(() => api<ApiTokenInfo[]>("/tokens"), 30000);
  const { data: activity } = usePolling(() => api<Activity[]>("/activity/feed?limit=8"), 8000);

  const totals = home?.totals;
  const online = nodes?.filter((node) => node.connected) ?? [];
  const gpus = online.flatMap((node) => node.info.gpus);
  const vram = gpus.reduce((sum, g) => sum + (g.memory_total_mb ?? 0), 0);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>안녕하세요, {user.username}님</h1>
          <p className="muted">데이터의 바다를 모아, 모델로. 지금 Hub의 상태입니다.</p>
        </div>
        <div className="head-actions">
          <a className="btn" href={projectHref("training", project)}>
            <Icon name="chart" size={14} />
            학습
          </a>
          <a className="btn primary-link" href={projectHref("datasets", project)}>
            <Icon name="database" size={14} />
            데이터
          </a>
        </div>
      </div>

      <div className="stats six">
        <Stat icon="folder" label="프로젝트" value={n(totals?.projects)} sub={`폴더 ${n(totals?.folders)}개`} />
        <Stat icon="database" label="데이터셋" value={n(totals?.datasets)} sub={`버전 ${n(totals?.releases)}개`} />
        <Stat icon="images" label="이미지" value={n(totals?.items)} sub={`박스 ${n(totals?.boxes)}개`} />
        <Stat icon="box" label="모델" value={n(totals?.models)} sub={`학습 ${n(totals?.runs)}회`} />
        <Stat
          icon="server"
          label="온라인 서버"
          value={
            <>
              {online.length}
              <small> / {nodes?.length ?? 0}</small>
            </>
          }
          sub={gpus.length ? `GPU ${gpus.length}개 · VRAM ${gb(vram)}` : "GPU 없음"}
        />
        <Stat
          icon="disk"
          label="저장 공간"
          value={storage ? bytesLabel(storage.bytes) : "–"}
          sub={storage ? `남은 공간 ${bytesLabel(storage.free)}` : " "}
        />
      </div>

      {home && <FirstSteps start={home.start} isAdmin={user.role === "admin"} agents={tokens?.length ?? 0} servers={nodes?.length ?? 0} />}

      <section className="home-block">
        <div className="card-head">
          <h3>최근 프로젝트</h3>
          <span className="layout-head">
            <LayoutSwitch value={layout} onChange={setLayout} />
            <a className="link" href="#/datasets">
              모든 프로젝트 <Icon name="arrow" size={14} />
            </a>
          </span>
        </div>
        {home && home.projects.length === 0 ? (
          <div className="card empty-state">
            <p className="muted">아직 프로젝트가 없습니다. 데이터셋 화면에서 프로젝트를 만들고 데이터셋을 가져오세요.</p>
          </div>
        ) : (
          <div className={`card-grid${layoutClass(layout)}`}>
            {home?.projects.map((card) => (
              <ProjectCard key={card.id} card={card} />
            ))}
          </div>
        )}
      </section>

      <div className="two-col">
        <section className="card table-wrap">
          <div className="card-head">
            <h3>최근 학습</h3>
            <a className="link" href="#/training">
              학습 화면 <Icon name="arrow" size={14} />
            </a>
          </div>
          <table>
            <tbody>
              {home?.runs.length === 0 && (
                <tr>
                  <td className="empty">아직 학습한 적이 없습니다.</td>
                </tr>
              )}
              {home?.runs.map((run) => (
                <tr key={run.id} {...openRow(() => (location.hash = `#/training/${run.id}`))}>
                  <td>
                    <strong>{run.name}</strong>
                    <div className="muted small">{run.project.name}</div>
                  </td>
                  <td>
                    <Badge kind={run.status}>{STATUS_LABEL[run.status] ?? run.status}</Badge>
                  </td>
                  <td className="num muted">
                    {run.epoch}/{run.epochs}
                  </td>
                  <td className="num">
                    {run.value != null ? (
                      <>
                        {run.value.toFixed(3)} <span className="muted small">{METRIC_NAME[run.metric] ?? run.metric}</span>
                      </>
                    ) : (
                      <span className="muted">–</span>
                    )}
                  </td>
                  <td className="muted right">{timeAgo(run.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="card">
          <div className="card-head">
            <h3>최근 활동</h3>
          </div>
          {activity?.length === 0 && <p className="muted">아직 활동이 없습니다.</p>}
          <ul className="feed">
            {activity?.map((a) => (
              <li key={a.id}>
                <span className="feed-dot" />
                <div>
                  <div>
                    <strong>{a.username ?? "시스템"}</strong> · {a.text}
                    {a.object && <span className="muted"> {a.object}</span>}
                    {a.others > 0 && <span className="muted"> 외 {a.others}개</span>}
                    {a.count > 1 && (
                      <span className="tag" title={`같은 일을 이어서 ${a.count}번 했습니다`}>
                        {a.count.toLocaleString()}번
                      </span>
                    )}
                  </div>
                  <div className="muted small">
                    {timeAgo(a.ts)} · {VIA_LABEL[a.via] ?? a.via}
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </section>
      </div>

      <section className="card table-wrap">
        <div className="card-head">
          <h3>최근 작업</h3>
          <span className="muted small">
            실행 중 {n(jobs?.all.running)} · 대기 {n(jobs?.all.queued)} · 실패 {n(jobs?.all.failed)}
          </span>
          <a className="link" href="#/jobs">
            전체 보기 <Icon name="arrow" size={14} />
          </a>
        </div>
        <table>
          <tbody>
            {jobs?.jobs.length === 0 && (
              <tr>
                <td className="empty">아직 실행한 작업이 없습니다.</td>
              </tr>
            )}
            {jobs?.jobs.map((job) => (
              <tr key={job.id}>
                <td className="job-cell">
                  <strong>{job.label ?? job.title}</strong>
                  {job.subject && <span title={job.subject}> · {job.subject}</span>}
                </td>
                <td>
                  <Badge kind={job.status}>{STATUS_LABEL[job.status]}</Badge>
                </td>
                <td>{job.node_name ?? <span className="muted">배정 대기</span>}</td>
                <td className="muted">{duration(job.duration_s)}</td>
                <td className="muted right">{timeAgo(job.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
