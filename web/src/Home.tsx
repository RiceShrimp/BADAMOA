import { useChosenProject } from "./ProjectPicker";
import { projectHref } from "./projectRoute";
import { LayoutSwitch, layoutClass, useCardLayout } from "./CardLayout";
import { type ApiTokenInfo, type JobPage, type NodeInfo, type User, api } from "./api";
import { bytesLabel } from "./catalogTypes";
import { METRIC_NAME, ProjectCard, type ProjectCardInfo } from "./DataBoard";
import { Badge, Icon, STATUS_LABEL, Stat, VIA_LABEL, duration, gb, timeAgo, usePolling } from "./ui";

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

interface StorageInfo {
  bytes: number;
  free: number;
  disk: number;
}

const n = (value?: number) => (value ?? 0).toLocaleString();

export function Home({ user, nodes }: { user: User; nodes: NodeInfo[] | null }) {
  const { data: home } = usePolling(() => api<HomeInfo>("/home"), 15000);
  const [layout, setLayout] = useCardLayout("home");
  const project = useChosenProject(); // the two buttons open where the menu does
  const { data: storage } = usePolling(() => api<StorageInfo>("/storage"), 60000);
  const { data: jobs } = usePolling(() => api<JobPage>("/jobs/page?page_size=5"), 5000);
  const { data: tokens } = usePolling(() => api<ApiTokenInfo[]>("/tokens"), 30000);
  const { data: activity } = usePolling(() => api<Activity[]>("/activity/feed?limit=8"), 8000);

  const totals = home?.totals;
  const online = nodes?.filter((node) => node.status === "online") ?? [];
  const gpus = online.flatMap((node) => node.info.gpus);
  const vram = gpus.reduce((sum, g) => sum + (g.memory_total_mb ?? 0), 0);

  // Shown until everything is done, then out of the way.
  const steps = [
    { done: (nodes?.length ?? 0) > 1, title: "원격 서버를 노드로 추가", text: "학습·데이터 서버에서 한 줄 명령을 실행하면 연결됩니다.", href: "#/nodes" },
    { done: (totals?.datasets ?? 0) > 0, title: "첫 데이터셋 가져오기", text: "노드에 있는 YOLO · COCO 데이터셋을 복사 없이 등록합니다.", href: "#/datasets" },
    { done: (totals?.runs ?? 0) > 0, title: "첫 학습", text: "데이터셋 버전을 골라 YOLO로 학습하고 모델을 남깁니다.", href: "#/training" },
    { done: (tokens?.length ?? 0) > 0, title: "에이전트 연결", text: "Claude Code 같은 에이전트가 MCP로 Hub를 조작할 수 있습니다.", href: "#/agents" },
  ];
  const showSteps = home != null && tokens != null && steps.some((s) => !s.done);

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
          label="온라인 노드"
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

      {showSteps && (
        <section className="card">
          <div className="card-head">
            <h3>시작하기</h3>
            <span className="muted small">
              {steps.filter((s) => s.done).length} / {steps.length} 완료
            </span>
          </div>
          <ol className="steps">
            {steps.map((s) => (
              <li key={s.title} className={s.done ? "done" : ""}>
                <span className="step-mark">{s.done && <Icon name="check" size={14} />}</span>
                <div>
                  <strong>{s.title}</strong>
                  <p>{s.text}</p>
                </div>
                <a className="btn" href={s.href}>
                  {s.done ? "보기" : "시작"}
                  <Icon name="arrow" size={14} />
                </a>
              </li>
            ))}
          </ol>
        </section>
      )}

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
            <p className="muted">아직 프로젝트가 없습니다. 데이터 화면에서 프로젝트를 만들고 데이터셋을 가져오세요.</p>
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
                <tr key={run.id} className="clickable" onClick={() => (location.hash = `#/training/${run.id}`)}>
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
