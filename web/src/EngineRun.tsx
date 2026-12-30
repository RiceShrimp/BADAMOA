import { useEffect, useRef, useState } from "react";
import type { AutolabelRun } from "./AutolabelRuns";
import { Fact, StatusBadge, modelName } from "./AutolabelRuns";
import { EngineApply } from "./EngineApply";
import { EngineResult } from "./EngineResult";
import { Boxes } from "./EngineViewer";
import { AllProjects } from "./ProjectPicker";
import { LogTail } from "./Training";
import { type EngineProgress, type EngineRunInfo, callModule, count, message } from "./engine";
import { Icon, Stat, duration, timeAgo, usePolling } from "./ui";
import "./engine.css";

const GOING = ["queued", "running"];

/** The steps of a run in the order they come. The first two only the first time on a server. */
type StepId = "environment" | "download" | "detect" | "write";
const STEPS: [StepId, string][] = [
  ["environment", "환경 설치"],
  ["download", "모델 받기"],
  ["detect", "찾기"],
  ["write", "판정과 저장"],
];
const stepOf = (p: EngineProgress | null | undefined): StepId | null =>
  !p ? null : p.stage === "environment" ? "environment" : p.download ? "download" : p.stage === "write" ? "write" : "detect";

/** How to go on after a run that failed, by the step it was at. */
const GO_ON: Record<StepId, string> = {
  environment: "서버의 인터넷 연결과 디스크 여유를 확인하고 다시 돌리세요. 환경 설치부터 다시 합니다.",
  download: "서버의 인터넷 연결과 디스크 여유를 확인하고 다시 돌리세요. 받아 둔 모델은 다시 받지 않습니다.",
  detect: "아래 로그에서 이유를 보세요. GPU 메모리가 모자랐다면 그 GPU를 쓰는 일이 끝난 뒤에 돌리거나 모델 수를 줄이세요.",
  write: "서버의 디스크 여유를 확인하고 아래 로그를 보세요.",
};

/** One run of an installed labeler, in the look of the app: how far it is, then its result to look through and put in. */
export function EngineRun({ row, module, onChanged }: { row: AutolabelRun; module: NonNullable<AutolabelRun["module"]>; onChanged: () => Promise<void> }) {
  const [going, setGoing] = useState(GOING.includes(row.status));
  const { data: run, error, refresh } = usePolling(
    () => (module.enabled ? callModule<EngineRunInfo>(module.name, "runs.get", { id: row.id }) : Promise.resolve(null)),
    going ? 1500 : 30000,
    [row.id, module.enabled],
  );
  useEffect(() => {
    if (!run) return;
    const now = GOING.includes(run.state);
    if (going && !now) void onChanged(); // it ended: the row says more
    setGoing(now);
  }, [run?.state]); // eslint-disable-line react-hooks/exhaustive-deps
  const [failed, setFailed] = useState("");
  const saved = useRef<() => Promise<void>>(async () => undefined);
  const stop = async () => {
    if (!window.confirm("이 오토라벨을 멈출까요? 지금까지 찾은 것은 남지 않고, 다시 하려면 처음부터 돌립니다.")) return;
    try {
      setFailed("");
      await callModule(module.name, "runs.stop", { id: row.id });
      await refresh();
    } catch (e) {
      setFailed(message(e));
    }
  };
  const request = run?.request;
  const names = request?.labels.map((l) => l.name) ?? row.labels ?? [];
  const summary = run?.summary ?? null;
  const compare = request?.compare ?? null;
  const status = run ? ({ done: "succeeded", stopped: "canceled" }[run.state as string] ?? run.state) : row.status;
  return (
    <>
      <nav className="page-crumbs">
        <AllProjects page="autolabel">오토라벨</AllProjects>
        {row.project && <a href={`#/autolabel/project/${row.project.id}`}>{row.project.name}</a>}
        <strong>기록</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1 className="with-badge">
            <span className="engine-title">{row.name}</span>
            <StatusBadge status={status} />
          </h1>
          <p className="muted">
            {row.dataset ? (
              <>
                {row.dataset.name} {row.release && <a href={`#/datasets/${row.release.id}`}>{row.release.draft ? "작업 중" : row.release.version}</a>} ·{" "}
              </>
            ) : (
              "지운 데이터셋 · "
            )}
            {(row.models ?? []).join(", ") || modelName(row)} · {row.started_by ?? "?"} · {timeAgo(row.created_at)}
            {!going && row.duration_s != null && ` · ${duration(row.duration_s)}`}
          </p>
        </div>
        <div className="head-actions">
          {going && run && (
            <button className="danger" onClick={() => void stop()}>
              중단
            </button>
          )}
          {!going && module.enabled && row.dataset && (
            <a className="btn" href={`#/autolabel/new/run/${row.id}`} title="같은 설정으로 새 오토라벨을 엽니다. 바꿀 것만 바꾸고 시작합니다">
              <Icon name="refresh" size={14} /> 다시 돌리기
            </a>
          )}
        </div>
      </div>
      {failed && <div className="error">{failed}</div>}
      {error && !run && <div className="error">{error}</div>}
      {!module.enabled && (
        <div className="notice">
          이 실행을 한 {module.title}이(가) 꺼졌거나 빠져 있어 결과를 열 수 없습니다. 관리자가 설정 → 모듈에서 켜거나 다시 설치하면 이어서 볼 수 있습니다.
        </div>
      )}
      {run?.state === "queued" && <div className="notice">{run.waiting || "차례를 기다리는 중입니다."}</div>}
      {run && (going || run.state === "failed") && <Progress run={run} reached={row.reached} models={row.models ?? []} />}
      {run?.state === "stopped" && <div className="notice">중간에 멈춘 실행입니다. 다시 돌리면 처음부터 합니다.</div>}
      {run?.state === "running" && run.live?.url && <Live live={run.live} names={names} models={row.models ?? []} ids={request?.models ?? []} />}

      {run?.state === "done" && summary && (
        <>
          <div className={`stats ${compare ? "" : "three"}`}>
            <Stat
              icon="images"
              label="본 이미지"
              value={count(summary.images)}
              sub={summary.errors || summary.unanswered ? `읽지 못한 이미지 ${count((summary.errors ?? 0) + (summary.unanswered ?? 0))}장` : `걸린 시간 ${duration(row.duration_s)}`}
            />
            <Stat icon="tag" label="라벨" value={count(summary.labels)} sub={`새로 찾은 것 ${count(summary.added)}개`} />
            <Stat
              icon="alert"
              label="애매한 박스"
              value={count(summary.unsure)}
              sub={run.unnamed ? `이 중 ${count(run.unnamed)}개는 이름을 골라야 하는 기존 라벨` : "라벨에 넣지 않은 것"}
            />
            {compare && <Stat icon="review" label="점검할 것" value={summary.findings == null ? "–" : count(summary.findings)} sub="있는 라벨과 다른 곳" />}
          </div>
          <EngineApply
            module={module.name}
            run={run}
            saved={() => saved.current()}
            onChanged={async () => {
              await refresh();
              await onChanged();
            }}
          />
          <EngineResult module={module.name} run={run} names={names} hides={row.paint_unsure ?? true} saved={saved} onDecided={refresh} />
        </>
      )}
      <section className="board-section">
        <h2>설정</h2>
        <div className="card al-facts">
          <div className="facts">
            <Fact label="모델">{(row.models ?? []).join(", ") || "–"}</Fact>
            <Fact label="찾은 라벨">{names.join(", ") || "–"}</Fact>
            <Fact label="이미 있는 라벨">{row.compare === "check" ? "점검만" : row.compare === "add" ? "빠진 것만 더함" : "쓰지 않음"}</Fact>
            <Fact label="서버">
              {row.node_name ?? "–"} · {row.gpus ? `GPU${row.gpu_indices?.length ? ` ${row.gpu_indices.join(", ")}` : ""}` : "CPU"}
            </Fact>
            <Fact label="프로그램">
              {module.title} {run?.module_version ?? ""}
            </Fact>
          </div>
        </div>
      </section>
      {row.job_id && <LogTail key={row.job_id} jobId={row.job_id} live={going} open={run?.state === "failed"} />}
    </>
  );
}

/** Which step it is at and how far. A failed one: the step it failed at, why, and how to go on. */
function Progress({ run, reached, models }: { run: EngineRunInfo; reached?: EngineProgress | null; models: string[] }) {
  const p = run.state === "failed" ? reached : run.progress;
  const at = stepOf(p);
  // the first two are shown only when this run went through them
  const passed = useRef(new Set<StepId>());
  if (at) passed.current.add(at);
  const steps = STEPS.filter(([id]) => id === "detect" || id === "write" || passed.current.has(id));
  const now = steps.findIndex(([id]) => id === at);
  const failed = run.state === "failed";
  const model = p?.model ? (models[run.request.models.indexOf(p.model)] ?? p.model) : "";
  // how long it still takes, from how fast this step went since it was first seen
  const since = useRef({ key: "", at: 0, done: 0 });
  const key = `${at}/${p?.model}`;
  if (since.current.key !== key) since.current = { key, at: Date.now(), done: p?.done ?? 0 };
  const went = (p?.done ?? 0) - since.current.done;
  const left = went > 0 && p?.total ? ((Date.now() - since.current.at) / 1000 / went) * (p.total - (p.done ?? 0)) : null;
  if (run.state === "queued") return null;
  const saying =
    at === "environment"
      ? "실행 환경을 설치하는 중입니다. 이 서버에서 한 번만 하고, 몇 분 걸립니다."
      : at === "download"
        ? `${model || "모델"} 파일을 받는 중입니다. 이 서버에서 한 번만 합니다.`
        : at === "write"
          ? "찾은 것을 견주어 정하는 중"
          : p?.stage === "inputs"
            ? "이미지를 읽는 중"
            : at === "detect"
              ? `${model || "모델"}(으)로 찾는 중`
              : "준비하는 중";
  return (
    <section className={`card engine-progress ${failed ? "failed" : ""}`} aria-label="진행">
      <ol className="engine-steps">
        {steps.map(([id, title], i) => (
          <li key={id} className={i === now ? (failed ? "bad" : "on") : i < now ? "past" : ""} aria-current={i === now ? "step" : undefined}>
            <i>{i < now ? <Icon name="check" size={11} /> : failed && i === now ? <Icon name="x" size={11} /> : i + 1}</i>
            {title}
          </li>
        ))}
      </ol>
      {failed ? (
        <div className="engine-why">
          <strong className="bad-text">{run.error || "이유를 남기지 않고 끝났습니다."}</strong>
          <span className="small">{at ? GO_ON[at] : "아래 로그에서 이유를 보고, 고친 뒤 다시 돌리세요."}</span>
        </div>
      ) : (
        <>
          <div className="engine-doing">
            <span>{saying}</span>
            {p?.total ? (
              <span className="muted small num">
                {count(p.done)} / {count(p.total)}
                {p.download ? " MB" : "장"}
                {left !== null && left > 5 && ` · ${left < 90 ? "1분쯤" : `${Math.round(left / 60)}분쯤`} 남음`}
              </span>
            ) : null}
          </div>
          <progress value={p?.total ? (p.done ?? 0) : undefined} max={p?.total || 1} />
        </>
      )}
    </section>
  );
}

/** The picture it just looked at, with what it found there. */
function Live({ live, names, models, ids }: { live: NonNullable<EngineRunInfo["live"]>; names: string[]; models: string[]; ids: string[] }) {
  const [size, setSize] = useState({ w: live.w || 16, h: live.h || 9 });
  const by = live.model ? (models[ids.indexOf(live.model)] ?? live.model) : "";
  return (
    <section className="board-section">
      <h2>
        지금 보는 이미지{" "}
        <span className="muted small">
          {live.name}
          {by && ` · ${by}`}
        </span>
      </h2>
      <div className="card engine-live">
        <div className="engine-live-picture" style={{ aspectRatio: `${size.w} / ${size.h}`, maxWidth: `calc(56vh * ${size.w / size.h})` }}>
          <img src={live.url ?? ""} alt="" onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          <Boxes
            width={size.w}
            height={size.h}
            line={Math.max(size.w, size.h) / 420}
            boxes={live.boxes.map((b, i) => ({
              key: String(i),
              box: b.slice(1, 5),
              label: b[0],
              tag: live.boxes.length <= 14 ? `${names[b[0]] ?? ""} ${b[5] != null ? `${Math.round(b[5] * 100)}%` : ""}` : "",
            }))}
          />
        </div>
      </div>
    </section>
  );
}
