import { type ReactNode, useEffect, useState } from "react";
import { AliasChip } from "./Annotate";
import { EngineRun } from "./EngineRun";
import { AllProjects, useInProject } from "./ProjectPicker";
import { LogTail } from "./Training";
import { api } from "./api";
import { type EngineProgress, count as n } from "./engine";
import { Badge, Icon, STATUS_LABEL, Stat, duration, timeAgo, usePolling } from "./ui";

/** 오토라벨's runs: the list of a project, of both kinds, and the page of a registered model's. */

export interface AutolabelResult {
  images: number;
  labels: number;
  accepted: number;
  empty: number;
  skipped: number;
  unsure?: number; // an installed labeler's
  findings?: number;
}

/** One 오토라벨 run: a registered model predicted a labeling set's images without labels (``model``), or an installed
 * labeler's models looked over a dataset (``engine``: no ``model`` and no ``set``). */
export interface AutolabelRun {
  id: string;
  kind: "model" | "engine";
  job_id: string | null;
  status: string;
  error: string | null;
  wait_reason: string | null;
  duration_s: number | null;
  node_name: string | null;
  gpus: number;
  created_at: string;
  finished_at: string | null;
  started_by: string | null;
  via: string | null;
  project: { id: string; name: string } | null;
  model: { id: string; name: string; version: number; aliases: string[]; deleted: boolean } | null;
  set: { id: string; name: string; review: boolean } | null; // null once the set is deleted
  set_gone: boolean;
  current: boolean; // the set's newest run: its editor starts from these predictions
  dataset: { id: string; name: string } | null;
  release: { id: string; version: string; draft: boolean } | null;
  keep: number | null;
  accept: number | null;
  items: number | null;
  result: AutolabelResult | null;
  // an installed labeler's
  name?: string;
  module?: { name: string; title: string; enabled: boolean };
  models?: string[];
  model_ids?: string[]; // the same, by what the labeler itself calls them
  labels?: string[];
  compare?: "check" | "add" | null;
  gpu_indices?: number[];
  paint_unsure?: boolean;
  reached?: EngineProgress | null; // how far it had come when it ended
  applied?: number;
  dropped?: boolean; // 버리기: its result is not used
}

export interface RunDetail extends AutolabelRun {
  code: { name?: string; version?: string; trained_with?: string };
  started_at: string | null;
  log_count: number;
  gpu_indices: number[];
}

const STATUS_KIND: Record<string, string> = {
  running: "running",
  queued: "queued",
  succeeded: "succeeded",
  failed: "failed",
  canceled: "idle",
};
export const GOING = ["queued", "running"];

export const modelName = (r: AutolabelRun) =>
  r.kind === "engine"
    ? `${r.models?.[0] ?? r.module?.title ?? "모델"}${(r.models?.length ?? 0) > 1 ? ` 외 ${r.models!.length - 1}개` : ""}`
    : r.model
      ? `${r.model.name} v${r.model.version}`
      : "지운 모델";
/** What it ran over: a labeling set, or a dataset. */
export const targetName = (r: AutolabelRun) => (r.kind === "engine" ? (r.dataset?.name ?? "지운 데이터셋") : (r.set?.name ?? "지운 묶음"));

export function StatusBadge({ status }: { status: string }) {
  return <Badge kind={STATUS_KIND[status] ?? "idle"}>{STATUS_LABEL[status] ?? status}</Badge>;
}

/** What a labeler's model is called; while it runs the row knows them only by their names in order. */
const engineModel = (run: AutolabelRun, id?: string) => run.models?.[(run.model_ids ?? []).indexOf(id ?? "")] ?? "";

/** Labels it drew, as one line: predicted images · labels · accepted · without any. */
export function Outcome({ run }: { run: AutolabelRun }) {
  const r = run.result;
  if (run.status === "failed") return <span className="bad-text small ellipsis">{run.error || "실패"}</span>;
  if (GOING.includes(run.status)) {
    const at = run.kind === "engine" && run.reached?.stage === "detect" && run.reached.total ? run.reached : null;
    const doing =
      run.kind !== "engine" ? `이미지 ${n(run.items)}장 예측 중` : at ? `${engineModel(run, at.model)} ${n(at.done)} / ${n(at.total)}장` : "이미지를 보는 중";
    return <span className="muted small">{run.status === "queued" ? (run.wait_reason ?? "차례를 기다리는 중") : doing}</span>;
  }
  if (!r) return <span className="muted small">–</span>;
  return (
    <span className="small">
      이미지 <strong>{n(r.images)}</strong> · 라벨 <strong>{n(r.labels)}</strong>
      {run.accept != null && (
        <>
          {" "}
          · 자동 승인 <strong>{n(r.accepted)}</strong>
        </>
      )}
      {r.empty > 0 && <span className="muted"> · 예측 없음 {n(r.empty)}</span>}
      {(r.unsure ?? 0) > 0 && <span className="muted"> · 애매함 {n(r.unsure)}</span>}
      {run.compare && (r.findings ?? 0) > 0 && <span className="muted"> · 점검할 것 {n(r.findings)}</span>}
    </span>
  );
}

export function RunsTable({ runs, onChanged }: { runs: AutolabelRun[] | null; onChanged: () => void }) {
  const [failed, setFailed] = useState("");
  return (
    <div className="card flush table-wrap">
      {failed && <div className="error">{failed}</div>}
      <table className="al-table al-runs">
        <thead>
          <tr>
            <th>상태</th>
            <th>모델</th>
            <th>대상</th>
            <th>결과</th>
            <th>설정</th>
            <th>서버</th>
            <th>시작</th>
            <th aria-label="지우기" />
          </tr>
        </thead>
        <tbody>
          {!runs && (
            <tr>
              <td colSpan={8} className="empty">
                불러오는 중…
              </td>
            </tr>
          )}
          {runs && runs.length === 0 && (
            <tr>
              <td colSpan={8} className="empty">
                아직 돌린 오토라벨이 없습니다.
              </td>
            </tr>
          )}
          {runs?.map((r) => (
            <tr key={r.id} onClick={() => (window.location.hash = `#/autolabel/run/${r.id}`)}>
              <td>
                <StatusBadge status={r.status} />
              </td>
              <td>
                <a href={`#/autolabel/run/${r.id}`} onClick={(e) => e.stopPropagation()}>
                  <strong>{modelName(r)}</strong>
                </a>
                {r.model?.aliases.map((a) => (
                  <AliasChip key={a} alias={a} />
                ))}
              </td>
              <td>
                {r.set ? (
                  <a href={`#/labeling/${r.set.id}`} onClick={(e) => e.stopPropagation()}>
                    {r.set.name}
                  </a>
                ) : r.kind === "engine" ? (
                  <span className="al-run-name" title={r.name}>
                    {r.name}
                  </span>
                ) : (
                  <span className="muted">지운 묶음</span>
                )}
                {(r.applied ?? 0) > 0 && <span className="tag ok al-current">데이터셋에 넣음</span>}
                {r.dropped && <span className="tag al-current">버림</span>}
                {r.current && <span className="tag al-current" title="이 묶음의 라벨링은 이 기록의 예측에서 시작합니다">지금 씀</span>}
                <div className="muted small">
                  {r.dataset?.name ?? ""} {r.release?.version ?? ""}
                </div>
              </td>
              <td className="al-outcome">
                <Outcome run={r} />
              </td>
              <td className="small">
                {r.kind === "engine" ? (
                  <>
                    라벨 {r.labels?.length ?? 0}종
                    <div className="muted">{r.compare === "check" ? "있는 라벨 점검" : r.compare === "add" ? "빠진 것만 더함" : "있는 라벨 안 봄"}</div>
                  </>
                ) : (
                  <>
                    확신도 {r.keep ?? "–"}
                    {r.accept != null && <div className="muted">자동 승인 {r.accept}</div>}
                  </>
                )}
              </td>
              <td className="small">
                {r.node_name ?? "–"} <span className="muted">{r.gpus ? "GPU" : "CPU"}</span>
              </td>
              <td className="small">
                {r.started_by ?? "?"} <span className="muted">· {timeAgo(r.created_at)}</span>
                {r.duration_s != null && <div className="muted">{duration(r.duration_s)}</div>}
              </td>
              <td className="right">{!GOING.includes(r.status) && <DeleteRun small run={r} onDone={onChanged} onError={setFailed} />}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** 기록 지우기: for good, asked first. The rows and the run's own page have it. */
async function deleteRun(run: AutolabelRun): Promise<boolean> {
  const kept = run.kind === "engine" ? "버전에 들어간 라벨은 그대로 남습니다." : "이미 저장한 라벨은 그대로 남습니다. 묶음의 남은 이미지는 예측 없이 시작합니다.";
  if (!window.confirm(`"${run.kind === "engine" ? run.name : `${modelName(run)} → ${targetName(run)}`}" 기록과 찾은 것을 지울까요? 되돌릴 수 없습니다. ${kept}`)) return false;
  await api(`/autolabel/runs/${run.id}`, { method: "DELETE" });
  return true;
}

export function DeleteRun({ run, onDone, onError, small }: { run: AutolabelRun; onDone: () => void; onError: (why: string) => void; small?: boolean }) {
  const [busy, setBusy] = useState(false);
  const go = async (e: { stopPropagation: () => void }) => {
    e.stopPropagation(); // a row opens when pressed
    setBusy(true);
    try {
      if (await deleteRun(run)) onDone();
    } catch (x) {
      onError(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(false);
    }
  };
  return small ? (
    <button type="button" className="icon-btn" disabled={busy} onClick={(e) => void go(e)} onKeyDown={(e) => e.stopPropagation()} aria-label="기록 지우기" title="기록 지우기">
      <Icon name="trash" size={13} />
    </button>
  ) : (
    <button type="button" className="danger" disabled={busy} onClick={(e) => void go(e)}>
      기록 지우기
    </button>
  );
}

// ---- one run -----------------------------------------------------------------------------

/** One run's page, of either kind: one address for both. */
export function RunPage({ opId }: { opId: string }) {
  const [going, setGoing] = useState(false);
  const { data: run, error, refresh } = usePolling(() => api<RunDetail>(`/autolabel/runs/${opId}`), going ? 3000 : 20000, [opId]);
  useEffect(() => setGoing(GOING.includes(run?.status ?? "")), [run?.status]);
  useInProject(run?.project?.id);
  const [failed, setFailed] = useState<string | null>(null);
  if (error && !run) return <div className="error">{error}</div>;
  if (!run) return <div className="muted">불러오는 중…</div>;
  if (run.kind === "engine" && run.module) return <EngineRun row={run} module={run.module} onChanged={refresh} />;
  const r = run.result;
  const cancel = async () => {
    if (!run.job_id || !window.confirm("이 오토라벨을 중단할까요? 이미 저장된 라벨은 그대로 남습니다.")) return;
    try {
      setFailed(null);
      await api(`/jobs/${run.job_id}/cancel`, { method: "POST" });
      void refresh();
    } catch (e) {
      setFailed(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <>
      <nav className="page-crumbs">
        <AllProjects page="autolabel">오토라벨</AllProjects>
        {run.project && <a href={`#/autolabel/project/${run.project.id}`}>{run.project.name}</a>}
        <strong>기록</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1 className="with-badge">
            {modelName(run)} → {targetName(run)}
            <StatusBadge status={run.status} />
          </h1>
          <p className="muted">
            {run.dataset && run.release ? (
              <>
                {run.dataset.name} <a href={`#/datasets/${run.release.id}`}>{run.release.version}</a>의 라벨 안 한 이미지 {n(run.items)}장 ·{" "}
              </>
            ) : null}
            {run.started_by ?? "?"} · {timeAgo(run.created_at)}
            {run.duration_s != null && ` · ${duration(run.duration_s)}`}
          </p>
        </div>
        <div className="head-actions">
          {run.set && (
            <a className="btn" href={`#/labeling/${run.set.id}`}>
              <Icon name="edit" size={14} /> 묶음 열기
            </a>
          )}
          {run.model && !run.model.deleted && (
            <a className="btn" href={`#/models/${run.model.id}`}>
              <Icon name="box" size={14} /> 모델
            </a>
          )}
          {going && run.job_id && (
            <button className="danger" onClick={() => void cancel()}>
              중단
            </button>
          )}
          {!going && run.set && run.model && !run.model.deleted && (
            <a className="btn primary" href={`#/autolabel/new/again/${run.id}`} title="같은 모델과 확신도로 이 묶음의 라벨 안 한 이미지에 다시 돌립니다">
              <Icon name="refresh" size={14} /> 다시 돌리기
            </a>
          )}
          {!going && <DeleteRun run={run} onDone={() => (window.location.hash = run.project ? `#/autolabel/project/${run.project.id}` : "#/autolabel")} onError={setFailed} />}
        </div>
      </div>
      {failed && <div className="error">{failed}</div>}
      {run.status === "failed" && (
        <div className="notice bad">
          <strong>실패</strong> · {run.error || "이유를 남기지 않았습니다. 아래 로그를 보세요."}
        </div>
      )}
      {run.status === "queued" && run.wait_reason && <div className="notice">{run.wait_reason}</div>}
      <div className="stats five">
        <Stat icon="images" label="예측한 이미지" value={r ? n(r.images) : "–"} sub={`맡긴 이미지 ${n(run.items)}장`} />
        <Stat icon="box" label="라벨" value={r ? n(r.labels) : "–"} sub={`확신도 ${run.keep ?? "–"} 이상만 남김`} />
        <Stat
          icon="check"
          label="자동 승인"
          value={run.accept == null ? "안 함" : r ? n(r.accepted) : "–"}
          sub={run.accept == null ? "사람이 모두 봅니다" : `모든 예측이 ${run.accept} 이상인 이미지`}
        />
        <Stat icon="alert" label="예측 없음" value={r ? n(r.empty) : "–"} sub="사람이 배경인지 봅니다" />
        <Stat icon="clock" label="걸린 시간" value={duration(run.duration_s)} sub={run.finished_at ? `${timeAgo(run.finished_at)} 끝남` : " "} />
      </div>
      {run.status === "succeeded" && run.set && (
        <div className="notice small">
          {run.current
            ? `"${run.set.name}"에서 라벨 안 한 이미지를 열면 이 기록의 예측에서 시작합니다${run.accept != null ? ` · 자동 승인한 이미지는 ${run.set.review ? "확인으로" : "완료로"} 갔습니다` : ""}.`
            : `"${run.set.name}"에는 이후 다른 오토라벨이 돌았습니다. 라벨링은 가장 최근 것의 예측에서 시작합니다.`}
        </div>
      )}
      <div className="card al-facts">
        <div className="facts">
          <Fact label="모델">
            {run.model ? (
              <>
                {modelName(run)}{" "}
                {run.model.aliases.map((a) => (
                  <AliasChip key={a} alias={a} />
                ))}
              </>
            ) : (
              "지운 모델"
            )}
          </Fact>
          <Fact label="라벨링 묶음">{run.set ? <a href={`#/labeling/${run.set.id}`}>{run.set.name}</a> : "지운 묶음"}</Fact>
          <Fact label="최소 확신도">{run.keep ?? "–"}</Fact>
          <Fact label="자동 승인 확신도">{run.accept ?? "안 함"}</Fact>
          <Fact label="서버">
            {run.node_name ?? "–"} · {run.gpus ? `GPU${run.gpu_indices.length ? ` ${run.gpu_indices.join(", ")}` : ""}` : "CPU"}
          </Fact>
          <Fact label="코드">
            {run.code.name ? `${run.code.name} ${run.code.version ?? ""}` : "–"}
            {run.code.trained_with && <span className="muted small"> (학습은 {run.code.trained_with})</span>}
          </Fact>
          <Fact label="시작">{run.via === "mcp" ? "에이전트" : run.via === "api" ? "API" : "웹"}</Fact>
        </div>
      </div>
      {run.job_id && <LogTail key={run.job_id} jobId={run.job_id} live={going} open={going || run.status === "failed"} />}
    </>
  );
}

export function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <div className="eyebrow">{label}</div>
      <div>{children}</div>
    </div>
  );
}
