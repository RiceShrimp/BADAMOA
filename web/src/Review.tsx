import { LayoutSwitch, layoutClass, useCardLayout } from "./CardLayout";
import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { type BoardProject, useBoardFilter } from "./Boards";
import { ClassFilter } from "./ClassFilter";
import { Collage, SPLIT_COLOR, Shot } from "./DataBoard";
import { ItemViewer } from "./ItemViewer";
import { EvalPlaceFields, useEvalPlace, usePlaces } from "./ModelOps";
import { CheckPicture, type Drawn } from "./CheckPicture";
import { MixNotice } from "./Mixes";
import { OriginsNotice } from "./Origins";
import { NameFilter, type NameOption } from "./NameFilter";
import type { ItemFilter } from "./ReleaseMaker";
import { NewSetDialog } from "./NewLabelSet";
import { OrderReset, SortHandle, SortItem, Sortable, useOrder } from "./Order";
import { StarButton, useStars } from "./Star";
import { Pager, usePaging } from "./Pager";
import { AllProjects, useInProject, useProject } from "./ProjectPicker";
import { colorFor } from "./ReleaseTabs";
import { api } from "./api";
import { AliasChip } from "./Annotate";
import {
  type CheckModel,
  type ItemPage,
  type ReleaseCheck,
  type ReleaseInfo,
  SPLIT_LABEL,
  STATE_HELP,
  STATE_HINT,
  STATE_LABEL,
  type TreeDataset,
  classColor,
  taskLabel,
} from "./catalogTypes";
import { LogTail } from "./Training";
import { METRIC_LABEL, metric } from "./trainTypes";
import { ListDownload } from "./ListDownload";
import { BULK, TidyDialog, TidyRuns } from "./Tidy";
import { type Trust, TrustTag } from "./TrustTag";
import { FIT, FitBar, FitCard, FitSettings, useFit } from "./FitCheck";
import { ConfirmDraft } from "./DraftBar";
import { RUN_CHECKS, RUN_ORDER, type RunBasis } from "./RunFound";
import type { RunCheck } from "./runFindings";
import { Badge, Icon, Modal, STATUS_LABEL, Stat, duration, timeAgo, usePolling } from "./ui";

/** One label check (rules on the labels) as the Hub counts it. */
interface Rule {
  id: string;
  group: "missing" | "wrong" | "boxes";
  title: string;
  hint: string;
  images: number;
  let_be: number; // images someone judged right ("문제 없음"): not counted in ``images``
  // a box check a threshold decides: the one counted at, its default, the count at each level
  limit?: number;
  default?: number;
  levels?: [number, number][];
}

/** How 검수 counts a model check (FiftyOne's way): how sure the model must be of what it finds. */
interface ModelRule {
  conf: number; // 라벨이 없는 물체: how sure of an object no label has
  reclass_conf: number; // 클래스가 다를 수 있는 라벨: how sure of another class on a label
  missed_iou: number; // 물체가 없거나 아닐 수 있는 라벨: no prediction overlaps it this much
  box_iou: number; // 박스가 어긋난 라벨: a label and a prediction of one object overlap less than this
  box_inside: number; // 1: also where one box lies nearly inside the other
  box_conf: number; // ... the model at least this sure of its box
  class_iou: number; // 클래스가 다를 수 있는 라벨: the two boxes overlap at least this much
  defaults: { conf: number; reclass_conf: number; missed_iou: number; box_iou: number; box_conf: number; class_iou: number };
}

/** How often an evaluation's predictions match the labels, by threshold, and the one that suits the model. */
interface Precision {
  labels: number;
  predictions: number;
  // [threshold, how often right from there up, the share of the labels found, how often right just over it]
  points: [number, number, number, number | null][];
  best: { conf: number; precision: number; recall: number } | null;
  sparse?: boolean; // even the surest match too seldom: labels are likely missing
}

type ConfKind = Mistake; // each model card's own threshold
type ConfKey = "conf" | "reclass_conf" | "missed_iou" | "box_iou" | "box_conf" | "class_iou";
const CONF_KEY: Record<ConfKind, "conf" | "reclass_conf" | "missed_iou" | "box_iou"> = {
  extra: "conf",
  reclass: "reclass_conf",
  missed: "missed_iou",
  shifted: "box_iou",
};
const byScore = (m: ConfKind) => m === "extra" || m === "reclass"; // its threshold is how sure the model is

type Mistake = "extra" | "missed" | "reclass" | "shifted";

interface Summary {
  release_id: string;
  computed_at: string;
  checks: Rule[];
  evaluations: (ReleaseCheck &
    Record<Mistake | `${Mistake}_let_be`, number> & {
      levels: Record<Mistake, [number, number][]>; // the count at each threshold level beside the chosen one
      shifted_inside: number; // of ``shifted``, those whose boxes all lie one in the other
      box_confs: [number, number][]; // ``shifted`` by how sure the model must be of its box
      class_ious: [number, number][]; // ``reclass`` by how much the two boxes must overlap
      precision: Precision;
    })[];
  rule?: ModelRule;
  filling?: { done: number; total: number } | null; // what the evaluations found is still being held against these labels
  pending: { id: string; job_id: string; status: string; split: string; model: CheckModel | null; created_at: string }[];
  runs: RunChoice[]; // the 오토라벨 runs that can be the basis instead of an evaluation, newest first
  run: RunSummary | null; // what the one picked found
  draft: { edited: number; left: number } | null; // the work in progress: changed images, those nobody looked at yet
}

/** An 오토라벨 run on this dataset, as a basis. */
interface RunChoice {
  id: string;
  kind: "engine" | "model"; // an installed labeler's, or a registered model's (자동 승인)
  name: string;
  models: string[];
  created_at: string;
  images: number;
  in_draft: boolean; // its labels are in the work in progress
  by: string;
}
interface RunSummary {
  id: string;
  images: number;
  checks: Record<RunCheck, { images: number; let_be: number; least: number; levels: [number, number][] }>;
  judging: { done: number; total: number } | null; // still being held against these labels
}
const whenAt = (iso: string) => new Date(iso).toLocaleString("ko-KR", { month: "long", day: "numeric", hour: "2-digit", minute: "2-digit" });
/** From how doubtful on a run's findings count. */
const DOUBTS: [number, string, string][] = [
  [0, "모두", "찾은 것을 모두 셉니다"],
  [0.5, "보통 이상", "의심이 50% 이상인 것만 셉니다"],
  [0.8, "높음만", "의심이 80% 이상인 것만 셉니다"],
];

/** One model check of this dataset as 검수 keeps it: like a training's record, there after it ends too. */
interface CheckRecord {
  id: string;
  job_id: string | null;
  status: string;
  error: string | null;
  wait_reason: string | null;
  node_name: string | null;
  duration_s: number | null;
  created_at: string;
  finished_at: string | null;
  log_count: number;
  by: string;
  model: CheckModel | null;
  release: { id: string; dataset: string; version: string } | null;
  splits: string[];
  code: { version?: string; trained_with?: string };
  images: number; // images it kept predictions of
  basis: boolean; // usable as the model basis here
  sent: { job_id: string; status: string; error: string | null; node_name: string | null; duration_s: number | null } | null;
}

/** A model (this project's, or another's with the same task and classes) and whether it can check this version. */
interface EvalChoice extends CheckModel {
  arch: string;
  metric: string;
  value: number | null;
  created_at: string;
  trained_on: boolean; // trained on this version: its train split was learned
  fits: boolean;
  why: string; // why it cannot, when it cannot
  relation: "same_version" | "same_dataset" | "same_project" | "other_project" | "uploaded"; // what it learned from
  trained: { project: string; dataset: string; version: string };
  warning: string; // when it learned from other data
  classes: number; // how many classes it knows
}

const RELATION: Record<EvalChoice["relation"], string> = {
  same_version: "이 버전으로 학습",
  same_dataset: "다른 버전으로 학습",
  same_project: "다른 데이터셋",
  other_project: "다른 프로젝트",
  uploaded: "올린 모델",
};

interface EvalChoices {
  release_id: string;
  evaluate: { id: string; version: string } | null; // where it runs: the version, or a work in progress's base
  task: string;
  splits: Record<string, number>;
  models: EvalChoice[];
}

/** What the grid shows: a rule, or one side of an evaluated model's view. */
type Pick = { kind: "rule"; id: string } | { kind: "model"; mistake: Mistake | RunCheck | "fit" };
/** A picked check as the Hub's ``picks`` take it: rule:duplicate, model:extra. */
const pickKey = (p: Pick) => (p.kind === "rule" ? `rule:${p.id}` : `model:${p.mistake}`);

const GROUPS: { id: Rule["group"]; title: string; hint: string }[] = [
  { id: "missing", title: "미라벨", hint: "라벨이 빠진 이미지 · 물체" },
  { id: "wrong", title: "오라벨", hint: "클래스나 박스가 틀렸을 라벨" },
  { id: "boxes", title: "박스 오류", hint: "크기나 자리가 틀렸을 박스" },
];
// A model's view, counted FiftyOne's way (the Hub's ``checks.judge``): only what the model is sure of
// ``short`` names a count on a board card, where the title would not fit.
const MODEL: Record<Mistake, { group: Rule["group"]; title: string; short: string; hint: string }> = {
  extra: { group: "missing", title: "라벨이 없는 물체", short: "라벨 없는 물체", hint: "라벨이 없는 곳에서 모델의 신뢰도가 높은 물체: 빠뜨린 라벨일 수 있음" },
  reclass: { group: "wrong", title: "클래스가 다를 수 있는 라벨", short: "클래스 다름", hint: "같은 자리에서 모델은 높은 신뢰도로 다른 클래스라고 함" },
  missed: { group: "wrong", title: "물체가 없거나 아닐 수 있는 라벨", short: "못 찾은 라벨", hint: "라벨은 있는데 모델은 거기서 아무것도 찾지 못함: 물체가 없거나, 찾는 물체가 아니거나, 모델이 놓친 것(라벨이 맞으면 문제 없음)" },
  shifted: { group: "boxes", title: "박스가 어긋난 라벨", short: "박스 어긋남", hint: "라벨과 모델이 같은 물체를 가리키는데 박스의 자리나 크기가 다름" },
};

/** A dataset's newest labels as 검수's screens show them. */
interface ReviewCard {
  project: BoardProject;
  dataset: { id: string; name: string };
  task: string;
  release: { id: string; version: string; draft: boolean; base: string; edited: number };
  items: number;
  checked: boolean; // a big version whose checks are out of date is checked when it is opened
  computed_at: string | null;
  groups: Record<Rule["group"] | "any", number> | null;
  checks: { id: string; title: string; group: Rule["group"]; images: number }[];
  flagged_shots: boolean; // the pictures are of flagged images
  collage: Shot[];
  evaluation: {
    id: string;
    model: { id: string; name: string; version: number } | null;
    created_at: string;
    images: number;
    extra: number;
    missed: number;
    reclass?: number;
    shifted?: number;
    fit?: number | null; // null: not looked at yet
  } | null;
}

interface ReviewBoardInfo {
  datasets: ReviewCard[]; // the most problems first
  totals: Totals;
}

interface Totals {
  datasets: number;
  checked: number;
  flagged: number;
  missing: number;
  wrong: number;
  boxes: number;
  evaluated: number;
}

/** A project's datasets on the board, in the board's order: the project with the worst dataset comes first. */
interface ReviewProject {
  project: BoardProject;
  datasets: ReviewCard[];
}

function byProject(cards: ReviewCard[]): ReviewProject[] {
  const out = new Map<string, ReviewProject>();
  for (const c of cards) {
    const group = out.get(c.project.id) ?? { project: c.project, datasets: [] };
    group.datasets.push(c);
    out.set(c.project.id, group);
  }
  return [...out.values()];
}

/** The board's numbers over some of its datasets: images with each kind of problem, among those checked. */
function totalsOf(cards: ReviewCard[]): Totals {
  const checked = cards.filter((c) => c.checked && c.groups);
  const sum = (g: Rule["group"] | "any") => checked.reduce((n, c) => n + (c.groups?.[g] ?? 0), 0);
  return {
    datasets: cards.length,
    checked: checked.length,
    flagged: sum("any"),
    missing: sum("missing"),
    wrong: sum("wrong"),
    boxes: sum("boxes"),
    evaluated: cards.filter((c) => c.evaluation).length,
  };
}

const projectOfGroup = (p: ReviewProject) => p.project;
const groupId = (p: ReviewProject) => p.project.id;
const datasetId = (c: ReviewCard) => c.dataset.id;
const LINES = 5; // datasets listed on a project's card; the rest are a click away
const versionName = (c: ReviewCard) => (c.release.draft ? "작업 중" : c.release.version);

/** 검수: projects (in folders, like the other first screens), then a project's datasets, then a version's checks. */
export function Review({ sub, arg }: { sub?: string; arg?: string }) {
  if (sub === "project" && arg) return <ReviewProjectPage key={arg} projectId={arg} />;
  return sub ? <ReviewPage key={`${sub}/${arg ?? ""}`} releaseId={sub} basis={arg} /> : <ReviewBoard />;
}

function useReviewBoard() {
  return usePolling(() => api<ReviewBoardInfo>("/boards/review"), 30000);
}

function ReviewStats({ totals: t }: { totals: Totals | undefined }) {
  return (
    <div className="stats five">
      <Stat icon="database" label="데이터셋" value={t?.datasets ?? "–"} sub={t ? `검사함 ${t.checked}` : " "} />
      {GROUPS.map((g) => (
        <Stat key={g.id} icon={g.id === "missing" ? "images" : g.id === "wrong" ? "alert" : "box"} label={g.title} value={(t?.[g.id] ?? 0).toLocaleString()} sub={g.hint} />
      ))}
      <Stat icon="chart" label="모델로 검사함" value={t?.evaluated ?? "–"} sub="모델이 본 미라벨 · 오라벨도 셈" />
    </div>
  );
}

/** Images per kind of problem: one dataset's, or a project's datasets' together. */
function ReviewCounts({ groups }: { groups: Record<Rule["group"], number> }) {
  return (
    <div className="review-counts">
      {GROUPS.map((g) => (
        <span key={g.id} className={`review-count ${groups[g.id] ? `has-${g.id}` : "zero"}`} title={g.hint}>
          <strong>{groups[g.id].toLocaleString()}</strong>
          {g.title}
        </span>
      ))}
    </div>
  );
}

function ReviewBoard() {
  const { data: board, error } = useReviewBoard();
  const projects = useMemo(() => byProject(board?.datasets ?? []), [board]);
  const order = useOrder("review.projects", projects, groupId);
  const { shown, tools, layout } = useBoardFilter(board ? order.ordered : null, projectOfGroup, "review");
  if (error && !board) return <div className="error">{error}</div>;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>검수</h1>
          <p className="muted">
            데이터셋마다 최신 라벨(작업 중이 있으면 작업 중)에서 라벨이 빠졌거나(미라벨) 틀렸을(오라벨) 이미지 수를 프로젝트별로 봅니다. 문제가
            많은 프로젝트가 먼저 나오고(끌어서 순서를 바꿀 수 있음), 프로젝트를 누르면 데이터셋별로, 데이터셋을 누르면 그 이미지를 보며 고치거나
            라벨링 묶음으로 맡깁니다.
          </p>
        </div>
        <div className="head-actions">
          <OrderReset order={order} />
        </div>
      </div>
      <ReviewStats totals={board?.totals} />
      {tools}
      {!board && <p className="muted">불러오는 중…</p>}
      {board && projects.length === 0 && <div className="card empty">검사할 데이터셋 버전이 없습니다.</div>}
      <Sortable ids={shown.map(groupId)} onMove={order.move}>
        <div className={`card-grid review-grid${layout}`}>
          {shown.map((p) => (
            <SortItem key={p.project.id} id={p.project.id}>
              <ProjectReviewCard group={p} />
            </SortItem>
          ))}
        </div>
      </Sortable>
    </>
  );
}

/** A project on the board: its datasets' problems together, and each dataset a click away. */
function ProjectReviewCard({ group }: { group: ReviewProject }) {
  const { project, datasets } = group;
  const t = totalsOf(datasets);
  const waiting = t.datasets - t.checked;
  const images = datasets.reduce((n, c) => n + c.items, 0);
  const lines = useStars().first(useOrder(`review.datasets.${project.id}`, datasets, datasetId).ordered, datasetId); // as on the project's own screen
  return (
    <div className="data-card review-card">
      <a className="data-card-link" href={`#/review/project/${project.id}`}>
        <Collage shots={datasets[0].collage} colorOf={classColor} />
        <div className="data-card-body">
          <div className="data-card-title">
            <span className="with-grip"><SortHandle /><strong title={project.name}>{project.name}</strong></span>
          </div>
          <div className="muted small">
            데이터셋 {datasets.length} · 이미지 {images.toLocaleString()}
          </div>
          {t.checked > 0 ? (
            <ReviewCounts groups={t} />
          ) : (
            <div className="muted small">이미지가 많아 아직 검사하지 않았습니다. 데이터셋을 누르면 검사합니다.</div>
          )}
          <div className="muted small">
            {t.checked > 0 && waiting > 0 && `검사 전 데이터셋 ${waiting} · `}
            {t.evaluated > 0 ? `모델로 검사한 데이터셋 ${t.evaluated}` : "모델 검사 전"}
          </div>
        </div>
      </a>
      <div className="board-lines">
        {lines.slice(0, LINES).map((c) => (
          <a key={c.dataset.id} href={`#/review/${c.release.id}`} className="board-line">
            <Icon name="database" size={12} />
            <span className="ellipsis">
              {c.dataset.name} <span className="muted">{versionName(c)}</span>
            </span>
            <span className={`num${c.groups?.any ? "" : " muted"}`} title="검사에 걸린 이미지">
              {c.checked && c.groups ? c.groups.any.toLocaleString() : "검사 전"}
            </span>
          </a>
        ))}
        {datasets.length > LINES && <div className="muted small board-foot">데이터셋 {datasets.length - LINES}개 더</div>}
      </div>
    </div>
  );
}

/** A project's datasets, each with its newest labels' problems; a dataset opens its version's checks. */
function ReviewProjectPage({ projectId }: { projectId: string }) {
  const { data: board, error } = useReviewBoard();
  const { projects } = useProject();
  const mine = useMemo(() => (board?.datasets ?? []).filter((c) => c.project.id === projectId), [board, projectId]);
  const order = useOrder(`review.datasets.${projectId}`, mine, datasetId);
  const [layout, setLayout] = useCardLayout("review");
  if (error && !board) return <div className="error">{error}</div>;
  const datasets = useStars().first(order.ordered, datasetId); // 즐겨찾기 first, whatever was dragged
  const project = datasets[0]?.project ?? projects?.find((p) => p.id === projectId);
  return (
    <>
      <nav className="page-crumbs">
        <AllProjects page="review">검수</AllProjects>
        {project?.folder && <span>{project.folder}</span>}
        <strong>{project?.name ?? "…"}</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>{project?.name ?? "검수"}</h1>
          <p className="muted">
            이 프로젝트의 데이터셋마다 최신 라벨(작업 중이 있으면 작업 중)의 문제 수입니다. 문제가 많은 데이터셋이 먼저 나오고(끌어서 순서를 바꿀
            수 있음), 누르면 그 버전의 검수 화면이 열립니다. 다른 버전은 거기서 고릅니다.
          </p>
        </div>
        <div className="head-actions">
          <OrderReset order={order} />
          <LayoutSwitch value={layout} onChange={setLayout} />
        </div>
      </div>
      <ReviewStats totals={board ? totalsOf(datasets) : undefined} />
      {!board && <p className="muted">불러오는 중…</p>}
      {board && datasets.length === 0 && <div className="card empty">이 프로젝트에는 검사할 데이터셋 버전이 없습니다.</div>}
      <Sortable ids={datasets.map(datasetId)} onMove={(ids) => order.move(ids, datasets.map(datasetId))}>
        <div className={`card-grid review-grid${layoutClass(layout)}`}>
          {datasets.map((c) => (
            <SortItem key={c.dataset.id} id={c.dataset.id}>
              <DatasetReviewCard card={c} />
            </SortItem>
          ))}
        </div>
      </Sortable>
    </>
  );
}

function DatasetReviewCard({ card: c }: { card: ReviewCard }) {
  return (
    <a className="data-card data-card-link review-card" href={`#/review/${c.release.id}`}>
      <Collage shots={c.collage} colorOf={classColor} title={c.flagged_shots ? "검사에 걸린 이미지" : undefined} />
      <div className="data-card-body">
        <div className="data-card-title">
          <span className="with-grip">
            <SortHandle />
            <strong title={c.dataset.name}>{c.dataset.name}</strong>
            <StarButton id={c.dataset.id} name={c.dataset.name} />
          </span>
          {c.release.draft && <span className="tag accent">작업 중</span>}
        </div>
        <div className="muted small">
          {c.release.draft ? `${c.release.base}에서 고친 것 ${c.release.edited}` : c.release.version} · 이미지 {c.items.toLocaleString()}
        </div>
        {c.checked && c.groups ? (
          <>
            <ReviewCounts groups={c.groups} />
            <div
              className="card-line muted small"
              title={[`규칙 검사 ${c.computed_at ? timeAgo(c.computed_at) : ""}`, ...c.checks.map((k) => `${k.title} ${k.images.toLocaleString()}장`)].join("\n")}
            >
              <span className="ellipsis">
                {c.checks.length > 0
                  ? c.checks
                      .slice(0, 2)
                      .map((k) => `${k.title} ${k.images.toLocaleString()}`)
                      .join(" · ") + (c.checks.length > 2 ? ` 외 ${c.checks.length - 2}` : "")
                  : "규칙 검사에 걸린 이미지 없음"}
              </span>
              {c.computed_at && <span className="card-when">{timeAgo(c.computed_at)}</span>}
            </div>
          </>
        ) : (
          <div className="muted small">이미지가 많아 아직 검사하지 않았습니다. 누르면 검사합니다.</div>
        )}
        <ModelCheck evaluation={c.evaluation} />
      </div>
    </a>
  );
}

/** A dataset card's last 모델로 검사하기: which model and when on one line, what it found as three counts under it. */
function ModelCheck({ evaluation: e }: { evaluation: ReviewCard["evaluation"] }) {
  if (!e)
    return (
      <div className="review-model">
        <div className="card-line muted small">
          <Icon name="box" size={12} />
          모델 검사 전
        </div>
      </div>
    );
  const name = e.model ? `${e.model.name} v${e.model.version}` : "모델";
  return (
    <div className="review-model">
      <div className="card-line small" title={`${name}로 검사 · 이미지 ${e.images.toLocaleString()}장 · ${timeAgo(e.created_at)}`}>
        <Icon name="box" size={12} />
        <span className="muted">모델 검사</span>
        {e.model && <MiddleCut text={e.model.name} />}
        <span className="card-when muted">
          {e.model && `v${e.model.version} · `}
          {timeAgo(e.created_at)}
        </span>
      </div>
      <div className="card-sums">
        {(Object.keys(MODEL) as Mistake[]).map((m) => {
          const n = e[m] ?? 0;
          return (
            <span key={m} className={n ? "" : "zero"} title={`${MODEL[m].title}: ${MODEL[m].hint}`}>
              <strong className="num">{n.toLocaleString()}</strong> {MODEL[m].short}
            </span>
          );
        })}
        {e.fit != null && (
          <span className={e.fit ? "" : "zero"} title={`${FIT.title}: ${FIT.hint}`}>
            <strong className="num">{e.fit.toLocaleString()}</strong> {FIT.short}
          </span>
        )}
      </div>
    </div>
  );
}

/** A long name cut in the middle when it does not fit, so its end stays: od_mlops_e…-yolov8s-custom. The end is from the
 * first - _ . or space that leaves at most 16 characters (the last 12 when there is none). */
function MiddleCut({ text }: { text: string }) {
  if (text.length <= 20) return <span className="ellipsis">{text}</span>;
  let cut = Math.max(1, text.length - 12);
  for (let i = Math.max(1, text.length - 16); i < text.length; i++)
    if ("-_. ".includes(text[i])) {
      cut = i;
      break;
    }
  return (
    <span className="middle-cut">
      <span>{text.slice(0, cut)}</span>
      <span>{text.slice(cut)}</span>
    </span>
  );
}

/** One version's checks: the images each found, to fix or hand out. The dataset's other versions are a pick away. */
function ReviewPage({ releaseId, basis }: { releaseId: string; basis?: string }) {
  const { projects } = useProject();
  const { data: release, error } = usePolling(() => api<ReleaseInfo>(`/releases/${releaseId}`), 0, [releaseId]);
  const projectId = release?.project_id ?? "";
  const datasetId = release?.dataset.id ?? "";
  const { data: tree } = usePolling(
    () => (projectId ? api<TreeDataset[]>(`/projects/${projectId}/datasets`) : Promise.resolve([] as TreeDataset[])),
    30000,
    [projectId],
  );
  useInProject(projectId);
  // This dataset's versions to check: its work in progress (where fixes go) first, then its versions, newest first.
  const choices = useMemo(
    () =>
      (tree ?? [])
        .filter((d) => d.id === datasetId)
        .flatMap((d) =>
          d.releases
            .filter((r) => !r.deleted_at && r.status !== "building")
            .map((r) => ({ id: r.id, label: r.status === "draft" ? `작업 중 · 고친 것 ${r.edited ?? 0}` : r.version })),
        ),
    [tree, datasetId],
  );
  if (error && !release) return <div className="error">{error}</div>;
  const project = projects?.find((p) => p.id === projectId);
  const title = release ? (release.status === "draft" ? "작업 중" : release.version) : "";

  return (
    <>
      <nav className="page-crumbs">
        <AllProjects page="review">검수</AllProjects>
        {project?.folder && <span>{project.folder}</span>}
        {projectId ? <a href={`#/review/project/${projectId}`}>{project?.name ?? "프로젝트"}</a> : <span>…</span>}
        <strong>{release ? `${release.dataset.name} ${title}` : "…"}</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>검수</h1>
          <p className="muted">
            라벨이 빠졌거나(미라벨) 틀렸을(오라벨) 이미지를 찾습니다. 규칙 검사는 모델 없이 바로 되고, 모델 평가나 오토라벨이 있으면 그 모델이
            본 것도 더합니다. 찾은 이미지는 눌러서 바로 고치거나 라벨링 묶음으로 사람에게 맡깁니다.
          </p>
        </div>
      </div>
      <div className="filters review-picker">
        <label className="project-picker">
          <span className="eyebrow">{release ? `${release.dataset.name} 버전` : "버전"}</span>
          <select value={releaseId} onChange={(e) => (window.location.hash = `#/review/${e.target.value}${basis ? `/${basis}` : ""}`)} aria-label="버전">
            {!choices.some((c) => c.id === releaseId) && <option value={releaseId}>{title || "…"}</option>}
            {choices.map((c) => (
              <option key={c.id} value={c.id}>
                {c.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <ReviewRelease releaseId={releaseId} basis={basis} />
    </>
  );
}

/** What is looked at in a version, carried to its work in progress (작업 중에서 이어서 검수). */
let carried: {
  to: string;
  op: string;
  byRun: boolean;
  confs: Partial<Record<ConfKind, number>>;
  withInside: boolean;
  boxConf: number | null;
  classIou: number | null;
  picks: Pick[];
} | null = null;

/** ``basis``: the 오토라벨 run the address names (from its page): opened on what it found, its images only. */
function ReviewRelease({ releaseId, basis }: { releaseId: string; basis?: string }) {
  const { data: release, refresh: refreshRelease } = usePolling(() => api<ReleaseInfo>(`/releases/${releaseId}`), 0, [releaseId]);
  const [watching, setWatching] = useState(false); // an evaluation is going: look again until it ends
  // how sure the model must be: FiftyOne's until moved from a model card's gear (the counts, images, frames follow)
  const [from] = useState(() => (carried?.to === releaseId ? carried : null)); // come here from the version it is based on
  useEffect(() => {
    carried = null;
  }, []);
  const [confs, setConfs] = useState<Partial<Record<ConfKind, number>>>(from?.confs ?? {});
  const [withInside, setWithInside] = useState(from?.withInside ?? true); // 박스가 어긋난 라벨: also where one box lies in the other
  const [boxConf, setBoxConf] = useState<number | null>(from?.boxConf ?? null); // ... how sure the model must be of its box
  const [classIou, setClassIou] = useState<number | null>(from?.classIou ?? null); // 클래스가 다를 수 있는 라벨: the IoU
  const [confTuning, setConfTuning] = useState<ConfKind | null>(null); // the card whose confidence dialog is open
  const confQuery = (params: URLSearchParams) => {
    if (confs.extra != null) params.set("conf", String(confs.extra));
    if (confs.reclass != null) params.set("reclass_conf", String(confs.reclass));
    if (confs.missed != null) params.set("missed_iou", String(confs.missed));
    if (confs.shifted != null) params.set("box_iou", String(confs.shifted));
    if (!withInside) params.set("box_inside", "false");
    if (boxConf != null) params.set("box_conf", String(boxConf));
    if (classIou != null) params.set("class_iou", String(classIou));
  };
  // the box checks' thresholds moved here (the rest at their defaults): duplicate:0.9,tiny:5
  const [ruleLimits, setRuleLimits] = useState<Record<string, number>>({});
  const rulesParam = Object.entries(ruleLimits)
    .map(([check, value]) => `${check}:${value}`)
    .join(",");
  // the basis: an evaluation of a model, or an 오토라벨 run
  const [op, setOp] = useState(basis ?? from?.op ?? "");
  const [byRun, setByRun] = useState(Boolean(basis) || Boolean(from?.byRun));
  const [onlyRun, setOnlyRun] = useState(Boolean(basis)); // 이번 오토라벨만 보기
  const [doubt, setDoubt] = useState(0); // from how doubtful on its findings count
  const runQuery = (params: URLSearchParams, findings: boolean) => {
    if (findings && doubt > 0) params.set("least", RUN_ORDER.map((c) => `${c}:${doubt}`).join(","));
    if (onlyRun) params.set("only_run", "true");
  };
  const limitQuery = (() => {
    const params = new URLSearchParams();
    if (byRun) {
      if (op) params.set("basis", op);
      runQuery(params, true);
    } else confQuery(params);
    if (rulesParam) params.set("rules", rulesParam);
    const text = params.toString();
    return text ? `?${text}` : "";
  })();
  const [tuning, setTuning] = useState<string | null>(null); // the box check whose threshold dialog is open
  const { data: summary, error, refresh } = usePolling(
    () => api<Summary>(`/releases/${releaseId}/qa${limitQuery}`),
    watching ? 4000 : 0,
    [releaseId, limitQuery],
  );
  const [choosing, setChoosing] = useState(false);
  // The evaluation started here; ``ended`` once its job is over and the summary has been read again since.
  const [started, setStarted] = useState<{ id: string; job_id: string; ended?: boolean } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => setWatching(!!started || (summary?.pending.length ?? 0) > 0 || Boolean(summary?.run?.judging) || Boolean(summary?.filling)), [started, summary]);
  const wasFilling = useRef(false); // worked out by now: the list is in its new order
  useEffect(() => {
    if (!summary) return;
    if (wasFilling.current && !summary.filling) void refreshItems();
    wasFilling.current = Boolean(summary.filling);
  }, [summary]);
  // The evaluation started here ended: show its view, or why it gave none.
  useEffect(() => {
    if (!started || !summary) return;
    if (summary.evaluations.some((e) => e.id === started.id)) {
      goBy(started.id, false);
      setStarted(null);
      return;
    }
    if (summary.pending.some((p) => p.id === started.id)) return;
    // Listed neither way: the summary may be older than the start. Ask the job itself.
    void api<{ status: string; error: string | null }>(`/jobs/${started.job_id}`).then((job) => {
      if (job.status === "queued" || job.status === "running") return; // still going: the next look shows it
      if (!started.ended) {
        setStarted({ ...started, ended: true }); // over: read the summary once more before saying anything
        void refresh();
        return;
      }
      setStarted(null);
      setFailed(
        job.status === "succeeded"
          ? "평가는 끝났지만 이미지별 예측을 남기지 않아 모델 기준으로 쓸 수 없습니다(템플릿의 평가 코드가 bm.log_predictions를 부르지 않음)."
          : `평가가 끝나지 못했습니다: ${job.error ?? STATUS_LABEL[job.status] ?? job.status}`,
      );
    });
  }, [started, summary]);
  // 모델 박스가 더 맞는 라벨: what other models say too of the images this evaluation saw (not for a run as the basis)
  const hasFit = !byRun && Boolean(release) && !["classify", "segment"].includes(release?.task ?? "detect");
  const fit = useFit(releaseId, op, hasFit && Boolean(summary?.evaluations.some((e) => e.id === op)), summary, () => void refreshItems());
  const [fitting, setFitting] = useState(false); // its gear's dialog
  // The checks picked: one by a click, more with Ctrl (⌘) or Shift held. ``pick``: the first, for what one shows.
  const [picks, setPicks] = useState<Pick[]>(from?.picks ?? []);
  const pick = picks[0] ?? null;
  const multi = picks.length > 1;
  const isPicked = (p: Pick) => picks.some((q) => pickKey(q) === pickKey(p));
  const choose = (p: Pick, e?: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }) => {
    if (e && (e.ctrlKey || e.metaKey || e.shiftKey)) {
      setPicks((was) => (was.some((q) => pickKey(q) === pickKey(p)) ? was.filter((q) => pickKey(q) !== pickKey(p)) : [...was, p]));
    } else setPicks([p]);
  };
  /** Take another basis; the cards only the last one had are let go. */
  const goBy = (id: string, run: boolean) => {
    setOp(id);
    setByRun(run);
    if (!run) setOnlyRun(false);
    setBoxConf(null);
    setConfs(({ missed, shifted }) => ({ ...(missed != null && { missed }), ...(shifted != null && { shifted }) })); // a score means another thing to another model
    setPicks((was) => was.filter((p) => p.kind === "rule" || (run ? p.mistake in RUN_CHECKS : p.mistake in MODEL || p.mistake === "fit")));
  };
  const { page, setPage, pageSize, setPageSize } = usePaging();
  const listTop = useRef<HTMLDivElement>(null); // the pager above the images: the one under them brings it back
  const [viewing, setViewing] = useState<number | null>(null);
  const [making, setMaking] = useState(false);
  const [tidying, setTidying] = useState(false); // 한 번에 정리: the dialog
  const [tidied, setTidied] = useState(0); // runs done here: what is listed of them is read again
  useEffect(() => {
    if (!summary || byRun || summary.evaluations.some((e) => e.id === op)) return;
    // no model has checked it: what an 오토라벨 run found, the one in the work in progress first
    const run = summary.runs.find((r) => r.in_draft) ?? summary.runs[0];
    if (summary.evaluations.length) setOp(summary.evaluations[0].id);
    else if (run && !summary.pending.length) goBy(run.id, true);
  }, [summary, op]);
  // Open on the check with the most images, so there is something to look at right away.
  useEffect(() => {
    if (pick || !summary) return;
    if (byRun) {
      if (!summary.run || summary.run.judging) return; // its cards come first
      const first = RUN_ORDER.find((c) => summary.run!.checks[c].images > 0);
      if (first) return setPicks([{ kind: "model", mistake: first }]);
    }
    const best = [...summary.checks].sort((a, b) => b.images - a.images)[0];
    if (best && best.images > 0) setPicks([{ kind: "rule", id: best.id }]);
  }, [summary, pick]);
  const [showLetBe, setShowLetBe] = useState(false); // the images someone judged right, instead
  useEffect(() => setShowLetBe(false), [picks, op]);
  // The found images narrowed like the dataset screen's: split, label state, class, site, camera, file name.
  const [filter, setFilter] = useState<ItemFilter>({});
  const [showBoxes, setShowBoxes] = useState(true); // the thumbnails' label boxes
  const narrowed = Object.values(filter).filter((v) => v?.length).length;
  const setOne = (key: keyof ItemFilter, value: string | string[]) => setFilter((f) => ({ ...f, [key]: value || undefined }));
  const query = useMemo(() => {
    if (!pick) return "";
    const params = new URLSearchParams();
    if (multi) {
      // several checks: the images any of them found (each image once), each marked by what found it
      params.set("picks", picks.map(pickKey).join(","));
      if (byRun ? op && (onlyRun || picks.some((p) => p.kind === "model")) : picks.some((p) => p.kind === "model") && op) {
        params.set("suspect", op);
        if (byRun) runQuery(params, true);
        else confQuery(params);
        if (picks.some((p) => p.kind === "model" && p.mistake === "fit")) fit.params(params);
      }
      if (rulesParam) params.set("rules", rulesParam);
    } else if (pick.kind === "rule") {
      params.set("check", pick.id);
      if (ruleLimits[pick.id] != null) params.set("rules", rulesParam);
      if (byRun && onlyRun && op) {
        params.set("suspect", op);
        runQuery(params, false);
      }
    } else if (op) {
      params.set("suspect", op);
      params.set("mistake", pick.mistake);
      if (byRun) runQuery(params, true);
      else confQuery(params);
      if (pick.mistake === "fit") fit.params(params);
    }
    if (showLetBe && !multi) params.set("let_be", "true");
    for (const [key, value] of Object.entries(filter)) {
      if (Array.isArray(value)) for (const one of value) params.append(key, one);
      else if (value) params.set(key, key === "split" && value === "none" ? "" : value);
    }
    return params.toString();
  }, [picks, op, byRun, onlyRun, doubt, showLetBe, filter, confs, withInside, ruleLimits, fit.key]);
  useEffect(() => setPage(0), [query]);
  const { data: items, refresh: refreshItems } = usePolling(
    () => (query ? api<ItemPage>(`/releases/${releaseId}/items?${query}&offset=${page * pageSize}&limit=${pageSize}`) : Promise.resolve(null)),
    0,
    [releaseId, query, page, pageSize],
  );

  if (error && !summary)
    return (
      <div className="error">
        {error}
        {byRun && (
          <button className="link small" onClick={() => goBy("", false)}>
            오토라벨 없이 보기
          </button>
        )}
      </div>
    );
  if (!summary || !release) return <CheckProgress releaseId={releaseId} />;
  const classes = release.label_space.classes;
  const colorOf = colorFor(classes);
  const task = release.task ?? "detect";
  const evaluation = byRun ? undefined : summary.evaluations.find((e) => e.id === op);
  const run = byRun ? summary.runs.find((r) => r.id === op) : undefined;
  const ran = byRun && summary.run?.id === op ? summary.run : null;
  const wordsOf = (m: Mistake | RunCheck | "fit") => (m === "fit" ? FIT : byRun ? RUN_CHECKS[m] : MODEL[m as Mistake]);
  const byFit = !multi && pick?.kind === "model" && pick.mistake === "fit";
  const rule = pick?.kind === "rule" && !multi ? summary.checks.find((c) => c.id === pick.id) : undefined;
  // what of the checks picked can be put right at once (an 오토라벨 run's findings are gone through in the image view)
  const bulk = picks.map(pickKey).filter((key) => key in BULK && (!byRun || key.startsWith("rule:")));
  const bulkKind = byFit ? ("fit" as const) : rule?.id === "duplicate" ? ("duplicate" as const) : bulk.length > 0 ? ("checks" as const) : null;
  const titleOf = (p: Pick) => (p.kind === "rule" ? (summary.checks.find((c) => c.id === p.id)?.title ?? p.id) : wordsOf(p.mistake).title);
  const titles: Record<string, string> = Object.fromEntries(picks.map((p) => [pickKey(p), titleOf(p)]));
  const title = picks.map(titleOf).join(" + ");
  // several checks: the images more than one found are listed once (100 + 100 with 20 in both: 180)
  const countOf = (p: Pick) => (p.kind === "rule" ? (summary.checks.find((c) => c.id === p.id)?.images ?? 0) : p.mistake === "fit" ? (fit.view?.images ?? 0) : ran ? ran.checks[p.mistake].images : (evaluation?.[p.mistake as Mistake] ?? 0));
  // what someone judged right for the check in view: listed apart
  const letBeCount = multi ? 0 : rule ? rule.let_be : pick?.kind !== "model" ? 0 : pick.mistake === "fit" ? (fit.view?.let_be ?? 0) : ran ? ran.checks[pick.mistake].let_be : evaluation ? evaluation[`${pick.mistake as Mistake}_let_be`] : 0;
  const total = items?.total ?? 0;
  const overlap = multi && !narrowed && items ? Math.max(0, picks.reduce((n, p) => n + countOf(p), 0) - total) : 0;
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const card = (key: string, name: string, hint: string, count: number, active: boolean, onClick: (e: React.MouseEvent) => void) => (
    <button key={key} className={`check-card ${active ? "active" : ""} ${count ? "" : "zero"}`} onClick={onClick} title={hint}>
      <span className="check-count">{count.toLocaleString()}</span>
      <span className="check-body">
        <span className="check-title">{name}</span>
        <span className="muted small">{hint}</span>
        <span className="check-meta">
          <TrustTag level="mid" why="규칙으로 찾은 것: 걸린 이미지를 보고 판단하세요" />
        </span>
      </span>
    </button>
  );
  // A model's check is not worked out on the spot like the rules: it needs an evaluation, started from here.
  const going = summary.pending[0];
  // the confidence that suits this model, from how often it is right against the labels: for both cards at once
  const best = evaluation?.precision.best ?? null;
  const takesBest = !!best && summary.rule?.conf === best.conf && summary.rule?.reclass_conf === best.conf;
  const modelCard = (m: Mistake) => {
    const count = evaluation ? evaluation[m] : null;
    const active = isPicked({ kind: "model", mistake: m });
    const rule = summary.rule;
    if (count != null && rule) {
      const key = CONF_KEY[m];
      const two = SECOND[m];
      const moved = rule[key] !== rule.defaults[key] || (two && rule[two.key] !== rule.defaults[two.key]) || (m === "shifted" && !withInside);
      const words = (of: Record<ConfKey, number>) => [CONF_WORDS[m].shown(of[key]), two?.shown(of[two.key])].filter(Boolean).join(" · ");
      return (
        <div key={m} className="check-card-wrap">
          {modelButton(m, count, active)}
          <button
            className={`icon-btn card-gear ${moved ? "moved" : ""}`}
            onClick={() => setConfTuning(m)}
            title={`기준 설정 (지금 ${words(rule)}${moved ? `, 기본 ${words(rule.defaults)}` : ""})`}
            aria-label={`${MODEL[m].title} 기준 설정`}
          >
            <Icon name="settings" size={14} />
          </button>
        </div>
      );
    }
    return modelButton(m, count, active);
  };
  const modelButton = (m: Mistake, count: number | null, active: boolean) => {
    return (
      <button
        key={m}
        className={`check-card model-check ${active ? "active" : ""} ${count ? "" : "zero"} ${count == null ? "waiting" : ""}`}
        onClick={(e) => (count == null ? !going && setChoosing(true) : choose({ kind: "model", mistake: m }, e))}
        title={MODEL[m].hint}
      >
        <span className="check-count">{count != null ? count.toLocaleString() : <Icon name={going ? "clock" : "box"} size={18} />}</span>
        <span className="check-body">
          <span className="check-title">{MODEL[m].title}</span>
          <span className="muted small">
            {count != null
              ? m === "shifted" && evaluation && evaluation.shifted_inside > 0
                ? `${MODEL[m].hint}. 이 가운데 ${evaluation.shifted_inside.toLocaleString()}장은 한쪽이 다른 쪽에 들어 있음(가려진 물체를 그리는 기준 차이일 수 있음)`
                : MODEL[m].hint
              : going
                ? `${going.model ? `${going.model.name} v${going.model.version}` : "모델"} 평가 중 — 끝나면 셉니다`
                : "모델이 있어야 셉니다. 눌러서 모델로 검사"}
          </span>
          <span className="check-meta">
            {count != null && summary.rule && <TrustTag {...trustOf(m, summary.rule, evaluation?.precision)} />}
            {count != null && byScore(m) && best && summary.rule && (
              <span className="tag" title={bestWords(best)}>
                {summary.rule[CONF_KEY[m]] === best.conf ? "추천값 씀" : `추천 ${best.conf}`}
              </span>
            )}
          </span>
        </span>
      </button>
    );
  };
  /** A card of the 오토라벨 run that is the basis. */
  const runCard = (c: RunCheck) => {
    const count = ran && !ran.judging ? ran.checks[c].images : null;
    return (
      <button
        key={c}
        className={`check-card model-check ${isPicked({ kind: "model", mistake: c }) ? "active" : ""} ${count ? "" : "zero"}`}
        onClick={(e) => choose({ kind: "model", mistake: c }, e)}
        title={RUN_CHECKS[c].hint}
      >
        <span className="check-count">{count != null ? count.toLocaleString() : "…"}</span>
        <span className="check-body">
          <span className="check-title">{RUN_CHECKS[c].title}</span>
          <span className="muted small">{RUN_CHECKS[c].hint}</span>
        </span>
      </button>
    );
  };
  const fitCard = (
    <FitCard
      key="fit"
      fit={fit}
      active={isPicked({ kind: "model", mistake: "fit" })}
      waiting={!evaluation}
      going={going ? `${going.model ? `${going.model.name} v${going.model.version}` : "모델"} 평가 중 — 끝나면 셉니다` : ""}
      onPick={(e) => (evaluation ? choose({ kind: "model", mistake: "fit" }, e) : !going && setChoosing(true))}
      onGear={() => setFitting(true)}
    />
  );
  const groupCards = (g: Rule["group"]) =>
    byRun
      ? (["extra", "reclass", "missed", "shifted", "boxes"] as RunCheck[]).filter((c) => (c === "boxes" ? "boxes" : MODEL[c as Mistake].group) === g).map(runCard)
      : [
          ...(Object.keys(MODEL) as Mistake[]).filter((m) => MODEL[m].group === g).map(modelCard),
          ...(hasFit && g === FIT.group ? [fitCard] : []),
        ];
  // Rules above, a model's checks below, in the same three columns: every group's cards share rows, so they line up.
  const rows = (of: (g: Rule["group"]) => number) => Math.max(...GROUPS.map((g) => of(g.id)));
  const ruleRows = rows((g) => summary.checks.filter((c) => c.group === g).length);
  const modelRows = rows((g) => groupCards(g).length);
  const basisName = byRun ? (run?.models.join(", ") || run?.name) : evaluation?.model && `${evaluation.model.name} v${evaluation.model.version}`;
  const bands = {
    rule: { title: "규칙 검사", about: "모델 없이 라벨만 보고 찾음" },
    model: { title: byRun ? "오토라벨 검사" : "모델 검사", about: basisName ? `${basisName}의 예측과 라벨을 비교해서 찾음` : "모델의 예측과 라벨을 비교해서 찾음" },
  };

  const again = () => {
    void refresh();
    void refreshItems();
  };

  return (
    <>
      {release.status === "draft" && summary.draft && (
        <DraftTop
          release={release}
          draft={summary.draft}
          onDone={() => {
            void refreshRelease();
            again();
          }}
        />
      )}
      <p className="muted small">
        {release.dataset.name} {release.status === "draft" ? "작업 중" : release.version} · 이미지 {(release.stats.items ?? 0).toLocaleString()}장 ·
        검사 {timeAgo(summary.computed_at)}
        {!release.fixable && " · 이 버전은 고칠 수 없어 보기만 합니다(고치기는 최신 버전이나 작업 중에서)"}
        <button className="link small" onClick={() => void refresh()}>
          다시 검사
        </button>
        <a className="link small review-to-dataset" href={`#/datasets/${release.id}`} title="이 버전을 데이터셋 탭에서 엽니다">
          데이터셋에서 보기
        </a>
      </p>
      {release.status === "ready" && release.fixable && release.draft && release.draft.edited > 0 && (
        <p className="notice small review-to-draft">
          확정한 버전은 바뀌지 않아서, 여기서 고친 이미지도 이 목록에는 그대로 남습니다. 고친 것은 작업 중에 모입니다(지금{" "}
          {release.draft.edited.toLocaleString()}장). <a
            href={`#/review/${release.draft.id}`}
            onClick={() => (carried = { to: release.draft!.id, op, byRun, confs, withInside, boxConf, classIou, picks })}
          >
            작업 중에서 이어서 검수
          </a>
        </p>
      )}
      <OriginsNotice
        release={release}
        onTaken={() => {
          void refreshRelease();
          again();
        }}
      />
      <MixNotice release={release} />
      <section className="card model-basis">
        <div className="model-basis-head">
          <span className="eyebrow">모델 기준</span>
          {summary.evaluations.length + summary.runs.length > 1 && (
            <select value={op} onChange={(e) => goBy(e.target.value, summary.runs.some((r) => r.id === e.target.value))} aria-label="기준으로 쓸 모델 평가나 오토라벨">
              {summary.evaluations.length > 0 && (
                <optgroup label="모델 평가">
                  {summary.evaluations.map((e) => (
                    <option key={e.id} value={e.id}>
                      {e.model ? `${e.model.name} v${e.model.version}` : "모델"} · {e.release?.version} {e.split} · {e.created_at.slice(0, 10)}
                    </option>
                  ))}
                </optgroup>
              )}
              {summary.runs.length > 0 && (
                <optgroup label="오토라벨">
                  {summary.runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name || r.models.join(", ")} · {whenAt(r.created_at)}
                      {r.in_draft ? " · 작업 중에 넣음" : ""}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          )}
          <span className="spacer" />
          <button className="small" onClick={() => setChoosing(true)}>
            <Icon name="box" size={13} /> {summary.evaluations.length ? "다른 모델로 검사" : "모델로 검사하기"}
          </button>
        </div>
        {byRun ? (
          <>
            {run && (
              <div className="model-basis-line">
                <strong className="ellipsis">{run.models.join(", ") || run.name}</strong>
                <span className="muted small">
                  {run.name && run.models.length > 0 && `${run.name} · `}이미지 {run.images.toLocaleString()}장에 돌림 · {timeAgo(run.created_at)}
                  {run.by && ` · ${run.by}`}
                  {run.kind === "engine" && (
                    <>
                      {" "}
                      · <a href={`#/autolabel/run/${run.id}`}>오토라벨 기록</a>
                    </>
                  )}
                </span>
              </div>
            )}
            <div className="model-basis-line run-basis">
              <button className={`chip ${onlyRun ? "active" : ""}`} aria-pressed={onlyRun} onClick={() => setOnlyRun(!onlyRun)} title="이 오토라벨이 라벨을 달았거나 찾은 것이 있는 이미지만 셉니다. 규칙 검사도 그 이미지에서만 셉니다">
                {onlyRun && <Icon name="check" size={12} />} 이번 오토라벨만 보기
              </button>
              <span className="small run-doubts">
                <span className="muted">의심</span>
                <span className="segmented" role="radiogroup" aria-label="얼마나 의심스러운 것부터 셀지">
                  {DOUBTS.map(([value, text, about]) => (
                    <button key={value} type="button" className={doubt === value ? "active" : ""} aria-pressed={doubt === value} onClick={() => setDoubt(value)} title={about}>
                      {text}
                    </button>
                  ))}
                </span>
              </span>
            </div>
            {ran?.judging && (
              <div className="run-judging small">
                <span className="muted num">
                  지금 라벨과 맞춰 보는 중 {ran.judging.done.toLocaleString()} / {ran.judging.total.toLocaleString()}장. 끝나면 셉니다
                </span>
                <progress value={ran.judging.done} max={ran.judging.total || 1} />
              </div>
            )}
          </>
        ) : evaluation && summary.filling ? (
          <div className="run-judging small">
            <span className="muted num">
              바뀐 라벨과 맞춰 세는 중 {summary.filling.done.toLocaleString()} / {summary.filling.total.toLocaleString()}장. 끝나면 숫자와 목록이 지금 라벨대로 바뀝니다
            </span>
            <progress value={summary.filling.done} max={summary.filling.total || 1} />
          </div>
        ) : evaluation ? (
          <div className="model-basis-line">
            <ModelName model={evaluation.model} />
            <span className="muted small">
              {evaluation.release?.version} {evaluation.split} 이미지 {evaluation.images.toLocaleString()}장을 평가 · {timeAgo(evaluation.created_at)}
            </span>
            {best && (
              <span className="small model-best" title={SPARSE_NOTE}>
                {bestWords(best)}
                {evaluation.precision.sparse && <span className="muted"> · 라벨이 많이 빠졌을 수 있어 참고만</span>}{" "}
                <button
                  className="link small"
                  onClick={() =>
                    setConfs(({ extra: _, reclass: __, ...rest }) => (takesBest ? rest : { ...rest, extra: best.conf, reclass: best.conf }))
                  }
                  title={'"라벨이 없는 물체"와 "클래스가 다를 수 있는 라벨"의 신뢰도를 함께 바꿉니다(이 화면에서만)'}
                >
                  {takesBest ? "기본값으로" : `추천값 쓰기 (${best.conf})`}
                </button>
              </span>
            )}
          </div>
        ) : (
          summary.pending.length === 0 && (
            <p className="muted small">
              아직 모델로 검사하지 않았습니다. "모델로 검사하기"에서 이 데이터셋에 맞는 모델(같은 태스크 · 클래스)을 고르면, 모델이 찾았는데 라벨이
              없는 물체와 라벨은 있는데 모델이 못 찾은 것도 셉니다.
            </p>
          )
        )}
        {summary.pending.map((p) => (
          <div key={p.id} className="model-basis-line pending">
            <span className="badge badge-running">
              <i />
              {p.status === "running" ? "평가 중" : "대기"}
            </span>
            <ModelName model={p.model} />
            <span className="muted small">
              {p.split} · {timeAgo(p.created_at)} 시작 · 끝나면 여기에 기준으로 나옵니다
            </span>
          </div>
        ))}
        {failed && <div className="error small">{failed}</div>}
        <CheckHistory releaseId={releaseId} nudge={summary} />
      </section>
      {byRun && <div className="run-cards">{(["fresh", "unsure"] as RunCheck[]).map(runCard)}</div>}
      <div className="check-groups" style={{ gridTemplateRows: `auto auto repeat(${ruleRows}, auto) auto repeat(${modelRows}, auto)` }}>
        {(["rule", "model"] as const).map((band) => (
          <div key={band} className={`check-band ${band}`} style={{ gridRow: band === "rule" ? 2 : ruleRows + 3 }}>
            <strong>{bands[band].title}</strong> <span className="muted small">{bands[band].about}</span>
          </div>
        ))}
        {GROUPS.map((g, column) => (
          <section key={g.id} className="check-group" style={{ gridRow: `1 / span ${ruleRows + modelRows + 3}`, gridColumn: column + 1 }}>
            <header>
              <strong>{g.title}</strong> <span className="muted small">{g.hint}</span>
            </header>
            <div className="check-band-own small muted">{bands.rule.title}</div>
            {summary.checks
              .filter((c) => c.group === g.id)
              .map((c, at) => (
                <div key={c.id} className="check-card-wrap" style={{ gridRow: at + 3 }}>
                  {card(c.id, c.title, c.hint, c.images, isPicked({ kind: "rule", id: c.id }), (e) => choose({ kind: "rule", id: c.id }, e))}
                  {c.levels && (
                    <button
                      className={`icon-btn card-gear ${c.limit !== c.default ? "moved" : ""}`}
                      onClick={() => setTuning(c.id)}
                      title={`기준 설정 (지금 ${thresholdText(c.id, c.limit ?? 0)}${c.limit !== c.default ? `, 기본 ${thresholdText(c.id, c.default ?? 0)}` : ""})`}
                      aria-label={`${c.title} 기준 설정`}
                    >
                      <Icon name="settings" size={14} />
                    </button>
                  )}
                </div>
              ))}
            <div className="check-band-own small muted">{bands.model.title}</div>
            {groupCards(g.id).map((one, at) => (
              <div key={one.key} className="check-cell" style={{ gridRow: ruleRows + 4 + at }}>
                {one}
              </div>
            ))}
          </section>
        ))}
      </div>
      <p className="muted small check-multi-hint">
        Ctrl(⌘)이나 Shift를 누른 채 카드를 누르면 여러 검사를 함께 봅니다(여러 검사에 걸린 이미지는 한 번만).
        {multi && (
          <button className="link small" onClick={() => setPicks(picks.slice(0, 1))}>
            하나만 보기
          </button>
        )}
      </p>

      {pick && (
        <section className="check-results">
          <div className="check-results-head">
            <h2>
              {title}
              {showLetBe && " · 문제 없음으로 둔 것"} <span className="muted">{total.toLocaleString()}장{narrowed ? " (거른 것)" : ""}</span>
              {overlap > 0 && <span className="muted small"> · 여러 검사에 함께 걸린 {overlap.toLocaleString()}장은 한 번만</span>}
              {onlyRun && <span className="muted small"> · 이번 오토라벨만</span>}
              {picks.some((p) => p.kind === "model") && !byFit && evaluation?.model && (
                <span className="muted small model-of">
                  {" "}
                  · {evaluation.model.name} v{evaluation.model.version} 기준
                </span>
              )}
            </h2>
            <span className="spacer" />
            {(letBeCount > 0 || showLetBe) && (
              <button className="link small" onClick={() => setShowLetBe(!showLetBe)}>
                {showLetBe ? "걸린 것 보기" : `문제 없음으로 둔 것 ${letBeCount.toLocaleString()}장`}
              </button>
            )}
            {total > 0 && (
              <ListDownload
                path={`/releases/${release.id}/items/list?${query}`}
                name={`${release.dataset.name}-${release.status === "draft" ? "작업중" : release.version}-검수-${title}${showLetBe ? "-문제없음" : ""}`}
              />
            )}
            {release.fixable && total > 0 && !showLetBe && rule?.id === "duplicate" && (
              <button onClick={() => setTidying(true)} title="겹친 박스 중 하나만 남기고 나머지를 모두 지웁니다. 먼저 미리 보여 줍니다">
                <Icon name="wand" size={13} /> 한 번에 정리
              </button>
            )}
            {release.fixable && total > 0 && !showLetBe && byFit && (fit.view?.opinions.length ?? 0) > 1 && (
              <button onClick={() => setTidying(true)} title="여러 모델이 같게 그린 박스로 라벨의 박스를 모두 바꿉니다. 먼저 미리 보여 줍니다">
                <Icon name="wand" size={13} /> 한 번에 바꾸기
              </button>
            )}
            {release.fixable && total > 0 && !showLetBe && bulkKind === "checks" && (
              <button onClick={() => setTidying(true)} title="걸린 라벨을 검사마다 정해진 대로 한 번에 고칩니다. 먼저 미리 보여 주고, 뒤에 되돌릴 수 있습니다">
                <Icon name="wand" size={13} /> 한 번에 고치기
              </button>
            )}
            {release.fixable && total > 0 && !showLetBe && (
              <button onClick={() => setMaking(true)} title="찾은 이미지를 일감으로 나눠 사람에게 맡깁니다">
                <Icon name="edit" size={13} /> 라벨링 묶음으로 만들기
              </button>
            )}
          </div>
          {byFit && <FitBar fit={fit} onGear={() => setFitting(true)} />}
          {bulkKind && (release.fixable || release.status === "draft") && (
            <TidyRuns kind={bulkKind} releaseId={releaseId} inDraft={release.status === "draft"} nudge={tidied} onUndone={again} />
          )}
          <div className="review-grid-bar">
            <ReviewFilters release={release} filter={filter} onChange={setOne} onClear={() => setFilter({})} />
            {items?.items.some((i) => marksOf(i)) && (
              <span className="found-key muted small">
                <i /> 걸린 것
                {items.items.some((i) => marksOf(i)?.model.length) && (
                  <>
                    <i className="model" /> 모델이 본 박스
                  </>
                )}
              </span>
            )}
            {task !== "classify" && (
              <label className="check inline-check" title="썸네일에 라벨 박스를 그릴지">
                <input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
                라벨
              </label>
            )}
          </div>
          {total > 0 && (
            <Pager page={page} pages={pages} onGo={setPage} pageSize={pageSize} onPageSize={setPageSize} innerRef={listTop} />
          )}
          {items && items.items.length === 0 && <div className="card empty">찾은 이미지가 없습니다.</div>}
          <div className="thumb-grid medium">
            {items?.items.map((item, i) => (
              <button key={item.id} className="thumb" onClick={() => setViewing(page * pageSize + i)}>
                <span className="thumb-image">
                  {item.thumb_url ? (
                    <Shot
                      shot={{ url: item.thumb_url, width: item.width, height: item.height, boxes: item.boxes, hidden: item.hidden }}
                      colorOf={colorOf}
                      task={task}
                      boxes={showBoxes}
                      marks={marksOf(item)}
                    />
                  ) : (
                    <Icon name="images" size={22} />
                  )}
                  {item.fixed && release.status !== "draft" && (
                    <span className="fixed-mark" title="작업 중에서 고친 이미지 (이 버전은 그대로)">
                      <Icon name="edit" size={11} />
                    </span>
                  )}
                  <span className="split-dot" style={{ background: SPLIT_COLOR[item.split] }} title={SPLIT_LABEL[item.split] ?? item.split} />
                </span>
                <span className="thumb-name" title={item.file_name}>
                  {item.file_name}
                </span>
                <Found item={item} pick={pick} words={pick.kind === "model" ? wordsOf(pick.mistake) : null} titles={multi ? titles : null} />
              </button>
            ))}
          </div>
          {pages > 1 && (items?.items.length ?? 0) > 0 && (
            <Pager page={page} pages={pages} onGo={setPage} pageSize={pageSize} onPageSize={setPageSize} bottom top={listTop} />
          )}
        </section>
      )}

      {viewing != null && items && (
        <ItemViewer
          releaseId={releaseId}
          filterQuery={query}
          start={viewing}
          total={total}
          colorOf={colorOf}
          classes={classes}
          task={task}
          checkOp={picks.some((p) => p.kind === "model") && run?.kind !== "engine" ? op : undefined}
          atHand={run?.kind !== "engine" ? op || undefined : undefined}
          run={run && (onlyRun || picks.some((p) => p.kind === "model")) ? runBasis(run, picks, doubt) : undefined}
          qaTitle={title}
          qaCheck={multi ? undefined : pick?.kind === "rule" ? pick.id : pick?.mistake}
          qaTitles={titles}
          qaLetBe={showLetBe && !multi}
          onSaved={() => {
            void refresh();
            void refreshItems();
            if (release.status !== "draft") void refreshRelease(); // the first fix starts the work in progress
          }}
          onClose={() => setViewing(null)}
        />
      )}
      {tuning &&
        (() => {
          const rule = summary.checks.find((c) => c.id === tuning);
          return rule ? (
            <RuleThreshold
              rule={rule}
              onChange={(value) => {
                setRuleLimits((was) => {
                  const next = { ...was };
                  if (value == null || value === rule.default) delete next[rule.id];
                  else next[rule.id] = value;
                  return next;
                });
              }}
              onClose={() => setTuning(null)}
            />
          ) : null;
        })()}
      {confTuning && summary.rule && evaluation && (
        <ConfThreshold
          kind={confTuning}
          rule={summary.rule}
          evaluation={evaluation}
          withInside={withInside}
          onInside={setWithInside}
          onSecond={(value) => {
            const kept = value === summary.rule?.defaults[confTuning === "reclass" ? "class_iou" : "box_conf"] ? null : value;
            if (confTuning === "reclass") setClassIou(kept);
            else setBoxConf(kept);
          }}
          filling={summary.filling}
          onChange={(value) =>
            setConfs((was) => {
              const next = { ...was };
              if (value == null || value === summary.rule?.defaults[CONF_KEY[confTuning]]) delete next[confTuning];
              else next[confTuning] = value;
              return next;
            })
          }
          onClose={() => setConfTuning(null)}
        />
      )}
      {choosing && (
        <CheckWithModel
          release={release}
          done={[
            ...summary.evaluations.map((e) => ({
              model_id: e.model?.id ?? "",
              words: `${e.release?.version ?? ""} ${e.split} · ${e.created_at.slice(0, 10)}`,
              going: false,
            })),
            ...summary.pending.map((p) => ({ model_id: p.model?.id ?? "", words: `${p.split} · 지금 검사 중`, going: true })),
          ]}
          onClose={() => setChoosing(false)}
          onStarted={(started) => {
            setChoosing(false);
            setFailed(null);
            setStarted(started);
            void refresh();
          }}
        />
      )}
      {fitting && fit.view && <FitSettings fit={fit} onClose={() => setFitting(false)} />}
      {tidying && bulkKind && (
        <TidyDialog
          kind={bulkKind}
          picks={bulk}
          names={titles}
          releaseId={releaseId}
          query={query}
          inDraft={release.status === "draft"}
          onClose={() => setTidying(false)}
          onDone={() => {
            setTidying(false);
            setTidied((n) => n + 1);
            void refresh();
            void refreshItems();
          }}
        />
      )}
      {making && pick && (
        <NewSetDialog
          release={release}
          filter={{
            ...Object.fromEntries(Object.entries(filter).map(([k, v]) => [k, k === "split" && v === "none" ? "" : v])),
            ...(multi
              ? { picks: picks.map(pickKey), ...(onlyRun || picks.some((p) => p.kind === "model") ? { suspect: op } : {}) }
              : pick.kind === "rule"
                ? { check: pick.id, ...(onlyRun ? { suspect: op } : {}) }
                : { suspect: op, mistake: pick.mistake }),
            ...Object.fromEntries([...new URLSearchParams(limitQuery)].filter(([k]) => k !== "basis")), // at the thresholds set here, as the list
            ...(picks.some((p) => p.kind === "model" && p.mistake === "fit") ? fit.asked : {}),
          }}
          filtered={total}
          describe={title}
          onClose={() => setMaking(false)}
        />
      )}
    </>
  );
}

const runBasis = (run: RunChoice, picks: Pick[], doubt: number): RunBasis => ({
  id: run.id,
  name: run.name || run.models.join(", "),
  picks: picks.flatMap((p) => (p.kind === "model" ? [p.mistake as RunCheck] : [])),
  least: Object.fromEntries(RUN_ORDER.map((c) => [c, doubt])),
});

/** At the top of the work in progress: what it changed, what nobody has looked at yet, and making it a version. */
function DraftTop({ release, draft, onDone }: { release: ReleaseInfo; draft: { edited: number; left: number }; onDone: () => void }) {
  const [confirming, setConfirming] = useState(false);
  const added = release.draft?.added_classes ?? [];
  const changed = draft.edited > 0 || added.length > 0;
  return (
    <div className="card draft-top">
      <span>
        <strong>작업 중</strong>{" "}
        {changed ? (
          <>
            · 바뀐 이미지 <strong className="num">{draft.edited.toLocaleString()}</strong>장{added.length > 0 && ` · 더한 클래스 ${added.join(", ")}`}
            {draft.left > 0 ? (
              <span title="오토라벨이 넣은 라벨이나 애매한 박스가 있고, 아직 아무도 보지 않은 이미지입니다. 다 보지 않아도 확정할 수 있습니다">
                {" "}
                · 확인할 것 <strong className="num">{draft.left.toLocaleString()}</strong>장
              </span>
            ) : null}
          </>
        ) : (
          <span className="muted">· 바뀐 이미지가 없습니다</span>
        )}
      </span>
      {changed && (
        <button className="primary" onClick={() => setConfirming(true)}>
          버전으로 확정
        </button>
      )}
      {confirming && release.draft && (
        <ConfirmDraft
          release={release}
          onClose={() => setConfirming(false)}
          onDone={() => {
            setConfirming(false);
            onDone();
          }}
        />
      )}
    </div>
  );
}

/** What the checks found on an image, for its thumbnail: labels, and the boxes a model drew. */
function marksOf(item: ItemPage["items"][number]) {
  const each = item.qa ? [item.qa] : Object.values(item.qa_by ?? {});
  // with ``ious`` each of the model's boxes stands beside a label; without, it is what was found (no label there)
  const model = each.filter((f) => f.ious).flatMap((f) => f.predicted ?? []);
  const alone = each.filter((f) => !f.ious).flatMap((f) => f.predicted ?? []);
  const found = [...(item.marks ?? []), ...alone];
  return found.length ? { found, model } : undefined;
}

/** One line under a thumbnail: how many the check found there, and the most telling thing about them. The whole of it is
 * a hover away; which ones they are shows on the picture. */
function Found({ item, pick, words, titles }: { item: ItemPage["items"][number]; pick: Pick; words: { short: string } | null; titles: Record<string, string> | null }) {
  if (titles) {
    const keys = Object.keys(item.qa_by ?? {});
    return (
      <span className="thumb-meta thumb-found" title={keys.map((k) => `${titles[k] ?? k}: ${item.qa_by?.[k]?.note ?? ""}`).join("\n")}>
        <span className="cut">{keys.map((k) => titles[k] ?? k).join(" · ")}</span>
      </span>
    );
  }
  const f = item.qa;
  if (!f) return <span className="thumb-meta" />;
  if (pick.kind === "rule")
    return (
      <span className="thumb-meta thumb-found" title={f.note}>
        <span className="cut">{f.note}</span>
      </span>
    );
  const n = f.boxes.length + (f.ious ? 0 : (f.predicted?.length ?? 0));
  // the first is the one the model is surest of
  const least = f.ious?.length ? `신뢰도 ${(f.scores?.[0] ?? 0).toFixed(2)} · IoU ${f.ious[0].toFixed(2)}` : "";
  const detail = pick.mistake === "shifted" ? least : pick.mistake === "missed" ? "" : f.note;
  return (
    <span className="thumb-meta thumb-found" title={f.note}>
      <span>
        {words?.short} <strong>{n}</strong>
      </span>
      {detail && <span className="muted cut">{detail}</span>}
    </span>
  );
}

/** The dataset screen's filters over the images a check found: split, label state, class, site, camera, name. */
function ReviewFilters({
  release,
  filter,
  onChange,
  onClear,
}: {
  release: ReleaseInfo;
  filter: ItemFilter;
  onChange: (key: keyof ItemFilter, value: string | string[]) => void;
  onClear: () => void;
}) {
  const stats = release.stats;
  const splits = Object.keys(stats.splits ?? {}).sort();
  const narrowed = Object.values(filter).some((v) => v?.length);
  const picked = (value?: string | string[]) => (value ? [value].flat() : []);
  return (
    <div className="filters review-filters">
      <select value={filter.split ?? ""} onChange={(e) => onChange("split", e.target.value)} aria-label="split">
        <option value="">모든 split</option>
        {splits.map((name) => (
          <option key={name || "none"} value={name === "" ? "none" : name}>
            {SPLIT_LABEL[name] ?? name}
          </option>
        ))}
      </select>
      <select value={filter.state ?? ""} onChange={(e) => onChange("state", e.target.value)} aria-label="라벨 상태">
        <option value="">모든 라벨 상태</option>
        {Object.entries(STATE_LABEL).map(([id, label]) => (
          <option key={id} value={id} title={STATE_HELP[id]}>
            {STATE_HINT[id] ? `${label} · ${STATE_HINT[id]}` : label}
          </option>
        ))}
      </select>
      {/* what it narrows is the findings of these classes (a flagged label of one of them, the model's missed or
          extra object of one of them), not the images that hold them */}
      <ClassFilter
        classes={release.label_space.classes}
        picked={(filter.classes ?? "").split(",").filter(Boolean).map(Number)}
        onChange={(ids) => onChange("classes", ids.join(","))}
        hint="고른 클래스의 라벨이 걸린 것만 보입니다(그 클래스가 들어 있는 이미지 전부가 아니라)."
      />
      {(stats.sites?.length ?? 0) > 0 && (
        <NameFilter label="사이트" all="모든 사이트" picked={picked(filter.site)} onChange={(names) => onChange("site", names)} options={stats.sites?.map((name) => ({ name }))} />
      )}
      {(stats.cameras?.length ?? 0) > 0 && (
        <NameFilter
          label={stats.frames ? "영상" : "카메라"}
          all={stats.frames ? "모든 영상" : "모든 카메라"}
          picked={picked(filter.camera)}
          onChange={(names) => onChange("camera", names)}
          load={() => api<NameOption[]>(`/releases/${release.id}/cameras`)}
        />
      )}
      <input value={filter.q ?? ""} onChange={(e) => onChange("q", e.target.value)} placeholder="파일 이름에 포함…" aria-label="파일 이름" />
      {narrowed && (
        <button className="link small" onClick={onClear}>
          필터 지우기
        </button>
      )}
    </div>
  );
}

/** How a box check's threshold reads: IoU as is, pixels, a share of the image as a percentage. */
function thresholdText(check: string, value: number): string {
  if (check === "tiny") return `${value}px`;
  if (check === "huge") return `${+(value * 100).toFixed(1)}%`;
  return value.toFixed(2);
}

const RULE_RANGES: Record<string, { min: number; max: number; step: number; what: string }> = {
  duplicate: { min: 0.5, max: 0.99, step: 0.01, what: "같은 클래스 두 박스의 IoU가 이 값 이상" },
  class_overlap: { min: 0.5, max: 0.99, step: 0.01, what: "다른 클래스 두 박스의 IoU가 이 값 이상" },
  tiny: { min: 1, max: 16, step: 1, what: "박스의 가로나 세로가 이 픽셀 미만" },
  huge: { min: 0.8, max: 0.99, step: 0.01, what: "박스가 이미지 넓이의 이 비율 이상" },
};

/**
 * A box check's threshold, set from its card's gear: a slider, the count at each level (a level is clicked to take
 * it), and back to the default. The card, the images and their frames count at it on the spot; it lasts while this
 * version is open here (nothing is saved for anyone else).
 */
function RuleThreshold({ rule, onChange, onClose }: { rule: Rule; onChange: (value: number | null) => void; onClose: () => void }) {
  const range = RULE_RANGES[rule.id];
  const [value, setValue] = useState(rule.limit ?? rule.default ?? range.min);
  useEffect(() => {
    if (value === rule.limit) return;
    const timer = window.setTimeout(() => onChange(value), 250);
    return () => window.clearTimeout(timer);
  }, [value]);
  if (!range || rule.levels == null) return null;
  return (
    <Modal title={`${rule.title} · 기준`} onClose={onClose} plain>
      <p className="muted small">{range.what}이면 걸립니다. 바꾸면 카드 · 이미지 목록 · 노란 테두리가 바로 이 값으로 다시 셉니다(이 화면에서만).</p>
      <CheckPicture check={rule.id as Drawn} value={value} />
      <label className="rule-threshold">
        <input
          type="range"
          min={range.min}
          max={range.max}
          step={range.step}
          value={value}
          onChange={(e) => setValue(Number(e.target.value))}
          aria-label={`${rule.title} 기준`}
        />
        <strong className="num">{thresholdText(rule.id, value)}</strong>
        <span className="muted small">걸린 이미지 {rule.images.toLocaleString()}장</span>
      </label>
      <table className="threshold-levels small">
        <tbody>
          <tr>
            <th>기준별 이미지 수</th>
            {rule.levels.map(([level, count]) => (
              <td key={level}>
                <button className={`level ${level === rule.limit ? "on" : ""}`} onClick={() => setValue(level)}>
                  <span className="muted">{thresholdText(rule.id, level)}</span>
                  <strong className="num">{count.toLocaleString()}</strong>
                </button>
              </td>
            ))}
          </tr>
        </tbody>
      </table>
      <div className="modal-actions">
        {rule.default != null && rule.limit !== rule.default && (
          <button
            type="button"
            className="push-left"
            onClick={() => {
              setValue(rule.default as number);
              onChange(null);
            }}
          >
            기본값으로 ({thresholdText(rule.id, rule.default)})
          </button>
        )}
        <button type="button" className="primary" onClick={onClose}>
          닫기
        </button>
      </div>
    </Modal>
  );
}

const percent = (v: number) => `${Math.floor(v * 100)}%`;
/** What the evaluation says of a threshold (one of its ``points``). */
const precisionAt = (p: Precision, v: number) => p.points.find(([conf]) => Math.abs(conf - v) < 0.005) ?? null;
const bestWords = (b: NonNullable<Precision["best"]>) =>
  `이 모델은 신뢰도가 ${b.conf} 이상이면 약 ${percent(b.precision)}가 라벨과 맞음 (라벨의 ${percent(b.recall)}를 찾음)`;
const SPARSE_NOTE =
  "평가할 때 라벨과 견준 값입니다. 라벨이 덜 달렸거나 박스가 많이 어긋난 데이터에서는 맞게 찾은 것도 틀린 것으로 세어 실제보다 낮게 나옵니다.";

/**
 * How far a model card's findings can be trusted to be label mistakes, by its threshold: the surer the model must be
 * (라벨이 없는 물체, 클래스가 다를 수 있는 라벨: right 90% of the time just over it 높음, 70% 보통; where that is not known 0.9
 * and up 높음, 0.7 and up 보통); 물체가 없거나 아닐 수 있는 라벨 always 낮음; 박스가 어긋난 라벨 보통 from 0.8 up, else 낮음.
 */
function trustOf(
  kind: Mistake,
  rule: { conf: number; reclass_conf: number; missed_iou: number; box_iou: number; box_conf: number },
  precision?: Precision,
): { level: Trust; why: string } {
  if (kind === "shifted")
    return {
      // (held against a third model: about half of those from 0.8 up were the label's mistake, a quarter of all)
      level: rule.box_iou <= 0.7 && rule.box_conf >= 0.8 ? "mid" : "low",
      why: `모델의 박스가 틀렸거나, 가려진 물체를 그리는 기준이 다른 것도 섞입니다: 두 박스를 보고 판단하세요. 모델의 신뢰도가 높을수록 라벨이 틀렸을 가능성이 크니 앞에서부터 보세요`,
    };
  if (kind === "missed") {
    // always low: a label the model did not find is as often the model's miss as a wrong label, whatever the IoU
    return { level: "low", why: "모델이 못 찾은 라벨은 모델이 놓친 것도 많이 섞입니다: 걸린 이미지를 보고 판단하세요" };
  }
  const v = kind === "extra" ? rule.conf : rule.reclass_conf;
  // how often this model is right from there up says more than the number itself (against labels with objects left
  // out it comes out too low: then only the number)
  // just over the threshold, where the least sure of what it finds lies
  const right = precision && !precision.sparse ? precisionAt(precision, v)?.[3] : null;
  if (right != null) {
    const said = `이 모델이 신뢰도 ${v}쯤으로 찾은 것은 약 ${percent(right)}가 라벨과 맞았습니다`;
    if (right >= 0.9) return { level: "high", why: `${said}: 라벨 실수일 가능성이 큽니다` };
    return right >= 0.7 ? { level: "mid", why: `${said}: 모델의 실수도 섞입니다` } : { level: "low", why: `${said}: 모델의 실수가 많이 섞입니다` };
  }
  const level: Trust = v >= 0.9 ? "high" : v >= 0.7 ? "mid" : "low";
  const why = {
    high: `모델의 신뢰도가 ${v} 이상인 것만 셉니다: 라벨 실수일 가능성이 큽니다`,
    mid: `모델의 신뢰도가 ${v} 이상인 것을 셉니다: 모델의 실수도 섞입니다`,
    low: `모델의 신뢰도가 ${v} 이상인 것을 셉니다: 모델의 실수가 많이 섞입니다`,
  }[level];
  return { level, why };
}

const CONF_WORDS: Record<ConfKind, { what: string; of: string; min: number; max: number; shown: (v: number) => string }> = {
  extra: {
    what: "라벨이 없는 자리에서 모델의 신뢰도가 이 값 이상인 물체를 셉니다.",
    of: "신뢰도별 이미지 수",
    min: 0.25,
    max: 0.99,
    shown: (v) => `신뢰도 ${v.toFixed(2)} 이상`,
  },
  reclass: {
    what: "라벨과 모델 박스가 같은 물체인데(IoU) 모델은 다른 클래스라고 하는(신뢰도) 라벨을 셉니다.",
    of: "신뢰도별 이미지 수",
    min: 0.25,
    max: 0.99,
    shown: (v) => `신뢰도 ${v.toFixed(2)} 이상`,
  },
  missed: {
    what: "모델의 어떤 박스와도 IoU가 이 값에 못 미치는 라벨을 셉니다. 낮추면 근처에 모델 박스가 아예 없는 라벨만 남습니다.",
    of: "IoU별 이미지 수",
    min: 0.01,
    max: 0.99,
    shown: (v) => `IoU ${v.toFixed(2)} 미만`,
  },
  shifted: {
    what: "라벨과 모델 박스가 같은 물체인데 IoU가 이 값에 못 미치는 라벨을 셉니다. 테두리마다 2픽셀(큰 이미지는 긴 변의 1/640)까지는 봐주어 작은 물체가 억울하게 걸리지 않습니다.",
    of: "IoU별 이미지 수",
    min: 0.1,
    max: 0.95,
    shown: (v) => `IoU ${v.toFixed(2)} 미만`,
  },
};
/** The other setting of the checks that have two. */
const SECOND: Partial<Record<ConfKind, { key: "box_conf" | "class_iou"; levels: "box_confs" | "class_ious"; of: string; about: string; shown: (v: number) => string }>> = {
  shifted: {
    key: "box_conf",
    levels: "box_confs",
    of: "신뢰도별 이미지 수",
    about: "모델의 신뢰도가 높을수록 라벨이 틀렸을 가능성이 커서 높은 것부터 보여 줍니다. 올리면 볼 이미지는 크게 줄지만 놓치는 것도 늘어납니다.",
    shown: (v) => `신뢰도 ${v.toFixed(2)} 이상`,
  },
  reclass: {
    key: "class_iou",
    levels: "class_ious",
    of: "IoU별 이미지 수",
    about: "낮추면 옆에 붙은 다른 물체와 짝지어지는 것이 섞입니다. 같은 물체여도 IoU가 0.95를 넘는 박스는 많지 않아, 걸린 것이 너무 적으면 0.7~0.9로 낮춰 보세요.",
    shown: (v) => `IoU ${v.toFixed(2)} 이상`,
  },
};

/**
 * How sure the model must be for one model card — of an object no label has (라벨이 없는 물체, ``conf``) or of
 * another class on a label (클래스가 다를 수 있는 라벨, ``reclass_conf``) — set from that card's gear. Moving it counts
 * again on the spot — the card, the images and their frames — and the counts at every level are laid out, so what it
 * changes is seen before choosing it (a level is clicked to take it). It lasts while this version is open here.
 */
function ConfThreshold({
  kind,
  rule,
  evaluation,
  withInside,
  onInside,
  onSecond,
  filling,
  onChange,
  onClose,
}: {
  kind: ConfKind;
  rule: ModelRule;
  evaluation: Summary["evaluations"][number];
  withInside: boolean; // 박스가 어긋난 라벨: also where one box lies in the other
  onInside: (on: boolean) => void;
  onSecond: (value: number | null) => void; // the other setting, of a check that has two
  filling?: Summary["filling"];
  onChange: (conf: number | null) => void;
  onClose: () => void;
}) {
  const key = CONF_KEY[kind];
  const [value, setValue] = useState(rule[key]);
  // the slider moves freely; the count follows once it rests
  useEffect(() => {
    if (value === rule[key]) return;
    const timer = window.setTimeout(() => onChange(value), 300);
    return () => window.clearTimeout(timer);
  }, [value]);
  const two = SECOND[kind];
  const [other, setOther] = useState(two ? rule[two.key] : 0);
  useEffect(() => {
    if (!two || other === rule[two.key]) return;
    const timer = window.setTimeout(() => onSecond(other), 300);
    return () => window.clearTimeout(timer);
  }, [other]);
  const words = CONF_WORDS[kind];
  const { best, sparse } = evaluation.precision;
  const now = byScore(kind) ? precisionAt(evaluation.precision, value) : null;
  return (
    <Modal title={`${MODEL[kind].title} · 기준`} onClose={onClose} plain>
      <p className="muted small">{words.what} 바꾸면 카드 · 이미지 목록 · 노란 테두리가 바로 이 값으로 다시 셉니다(이 화면에서만).</p>
      <CheckPicture check={kind} value={value} second={other} />
      <label className="rule-threshold">
        <input
          type="range"
          min={words.min}
          max={words.max}
          step={0.01}
          value={value}
          onChange={(e) => setValue(Number(e.target.value))}
          aria-label={`${MODEL[kind].title} · ${byScore(kind) ? "신뢰도" : "IoU"}`}
        />
        <strong className="num">{words.shown(value)}</strong>
        <TrustTag {...trustOf(kind, { ...rule, [key]: value, ...(two && { [two.key]: other }) }, evaluation.precision)} />
      </label>
      {two && (
        <>
          <label className="rule-threshold">
            <input
              type="range"
              min={0.5}
              max={0.99}
              step={0.01}
              value={other}
              onChange={(e) => setOther(Number(e.target.value))}
              disabled={Boolean(filling)}
              aria-label={`${MODEL[kind].title} · ${two.key === "box_conf" ? "신뢰도" : "IoU"}`}
            />
            <strong className="num">{two.shown(other)}</strong>
          </label>
          <p className="muted small">
            {filling
              ? `지금 라벨과 맞춰 세는 중입니다 ${filling.done.toLocaleString()} / ${filling.total.toLocaleString()}장. 끝나면 이 막대를 쓸 수 있습니다.`
              : two.about}
          </p>
        </>
      )}
      {byScore(kind) && (
        <div className="threshold-best small">
          {best ? (
            <div>
              <strong>추천 {best.conf}</strong> {bestWords(best)}
              {rule[key] !== best.conf && (
                <button type="button" className="small" onClick={() => setValue(best.conf)}>
                  추천값 쓰기
                </button>
              )}
            </div>
          ) : (
            <div>추천값 없음: 견줄 예측이나 라벨이 적거나, 라벨과 맞는 예측이 반도 안 됩니다.</div>
          )}
          {now && (
            <div>
              지금 값 {value.toFixed(2)}: 약 {percent(now[1])}가 라벨과 맞음 (라벨의 {percent(now[2])}를 찾음)
            </div>
          )}
          <div className="muted">
            점수의 뜻은 모델마다 다릅니다. {SPARSE_NOTE}
            {sparse && " 이 모델은 신뢰도가 가장 높은 것도 라벨과 잘 맞지 않아, 라벨이 많이 빠졌을 수 있습니다: 추천값은 참고만 하세요."}
          </div>
        </div>
      )}
      {kind === "shifted" && (
        <label className="check threshold-inside small">
          <input type="checkbox" checked={withInside} onChange={(e) => onInside(e.target.checked)} />
          <span>
            한쪽이 다른 쪽에 거의 들어 있는 것도 셈
            <span className="muted"> · 가려진 물체를 라벨은 전체로, 모델은 보이는 부분만 그리면 이렇게 됩니다(오류가 아닐 수 있음)</span>
          </span>
        </label>
      )}
      <table className="threshold-levels small">
        <tbody>
          {[kind].map((row) => (
            <tr key={row}>
              <th>{words.of}</th>
              {evaluation.levels[row].map(([level, count]) => (
                <td key={level}>
                  <button className={`level ${level === rule[key] ? "on" : ""}`} onClick={() => setValue(level)} title={`${words.shown(level)}로 세기`}>
                    <span className="muted">{level.toFixed(2)}</span>
                    <strong className="num">{count.toLocaleString()}</strong>
                  </button>
                </td>
              ))}
            </tr>
          ))}
          {two && !filling && (
            <tr>
              <th>{two.of}</th>
              {evaluation[two.levels].map(([level, count]) => (
                <td key={level}>
                  <button className={`level ${level === rule[two.key] ? "on" : ""}`} onClick={() => setOther(level)} title={`${two.shown(level)}으로 세기`}>
                    <span className="muted">{level.toFixed(2)}</span>
                    <strong className="num">{count.toLocaleString()}</strong>
                  </button>
                </td>
              ))}
            </tr>
          )}
        </tbody>
      </table>
      <div className="modal-actions">
        {(rule[key] !== rule.defaults[key] || (two && rule[two.key] !== rule.defaults[two.key])) && (
          <button
            type="button"
            className="push-left"
            onClick={() => {
              setValue(rule.defaults[key]);
              onChange(null);
              if (!two) return;
              setOther(rule.defaults[two.key]);
              onSecond(null);
            }}
          >
            기본값으로 ({[words.shown(rule.defaults[key]), two?.shown(rule.defaults[two.key])].filter(Boolean).join(" · ")})
          </button>
        )}
        <button type="button" className="primary" onClick={onClose}>
          닫기
        </button>
      </div>
    </Modal>
  );
}

interface QaProgress {
  running: boolean;
  step?: "prepare" | "read" | "write";
  done?: number;
  total?: number;
  seconds?: number;
}

/**
 * While a version's label checks run for the first time (a big one takes a while): how far they got, read every
 * second — looking at the labels, reading and judging N / M images with the time left, keeping the results. The
 * checks go on on the Hub whatever this screen does, and are kept.
 */
function CheckProgress({ releaseId }: { releaseId: string }) {
  const { data } = usePolling(() => api<QaProgress>(`/releases/${releaseId}/qa/progress`), 1000, [releaseId]);
  const done = data?.done ?? 0;
  const total = data?.total ?? 0;
  const reading = data?.running && data.step === "read" && total > 0;
  const share = !data?.running ? 0 : data.step === "write" ? 1 : reading ? done / total : 0;
  let words = "검사 준비하는 중…";
  if (data?.running && data.step === "prepare") words = "라벨 살펴보는 중…";
  if (reading) words = `라벨 검사하는 중 · ${done.toLocaleString()} / ${total.toLocaleString()}장 · ${Math.floor(share * 100)}%`;
  if (data?.running && data.step === "write") words = "검사 결과 저장하는 중…";
  if (data && !data.running && total === 0) words = "검사 결과 모으는 중…";
  let left = "";
  if (reading && done > 0 && (data?.seconds ?? 0) >= 2) {
    const seconds = ((total - done) * (data?.seconds ?? 0)) / done;
    left = seconds < 60 ? "1분 안에 끝남" : `약 ${Math.ceil(seconds / 60)}분 남음`;
  }
  return (
    <section className="card check-progress">
      <div className="import-progress">
        <div className="bar">
          <i style={{ width: `${Math.round(share * 100)}%` }} />
        </div>
        <div className="import-progress-line">
          <span className="small">{words}</span>
          {left && <span className="muted small">{left}</span>}
        </div>
      </div>
      <p className="muted small">처음 여는 버전만 이렇게 한 번 검사합니다. 다른 탭으로 가도 검사는 Hub에서 계속되고 결과는 저장됩니다.</p>
    </section>
  );
}

const ENDED_BADLY = ["failed", "canceled", "cancelled"];

/**
 * The model checks of this dataset (its versions with the same classes), newest first: each with how it went, on
 * which server, how long, who started it, the images it had sent there first, and its log — kept after it ends,
 * as a training's are. The newest one failing stays said until another starts.
 */
function CheckHistory({ releaseId, nudge }: { releaseId: string; nudge: unknown }) {
  const [busy, setBusy] = useState(false);
  const { data: rows, refresh } = usePolling(
    () => api<CheckRecord[]>(`/releases/${releaseId}/qa/history`),
    busy ? 4000 : 20000,
    [releaseId],
  );
  useEffect(() => setBusy((rows ?? []).some((r) => r.status === "queued" || r.status === "running")), [rows]);
  useEffect(() => {
    void refresh(); // the summary was read again: a check may have started or ended
  }, [nudge]);
  const [open, setOpen] = useState(false);
  const [log, setLog] = useState<string | null>(null); // the job whose log is shown
  if (!rows || rows.length === 0) return null;
  const last = rows[0];
  const said = (r: CheckRecord) => STATUS_LABEL[r.status] ?? r.status;
  const showLog = (jobId: string | null) => {
    setOpen(true);
    setLog(jobId);
  };
  return (
    <div className="check-history">
      {ENDED_BADLY.includes(last.status) && !open && (
        <div className="check-history-failed small">
          <Badge kind={last.status}>{said(last)}</Badge>
          <span>
            마지막 검사({last.model ? `${last.model.name} v${last.model.version}` : "모델"} · {timeAgo(last.created_at)}):{" "}
            {last.error || last.sent?.error || "끝나지 못했습니다"}
          </span>
          {last.job_id && (
            <button className="link small" onClick={() => showLog(last.job_id)}>
              로그 보기
            </button>
          )}
        </div>
      )}
      <button className="link small check-history-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
        {open ? "▾" : "▸"} 검사 작업 기록 {rows.length}개
      </button>
      {open && (
        <ul className="check-history-list">
          {rows.map((r) => (
            <li key={r.id}>
              <div className="check-history-row">
                <Badge kind={r.status}>{said(r)}</Badge>
                <ModelName model={r.model} />
                <span className="muted small check-history-what">
                  {[
                    r.release?.version,
                    r.splits.join("·"),
                    r.node_name,
                    r.duration_s != null && r.status !== "queued" ? duration(r.duration_s) : "",
                    r.by,
                    timeAgo(r.created_at),
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                  {r.code.trained_with ? ` · ${r.code.version} 코드로` : ""}
                  {r.basis ? ` · 기준 이미지 ${r.images.toLocaleString()}장` : ""}
                </span>
                <span className="spacer" />
                {r.job_id && (
                  <button className="link small" onClick={() => setLog(log === r.job_id ? null : r.job_id)} aria-expanded={log === r.job_id}>
                    {log === r.job_id ? "로그 닫기" : "로그"}
                  </button>
                )}
                <a className="small" href={`#/models/eval/${r.id}`} title="평가 화면: 클래스별 · 다시 실행 · 같은 데이터로 비교">
                  평가 화면
                </a>
              </div>
              {r.sent && (
                <div className={`small check-history-sub ${ENDED_BADLY.includes(r.sent.status) ? "bad-text" : "muted"}`}>
                  이미지를 {r.sent.node_name || "그 서버"}에 먼저 보냄: {STATUS_LABEL[r.sent.status] ?? r.sent.status}
                  {r.sent.duration_s != null ? ` · ${duration(r.sent.duration_s)}` : ""}
                  {r.sent.error ? ` · ${r.sent.error}` : ""}
                </div>
              )}
              {r.status === "queued" && r.wait_reason && <div className="muted small check-history-sub">{r.wait_reason}</div>}
              {r.error && <div className="bad-text small check-history-sub">{r.error}</div>}
              {log === r.job_id && r.job_id && (
                <div className="check-history-log">
                  <LogTail jobId={r.job_id} live={r.status === "queued" || r.status === "running"} open />
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ModelName({ model }: { model: CheckModel | null }) {
  if (!model) return <strong>지운 모델</strong>;
  return (
    <span className="model-name">
      <a href={`#/models/${model.id}`}>
        <strong>
          {model.name} v{model.version}
        </strong>
      </a>
      <span className="tag task-tag">{taskLabel(model.task)}</span>
      {model.aliases.map((a) => (
        <AliasChip key={a} alias={a} />
      ))}
    </span>
  );
}

/**
 * Pick a model to check this version's labels with: only the project's models of the dataset's task whose
 * classes the version has can be picked; the others say why not. The evaluation runs on the version (a work
 * in progress: on its base), over the splits ticked (one basis for all of them), on the server holding the images
 * or one picked (which receives them first).
 */
function CheckWithModel({
  release,
  done,
  onClose,
  onStarted,
}: {
  release: ReleaseInfo;
  // the models this dataset was checked with already (or is being): marked, so one is not run twice by mistake
  done: { model_id: string; words: string; going: boolean }[];
  onClose: () => void;
  onStarted: (op: { id: string; job_id: string }) => void;
}) {
  const { data: choices, error: loadError } = usePolling(() => api<EvalChoices>(`/releases/${release.id}/eval-models`), 0, [release.id]);
  const [model, setModel] = useState("");
  const [picked, setPicked] = useState<string[] | null>(null); // null: not touched yet (every split)
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const usedBy = (id: string) => done.filter((d) => d.model_id === id);
  // the ones not used here yet first
  const fitting = [...(choices?.models.filter((m) => m.fits) ?? [])].sort((a, b) => Number(usedBy(a.id).length > 0) - Number(usedBy(b.id).length > 0));
  const others = choices?.models.filter((m) => !m.fits) ?? [];
  const splits = ["train", "val", "test"].filter((k) => choices?.splits[k]);
  // Every split by default: a label check wants to see as many images as it can.
  const chosenSplits = picked ?? splits;
  const toggleSplit = (k: string) =>
    setPicked(splits.filter((s) => (s === k ? !chosenSplits.includes(k) : chosenSplits.includes(s))));
  const images = chosenSplits.reduce((n, k) => n + (choices?.splits[k] ?? 0), 0);
  useEffect(() => {
    if (!choices) return;
    const fresh = choices.models.find((m) => m.fits && !done.some((d) => d.model_id === m.id));
    setModel((current) => current || (fresh ?? choices.models.find((m) => m.fits))?.id || "");
  }, [choices]);
  const chosen = choices?.models.find((m) => m.id === model);
  const { data: places, error: placesError } = usePlaces(model, "eval", chosen?.fits ? (choices?.evaluate?.id ?? "") : "");
  const place = useEvalPlace(places); // picked again for another model: its own servers

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!choices?.evaluate || !chosen) return;
    setBusy(true);
    setError(null);
    try {
      const op = await api<{ id: string; job_id: string }>(`/models/${chosen.id}/eval`, {
        body: { release_id: choices.evaluate.id, split: chosenSplits[0], splits: chosenSplits, ...place.body },
      });
      onStarted(op);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <Modal title="모델로 검사하기" onClose={onClose}>
      <form onSubmit={submit}>
        <p className="muted">
          고른 모델로 이 데이터셋을 평가해, 모델이 찾았는데 라벨이 없는 물체(미라벨일 수 있음)와 라벨은 있는데 모델이 못 찾은 것(오라벨일 수
          있음)을 셉니다. {taskLabel(choices?.task)} 모델이고 이 버전에 모델의 클래스가 모두 있으면(이름으로 맞춤), 이 데이터셋의 다른
          버전이나 다른 데이터셋 · 다른 프로젝트에서 학습한 모델도 고를 수 있습니다.
          {release.status === "draft" && choices?.evaluate && ` 작업 중은 바탕 버전(${choices.evaluate.version})으로 평가합니다.`}
        </p>
        {loadError && <div className="error">{loadError}</div>}
        {choices && choices.models.length === 0 && (
          <div className="notice">
            이 프로젝트에는 아직 모델이 없습니다. <a href={`#/training/project/${release.project_id}`}>학습</a>을 하면 끝날 때 모델이 등록됩니다.
          </div>
        )}
        {choices && choices.models.length > 0 && fitting.length === 0 && (
          <div className="notice">이 데이터셋을 검사할 수 있는 모델이 없습니다. 아래에서 모델마다 이유를 볼 수 있습니다.</div>
        )}
        {fitting.length > 0 && (
          <div className="eval-choices" role="radiogroup" aria-label="검사할 모델">
            {fitting.map((m) => (
              <label key={m.id} className={`eval-choice ${model === m.id ? "active" : ""}`}>
                <input type="radio" name="model" value={m.id} checked={model === m.id} onChange={() => setModel(m.id)} />
                <ModelName model={m} />
                <span className={`tag relation-${m.relation}`}>{RELATION[m.relation]}</span>
                {usedBy(m.id).length > 0 && (
                  <span
                    className={`tag used-tag ${usedBy(m.id).some((d) => d.going) ? "going" : ""}`}
                    title={`이 데이터셋을 이 모델로 검사한 기록: ${usedBy(m.id)
                      .map((d) => d.words)
                      .join(", ")}`}
                  >
                    {usedBy(m.id).some((d) => d.going) ? "검사 중" : `이미 검사함${usedBy(m.id).length > 1 ? ` ${usedBy(m.id).length}번` : ""}`}
                  </span>
                )}
                <span className="muted small">
                  {m.arch ? `${m.arch} · ` : ""}
                  {METRIC_LABEL[m.metric] ?? m.metric} {metric(m.value)} · {timeAgo(m.created_at)}
                  {m.relation !== "same_version" && m.trained.dataset
                    ? ` · 학습: ${m.relation === "other_project" ? `${m.trained.project} · ` : ""}${m.trained.dataset} ${m.trained.version}`
                    : ""}
                </span>
              </label>
            ))}
          </div>
        )}
        {others.length > 0 && (
          <details className="eval-others">
            <summary className="muted small">쓸 수 없는 모델 {others.length}개</summary>
            {others.map((m) => (
              <div key={m.id} className="eval-choice disabled">
                <ModelName model={m} />
                <span className="muted small">{m.why}</span>
              </div>
            ))}
          </details>
        )}
        {fitting.length > 0 && (
          <fieldset className="eval-splits">
            <legend>평가할 부분</legend>
            {splits.map((k) => (
              <label key={k} className="check-line">
                <input type="checkbox" checked={chosenSplits.includes(k)} onChange={() => toggleSplit(k)} />
                {k} <span className="muted small">{(choices?.splits[k] ?? 0).toLocaleString()}장</span>
              </label>
            ))}
            <span className="muted small">
              {chosenSplits.length > 1
                ? `${chosenSplits.join(" · ")} ${images.toLocaleString()}장을 차례로 평가해 한 기준으로 봅니다`
                : chosenSplits.length === 0
                  ? "하나 이상 고르세요"
                  : ""}
            </span>
          </fieldset>
        )}
        {chosen?.fits && chosen.warning && (
          <div className={`notice small ${chosen.relation === "same_dataset" ? "" : "warn"}`} role="alert">
            {chosen.warning}
          </div>
        )}
        {chosen && usedBy(chosen.id).length > 0 && (
          <div className="notice small warn" role="alert">
            {usedBy(chosen.id).some((d) => d.going)
              ? "이 모델로 지금 이 데이터셋을 검사하고 있습니다. 끝나면 모델 기준에 나옵니다."
              : `이 모델로 이미 검사했습니다(${usedBy(chosen.id)
                  .map((d) => d.words)
                  .join(", ")}). 다시 하면 결과가 하나 더 생기니, 라벨을 많이 고친 뒤 다시 볼 때만 하세요.`}
          </div>
        )}
        {chosen?.fits && chosen.classes > 0 && chosen.classes < release.label_space.classes.length && (
          <div className="notice small">
            이 버전의 클래스 {release.label_space.classes.length}개 가운데 모델이 아는 {chosen.classes}개만 검사합니다. 나머지 클래스의 라벨은 이
            검사에 나오지 않습니다.
          </div>
        )}
        {chosen?.fits && <EvalPlaceFields places={places} error={placesError} place={place} />}
        {chosen?.trained_on && chosenSplits.includes("train") && (
          <div className="notice small">
            이 모델이 학습한 이미지입니다. 모델이 라벨을 그대로 외웠을 수 있어 틀린 라벨을 덜 찾습니다. 다른 데이터로 학습한 모델이나 val로 보면 더
            잘 드러납니다.
          </div>
        )}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button
            className="primary"
            disabled={busy || !chosen?.fits || chosenSplits.length === 0 || !choices?.evaluate || !place.ready}
          >
            검사 시작
          </button>
        </div>
      </form>
    </Modal>
  );
}
