export interface Project {
  id: string;
  name: string;
  /** The tasks of its datasets, oldest dataset first (a project has none of its own). */
  tasks: string[];
  task: string; // the first of them
  folder: string;
  settings: { template?: string };
  releases: number;
  items: number;
}

export interface TreeRelease {
  id: string;
  version: string;
  status: "building" | "ready" | "draft";
  items: number;
  label_space: string;
  created_at: string;
  deleted_at: string | null;
  mixed?: boolean; // 학습 데이터 고르기: picked from other datasets by a rule
  edited?: number; // the work in progress: how many images it changed
  review?: { recorded: boolean; open: number | null } | null; // 검수: a record kept on confirming, flagged images left
}

export interface TreeDataset {
  id: string;
  name: string;
  task: string;
  releases: TreeRelease[];
}

export interface LabelClass {
  id: number;
  name: string;
  color?: string | null; // set on the classes tab; otherwise an automatic colour
  keypoints?: string[]; // keypoint (pose) projects: the points' names …
  skeleton?: number[][]; // … and the limbs between them (0-based pairs)
}

/** The keypoints after a pose label's box: [x, y, visibility] each (0 not labelled, 1 hidden, 2 seen). */
export function keypointsOf(box: number[]): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (let i = 5; i + 2 < box.length; i += 3) out.push([box[i], box[i + 1], box[i + 2]]);
  return out;
}

/** What became of the places to hide a folder lists (hidden.json) when it was imported, or, without a list, of those
 * the version before had. */
export interface HiddenListed {
  put?: number; // places put in …
  put_images?: number; // … on so many images
  unmatched?: number; // images it lists that the folder does not have
  unmatched_places?: number;
  unmatched_examples?: string[];
  bad?: number; // places not written as they should be
  bad_examples?: string[];
  unread?: number; // places of images that could not be read
  twice?: number; // places of an image the folder has twice, of the one not used
  unnamed?: number; // of a class the version does not have: put in without a name
  unnamed_examples?: string[];
  kept?: number; // no list: places the version before had for the same images
  kept_images?: number;
  not_read?: string; // the node's version, too old to read a list
}

/** What became of a folder's list of cameras, sites … (image_info.csv) when it was imported, or of one put onto a version. */
export interface InfoListed {
  images?: number; // that got something of it
  rows?: number;
  words?: string[]; // what did not fit, a line each
  not_read?: string; // the node's version, too old to read a list
}

/** How images are picked: any of them, or evenly over the groups they are in. */
export type PickBy = "random" | "camera" | "site" | "folder" | "label_source";

/** What a mix (학습 데이터 고르기) took of one dataset. */
export interface MixSource {
  dataset: string;
  name: string;
  release: string;
  version: string;
  newest: boolean; // the rule takes the newest version (else this one for good)
  from: Record<string, number>; // images there were to pick from, by the split they go to
  taken: Record<string, number>;
  background?: number; // of those for training, with nothing to find in them
  cameras: number;
  films?: boolean; // its cameras are the videos the images were taken from
  pick?: PickBy; // how they were picked (versions of before: not said, evenly over cameras)
  groups?: number; // over how many groups
  no_camera?: number; // of no camera known: not held to the limit of a camera
  no_group?: number; // the same of another group
  asked?: Record<string, number>; // by split, where fewer could be taken than asked for: how many were
  left: Record<string, number>;
}

/** At most so many images or a share (0..1) of them, and at most so many of one group (or camera). */
export interface MixLimit {
  images?: number;
  share?: number;
  per_group?: number;
  per_camera?: number;
}

/** The rule of one dataset, as the Hub takes it. */
export interface MixRule {
  dataset: string;
  release?: string; // "" the newest version
  filter?: Record<string, string | string[]>;
  takes?: Record<string, string>; // its split → the split it goes to
  pick?: PickBy; // none: a rule of before there was a choice, evenly over cameras
  limits?: Record<string, MixLimit>;
  background?: number;
}

export interface MixAgainst {
  release: string;
  version: string;
  added: number;
  removed: number;
  relabelled: number;
}

/** Labels fixed in the versions of a mix itself, and what becomes of them (``words``, as asked for). */
export interface MixEdits {
  release: string; // the version they are in
  version: string;
  images: number;
  put: number; // can go into the dataset the image is from …
  going: number; // … and do, as asked for
  waiting: number; // in its work in progress already
  overlap: number; // its labels were changed there too
  blocked: number;
  kept: number;
  cannot: number; // of a class the datasets have not
  words: string[];
}

export interface MixOutcome {
  items: number;
  background?: { images: number; of: number }; // of those for training
  edits?: MixEdits;
  boxes: number;
  splits: Record<string, number>;
  sources: MixSource[];
  notes?: string[];
  capped?: string[]; // of the notes, those the row of a dataset says already
  sample?: PickedImage[]; // some of the images it would take
  against?: MixAgainst;
  release_id?: string;
}

export interface PickedImage {
  id: number;
  dataset: string;
  file_name: string;
  thumb_url: string;
}

/** What a dataset has to pick from: by split, the images of each finished version someone looked at. */
export interface PickFrom {
  dataset: string;
  copy: boolean; // all of its images are in the other datasets
  releases: { id: string; splits: Record<string, number> }[];
}

/** What a version's images can be picked evenly over. */
export interface PickGroups {
  images: number;
  films: boolean;
  groups: { by: Exclude<PickBy, "random">; groups: number; images: number }[];
}

/** On a version made by a rule: the rule, and what came of it. */
export interface MixRecipe {
  seed: number;
  sources: (MixSource & { rule: MixRule; gone: boolean; newer: { id: string; version: string; created_at: string } | null })[];
  against?: MixAgainst | null;
  from?: { release: string; version: string; gone: boolean } | null; // not the rule's own: made from that one, by hand
  fixed?: number; // images whose labels were fixed here, not (yet) in the dataset they are from
}

export interface ReleaseStats {
  items?: number;
  bytes?: number;
  boxes?: number;
  splits?: Record<string, { items: number; bytes: number }>;
  states?: Record<string, number>;
  classes?: Record<string, { boxes: number; items: number }>;
  sites?: string[];
  cameras?: string[]; // of images taken from videos, the videos
  frames?: { items: number; videos: number }; // images taken from videos
  /** The import that took them: what each video gave, and which were left out and why. */
  video?: {
    source: string;
    settings: { every: number; skip_same: boolean; max_frames: number; start: number; end: number };
    found: number;
    used: number;
    left_out: number;
    videos: { name: string; seconds: number; frames: number; same: number; note?: string }[];
    skipped: { name: string; reason: string }[];
  };
  hidden?: { items: number; places: number }; // images with places to hide (none: left out)
  hidden_list?: HiddenListed; // of an import: what the folder's hidden.json gave
  info_list?: InfoListed; // of an import: what the folder's image_info.csv gave
  came_in?: object; // of an import: what it had to tell (``CameIn`` asks for it in words)
  no_label?: Record<string, number>; // images whose folder had no label file, by label state
  label_sources?: Record<string, number>; // where imported labels came from, as their list says: images of each
  partial?: number; // images labelled for some of the classes only: trainings leave them out
}

/** A dataset's work in progress ("작업 중"): fixed labels not yet made a version. */
export interface DraftInfo {
  id: string;
  base: { id: string; version: string } | null;
  edited: number;
  editors: string[];
  modules?: string[]; // whose labels are in it that nobody decided about
  added_classes?: string[]; // classes its base version has not
  created_at: string;
  /** A newer version came in after it was started: it can be moved onto that one. */
  behind: { id: string; version: string } | null;
}

export interface ReleaseInfo {
  id: string;
  version: string;
  status: "building" | "ready" | "draft";
  note: string;
  digest?: string; // a fingerprint of its content, like a commit hash ("" until it is ready)
  same_as?: { id: string; version: string; dataset: string }[]; // other versions with exactly this content
  created_at: string;
  project_id: string;
  dataset: { id: string; name: string };
  task: string; // the dataset's
  label_space: { id: string; name: string; classes: LabelClass[] };
  base: { id: string; version: string } | null;
  recipe?: MixRecipe | null; // 학습 데이터 고르기: made by a rule from several datasets
  stats: ReleaseStats;
  siblings: { id: string; version: string }[];
  draft: DraftInfo | null; // the dataset's work in progress, whichever version is open
  fixable: boolean; // labels are fixed (and labeling sets made) here: the newest version or the work in progress
}

export interface GridItem {
  id: number;
  file_name: string;
  width: number;
  height: number;
  split: string;
  state: "labelled" | "background" | "unlabelled";
  box_count: number;
  thumb_url: string | null;
  boxes: number[][]; // [class, cx, cy, w, h] as fractions, for drawing over the thumbnail
  hidden?: number[][]; // places to hide, [class or -1, cx, cy, w, h]: painted grey for trainings
  pred?: { labels: number[][]; scores: number[] }; // what the run picked over the grid predicted for it
  fixed?: boolean; // changed in the work in progress
  change?: ChangeCounts & { hidden?: number }; // how: labels added, removed, moved, reclassed against the base version
  check?: { found: number; missed: number; extra: number; reclass?: number; shifted?: number }; // sorted by an evaluation: its mistakes on this image
  set?: { state: SetState; note: string; part: number }; // in a labeling set: how far it got
  // flagged by a label check (검수): which labels, why
  qa?: { check: string } & Flagged;
  // several checks picked (검수): the same by each that found something here, by "rule:<check>" / "model:<mistake>"
  qa_by?: Record<string, Flagged>;
  marks?: number[][]; // the labels those found, for the thumbnail: [class, cx, cy, w, h]
  let_be?: { note: string; by: string | null; at: string }; // judged right for the check in play ("문제 없음")
}

/** What a check found on an image: labels (indices) and why; for 라벨이 없는 물체 the model's boxes (``predicted``) and how
 * sure; for 박스가 어긋난 라벨 both, in one order: each label with the prediction of the same object, how far they overlap
 * and which lies in the other (0 neither, 1 the prediction in the label, 2 the label in the prediction). */
export interface Flagged {
  boxes: number[];
  note: string;
  limit?: number; // a box check's threshold: what it finds can be judged again on the labels as they are now
  predicted?: number[][];
  scores?: number[];
  ious?: number[];
  inside?: number[];
  // 모델 박스가 더 맞는 라벨 (``fit``), by label: how sure (3 · 2 · 1), how far the worst side is off, which of ``names``
  // draw the box alike, why it is set apart
  level?: number[];
  off?: number[];
  who?: number[][];
  names?: string[];
  apart?: string[][];
  covers?: boolean[]; // the prediction takes in another labelled object too: no box to put in the label's place
}

export type SetState = "todo" | "labelled" | "approved" | "rejected";
export const SET_STATE_LABEL: Record<SetState, string> = { todo: "할 일", labelled: "라벨함", approved: "승인", rejected: "돌려받음" };
export type SetColumn = "unassigned" | "labeling" | "review" | "done";

/** A labeling set as listed. */
export interface LabelSetSummary {
  id: string;
  name: string;
  project_id: string;
  dataset: { id: string; name: string } | null;
  release: { id: string; version: string } | null;
  review: boolean;
  part_size: number;
  items: number;
  states: Record<SetState, number>;
  parts: number;
  columns: Record<SetColumn, number>;
  mine: number; // parts given to the viewer (to label or review)
  created_by: string | null;
  created_at: string;
  autolabel: AutolabelStatus | null; // the last 오토라벨 over the set's images
}

/** A labeling set's 오토라벨: a registered model drew labels first; people start from them. */
export interface AutolabelStatus {
  model: { id: string; name: string; version: number } | null;
  keep: number; // predictions below were dropped
  accept: number | null; // images whose predictions all reached it were saved and sent on
  items: number; // images it was asked for
  started_at: string;
  finished_at: string | null;
  result: { images: number; labels: number; accepted: number; empty: number; skipped: number } | null;
  job_id: string | null;
  status: string; // the job's: queued · running · succeeded · failed · canceled
  error: string | null;
}

/** A model offered for 오토라벨, with why it cannot when it cannot. */
export interface AutolabelModel {
  id: string;
  name: string;
  version: number;
  aliases: string[];
  task: string;
  metric: string;
  value: number | null;
  classes: number;
  matched: number; // of its classes, those the dataset has (by name)
  missing: string[];
  problem: string;
  created_at: string;
}

export interface LabelSetPart {
  part: number;
  size: number;
  states: Record<SetState, number>;
  assignee: { id: string; name: string } | null;
  reviewer: { id: string; name: string } | null;
  column: SetColumn;
  next_label: number | null; // index in the part of the first image to label (or sent back)
  next_review: number | null;
}

export interface LabelSetView extends LabelSetSummary {
  instructions: string;
  open_release_id: string | null; // where its images are labelled: the work in progress or the newest version
  unlabelled: number; // images without labels: what 오토라벨 can run over (a set to check labels has none)
  people: { id: string; name: string }[];
  part_list: LabelSetPart[];
  me: string;
}

/** An evaluation that can sort a version's images by likely wrong labels. */
/** The model an evaluation is by. */
export interface CheckModel {
  id: string;
  name: string;
  version: number;
  task: string;
  aliases: string[];
}

export interface ReleaseCheck {
  id: string;
  model: CheckModel | null;
  release: { id: string; version: string } | null;
  split: string;
  created_at: string;
  images: number; // images of this version it measured
  wrong: number; // of those, the ones with a mistake
}

/** What an evaluated model predicted for one image (labels in the version's label form). */
export interface ItemPredictions {
  op_id: string;
  model: { id: string; name: string; version: number } | null;
  split: string;
  evaluated: boolean;
  labels: number[][];
  scores: number[];
  found: number;
  missed: number;
  extra: number;
}

/** A model run whose predictions can be laid over a version's images: an evaluation or a 오토라벨 run. */
export interface PredictionRun {
  op_id: string;
  kind: "eval" | "autolabel";
  model: { id: string; name: string; version: number } | null;
  created_at: string;
  split?: string; // an evaluation's split
  set?: { id: string; name: string } | null; // the labeling set a 오토라벨 run labelled
  keep?: number | null;
  images?: number; // how many images it predicted (the version's list)
  labels?: number[][]; // what it predicted for one image (an image's list)
  scores?: number[];
  same?: [number, number][]; // (prediction, label): its object is labelled, however little the boxes overlap
  pairs?: [number, number, number][]; // (prediction, label, 1: it takes in a neighbour too) of one object each
  found?: number;
  missed?: number;
  extra?: number;
  reclass?: number; // labels whose class the model is sure is another
  shifted?: number; // labels whose box is off the model's of the same object
}

/** A run as the screens name it: od-yolo11n v3 · 평가(val) · 11/19, or … · 오토라벨 · 1차 묶음 · 11/19. */
export function runName(run: PredictionRun, short = false): string {
  const model = run.model ? `${run.model.name} v${run.model.version}` : "모델";
  const what =
    run.kind === "eval" ? `평가${run.split ? `(${run.split})` : ""}` : `오토라벨${run.set?.name && !short ? ` · ${run.set.name}` : ""}`;
  const day = run.created_at ? ` · ${run.created_at.slice(5, 10).replace("-", "/")}` : "";
  return `${model} · ${what}${short ? "" : day}`;
}

export interface ItemPage {
  total: number;
  offset: number;
  limit: number;
  items: GridItem[];
}

export interface Revision {
  id: number;
  rev: number;
  state: string;
  box_count: number;
  source: string;
  origin?: string; // imported: where the labels came from before that, as the folder's list says
  created_at: string;
  label_space: { id: string; name: string; classes: number };
  labelled_classes: string[];
  boxes: number[][];
  hidden: number[][]; // places to hide, [class or -1, cx, cy, w, h]
  classes: LabelClass[];
}

export interface ItemDetail {
  id: number;
  file_name: string;
  width: number;
  height: number;
  bytes: number;
  sha256: string;
  site: string;
  camera: string;
  frame_ms?: number | null; // taken from a video (camera: which): when in it, in milliseconds
  frame_at?: string; // the same as "1:23"; "" for an image of no video
  taken_at?: string; // when it was taken, a wall clock's time; "" not known
  rel_path: string;
  split: string;
  revision_id: number;
  release_label_space_id: string;
  thumb_url: string | null;
  image_url: string | null;
  image_local?: boolean; // false: the original comes from the node that has it
  project_id?: string;
  embedded?: boolean; // it has a vector: 이미지 탐색 can look for similar images
  edit: ItemEdit;
  /** Looked at against another version (``versus``): its labels of the image, in this version's classes. */
  versus?: (Pick<Revision, "boxes" | "hidden"> & { release_id: string; version: string; revision_id: number; gone_classes: LabelClass[] }) | null;
  revisions: Revision[];
  releases: { id: string; dataset: string; version: string; split: string; rev: number | null; current: boolean; draft: boolean }[];
}

/** Whether an image may be fixed where it is open, and the labels a fix starts from. */
export interface ItemEdit {
  allowed: boolean;
  reason: string;
  home?: { id: string; name: string } | null; // of a version picked by a rule: the dataset the image is from
  own?: { origin: string } | null; // its labels were fixed in this dataset, not in the original of that name
  latest: { id: string; version: string } | null;
  draft_id: string | null;
  classes?: LabelClass[]; // to label with: the work in progress may have more than this version
  revision_id: number | null; // the work in progress's labels, else this version's
  fixed: boolean; // fixed in the work in progress (looking at its base version)
  base_revision_id: number | null; // the base version's labels: what a fix is compared with
}

export type ChangeKind = "added" | "removed" | "moved" | "reclassed";
export type ChangeCounts = Record<ChangeKind, number>;
/** The grid's: a kind of change, places to hide, images only here (in), only in the other version (out), in another
 * split, or any change of labels. */
export type ChangeFilter = ChangeKind | "hidden" | "in" | "out" | "split" | "";

/** What a work in progress changed against its base version, like a commit's summary. */
export interface DraftChanges {
  release_id: string;
  base: { id: string; version: string } | null;
  images: number;
  boxes: ChangeCounts; // labels
  images_by_kind: ChangeCounts; // images with at least one such change
  hidden: { added: number; removed: number; images: number }; // places to hide that came and went
  /** Images only in the later version (in), only in the earlier one (out), and in another split. */
  items?: { in: number; out: number; split: number };
  classes?: { added: string[]; removed: string[] };
  class_changes: { from: string; to: string; count: number }[];
  states: { from: string; to: string; count: number }[];
  editors: { name: string; images: number }[];
  modules?: { name: string; images: number }[]; // labelled by a module, decided by nobody
}

/** Everything deleted, to bring back or remove for good. */
/** Images taken from videos: files MOA made on the server, which may go with what holds them. */
export interface TakenFrames {
  items: number;
  bytes: number;
}

export interface TrashInfo {
  projects: { id: string; name: string; folder: string; deleted_at: string; releases: number; items: number; frames?: TakenFrames }[];
  releases: {
    id: string;
    dataset: string;
    version: string;
    project: { id: string; name: string };
    deleted_at: string;
    items: number;
    frames?: TakenFrames;
    in_use: string[]; // what still points at it, e.g. "학습 1개": it cannot be removed for good
  }[];
  runs: {
    id: string;
    name: string;
    project: { id: string; name: string };
    release: string; // "coco v2"
    template: string;
    epoch: number;
    created_by: string | null;
    deleted_at: string;
    in_use: string[]; // "모델 1개": the models it trained keep it
  }[];
  models: {
    id: string;
    name: string;
    version: number;
    task: string;
    bytes: number;
    project: { id: string; name: string };
    run: string;
    deleted_at: string;
    restorable: boolean; // false: its weights were removed before the trash kept files
  }[];
  templates: {
    id: string;
    name: string;
    title: string;
    task: string;
    versions: string[];
    deleted_at: string;
    runs: number; // runs made with it: they cannot be started again once it is removed for good
  }[];
}

export interface CompareResult {
  changes: DraftChanges; // as the work in progress's own
  release: { id: string; version: string; items: number; boxes: number; hidden: number };
  other: { id: string; version: string; items: number; boxes: number; hidden: number };
  hidden: { added: number; removed: number; images: number }; // places to hide, on the images in both
  added: number;
  removed: number;
  relabelled: number;
  moved_split: number;
  label_space_changed: boolean;
  classes: { name: string; boxes: number; other: number; delta: number }[];
}

export const SPLIT_LABEL: Record<string, string> = { train: "train", val: "val", test: "test", "": "미분할" };
export const STATE_LABEL: Record<string, string> = { labelled: "라벨 있음", background: "배경", unlabelled: "아직 안 함" };
/** What each label state means, where they are picked. */
export const STATE_HINT: Record<string, string> = { labelled: "", background: "찾을 것 없음", unlabelled: "라벨할 이미지" };
export const STATE_HELP: Record<string, string> = {
  labelled: "박스나 클래스 라벨이 있는 이미지",
  background: "다 봤는데 찾을 물체가 없는 이미지. 찾을 물체가 없는 예로 학습에 들어갑니다.",
  unlabelled: "아직 아무도 라벨하지 않은 이미지. 학습에서는 빠집니다.",
};

/** Something went into or out of the trash: the sidebar's count looks again. */
export const TRASH_EVENT = "badamoa:trash";
export const announceTrash = () => window.dispatchEvent(new Event(TRASH_EVENT));

/** Do ``work`` for each item, one after another; what failed comes back as "name: reason" lines. */
export async function eachOf<T>(items: T[], work: (item: T) => Promise<unknown>, name: (item: T) => string): Promise<string[]> {
  const failed: string[] = [];
  for (const item of items) {
    try {
      await work(item);
    } catch (e) {
      failed.push(`${name(item)}: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  return failed;
}

/** Tasks by their short English names; a task a team named is shown as typed. */
export const TASK_LABEL: Record<string, string> = { detect: "Det", segment: "Seg", pose: "Kpt", classify: "Cls" };
export const TASK_HINT: Record<string, string> = {
  detect: "박스",
  segment: "윤곽 · 마스크",
  pose: "키포인트 · 관절",
  classify: "이미지 분류",
};
export const taskLabel = (task: string | undefined | null) => (task ? (TASK_LABEL[task] ?? task) : "Det");
/** Two tasks are the same one (no task means detection, as the Hub reads it). */
export const sameTask = (a: string | undefined | null, b: string | undefined | null) =>
  (a || "detect").toLowerCase() === (b || "detect").toLowerCase();

export function classColor(id: number): string {
  return `hsl(${(id * 137.5) % 360} 72% 52%)`;
}

export function bytesLabel(bytes?: number): string {
  if (!bytes) return "0 MB";
  const gbValue = bytes / 1024 ** 3;
  if (gbValue >= 1) return `${gbValue.toFixed(gbValue >= 100 ? 0 : 1)} GB`;
  if (bytes < 1024 ** 2) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 ** 2).toFixed(bytes < 10 * 1024 ** 2 ? 1 : 0)} MB`;
}
