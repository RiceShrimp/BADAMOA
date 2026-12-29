/** 추론: what its screen and the Hub (hub/infer.py) say to each other. */

export interface InferModel {
  what: string; // model:<id> | module:<name>:<model>
  id: string;
  name: string;
  version: number;
  task: string;
  arch: string;
  library: string;
  aliases: string[];
  project: { id: string; name: string } | null;
  classes: string[];
  dataset?: string; // the dataset it was trained on
  mode: "serve" | "predict" | "module" | "";
  why: string; // why it cannot be picked ("" when it can)
  text: boolean; // finds what is written: asks for words
  deleted: boolean;
}

export interface InferSession {
  id: string;
  state: "waiting" | "loading" | "ready" | "closing" | "closed";
  mode: "serve" | "predict" | "module";
  why: string;
  wait_reason: string;
  left_s: number | null; // until it goes off by itself (null while it answers)
  video: { left_s: number | null; mine: boolean } | null; // the video it is looking at
  device: "gpu" | "cpu";
  gpus: number[];
  node: { id: string; name: string };
  job_id: string | null;
  note: string;
}

export type InputSpec =
  | { kind: "upload"; id: string }
  | { kind: "item"; release: string; id: number }
  | { kind: "source"; release: string; path: string; location?: string };

export interface InferInput {
  key: string;
  spec: InputSpec;
  kind: "image" | "video";
  name: string;
  url: string | null;
  thumb: string | null;
  width: number;
  height: number;
  gone: boolean;
  until?: string;
  split?: string;
  state?: string;
  task?: string;
  truth: { labels: number[][]; classes: [number, string][]; hidden?: number[][] } | null; // hidden: places to hide
}

export interface VideoInfo {
  width: number;
  height: number;
  duration: number; // seconds
  tick: number; // pictures a second of the copy that is played
  segment: number; // seconds one part of it lasts
  parts: number; // parts ready
  frames: number; // frames answered
  total: number; // frames there are to answer, as far as known
  upto: number; // seconds answered
  left_s: number | null; // about how long the rest takes
  whole?: boolean; // looked at to its end
}

export interface DrawnVideo {
  state: "making" | "ready" | "failed";
  format: "webm" | "mp4";
  done: number; // 0..1
  bytes?: number;
  error: string;
}

export interface InferResult {
  labels?: number[][]; // [class, cx, cy, w, h, then the outline or keypoints]
  scores?: (number | null)[];
  top?: [number, number][];
  video?: VideoInfo;
  drawn?: DrawnVideo | null;
}

/** What a video's screen tells the panel beside it: the answers at the moment shown, the classes seen so far. */
export interface VideoNow {
  time: number;
  results: Record<number, InferResult>; // by task
  seen: Record<number, number[]>; // class numbers found anywhere so far, by task
}

export interface InferTask {
  id: number;
  what: string;
  asked: string; // the words and images a second it was asked with
  input: string;
  state: "queued" | "running" | "done" | "failed" | "stopped";
  error: string;
  ms: number;
  result: InferResult;
  changed: number;
}

export interface LookModel extends InferModel {
  spec: { what: string; words?: string };
  asked: string;
  session: InferSession | null;
}

export interface LookOptions {
  node?: string;
  device?: string; // "" the GPU when the server has one | "cpu"
  every?: number; // a video: images a second (0: every one)
}

export interface Look {
  id: string;
  options: LookOptions;
  models: LookModel[];
  tasks: InferTask[];
  changed: number;
  active: number;
  inputs?: InferInput[]; // only in the first answer
}

export interface RecentLook {
  id: string;
  used_at: string;
  models: string[];
  count: number;
  first: string;
}

export interface InferLimits {
  image_bytes: number;
  video_bytes: number;
  free_bytes: number;
  keep_days: number;
  idle_s: number;
  max_inputs: number;
  max_models: number;
  mine_bytes: number;
  video_suffixes: string[];
}

export interface Upload {
  id: string;
  name: string;
  kind: "image" | "video";
  bytes: number;
  url: string;
  until: string;
}

/** One found object with its score, as drawn and listed. */
export interface Found {
  label: number[];
  score: number | null;
}

export type NameTag = "both" | "name" | "none";

/** What of an answer is on screen: nothing is asked again when these change. */
export interface Shown {
  conf: number;
  off: Set<string>; // class names turned off
  tag: NameTag;
  fill: boolean;
  truth: boolean;
}

export const nameOf = (model: InferModel, id: number) => model.classes[id] ?? `#${id}`;

/** A result's objects at the confidence and classes on screen (a score nobody gave counts as sure). */
export function visible(model: InferModel, result: InferResult | undefined, shown: Shown): Found[] {
  const labels = result?.labels ?? [];
  const scores = result?.scores ?? [];
  const out: Found[] = [];
  labels.forEach((label, i) => {
    const score = scores[i] ?? null;
    if ((score ?? 1) >= shown.conf && !shown.off.has(nameOf(model, label[0]))) out.push({ label, score });
  });
  return out;
}

export const title = (m: InferModel) => (m.version ? `${m.name} v${m.version}` : m.name);
