import { useEffect } from "react";
import { api } from "./api";
import { usePolling } from "./ui";

/**
 * An installed labeler ("engine"; docs/MODULES.md) as the 오토라벨 screens use it: its models beside the registered
 * ones, its runs in the same list. It is asked through the calls of the module contract, so any labeler works here.
 */

/** Something was installed, switched or taken out: every list asks again. */
export const MODULES_CHANGED = "badamoa.modules";
export const modulesChanged = () => window.dispatchEvent(new Event(MODULES_CHANGED));

export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
export const count = (value: number | null | undefined) => (value ?? 0).toLocaleString();

export const callModule = async <T,>(name: string, what: string, args: Record<string, unknown> = {}) =>
  (await api<{ result: T }>(`/modules/${name}/call/${what}`, { body: args })).result;

// ---- what it says it has ------------------------------------------------------------------------------------

export interface EngineModel {
  id: string;
  name: string;
  kind: "fixed" | "text"; // Closed-Voca · Open-Voca
  family?: string; // models of one family do not confirm each other
  ready: boolean; // its file is on the server
  classes: { id: number; name: string; title?: string }[];
  about?: string;
  seconds?: number | null; // for an image, on a GPU
  gb?: number | null; // of a GPU's memory
  download_gb?: number | null; // what is fetched the first time
  needs_gpu?: boolean;
  one_of?: string; // models that say the same are modes of one model: a run takes one of them
}

export interface EngineSetting {
  key: string;
  title: string;
  type: "choice" | "text" | "number";
  choices?: [unknown, string][];
  default?: unknown;
  help?: string;
  when?: string; // "compare" · "text" · "mixed": only then it means anything
  place?: string; // "labels": shown with the labels to find, not among the other settings
  needs?: string[]; // models of which one has to run with it
}

/** What a setting is set to, in words. */
export const settingSays = (s: EngineSetting, value: unknown): string => {
  const now = value ?? s.default;
  return s.type === "choice" ? (s.choices?.find(([v]) => v === now)?.[1] ?? String(now ?? "–")) : String(now ?? "").trim() || "없음";
};

export interface Engine {
  name: string;
  title: string;
  version: string;
  description: string;
  models: EngineModel[]; // [] until a server was asked
  settings: EngineSetting[];
  current: boolean; // said by the file installed now
  servers: string[]; // the servers that said it themselves
  ready: Record<string, string[]>; // by server: the models whose files are there
  asking: { server: string; job: string }[];
  failed: { server: string; error: string; job: string | null }[]; // the last asking of a server went wrong
  environment: { packages: number; torch: boolean };
}

/** Whether a model's file is on the server (or on any, before one is picked). */
export const isReady = (engine: Engine, model: EngineModel, server?: string) =>
  server ? Boolean(engine.ready[server]?.includes(model.id)) : Object.values(engine.ready).some((ids) => ids.includes(model.id));

/** The labelers switched on. Looking at them starts nothing on a server. */
export function useEngines(ms = 30000): { engines: Engine[] | null; refresh: () => Promise<void> } {
  const { data, refresh } = usePolling(() => api<Engine[]>("/autolabel/engines"), ms);
  useEffect(() => {
    const again = () => void refresh();
    window.addEventListener(MODULES_CHANGED, again);
    return () => window.removeEventListener(MODULES_CHANGED, again);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return { engines: data, refresh };
}

export interface EngineServer {
  id: string;
  name: string;
  online: boolean;
  installed: boolean; // its environment is there
  gpus: { index: number; name: string; busy: boolean; free_gb: number | null }[];
}

export interface EngineDataset {
  id: string;
  name: string;
  version: string;
  release: string;
  images: number;
  labelled: number;
  classes: { name: string; boxes: number }[];
}

// ---- its runs -----------------------------------------------------------------------------------------------

export interface EngineLabel {
  name: string;
  words: string[];
  from: Record<string, string[]>;
}

export type OldMap = Record<string, string[] | "hide">;

export interface EngineRequest {
  release: string;
  server: string;
  gpus: number[];
  name: string;
  models: string[];
  labels: EngineLabel[];
  compare: { mode: "check" | "add"; map: OldMap } | null;
  settings: Record<string, unknown>;
}

export interface EngineProgress {
  stage?: string; // environment (the server's own word) · inputs · detect · write
  model?: string;
  done?: number;
  total?: number;
  download?: boolean; // done and total are MB
}

export interface Applied {
  as?: string;
  release: string;
  version?: string;
  images: number;
  labels: number;
  unchanged?: number;
  skipped?: number;
  painted?: number;
  unnamed?: number;
  by?: string | null;
  at?: string;
}

export interface EngineRunInfo {
  id: string;
  name: string;
  state: "queued" | "running" | "done" | "failed" | "stopped";
  created: string;
  progress?: EngineProgress | null;
  live?: { image: string; model?: string; name?: string; url?: string | null; w?: number; h?: number; boxes: number[][] } | null;
  summary: {
    images?: number;
    labels?: number;
    added?: number;
    unsure?: number;
    findings?: number;
    seconds?: number;
    errors?: number;
    unanswered?: number;
    excluded?: Record<string, number>; // boxes left out for being something excluded, by its word
  } | null;
  error?: string;
  waiting?: string;
  request: EngineRequest;
  painted?: number; // images with places to hide: painted grey for trainings
  unnamed?: number; // labels that were there nobody could name
  /** Why a finished run cannot be put in ("": it can); ``missing``: classes to add to the dataset for it. */
  blocked?: { draft: string; version: string; missing?: { release: string; classes: string[] } } | null;
  job?: string | null;
  applied?: Applied[];
  module_version?: string;
}

/** What differs from a label that was there, or is missing: where, how sure, and what would put it right. */
export interface Finding {
  kind: string;
  score: number;
  box: number[];
  label: number | null; // which of the image's labels
  to: number | null; // the label it should have
  word?: string; // what is seen there when it is none of the labels
}

export interface Decision {
  labels: number[][];
  hide: number[][];
  open?: number[];
}

export interface ResultItem {
  id: string;
  name: string;
  url: string | null;
  thumb: string | null;
  w: number;
  h: number;
  row: {
    error?: string;
    labels?: number[][];
    scores?: (number | null)[];
    by?: ("original" | "model")[];
    unsure?: number[][];
    among?: (number[] | null)[];
    was?: (string | null)[];
    hide?: number[][];
    paint_unsure?: boolean;
  };
  findings: Finding[];
  decision: Decision | null;
}

/** Each kind of finding: its group, its name, what it means and the word on the button that puts it right. */
export const FINDING: Record<string, { group: string; title: string; about: string; fix: string }> = {
  missing: { group: "빠진 라벨", title: "라벨이 빠진 곳", about: "모델은 찾았는데 라벨이 없습니다", fix: "라벨로 넣기" },
  new: { group: "새 라벨", title: "새로 다는 라벨", about: "있는 라벨에 없던 종류라 이번에 새로 답니다", fix: "라벨로 넣기" },
  ghost: { group: "틀린 라벨", title: "대상이 아닐 수 있는 라벨", about: "그 자리에서 모델이 대상을 찾지 못했습니다", fix: "라벨 빼기" },
  class: { group: "틀린 라벨", title: "이름이 다를 수 있는 라벨", about: "모델은 다른 것으로 봅니다", fix: "바꾸기" },
  double: { group: "박스 오류", title: "같은 물체에 라벨 둘", about: "거의 같은 자리에 라벨이 겹쳐 있습니다", fix: "하나 빼기" },
  shift: { group: "박스 오류", title: "박스가 어긋난 라벨", about: "여러 모델이 똑같이 그린 박스와 크게 다릅니다", fix: "모델 박스로 바꾸기" },
  size: { group: "박스 오류", title: "크기가 이상한 박스", about: "점처럼 작거나 화면 전체를 덮습니다", fix: "라벨 빼기" },
};
