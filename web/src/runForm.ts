/** What 새 학습 is filled with and shows, apart from its screen. No React here, so it can be tried alone. */
import type { TemplateParam } from "./trainTypes";

export type StepKind =
  | "import"
  | "mix"
  | "check"
  | "review"
  | "sync"
  | "embed"
  | "autolabel"
  | "label"
  | "confirm"
  | "train"
  | "sweep"
  | "eval"
  | "promote"
  | "export";
export interface StepSpec {
  kind: StepKind;
  config: Record<string, unknown>;
}

export const DEFAULT_ALIAS = "SOTA";

export interface FollowSpec {
  template?: string; // a template's steps after its training (or AS_BEFORE), instead of the choices below
  templateSteps?: (StepSpec & { label?: string; summary?: string; gate?: boolean })[];
  eval: boolean;
  release: string; // "" = the version it trained on
  split: string; // auto | val | test | train
  review: boolean;
  promote: boolean;
  alias: string;
  export: boolean;
}

export const NO_FOLLOW: FollowSpec = { eval: false, release: "", split: "auto", review: true, promote: false, alias: DEFAULT_ALIAS, export: false };

export const AS_BEFORE = "before"; // the steps that followed the run done again, where the choices below cannot say them

/** The choice that makes the steps a run had after it: the same ticks, else those steps as they were. */
export function followOf(after: NonNullable<FollowSpec["templateSteps"]>): FollowSpec {
  const of = (kind: string) => after.find((s) => s.kind === kind)?.config ?? {};
  const spec: FollowSpec = {
    ...NO_FOLLOW,
    eval: after.some((s) => s.kind === "eval"),
    release: String(of("eval").release_id ?? ""),
    split: String(of("eval").split ?? "auto"),
    review: Boolean(of("eval").review ?? true),
    promote: after.some((s) => s.kind === "promote"),
    alias: String(of("promote").alias ?? DEFAULT_ALIAS),
    export: after.some((s) => s.kind === "export"),
  };
  const said = (steps: StepSpec[]) => JSON.stringify(steps.map((s) => [s.kind, Object.entries(s.config).filter(([, v]) => v !== "" && v != null).sort()]));
  return said(followSteps(spec)) === said(after) ? spec : { ...spec, template: AS_BEFORE, templateSteps: after };
}

/** The steps a choice makes, in the Hub's order (evaluate → promote → export). */
export function followSteps(spec: FollowSpec): StepSpec[] {
  if (spec.template && spec.templateSteps) return spec.templateSteps.map(({ kind, config }) => ({ kind, config }));
  const steps: StepSpec[] = [];
  if (spec.eval) steps.push({ kind: "eval", config: { release_id: spec.release, split: spec.split, review: spec.review } });
  if (spec.eval && spec.promote) steps.push({ kind: "promote", config: { alias: spec.alias.trim() || DEFAULT_ALIAS } });
  if (spec.export) steps.push({ kind: "export", config: { format: "onnx" } });
  return steps;
}


// settings most people look at: they stand outside of 세부 설정 in every kind that has them, whatever it calls them
const EPOCHS = ["epochs", "epoch", "num_epochs", "max_epochs"];
const SIZES = ["imgsz", "image_size", "img_size", "input_size", "resolution"];
/** The epochs and the image size, with the settings that decide which size there is (정사각형 · 비율 그대로 → 너비 · 높이). */
export function frontOf(fields: TemplateParam[]): Set<string> {
  const deciding = new Set(fields.filter((p) => SIZES.includes(p.name)).flatMap((p) => Object.keys(p.only_when ?? {})));
  const front = fields.filter((p) => EPOCHS.includes(p.name) || SIZES.includes(p.name) || deciding.has(p.name) || Object.keys(p.only_when ?? {}).some((name) => deciding.has(name)));
  return new Set(front.map((p) => p.name));
}
