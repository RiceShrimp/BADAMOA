/**
 * The labels an installed labeler is to find, as 새 오토라벨 puts them together: a name, the words a model that is told
 * what to look for gets, and the classes of each model with fixed ones. The place in the list is the class number in
 * a new version. One word, and one class of a model, belongs to one label only (the module contract).
 */
import type { EngineLabel, EngineModel, OldMap } from "./engine";

export interface Label extends EngineLabel {
  id: string;
}

let made = 0;
export const newLabel = (name: string, words: string[] = [], from: Record<string, string[]> = {}): Label => ({
  id: `n${(made += 1)}`,
  name,
  words,
  from,
});

/** Names written differently for the same thing: "Traffic_Light", "traffic light". */
const plain = (name: string) => name.trim().toLowerCase().replace(/[\s_-]+/g, " ");
export const sameName = (a: string, b: string) => plain(a) === plain(b);
export const asWord = (text: string) => text.trim().replace(/[_\s]+/g, " ").toLowerCase();
export const isEnglish = (word: string) => !/[^\x20-\x7e]/.test(word);

/** A name that is not taken yet: "car", "car 2". */
export function freeName(name: string, labels: Label[]): string {
  let free = name;
  for (let n = 2; labels.some((l) => sameName(l.name, free)); n += 1) free = `${name} ${n}`;
  return free;
}

/** What a model has to go by for a label: words, or its own classes. */
export const picksOf = (label: Label, model: EngineModel): string[] => (model.kind === "text" ? label.words : (label.from[model.id] ?? []));

/** How many families of models look for a label: from two on they confirm each other. */
export const familiesOf = (label: Label, models: EngineModel[]) =>
  new Set(models.filter((m) => picksOf(label, m).length > 0).map((m) => m.family || m.id)).size;

/** The labels with each of the models' classes of the same name put in, where no label has that class yet. */
export function linkModels(labels: Label[], models: EngineModel[]): Label[] {
  const out = labels.map((l) => ({ ...l, from: { ...l.from } }));
  for (const model of models) {
    if (model.kind !== "fixed") continue;
    const taken = new Set(out.flatMap((l) => l.from[model.id] ?? []));
    for (const c of model.classes) {
      if (taken.has(c.name)) continue;
      const mine = out.find((l) => !l.from[model.id]?.length && [l.name, ...l.words].some((n) => sameName(n, c.name) || (c.title && sameName(n, c.title))));
      if (mine) mine.from[model.id] = [c.name];
    }
  }
  return out;
}

/** A label for each class name the list does not have yet, with the name as its word. */
export function fromClasses(names: string[], labels: Label[], models: EngineModel[]): Label[] {
  const out = [...labels];
  for (const name of names) {
    if (out.some((l) => sameName(l.name, name))) continue;
    const word = asWord(name);
    out.push(newLabel(name, word && !out.some((l) => l.words.includes(word)) ? [word] : []));
  }
  return linkModels(out, models);
}

/** What was made for an earlier run, to change here. */
export const fromRequest = (labels: EngineLabel[]): Label[] =>
  labels.map((l) => newLabel(l.name, [...(l.words ?? [])], Object.fromEntries(Object.entries(l.from ?? {}).map(([k, v]) => [k, [...v]]))));

// ---- the labels that are there already -----------------------------------------------------------------------

export type OldPick = string[] | "hide"; // ids of labels ([]: not compared)

export interface Old {
  mode: "add" | "check" | ""; // "": the labels there are not used
  picks: Record<string, OldPick>; // only what a person chose; else the label of the same name
}

/** Which labels an old class is compared with: as chosen, else the one of its name (or with it among its words). */
export function pickOf(old: Old, name: string, labels: Label[]): OldPick {
  const chosen = old.picks[name];
  if (chosen === "hide") return chosen;
  if (chosen) return chosen.filter((id) => labels.some((l) => l.id === id));
  const same = labels.find((l) => sameName(l.name, name)) ?? labels.find((l) => l.words.some((w) => sameName(w, name)));
  return same ? [same.id] : [];
}

/** The labels a run is asked for: those something looks for, or that an old class is compared with. */
export function wantedLabels(labels: Label[], models: EngineModel[], old: Old, classes: string[]): Label[] {
  const compared = new Set(old.mode ? classes.flatMap((c) => (pickOf(old, c, labels) === "hide" ? [] : (pickOf(old, c, labels) as string[]))) : []);
  return labels.filter((l) => familiesOf(l, models) > 0 || compared.has(l.id));
}

/** The old classes as the run is told of them: names instead of ids, and nothing of those not compared. */
export function oldMap(old: Old, classes: string[], labels: Label[]): OldMap {
  const out: OldMap = {};
  for (const name of classes) {
    const pick = pickOf(old, name, labels);
    if (pick === "hide") out[name] = "hide";
    else if (pick.length) out[name] = pick.map((id) => labels.find((l) => l.id === id)!.name);
  }
  return out;
}

/** The other way round: an earlier run's map for the labels made from it. */
export function picksFrom(map: OldMap, classes: string[], labels: Label[]): Record<string, OldPick> {
  return Object.fromEntries(
    classes.map((name) => {
      const to = map[name];
      return [name, to === "hide" ? "hide" : (to ?? []).flatMap((n) => labels.filter((l) => l.name === n).map((l) => l.id))];
    }),
  );
}

/** Labels as the run wants them: only what its models can use. */
export const askedLabels = (labels: Label[], models: EngineModel[]): EngineLabel[] =>
  labels.map((l) => ({
    name: l.name,
    words: models.some((m) => m.kind === "text") ? l.words : [],
    from: Object.fromEntries(models.filter((m) => m.kind === "fixed" && l.from[m.id]?.length).map((m) => [m.id, l.from[m.id]])),
  }));
