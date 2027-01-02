import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import type { ItemDetail } from "./catalogTypes";
import { followLabels } from "./foundLabels";
import { isPlace, toPlace, together } from "./Hidden";
import type { Offer } from "./modelBox";
import { type FoundRow, RUN_ORDER, type RunBasis } from "./RunFound";
import { type Answer, type Now, type RunFinding, answered, isOpen, labelAt, overlap, placeAt, together as inOneGo, under } from "./runFindings";

type Box = number[];
type On = { at: [number, number]; near: [number, number] } | null;

/** What was found on an image, and the labels it was found for. */
interface Loaded {
  item: number;
  release: string; // whose labels: the version's, or the work in progress's where the image is fixed there
  revision: number | null;
  labels: Box[];
  hidden: Box[]; // [cx, cy, w, h]
  findings: RunFinding[];
  looked: boolean;
}

/** One answer: how deep the editor's undo was before it, and the findings settled by a word. */
interface Act {
  depth: number;
  edits: boolean;
  keys: string[];
}

/** What was done to an image and left behind (saved, or said), to go back to. */
interface Past {
  index: number;
  item: number;
  name: string;
  release: string;
  from: number | null;
  to: number;
  keys: string[];
}

/** 검수 by an 오토라벨 run, for the image in view: the findings still open on the labels being fixed, and the answers. */
export function useRunFound({
  basis,
  releaseId,
  item,
  index,
  reloads,
  fixing,
  undone,
  change,
  undoStep,
  addClasses,
  onSaved,
  goBack,
  onError,
}: {
  basis: RunBasis | undefined;
  releaseId: string;
  item: ItemDetail | null;
  index: number;
  reloads: number;
  fixing: Box[] | null; // the labels being fixed; null: only looking
  undone: number; // how many steps can be undone in the editor
  change: (to: (current: Box[]) => Box[]) => void;
  undoStep: () => void;
  addClasses: (names: string[]) => Promise<void>;
  onSaved?: () => void;
  goBack: (index: number) => void;
  onError: (text: string) => void;
}) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [said, setSaid] = useState<Set<string>>(new Set()); // settled by a word here
  const [hot, setHot] = useState("");
  const [asking, setAsking] = useState("");
  const [note, setNote] = useState("");
  const [again, setAgain] = useState(0);
  const total = useRef({ item: 0, n: 0 });
  const acts = useRef<Act[]>([]);
  const past = useRef<Past[]>([]);
  const last = useRef<{ item: number; name: string; index: number; release: string } | null>(null);
  const telling = useRef(""); // to be told on the image gone back to
  const run = basis?.id;

  // another image: what was said on the last one can still be taken back from here
  useEffect(() => {
    const was = last.current;
    if (was && was.item !== item?.id) {
      const keys = acts.current.flatMap((a) => a.keys);
      const saved = past.current[past.current.length - 1];
      if (keys.length && saved?.item === was.item) saved.keys = [...new Set([...saved.keys, ...keys])];
      else if (keys.length) past.current.push({ ...was, from: null, to: 0, keys });
      acts.current = [];
      setSaid(new Set());
      setHot("");
      setAsking("");
      setNote(telling.current);
      telling.current = "";
    }
    if (item) last.current = { item: item.id, name: item.file_name, index, release: releaseId };
  }, [item?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // fixes go into the work in progress: where the image is fixed there, its labels there are what is gone through
  const there = item?.edit.fixed && item.edit.draft_id ? item.edit.draft_id : releaseId;
  const revision = item ? (there === releaseId ? item.revision_id : item.edit.revision_id) : null;
  useEffect(() => {
    if (!run || !item) return;
    let alive = true;
    api<{ looked: boolean; findings: RunFinding[] }>(`/releases/${there}/items/${item.id}/findings?run=${run}`)
      .then((found) => {
        if (!alive) return;
        const rev = item.revisions.find((r) => r.id === revision);
        const hidden = (rev?.hidden ?? []).map((h) => h.slice(-4));
        if (total.current.item !== item.id) total.current = { item: item.id, n: found.findings.length };
        setLoaded({ item: item.id, release: there, revision, labels: rev?.boxes ?? [], hidden, ...found });
      })
      .catch((e) => alive && onError(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, [run, item?.id, there, revision, again, reloads]); // eslint-disable-line react-hooks/exhaustive-deps

  const here = loaded && item && loaded.item === item.id ? loaded : null;
  const now = useMemo<Now>(() => {
    const labels = here?.labels ?? [];
    const rev = item?.revisions.find((r) => r.id === here?.revision);
    const boxes = fixing ?? together(labels, rev?.hidden ?? []);
    return { boxes, follow: followLabels(labels, boxes), hidden: here?.hidden ?? [], isPlace };
  }, [here, fixing, item]);
  const rows = useMemo<FoundRow[]>(() => {
    if (!here || !basis) return [];
    const order = [...basis.picks, ...RUN_ORDER.filter((c) => !basis.picks.includes(c))];
    return [...here.findings]
      .sort((a, b) => order.indexOf(a.check) - order.indexOf(b.check) || b.s - a.s)
      .map((f, i) => ({ f, n: i + 1, open: !said.has(f.key) && isOpen(f, now), hidden: f.at === null && placeAt(f, now) >= 0 }));
  }, [here, now, said, basis]);
  const open = rows.filter((r) => r.open).map((r) => r.f);

  const settle = async (keys: string[], undo: boolean, at: { release: string; item: number }) => {
    if (!keys.length || !run) return;
    try {
      await api(`/releases/${at.release}/items/${at.item}/findings/settle`, { body: { run, keys, undo } });
      onSaved?.();
    } catch (e) {
      if (!undo) setSaid((was) => new Set([...was].filter((k) => !keys.includes(k))));
      onError(e instanceof Error ? e.message : String(e));
    }
  };
  /** One step: other labels, or findings settled by a word, or both. */
  const step = (boxes: Box[] | null, keys: string[]) => {
    if (!here) return;
    acts.current.push({ depth: undone, edits: boxes !== null, keys });
    if (boxes) change(() => boxes);
    if (keys.length) {
      setSaid((was) => new Set([...was, ...keys]));
      void settle(keys, false, here);
    }
    setAsking("");
    setHot("");
    setNote("");
  };
  const answer = (f: RunFinding, what: Answer) => {
    const done = answered(f, what, now, toPlace);
    if (done.boxes && !item?.edit.allowed) return;
    step(done.boxes, done.said ? [f.key] : []);
  };
  const all = (to: "in" | "out") => {
    const mine = inOneGo(open, now, to);
    if (to === "in" && !item?.edit.allowed) return;
    if (!mine.length) return setNote(to === "in" ? "한 번에 넣을 것이 없습니다." : "라벨이 없는 곳이 없습니다. 라벨은 하나씩 가리켜 뺍니다.");
    let at = now;
    let edits = false;
    const keys: string[] = [];
    for (const f of mine) {
      const done = answered(f, to === "in" ? { act: "in", cls: f.cls as number } : { act: "out" }, at, toPlace);
      if (done.boxes && item?.edit.allowed) {
        at = { ...at, boxes: done.boxes };
        edits = true;
      }
      if (done.said) keys.push(f.key);
    }
    step(edits ? at.boxes : null, keys);
    const left = to === "in" ? open.filter((f) => f.at === null && f.cls === null).length : 0;
    if (left) setNote(`클래스를 골라야 하는 ${left}개는 남겨 두었습니다.`);
  };
  const back = async () => {
    const act = acts.current[acts.current.length - 1];
    if (act && here && undone <= act.depth + (act.edits ? 1 : 0)) {
      acts.current.pop();
      if (act.edits && undone > act.depth) undoStep();
      setSaid((was) => new Set([...was].filter((k) => !act.keys.includes(k))));
      await settle(act.keys, true, here);
      return;
    }
    if (undone > 0) return undoStep();
    const before = past.current.pop();
    if (!before) return setNote("되돌릴 것이 없습니다.");
    try {
      if (before.from !== null && before.from !== before.to)
        await api(`/releases/${before.release}/items/${before.item}/undo`, { body: { now: before.to, to: before.from } });
      await settle(before.keys, true, before);
      onSaved?.();
      const told = `${before.name.split(/[\\/]/).pop()}에서 한 일을 되돌렸습니다.`;
      if (before.item !== item?.id) telling.current = told;
      goBack(before.index);
      onError("");
      setNote(told);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  // ---- on the picture
  /** The finding under a point; while fixing, a smaller label lying there is what is meant. */
  const on = (p: On, editing: boolean): RunFinding | undefined => {
    if (!p) return undefined;
    const f = under(open, now, p.at[0], p.at[1], p.near);
    if (!f || !editing) return f;
    const size = f.box[2] * f.box[3];
    const mine = labelAt(f, now);
    const label = now.boxes.some(
      (b, i) => i !== mine && b.length >= 5 && !isPlace(b) && Math.abs(p.at[0] - b[1]) <= b[3] / 2 && Math.abs(p.at[1] - b[2]) <= b[4] / 2 && b[3] * b[4] < size,
    );
    return label ? undefined : f;
  };
  const press = (p: On, editing: boolean): boolean => {
    const f = on(p, editing);
    if (!f || (editing && f.at !== null)) return false; // (a label being fixed is picked, as always)
    setHot(f.key);
    if (f.at === null && f.cls !== null && item?.edit.allowed) answer(f, { act: "in", cls: f.cls });
    else setAsking(asking === f.key ? "" : f.key);
    return true;
  };
  const out = (key: string) => {
    const f = open.find((x) => x.key === key);
    if (f) answer(f, { act: "out" });
  };

  return {
    hot,
    said: said.size > 0, // something was settled by a word here
    out,
    all,
    back,
    press,
    revision: here?.revision ?? null,
    /** The boxes the run proposes for labels (박스가 어긋난 라벨), also where the label has it by now. */
    offers: rows.flatMap(({ f }): Offer[] => {
      const at = f.check === "shifted" ? labelAt(f, now) : -1;
      if (at < 0 || isPlace(now.boxes[at])) return [];
      return [{ at, box: [now.boxes[at][0], ...f.box], score: null, who: basis?.name ?? "", over: overlap(now.boxes[at].slice(1, 5), f.box), covers: false }];
    }),
    point: (p: On, editing: boolean) => setHot(on(p, editing)?.key ?? ""),
    leaveOut: (p: On, editing: boolean) => {
      const f = on(p, editing);
      if (f) out(f.key);
    },
    /** This image was saved: what it was before can be gone back to from the next ones. */
    saved: (one: Omit<Past, "keys">) => {
      const before = past.current[past.current.length - 1];
      if (before?.item === one.item && before.from !== null) before.to = one.to; // several saves of one image are one
      else past.current.push({ ...one, keys: [] });
    },
    /** The yellow frames over the image. ``labels``: whether the labels shown are those that were gone through. */
    frames: (labels: boolean) =>
      rows
        .filter((r) => r.open && (r.f.s >= (basis?.least[r.f.check] ?? 0) || r.f.key === hot))
        .flatMap(({ f, n }) => {
          const at = labelAt(f, now);
          const label = at >= 0 && labels ? now.boxes[at] : null;
          const box = [f.cls ?? -1, ...f.box];
          const name = f.kind === "name" ? `${f.was ?? ""}?` : (f.name ?? f.word ?? "");
          const tag = `${n} ${name}${f.p != null ? ` ${Math.round(f.p * 100)}%` : ""}`;
          if (f.at === null) return [{ key: f.key, box, tag }];
          if (!label) return [];
          return [
            { key: f.key, box: label.slice(0, 5), tag: f.check === "reclass" && f.to ? `${n} ${name} → ${f.to}` : tag },
            ...(f.check === "shifted" ? [{ key: f.key, box, tag: `${n} 모델`, model: true }] : []),
          ];
        }),
    panel: {
      rows,
      total: total.current.item === item?.id ? total.current.n : 0,
      hot,
      asking,
      looked: here?.looked ?? true,
      note,
      onHot: setHot,
      onAsk: (key: string) => setAsking(asking === key ? "" : key),
      onAnswer: answer,
      onAddClass: (name: string) =>
        void addClasses([name]).then(
          () => setAgain((n) => n + 1),
          (e) => onError(e instanceof Error ? e.message : String(e)),
        ),
      onAll: all,
      onBack: () => void back(),
    },
  };
}
