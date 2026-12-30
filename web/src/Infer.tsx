import { rememberProject, useChosenProject } from "./ProjectPicker";
import { projectHref } from "./projectRoute";
import "./infer.css";
import { type DragEvent, Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, downloadFile } from "./api";
import { bytesLabel, sameTask, taskLabel } from "./catalogTypes";
import { InferSource } from "./InferSource";
import { Shapes, Stage, type View, WHOLE, paint, rgbOf, useColours } from "./InferPicture";
import { VideoStage, about } from "./InferVideo";
import { tooMany, uploader, useUploads } from "./inferUploads";
import {
  type InferInput,
  type InferLimits,
  type InferModel,
  type InferResult,
  type InferTask,
  type InputSpec,
  type Look,
  type LookModel,
  type LookOptions,
  type NameTag,
  type RecentLook,
  type Shown,
  type Upload,
  type VideoNow,
  nameOf,
  title,
  visible,
} from "./inferTypes";
import { Icon, Modal, copyText, timeAgo, usePolling } from "./ui";
import { leaving } from "./leave";
import { composing } from "./keys";

const MODEL_KEY = "badamoa.infer.models";
const SHOWN_KEY = "badamoa.infer.shown";
const TICKET_EVERY_MS = 6 * 3600 * 1000;

const keyOf = (s: InputSpec) =>
  s.kind === "upload" ? `upload:${s.id}` : s.kind === "item" ? `item:${s.release}:${s.id}` : `source:${s.location ?? s.release}:${s.path}`;

function kept<T>(key: string, fallback: T): T {
  try {
    return { ...fallback, ...(JSON.parse(localStorage.getItem(key) ?? "{}") as Partial<T>) };
  } catch {
    return fallback;
  }
}
function keep(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* not remembered */
  }
}

type ModelSpec = { what: string; words?: string };

let lastLook = ""; // what was on this screen when it was left for another menu: coming back shows it again

/** The model to look at a version's images with: one trained on that dataset (an alias's first), else the one picked
 * when it does the same task, else one of the project's, else any of the task. */
async function modelFor(release: string, models: InferModel[], picked: ModelSpec[]): Promise<ModelSpec[]> {
  try {
    const info = await api<{ task: string; project_id: string; dataset: { id: string } }>(`/releases/${release}`);
    const fit = models.filter((m) => m.mode && m.mode !== "module" && !m.deleted && sameTask(m.task, info.task));
    const own = fit.filter((m) => m.dataset === info.dataset.id);
    const best =
      own.find((m) => m.aliases.length) ?? own[0] ?? fit.find((m) => m.what === picked[0].what) ?? fit.find((m) => m.project?.id === info.project_id) ?? fit[0];
    return best ? [{ what: best.what }] : picked;
  } catch {
    return picked; // the version cannot be read: said when its images are asked for
  }
}

/** The part of the address after #/infer: what to open. */
function wanted(): { kind: string; id: string } {
  const [, , kind = "", id = ""] = window.location.hash.split("/");
  return { kind, id };
}

/**
 * 추론: pick a model, put images or videos in (uploaded, or a dataset's), see what it finds. The Hub asks for
 * everything from 5% up once; the confidence, classes and tags here only change what is drawn.
 */
export function Infer({ isAdmin }: { isAdmin: boolean }) {
  const { data: models, error: modelsError, refresh: refreshModels } = usePolling(() => api<InferModel[]>("/infer/models"), 60000);
  const { data: limits, refresh: refreshLimits } = usePolling(() => api<InferLimits>("/infer/limits"), 60000);
  const [picked, setPicked] = useState<ModelSpec[]>([]);
  const [options, setOptions] = useState<LookOptions>({});
  const [look, setLook] = useState<Look | null>(null);
  const [inputs, setInputs] = useState<InferInput[]>([]);
  const [tasks, setTasks] = useState<Map<number, InferTask>>(new Map());
  const [at, setAt] = useState(0);
  const [view, setView] = useState<View>(WHOLE);
  const [error, setError] = useState<string | null>(null);
  const [release, setRelease] = useState(""); // came from a version's screen: the dataset tab opens on it
  const [ticket, setTicket] = useState(false);
  const [shown, setShown] = useState<Shown>(() => {
    const k = kept(SHOWN_KEY, { conf: 0.25, tag: "both" as NameTag, fill: true, truth: true });
    return { ...k, off: new Set<string>() };
  });
  const change = (part: Partial<Shown>) =>
    setShown((s) => {
      const next = { ...s, ...part };
      keep(SHOWN_KEY, { conf: next.conf, tag: next.tag, fill: next.fill, truth: next.truth });
      return next;
    });

  // <img> cannot send the sign-in: a cookie of the Hub's shows this browser its user's own uploads
  useEffect(() => {
    const ask = () => api("/infer/ticket", { method: "POST" }).then(() => setTicket(true), () => setTicket(true));
    void ask();
    const timer = setInterval(() => void ask(), TICKET_EVERY_MS);
    return () => clearInterval(timer);
  }, []);

  // ---- a look: opened, changed, followed
  const lookRef = useRef<Look | null>(null);
  lookRef.current = look;
  const turn = useRef(Promise.resolve()); // changes go to the Hub one after the other
  const take = useCallback((next: Look, fresh = false) => {
    setLook(next);
    if (next.inputs) setInputs(next.inputs);
    setTasks((before) => {
      const all = fresh ? new Map<number, InferTask>() : new Map(before);
      for (const t of next.tasks) all.set(t.id, t);
      return all;
    });
  }, []);

  const start = useCallback(
    (specs: ModelSpec[], wantedInputs: InputSpec[], opts: LookOptions, again = false) => {
      const go = async () => {
        const usable = specs.filter((s) => s.what);
        if (!usable.length || !wantedInputs.length) return;
        const now = lookRef.current;
        const body = { models: usable, inputs: wantedInputs, options: opts, again };
        try {
          const next = now ? await api<Look>(`/infer/looks/${now.id}`, { method: "PUT", body }) : await api<Look>("/infer/looks", { body });
          take(next, !now);
          lookRef.current = next;
          lastLook = next.id;
          setError(null);
          leaving.setAddress(`#/infer/look/${next.id}`);
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e));
        }
      };
      turn.current = turn.current.then(go, go);
      return turn.current;
    },
    [take],
  );

  const [incoming, setIncoming] = useState<InputSpec | null>(null);
  const reset = useCallback(() => {
    lookRef.current = null;
    setLook(null);
    setInputs([]);
    setTasks(new Map());
    setAt(0);
    setView(WHOLE);
    setError(null);
  }, []);

  const asked = useRef(""); // the model in the address, until its project is known
  const open = useCallback(
    async (kind: string, id: string) => {
      if (kind === "look" && id) {
        if (lookRef.current?.id === id) return;
        reset();
        lastLook = "";
        try {
          const found = await api<Look>(`/infer/looks/${id}`);
          lookRef.current = found;
          lastLook = found.id;
          take(found, true);
          setPicked(found.models.map((m) => m.spec));
          setOptions(found.options);
        } catch (e) {
          setError(e instanceof ApiError && e.status === 404 ? "본 기록이 지워졌거나 기간이 지났습니다. 새로 시작하세요." : String((e as Error).message));
          leaving.setAddress("#/infer");
        }
        return;
      }
      reset();
      lastLook = "";
      arrived.current = "";
      const cut = kind === "item" ? id.lastIndexOf("-") : id.length;
      setRelease(kind === "release" || kind === "item" ? id.slice(0, cut) : "");
      if (kind === "item" && id) {
        setIncoming({ kind: "item", release: id.slice(0, cut), id: Number(id.slice(cut + 1)) });
      }
      if (kind === "model" && id) {
        asked.current = id;
        setPicked([{ what: `model:${id}` }]);
      }
    },
    [reset, take],
  );
  useEffect(() => {
    const go = () => {
      if (!window.location.hash.startsWith("#/infer")) return;
      const w = wanted();
      void open(w.kind, w.id);
    };
    if (!wanted().kind && lastLook) void open("look", lastLook);
    else go();
    window.addEventListener("hashchange", go);
    return () => window.removeEventListener("hashchange", go);
  }, [open]);

  // with a project chosen in the top bar only its models are offered (and the modules', which are no project's)
  const project = useChosenProject();
  const offered = useMemo(() => models?.filter((m) => !project || !m.project || m.project.id === project) ?? null, [models, project]);
  // opened from a model: its project is the one being worked in from here on
  useEffect(() => {
    if (!models || !asked.current) return;
    const of = models.find((m) => m.what === `model:${asked.current}`)?.project;
    asked.current = "";
    if (of) rememberProject(of.id);
  }, [models, picked]);
  // another project chosen while nothing is looked at yet: begin with one of its models
  const was = useRef(project);
  useEffect(() => {
    if (was.current === project) return;
    was.current = project;
    if (offered && !lookRef.current) setPicked((now) => (now.every((s) => offered.some((m) => m.what === s.what)) ? now : []));
  }, [project, offered]);

  // the model to begin with: the one in the address, the last one used here, else an alias's, else the newest
  useEffect(() => {
    if (!offered || picked.length) return;
    const usable = offered.filter((m) => m.mode && !m.deleted);
    const last = kept<{ list: ModelSpec[] }>(MODEL_KEY, { list: [] }).list.filter((s) => usable.some((m) => m.what === s.what));
    const first = usable.find((m) => m.aliases.length) ?? usable[0];
    if (last.length) setPicked(last.slice(0, 1));
    else if (first) setPicked([{ what: first.what }]);
  }, [offered, picked.length]);

  // an image came in the address (이미지 보기's "추론"): looked at as soon as a model of its task is known
  const arrived = useRef(""); // the version a model was chosen for
  useEffect(() => {
    if (!models || !picked.length || !release || (arrived.current === release && !incoming)) return;
    const known = arrived.current === release;
    arrived.current = release;
    setIncoming(null);
    void (async () => {
      const specs = known ? picked : await modelFor(release, models, picked);
      setPicked(specs);
      if (incoming) void start(specs, [incoming], options);
    })();
  }, [incoming, release, models, picked, options, start]);

  // follow it: often while something is being answered, now and then for how long the models stay on
  const busy = (look?.active ?? 0) > 0;
  const live = look?.models.some((m) => m.session && ["waiting", "loading", "ready", "closing"].includes(m.session.state)) ?? false;
  useEffect(() => {
    if (!look || (!busy && !live)) return;
    let gone = false;
    const timer = setTimeout(async () => {
      try {
        const next = await api<Look>(`/infer/looks/${look.id}?after=${look.changed}`);
        if (!gone && lookRef.current?.id === next.id) take(next);
      } catch (e) {
        if (gone) return;
        if (e instanceof ApiError && e.status === 404) reset();
        else setLook((l) => (l ? { ...l } : l)); // the Hub is away for a moment: ask again
      }
    }, busy ? 300 : 3000);
    return () => {
      gone = true;
      clearTimeout(timer);
    };
  }, [look, busy, live, take, reset]);

  const choose = (next: ModelSpec[]) => {
    setPicked(next);
    keep(MODEL_KEY, { list: next.filter((s) => s.what) });
    const ready = next.filter((s) => s.what && !(models?.find((m) => m.what === s.what)?.text && !s.words));
    if (inputs.length && ready.length) void start(ready, inputs.filter((i) => !i.gone).map((i) => i.spec), options);
  };
  const place = (part: LookOptions) => {
    const next = { ...options, ...part };
    setOptions(next);
    if (inputs.length) void start(picked, inputs.filter((i) => !i.gone).map((i) => i.spec), next);
  };
  const add = useCallback(
    (specs: InputSpec[], replace = false, show = true) => {
      const before = replace ? [] : (lookRef.current ? inputsRef.current : []).filter((i) => !i.gone).map((i) => i.spec);
      const seen = new Set(before.map(keyOf));
      const fresh = specs.filter((s) => !seen.has(keyOf(s)));
      const most = limitsRef.current?.max_inputs ?? 200;
      const fit = fresh.slice(0, Math.max(0, most - before.length));
      const over = fit.length < fresh.length ? tooMany(fresh.length, fit.length, most, "넣지") : "";
      if (!fit.length && fresh.length) {
        setError(over);
        return Promise.resolve();
      }
      const next = [...before, ...fit];
      const first = next.findIndex((s) => specs[0] && keyOf(s) === keyOf(specs[0]));
      return start(pickedRef.current, next, optionsRef.current).then(() => {
        if (show) setAt(Math.max(0, first));
        if (over) setError(over);
      });
    },
    [start],
  );
  const inputsRef = useRef(inputs);
  inputsRef.current = inputs;
  const pickedRef = useRef(picked);
  pickedRef.current = picked;
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const drop = (n: number) => {
    const next = inputs.filter((_, i) => i !== n);
    if (!next.length) {
      reset();
      leaving.setAddress("#/infer");
      return;
    }
    setAt((a) => Math.min(a > n ? a - 1 : a, next.length - 1));
    void start(picked, next.map((i) => i.spec), options);
  };

  const uploads = useUploads();
  const limitsRef = useRef(limits);
  limitsRef.current = limits;
  const send = useCallback((files: File[]) => {
    const here = inputsRef.current.filter((i) => !i.gone).length;
    uploader.send(files, limitsRef.current, (limitsRef.current?.max_inputs ?? 200) - (lookRef.current ? here : 0));
  }, []);
  // what arrived is looked at here, also what arrived while another menu was open
  const [adding, setAdding] = useState(false); // one change at a time: what arrives meanwhile goes in together after it
  const settledIn = !!picked.length && (!lastLook || !!look);
  useEffect(() => {
    if (!uploads.arrived.length || !settledIn || adding) return;
    const came = uploader.take();
    const shown = came.find((a) => a.first);
    const specs = came.map((a): InputSpec => ({ kind: "upload", id: a.up.id }));
    setAdding(true);
    void add(shown ? [{ kind: "upload", id: shown.up.id }, ...specs] : specs, false, !!shown).finally(() => setAdding(false));
    void refreshLimits();
  }, [uploads.arrived, settledIn, adding, add, refreshLimits]);
  const [over, setOver] = useState(false);
  useEffect(() => {
    const paste = (e: ClipboardEvent) => {
      const files = Array.from(e.clipboardData?.files ?? []);
      if (!files.length) return;
      e.preventDefault();
      send(files.map((f, i) => (f.name && f.name !== "image.png" ? f : new File([f], `붙여 넣은 그림 ${new Date().toLocaleTimeString("ko-KR")}${i ? ` ${i + 1}` : ""}.png`, { type: f.type }))));
    };
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  }, [send]);
  const dropped = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const files = Array.from(e.dataTransfer.files);
    if (files.length) send(files);
  };

  const input = inputs[Math.min(at, inputs.length - 1)] as InferInput | undefined;
  useEffect(() => setView(WHOLE), [input?.key]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName) || e.ctrlKey || e.metaKey || e.altKey || t.closest(".infer-video, .modal")) return;
      if (e.key === "ArrowRight") setAt((a) => Math.min(a + 1, inputs.length - 1));
      else if (e.key === "ArrowLeft") setAt((a) => Math.max(a - 1, 0));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [inputs.length]);

  // each model's answer to the input on screen; the newest one asked the way it is asked now
  const answers = useMemo(() => {
    const all = [...tasks.values()].sort((a, b) => a.id - b.id);
    return (m: LookModel, i: InferInput | undefined) => {
      if (!i) return undefined;
      const every = i.kind === "video" ? (look?.options.every ?? 0) : 0;
      const asked = `${m.asked}${every}`;
      return all.filter((t) => t.what === m.what && t.input === i.key && t.asked === asked).at(-1);
    };
  }, [tasks, look?.options.every]);

  const shownModels = look?.models ?? [];
  const [videoNow, setVideoNow] = useState<VideoNow | null>(null);
  const copies = useMemo(() => {
    if (input?.kind !== "video") return [];
    return [...tasks.values()].filter((t) => t.input === input.key && t.asked.split("|").pop() === String(look?.options.every ?? 0));
  }, [tasks, input, look?.options.every]);
  const colour = useColours(shownModels);
  const [recentOpen, setRecentOpen] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);

  return (
    <div
      className={`infer ${over ? "over" : ""}`}
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes("Files")) return;
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={(e) => !e.currentTarget.contains(e.relatedTarget as Node | null) && setOver(false)}
      onDrop={dropped}
    >
      <div className="page-head">
        <div>
          <h1>추론</h1>
          <p className="muted">모델을 골라 이미지나 영상에 바로 돌려 봅니다</p>
        </div>
        <div className="head-actions">
          {inputs.length > 0 && (
            <button onClick={() => (window.location.hash = "#/infer")} title="지금 보는 것을 두고 새로 시작합니다">
              <Icon name="plus" size={14} />
              새로 보기
            </button>
          )}
          <button onClick={() => setRecentOpen(true)}>
            <Icon name="clock" size={14} />
            최근에 본 것
          </button>
        </div>
      </div>
      {modelsError && <div className="error">{modelsError}</div>}
      <ModelCard
        models={models}
        picked={picked}
        look={look}
        options={options}
        most={limits?.max_models ?? 3}
        onPick={choose}
        onPlace={place}
        onRefresh={() => {
          void refreshModels();
          setLook((l) => (l ? { ...l, active: Math.max(1, l.active) } : l)); // look again soon
        }}
        take={take}
      />
      <InferSource
        release={release}
        limits={limits}
        uploads={uploads}
        onSend={send}
        most={limits?.max_inputs ?? 200}
        started={inputs.length > 0}
        fromDataset={inputs.length > 0 && inputs[0].spec.kind !== "upload"}
        onAdd={(specs, replace) => void add(specs, replace)}
        onFiles={() => setFilesOpen(true)}
      />
      {error && <div className="error">{error}</div>}

      {input && look && (
        <div className="infer-body">
          <section className="card infer-view">
            {input.kind === "video" ? (
              <VideoStage
                key={`${input.key}|${look.options.every ?? 0}`}
                input={input}
                copies={copies}
                every={look.options.every ?? 0}
                onNow={setVideoNow}
                answers={shownModels.map((m) => ({ model: m, task: answers(m, input) }))}
                shown={shown}
                colour={colour}
                view={view}
                onView={setView}
                onEvery={(every) => place({ every })}
                onAgain={() => void start(picked, inputs.filter((i) => !i.gone).map((i) => i.spec), options, true)}
              />
            ) : (
              <div className={`infer-sides n${shownModels.length}`}>
                {shownModels.map((m) => (
                  <ImageSide
                    key={`${m.what}|${m.asked}`}
                    model={m}
                    input={input}
                    task={answers(m, input)}
                    shown={shown}
                    colour={(id) => colour(m, id)}
                    several={shownModels.length > 1}
                    view={view}
                    onView={setView}
                    ready={ticket}
                    onAgain={() => void start(picked, inputs.filter((i) => !i.gone).map((i) => i.spec), options, true)}
                  />
                ))}
              </div>
            )}
            <Strip inputs={inputs} at={at} onPick={setAt} onDrop={drop} states={(i) => shownModels.map((m) => answers(m, i)?.state)} ready={ticket} />
          </section>
          <Side
            look={look}
            models={shownModels}
            input={input}
            inputs={inputs}
            answers={answers}
            now={input.kind === "video" ? videoNow : null}
            shown={shown}
            onShown={change}
            colour={colour}
            onStop={() => void api(`/infer/looks/${look.id}/stop`, { method: "POST" }).then(() => setLook((l) => (l ? { ...l, active: Math.max(1, l.active) } : l)))}
          />
        </div>
      )}
      {!input && !error && <p className="muted small infer-empty">이미지나 영상을 넣으면 여기에 결과가 나옵니다. 화면을 붙여 넣어도(Ctrl+V) 됩니다.</p>}
      {recentOpen && <Recent onClose={() => setRecentOpen(false)} now={look?.id} />}
      {filesOpen && <Files onClose={() => setFilesOpen(false)} onAdd={(id) => void add([{ kind: "upload", id }])} onGone={refreshLimits} limits={limits} isAdmin={isAdmin} />}
    </div>
  );
}

// ---- models -------------------------------------------------------------------------------------

function ModelCard({
  models,
  picked,
  look,
  options,
  most,
  onPick,
  onPlace,
  onRefresh,
  take,
}: {
  models: InferModel[] | null;
  picked: ModelSpec[];
  look: Look | null;
  options: LookOptions;
  most: number;
  onPick: (next: ModelSpec[]) => void;
  onPlace: (part: LookOptions) => void;
  onRefresh: () => void;
  take: (next: Look) => void;
}) {
  const what = picked[0]?.what ?? "";
  const { data: places } = usePolling(
    () => (what ? api<{ id: string; name: string; gpus: number; why: string }[]>(`/infer/places?what=${encodeURIComponent(what)}`) : Promise.resolve([])),
    30000,
    [what],
  );
  const project = useChosenProject();
  // what is picked stays in the list, whoever's it is (a look opened again)
  const offered = useMemo(
    () => (models ?? []).filter((m) => !project || !m.project || m.project.id === project || picked.some((p) => p.what === m.what)),
    [models, project, picked],
  );
  const groups = useMemo(() => {
    const by = new Map<string, InferModel[]>();
    for (const m of offered) {
      const name = m.project?.name ?? "오토라벨 모듈";
      by.set(name, [...(by.get(name) ?? []), m]);
    }
    return [...by];
  }, [offered]);
  if (models && models.length === 0) {
    return (
      <section className="card">
        <strong>모델</strong>
        <p className="muted infer-note">
          아직 모델이 없습니다. <a href={projectHref("training", project)}>학습</a>하거나 <a href={projectHref("models", project)}>모델 화면</a>에서 가중치를 올리면 여기서 돌려 볼 수 있습니다.
        </p>
      </section>
    );
  }
  const other = offered.find((m) => m.mode && !picked.some((p) => p.what === m.what));
  const someGpu = places?.some((p) => p.gpus && !p.why && (!options.node || p.id === options.node));
  return (
    <section className="card infer-models">
      <div className="infer-row">
        <strong>모델</strong>
        {picked.map((spec, n) => {
          const m = models?.find((x) => x.what === spec.what);
          return (
            <Fragment key={n}>
              <select
                value={spec.what}
                aria-label={`모델 ${n + 1}`}
                onChange={(e) => onPick(picked.map((p, i) => (i === n ? { what: e.target.value } : p)))}
              >
                {!m && <option value={spec.what}>{look?.models.find((x) => x.what === spec.what)?.name ?? "모델을 고르세요"}</option>}
                {groups.map(([name, list]) => (
                  <optgroup key={name} label={name}>
                    {list.map((x) => (
                      <option key={x.what} value={x.what} disabled={!x.mode} title={x.why}>
                        {[title(x), taskLabel(x.task), x.library, ...x.aliases].filter(Boolean).join(" · ")}
                        {x.mode ? "" : ` (${x.why})`}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
              {(m?.text ?? false) && <Words value={spec.words ?? ""} onChange={(words) => onPick(picked.map((p, i) => (i === n ? { ...p, words } : p)))} />}
              {picked.length > 1 && (
                <button className="icon-btn" onClick={() => onPick(picked.filter((_, i) => i !== n))} aria-label={`모델 ${n + 1} 빼기`} title="비교에서 빼기">
                  <Icon name="x" size={14} />
                </button>
              )}
            </Fragment>
          );
        })}
        {picked.length < most && other && (
          <button onClick={() => onPick([...picked, { what: other.what }])}>
            <Icon name="columns" size={14} />
            다른 모델과 비교
          </button>
        )}
        <span className="spacer" />
        {(places?.length ?? 0) > 1 && (
          <select className="infer-place" value={options.node ?? ""} onChange={(e) => onPlace({ node: e.target.value })} aria-label="서버" title="어느 서버에서 돌릴지">
            <option value="">서버 자동</option>
            {places?.map((p) => (
              <option key={p.id} value={p.id} disabled={!!p.why}>
                {p.name}
                {p.why ? ` (${p.why})` : ""}
              </option>
            ))}
          </select>
        )}
        {someGpu && (
          <select className="infer-place" value={options.device ?? ""} onChange={(e) => onPlace({ device: e.target.value })} aria-label="장치">
            <option value="">GPU로</option>
            <option value="cpu">CPU로</option>
          </select>
        )}
      </div>
      {project && models && !models.some((m) => m.project?.id === project) && (
        <p className="muted small infer-note">
          이 프로젝트에는 아직 모델이 없습니다. 다른 프로젝트의 모델을 쓰려면 위에서 &quot;모든 프로젝트&quot;를 고르세요.
        </p>
      )}
      {look?.models.map((m) => (
        <SessionLine key={m.what + m.asked} look={look} model={m} several={look.models.length > 1} onRefresh={onRefresh} take={take} />
      ))}
    </section>
  );
}

/** What a text model looks for, sent when it is done being typed. */
function Words({ value, onChange }: { value: string; onChange: (words: string) => void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const send = () => text.trim() !== value && onChange(text.trim());
  return (
    <span className="infer-words">
      <input
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && !composing(e.nativeEvent) && send()}
        onBlur={send}
        placeholder="찾을 것을 쉼표로 (예: car, person)"
        aria-label="찾을 단어"
      />
      <button onClick={send} disabled={!text.trim() || text.trim() === value}>
        찾기
      </button>
    </span>
  );
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function SessionLine({ look, model, several, onRefresh, take }: { look: Look; model: LookModel; several: boolean; onRefresh: () => void; take: (l: Look) => void }) {
  const s = model.session;
  const [left, setLeft] = useState<number | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (s?.left_s === null || s?.left_s === undefined) return setLeft(null);
    const until = Date.now() + s.left_s * 1000;
    const tick = () => setLeft(Math.max(0, Math.round((until - Date.now()) / 1000)));
    tick();
    const timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, [s]);
  if (!s) return null;
  const off = () =>
    api(`/infer/sessions/${s.id}/off`, { method: "POST" }).then(onRefresh, (e) => setError(e instanceof Error ? e.message : String(e)));
  const cpu = () =>
    api<Look>(`/infer/looks/${look.id}/device`, { body: { device: "cpu" } }).then(take, (e) => setError(e instanceof Error ? e.message : String(e)));
  const where = `${s.node.name} · ${s.device === "cpu" ? "CPU" : `GPU ${s.gpus.join(", ")}`.trim()}`;
  const slow = s.mode === "serve" ? "" : s.mode === "module" ? "모듈의 모델은 볼 때마다 새로 불러와 느립니다." : "켜 둘 수 없는 모델 종류라 볼 때마다 새로 불러옵니다. 느립니다.";
  return (
    <div className="infer-session" data-state={s.state}>
      {several && <b>{title(model)}</b>}
      {s.state === "waiting" && (
        <>
          <span className="tag infer-wait">기다리는 중</span>
          <span className="muted small">{s.wait_reason}</span>
          {s.device !== "cpu" && (
            <button className="link small" onClick={() => void cpu()}>
              기다리지 않고 CPU로
            </button>
          )}
        </>
      )}
      {s.state === "loading" && (
        <>
          <span className="tag infer-wait">
            <span className="spin">
              <Icon name="refresh" size={12} />
            </span>{" "}
            모델을 불러오는 중
          </span>
          <span className="muted small infer-said" title={s.note}>
            {where}
            {s.note ? ` · ${s.note}` : ""}
          </span>
        </>
      )}
      {(s.state === "ready" || s.state === "closing") && (
        <>
          <span className="tag infer-on">{left === null ? "모델 켜져 있음 · 보는 중" : `모델 켜져 있음 · ${clock(left)} 뒤 꺼짐`}</span>
          <span className="muted small">{where}</span>
        </>
      )}
      {s.state === "closed" && (
        <>
          <span className="tag">꺼짐</span>
          <span className="muted small">{s.why || "다음에 볼 때 다시 켭니다."}</span>
        </>
      )}
      {["waiting", "loading", "ready"].includes(s.state) && (
        <button className="link small" onClick={() => void off()} title="모델을 끄고 GPU를 돌려줍니다">
          끄기
        </button>
      )}
      {slow && s.state !== "closed" && <span className="muted small">{slow}</span>}
      {error && <span className="bad-text small">{error}</span>}
    </div>
  );
}

// ---- one image, one model ------------------------------------------------------------------------

export function TaskNote({ task, model, onAgain }: { task: InferTask | undefined; model: LookModel; onAgain: () => void }) {
  if (!task || task.state === "done") return null;
  if (task.state === "queued" || task.state === "running") {
    return (
      <div className="infer-doing" role="status">
        <span className="spin">
          <Icon name="refresh" size={14} />
        </span>
        {task.state === "running" ? "찾는 중…" : waitsFor(model)}
      </div>
    );
  }
  return (
    <div className="infer-failed" role="alert">
      <span>{task.state === "stopped" ? "멈췄습니다." : task.error || "실패했습니다."}</span>
      <button className="small" onClick={onAgain}>
        다시
      </button>
    </div>
  );
}

/** What an input that is not looked at yet waits for. */
function waitsFor(model: LookModel): string {
  const film = model.session?.video;
  if (film) return `${film.mine ? "앞에 넣은" : "다른 사람이 넣은"} 영상을 보고 있습니다${film.left_s ? ` · ${about(film.left_s)} 뒤` : ""}`;
  if (model.session?.state === "waiting") return "서버의 자리를 기다리는 중…";
  if (model.session?.state === "loading") return "모델을 불러오는 중…";
  return "차례를 기다리는 중…";
}

function ImageSide({
  model,
  input,
  task,
  shown,
  colour,
  several,
  view,
  onView,
  ready,
  onAgain,
}: {
  model: LookModel;
  input: InferInput;
  task: InferTask | undefined;
  shown: Shown;
  colour: (id: number) => string;
  several: boolean;
  view: View;
  onView: (v: View) => void;
  ready: boolean;
  onAgain: () => void;
}) {
  const [bad, setBad] = useState(false);
  const [size, setSize] = useState({ w: input.width, h: input.height });
  useEffect(() => {
    setBad(false);
    setSize({ w: input.width, h: input.height });
  }, [input.key, input.width, input.height]);
  const found = visible(model, task?.result, shown);
  const top = task?.result.top;
  return (
    <figure className="infer-side">
      {several && (
        <figcaption>
          <b>{title(model)}</b>
          <span className="muted small">{task?.state === "done" ? (top ? "" : `${found.length}개`) : ""}</span>
        </figcaption>
      )}
      {input.gone || !input.url ? (
        <div className="infer-gone muted">{input.gone ? "지워진 파일입니다. 목록에서 빼 주세요." : "이미지가 있는 서버를 알 수 없습니다."}</div>
      ) : (
        <Stage
          width={size.w}
          height={size.h}
          view={view}
          onView={onView}
          label={`${input.name}, ${title(model)}`}
          overlay={(px) => (
            <Shapes
              width={size.w}
              height={size.h}
              px={px}
              model={model}
              found={found}
              shown={shown}
              colour={colour}
              truth={shown.truth && input.truth && !sameTask(input.task, "classify") ? { labels: input.truth.labels, task: input.task ?? "detect", hidden: input.truth.hidden } : null}
            />
          )}
        >
          {input.thumb && <img src={input.thumb} alt="" className="infer-under" draggable={false} />}
          {ready && !bad && (
            <img
              src={input.url}
              alt={input.name}
              data-input={input.key}
              draggable={false}
              onError={() => setBad(true)}
              onLoad={(e) => {
                const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
                // the shape as the browser turned it: what is registered may be the file's own way round
                if (w && h && Math.abs(w / h - size.w / size.h) > 0.02) setSize({ w, h });
              }}
            />
          )}
        </Stage>
      )}
      {bad && <p className="bad-text small">원본을 받지 못했습니다. 이미지가 있는 노드가 꺼져 있거나 파일이 바뀌었을 수 있습니다.</p>}
      <TaskNote task={task} model={model} onAgain={onAgain} />
      {top && <Top model={model} top={top} colour={colour} />}
    </figure>
  );
}

function Top({ model, top, colour }: { model: InferModel; top: [number, number][]; colour: (id: number) => string }) {
  return (
    <ol className="infer-top">
      {top.map(([id, p], i) => (
        <li key={id} className={i ? "" : "first"}>
          <span>{nameOf(model, id)}</span>
          <span className="infer-bar">
            <i style={{ width: `${p * 100}%`, background: colour(id) }} />
          </span>
          <b>{(p * 100).toFixed(1)}%</b>
        </li>
      ))}
    </ol>
  );
}

// ---- the inputs --------------------------------------------------------------------------------------

function Strip({
  inputs,
  at,
  onPick,
  onDrop,
  states,
  ready,
}: {
  inputs: InferInput[];
  at: number;
  onPick: (n: number) => void;
  onDrop: (n: number) => void;
  states: (i: InferInput) => (InferTask["state"] | undefined)[];
  ready: boolean;
}) {
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    list.current?.children[at]?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [at]);
  return (
    <div className="infer-strip" ref={list} role="listbox" aria-label="넣은 것">
      {inputs.map((input, n) => {
        const now = states(input);
        const state = now.includes("failed") ? "failed" : now.some((s) => s === "running" || s === "queued") ? "busy" : now.includes("stopped") ? "stopped" : "";
        return (
          <div key={input.key} className={`infer-thumb ${n === at ? "on" : ""}`} data-state={state}>
            <button role="option" aria-selected={n === at} onClick={() => onPick(n)} title={input.name}>
              {input.kind === "video" ? (
                <span className="infer-film">
                  <Icon name="play" size={20} />
                </span>
              ) : (input.thumb || (ready && input.url)) && !input.gone ? (
                <img src={input.thumb ?? input.url ?? ""} alt="" loading="lazy" />
              ) : (
                <span className="infer-film muted">없음</span>
              )}
              <span>{input.name}</span>
            </button>
            <button className="infer-x" onClick={() => onDrop(n)} aria-label={`${input.name} 빼기`} title="목록에서 빼기">
              <Icon name="x" size={12} />
            </button>
          </div>
        );
      })}
    </div>
  );
}

// ---- beside the picture: what is shown, and taking it away -----------------------------------------------

export function save(name: string, content: Blob) {
  const url = URL.createObjectURL(content);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const stem = (name: string) => name.replace(/\.[^.]+$/, "");
const round = (v: number, n = 1) => Number(v.toFixed(n));

/** What is on screen of one answer, in the picture's own pixels. */
function rowsOf(model: InferModel, input: { width: number; height: number }, result: InferResult | undefined, shown: Shown) {
  if (result?.top) return result.top.map(([id, p]) => ({ class: nameOf(model, id), confidence: round(p, 4) }));
  const w = input.width || 1;
  const h = input.height || 1;
  return visible(model, result, shown).map(({ label: b, score }) => ({
    class: nameOf(model, b[0]),
    confidence: score === null ? null : round(score, 4),
    x: round((b[1] - b[3] / 2) * w),
    y: round((b[2] - b[4] / 2) * h),
    width: round(b[3] * w),
    height: round(b[4] * h),
    ...(sameTask(model.task, "segment") && b.length >= 11
      ? { outline: Array.from({ length: (b.length - 5) >> 1 }, (_, i) => [round(b[5 + i * 2] * w), round(b[6 + i * 2] * h)]) }
      : {}),
    ...(sameTask(model.task, "pose")
      ? { keypoints: Array.from({ length: Math.floor((b.length - 5) / 3) }, (_, i) => [round(b[5 + i * 3] * w), round(b[6 + i * 3] * h), b[7 + i * 3] > 0]) }
      : {}),
  }));
}

function Side({
  look,
  models,
  input,
  inputs,
  answers,
  now,
  shown,
  onShown,
  colour,
  onStop,
}: {
  look: Look;
  models: LookModel[];
  input: InferInput;
  inputs: InferInput[];
  answers: (m: LookModel, i: InferInput | undefined) => InferTask | undefined;
  now: VideoNow | null; // a video: the answers at the moment on screen
  shown: Shown;
  onShown: (part: Partial<Shown>) => void;
  colour: (m: InferModel, id: number) => string;
  onStop: () => void;
}) {
  const [json, setJson] = useState(false);
  const [copied, setCopied] = useState(false);
  const classify = models.every((m) => sameTask(m.task, "classify"));
  const video = input.kind === "video";
  const resultNow = useCallback(
    (m: LookModel): InferResult | undefined => {
      const task = answers(m, input);
      return video ? now?.results[task?.id ?? 0] : task?.result;
    },
    [answers, input, video, now],
  );
  // every class any model found in this input, however unsure, with how many are on screen by model
  const classes = useMemo(() => {
    const found = new Map<string, { colour: string; counts: number[]; any: number }>();
    models.forEach((m, n) => {
      const result = resultNow(m);
      for (const id of now?.seen[answers(m, input)?.id ?? 0] ?? []) {
        const name = nameOf(m, id);
        if (!found.has(name)) found.set(name, { colour: colour(m, id), counts: models.map(() => 0), any: 0 });
      }
      (result?.labels ?? []).forEach((label, i) => {
        const name = nameOf(m, label[0]);
        const row = found.get(name) ?? { colour: colour(m, label[0]), counts: models.map(() => 0), any: 0 };
        row.any += 1;
        if ((result?.scores?.[i] ?? 1) >= shown.conf) row.counts[n] += 1;
        found.set(name, row);
      });
    });
    const sum = (r: { counts: number[] }) => r.counts.reduce((a, b) => a + b, 0);
    if (video) return [...found].sort((a, b) => a[0].localeCompare(b[0])); // in place while it plays
    return [...found].sort((a, b) => sum(b[1]) - sum(a[1]) || b[1].any - a[1].any || a[0].localeCompare(b[0]));
  }, [models, input, answers, resultNow, now, video, colour, shown.conf]);
  const done = models.map((m) => answers(m, input));
  const size = done.find((t) => t?.result.video)?.result.video ?? input;
  const record = () => ({
    [video ? "video" : "image"]: input.name,
    ...(video ? { time: now?.time } : {}),
    width: size.width,
    height: size.height,
    ...(classify ? {} : { min_confidence: shown.conf }),
    models: models.map((m) => ({ model: title(m), predictions: rowsOf(m, size, resultNow(m), shown) })),
  });
  const csv = () => {
    const cell = (v: unknown) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v ?? ""));
    const lines = [classify ? "파일,모델,순위,클래스,확률" : "파일,모델,클래스,확신도,x,y,폭,높이,이미지 폭,이미지 높이"];
    for (const i of inputs.filter((i) => i.kind === "image")) {
      for (const m of models) {
        rowsOf(m, i, answers(m, i)?.result, shown).forEach((r, n) => {
          const rest = "x" in r ? [r.class, r.confidence, r.x, r.y, r.width, r.height, i.width, i.height] : [n + 1, r.class, r.confidence];
          lines.push([i.name, title(m), ...rest].map(cell).join(","));
        });
      }
    }
    save("추론 결과.csv", new Blob([`\ufeff${lines.join("\r\n")}\r\n`], { type: "text/csv;charset=utf-8" }));
  };
  const picture = () => {
    const img = document.querySelector<HTMLImageElement>(`img[data-input="${CSS.escape(input.key)}"]`);
    if (!img?.complete || !img.naturalWidth) return;
    for (const m of models) {
      const canvas = document.createElement("canvas");
      paint(canvas, img, img.naturalWidth, img.naturalHeight, m, visible(m, answers(m, input)?.result, shown), shown, (id) => colour(m, id));
      canvas.toBlob((blob) => blob && save(`${stem(input.name)}${models.length > 1 ? ` ${title(m)}` : ""} 추론.png`, blob), "image/png");
    }
  };
  const finished = done.some((t) => t?.state === "done" || (video && t?.result.video));
  const text = json ? JSON.stringify(record(), null, 1) : "";
  const toggle = (name: string) => {
    const off = new Set(shown.off);
    if (!off.delete(name)) off.add(name);
    onShown({ off });
  };
  return (
    <aside className="card infer-tools">
      {!classify && (
        <>
          <label className="infer-conf">
            <span>
              확신도 <b>{Math.round(shown.conf * 100)}% 이상</b>
            </span>
            <input type="range" min={5} max={95} value={Math.round(shown.conf * 100)} onChange={(e) => onShown({ conf: Number(e.target.value) / 100 })} />
          </label>
          <p className="muted small">다시 돌리지 않고 바로 바뀝니다</p>
          <div className="infer-head">
            <strong>클래스</strong>
            {classes.length > 1 && (
              <button className="link small" onClick={() => onShown({ off: shown.off.size ? new Set() : new Set(classes.map(([name]) => name)) })}>
                {shown.off.size ? "모두 보기" : "모두 끄기"}
              </button>
            )}
          </div>
          <div className="infer-classes">
            {classes.map(([name, row]) => (
              <label key={name} className={row.counts.some(Boolean) ? "" : "none"}>
                <input type="checkbox" checked={!shown.off.has(name)} onChange={() => toggle(name)} />
                <i style={{ background: row.colour }} />
                <span title={name}>{name}</span>
                {row.counts.map((n, k) => (
                  <b key={k} title={models.length > 1 ? title(models[k]) : undefined}>
                    {n}
                  </b>
                ))}
              </label>
            ))}
            {classes.length === 0 && <span className="muted small">{finished ? "찾은 것이 없습니다." : "–"}</span>}
          </div>
          <div className="infer-head">
            <strong>이름표</strong>
          </div>
          <div className="infer-choice" role="group" aria-label="이름표">
            {(["both", "name", "none"] as const).map((tag) => (
              <button key={tag} className={shown.tag === tag ? "on" : ""} aria-pressed={shown.tag === tag} onClick={() => onShown({ tag })}>
                {{ both: "이름+점수", name: "이름", none: "없음" }[tag]}
              </button>
            ))}
          </div>
          <label className="infer-check">
            <input type="checkbox" checked={shown.fill} onChange={(e) => onShown({ fill: e.target.checked })} /> 박스 채우기
          </label>
        </>
      )}
      {input.truth && (
        <label className="infer-check">
          <input type="checkbox" checked={shown.truth} onChange={(e) => onShown({ truth: e.target.checked })} /> 정답 함께 보기{!classify && (input.truth.hidden?.length ? " (흰 점선, 가릴 곳은 빗금)" : " (흰 점선)")}
        </label>
      )}
      {classify && shown.truth && input.truth && (
        <p className="small">
          정답: <b>{input.truth.labels.map((l) => input.truth?.classes.find(([id]) => id === l[0])?.[1] ?? l[0]).join(", ") || "없음"}</b>
        </p>
      )}
      <div className="muted small infer-times">
        {done.map((t, n) =>
          t && t.ms > 0 ? (
            <div key={n}>
              {models.length > 1 && `${title(models[n])} · `}
              {video ? "한 화면 " : ""}
              {t.ms >= 1000 ? `${(t.ms / 1000).toFixed(1)}초` : `${Math.round(t.ms)} ms`}
            </div>
          ) : null,
        )}
      </div>
      {look.active > 0 && (
        <button className="small" onClick={onStop} title="아직 보지 않은 것을 보지 않습니다. 지금까지 나온 것은 남습니다.">
          멈추기 ({look.active}개 남음)
        </button>
      )}
      {video && models.map((m) => <TakeVideo key={m.what + m.asked} model={m} task={answers(m, input)} shown={shown} colour={colour} several={models.length > 1} name={input.name} />)}
      {video && (
        <button className="small" aria-pressed={json} onClick={() => setJson(!json)} disabled={!finished}>
          지금 화면의 JSON
        </button>
      )}
      {!video && (
        <div className="infer-take">
          <button className="small" aria-pressed={json} onClick={() => setJson(!json)} disabled={!finished}>
            JSON
          </button>
          <button className="small" onClick={picture} disabled={!finished || classify} title="지금 화면의 확신도와 클래스대로 그립니다">
            그림 받기
          </button>
          <button className="small" onClick={csv} disabled={!finished} title={inputs.length > 1 ? "넣은 이미지 모두, 지금 화면의 확신도와 클래스대로" : "지금 화면의 확신도와 클래스대로"}>
            CSV 받기
          </button>
        </div>
      )}
      {text && (
        <div className="infer-json">
          <pre>{text}</pre>
          <div className="infer-take">
            <button
              className="small"
              onClick={(e) =>
                void copyText(text, e.currentTarget.parentElement).then((ok) => {
                  setCopied(ok);
                  setTimeout(() => setCopied(false), 1500);
                })
              }
            >
              {copied ? "복사됨" : "복사"}
            </button>
            <button className="small" onClick={() => save(`${stem(input.name)}.json`, new Blob([text], { type: "application/json" }))}>
              받기
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}

/** A video's answers to take away: every moment's as JSON or CSV, and the video with them drawn on it. */
function TakeVideo({
  model,
  task,
  shown,
  colour,
  several,
  name,
}: {
  model: LookModel;
  task: InferTask | undefined;
  shown: Shown;
  colour: (m: InferModel, id: number) => string;
  several: boolean;
  name: string;
}) {
  const [format, setFormat] = useState<"webm" | "mp4">("webm");
  const [error, setError] = useState("");
  const [asked, setAsked] = useState(false);
  const drawn = task?.result.drawn;
  useEffect(() => setAsked(false), [drawn?.state]);
  // the look is not followed when nothing is being answered: this asks by itself while the video is drawn
  const { data: later } = usePolling(
    () => (asked || drawn?.state === "making" ? api<InferResult["drawn"]>(`/infer/tasks/${task?.id}/drawn`) : Promise.resolve(null)),
    asked || drawn?.state === "making" ? 1500 : 0,
    [asked, drawn?.state, task?.id],
  );
  const now = later ?? drawn;
  if (!task?.result.video?.frames) return null;
  const off = [...shown.off];
  const take = (kind: "json" | "csv") => {
    setError("");
    const query = new URLSearchParams({ format: kind, conf: String(shown.conf), off: JSON.stringify(off) });
    downloadFile(`/infer/tasks/${task.id}/found?${query}`, `${stem(name)}${several ? ` ${title(model)}` : ""} 추론.${kind}`).catch((e) => setError(String(e.message ?? e)));
  };
  const make = () => {
    setError("");
    const colours = model.classes.map((_, id) => rgbOf(colour(model, id)).map((v) => Math.round(v * 255)));
    const body = { conf: shown.conf, off, tag: shown.tag, fill: shown.fill, colours, format };
    api(`/infer/tasks/${task.id}/drawn`, { body }).then(() => setAsked(true), (e) => setError(e instanceof Error ? e.message : String(e)));
  };
  return (
    <div className="infer-take-video">
      {several && <b className="small">{title(model)}</b>}
      <div className="infer-take">
        <button className="small" onClick={() => take("json")} title="시각마다 찾은 것, 지금 화면의 확신도와 클래스대로">
          JSON 받기
        </button>
        <button className="small" onClick={() => take("csv")} title="시각마다 찾은 것, 지금 화면의 확신도와 클래스대로">
          CSV 받기
        </button>
      </div>
      <div className="infer-take">
        <button className="small" onClick={make} disabled={now?.state === "making"} title="지금 화면의 확신도, 클래스, 이름표대로 그린 영상을 서버에서 만듭니다">
          {now?.state === "making" ? `그리는 중 ${Math.round(now.done * 100)}%` : "그린 영상 만들기"}
        </button>
        <select value={format} onChange={(e) => setFormat(e.target.value as "webm" | "mp4")} aria-label="영상 형식" title="webm은 브라우저와 VLC에서, mp4(MPEG-4)는 문서 프로그램과 플레이어에서 열립니다">
          <option value="webm">webm</option>
          <option value="mp4">mp4</option>
        </select>
      </div>
      {now?.state === "ready" && (
        <a className="link small" href={`/media/infer/drawn/${task.id}`} download>
          <Icon name="download" size={13} />
          그린 영상 받기 ({now.format}, {bytesLabel(now.bytes)})
        </a>
      )}
      {(error || now?.state === "failed") && <span className="bad-text small">{error || now?.error}</span>}
    </div>
  );
}

// ---- uploads ----------------------------------------------------------------------------------------------

function Files({
  onClose,
  onAdd,
  onGone,
  limits,
  isAdmin,
}: {
  onClose: () => void;
  onAdd: (id: string) => void;
  onGone: () => unknown;
  limits: InferLimits | null;
  isAdmin: boolean;
}) {
  const { data: files, refresh } = usePolling(() => api<Upload[]>("/infer/uploads"), 0);
  const [error, setError] = useState("");
  const remove = async (list: Upload[]) => {
    if (list.length > 1 && !window.confirm(`올린 파일 ${list.length}개를 모두 지울까요? 거기서 찾은 결과도 함께 지워집니다.`)) return;
    try {
      for (const f of list) await api(`/infer/uploads/${f.id}`, { method: "DELETE" });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    void refresh();
    void onGone();
  };
  return (
    <Modal title="내가 올린 파일" onClose={onClose}>
      <p className="muted">
        나만 볼 수 있고, 올린 지 {limits?.keep_days ?? 7}일이 지나면 지워집니다.
        {isAdmin && " 기간은 설정에서 바꿉니다."}
      </p>
      {error && <div className="error">{error}</div>}
      <div className="infer-files">
        {files?.map((f) => (
          <div key={f.id}>
            <Icon name={f.kind === "video" ? "play" : "images"} size={14} />
            <span title={f.name}>{f.name}</span>
            <span className="muted small">{bytesLabel(f.bytes)}</span>
            <span className="muted small">{new Date(f.until).toLocaleDateString("ko-KR")}까지</span>
            <button className="small" onClick={() => { onAdd(f.id); onClose(); }}>
              보기
            </button>
            <button className="small danger" onClick={() => void remove([f])}>
              지우기
            </button>
          </div>
        ))}
        {files?.length === 0 && <p className="muted">올린 파일이 없습니다.</p>}
      </div>
      <div className="modal-actions">
        {(files?.length ?? 0) > 1 && (
          <button className="danger" onClick={() => void remove(files ?? [])}>
            모두 지우기
          </button>
        )}
        <button onClick={onClose}>닫기</button>
      </div>
    </Modal>
  );
}

function Recent({ onClose, now }: { onClose: () => void; now?: string }) {
  const { data: looks, refresh } = usePolling(() => api<RecentLook[]>("/infer/looks"), 0);
  return (
    <Modal title="최근에 본 것" onClose={onClose}>
      <div className="infer-files">
        {looks?.map((l) => (
          <div key={l.id}>
            <a href={`#/infer/look/${l.id}`} onClick={onClose}>
              <b>{l.first}</b>
              {l.count > 1 && ` 외 ${l.count - 1}개`}
              <span className="muted small">{l.models.join(" / ")}</span>
            </a>
            <span className="muted small">{timeAgo(l.used_at)}</span>
            {l.id !== now && (
              <button className="icon-btn" aria-label="기록 지우기" title="기록 지우기" onClick={() => void api(`/infer/looks/${l.id}`, { method: "DELETE" }).then(refresh)}>
                <Icon name="x" size={14} />
              </button>
            )}
          </div>
        ))}
        {looks?.length === 0 && <p className="muted">아직 본 것이 없습니다.</p>}
      </div>
    </Modal>
  );
}
