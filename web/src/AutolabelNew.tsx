import { METRIC_LABEL } from "./trainTypes";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { AliasChip } from "./Annotate";
import type { TargetDataset, Targets } from "./Autolabel";
import { ClassList, LabelsStep } from "./AutolabelLabels";
import { OldLabelsStep } from "./AutolabelOld";
import type { AutolabelRun, RunDetail } from "./AutolabelRuns";
import { Step } from "./AutolabelStep";
import { InstallHere, PrepareServer, environmentSays, fetchSays } from "./EngineSetup";
import { AllProjects, ProjectPicker, rememberProject, useProject } from "./ProjectPicker";
import { DataAfterChoice, type GpuChoice, GpuChips, ImagesNote, PlaceGrid, PlaceRow, type PlaceServer, ServerSelect, copiedTo, gpuBody, spaceShort } from "./ServerPlace";
import { api } from "./api";
import { type AutolabelModel, type LabelSetView, type ReleaseInfo, sameTask, taskLabel } from "./catalogTypes";
import {
  type Engine,
  type EngineDataset,
  type EngineModel,
  type EngineRequest,
  type EngineRunInfo,
  type EngineServer,
  type EngineSetting,
  callModule,
  count,
  isReady,
  message,
  settingSays,
  useEngines,
} from "./engine";
import { type Label, type Old, askedLabels, familiesOf, fromClasses, fromRequest, linkModels, oldMap, picksFrom, picksOf, wantedLabels } from "./engineLabels";
import { Icon, usePolling, useTyped, useUnsaved } from "./ui";
import "./engine.css";

/** What starting one with a registered model asks the Hub: its models that fit, and the servers. */
interface Offer {
  todo: number | null;
  keep: number;
  models: AutolabelModel[];
  servers: { default: string; holder: { id: string; name: string } | null; items: number; bytes: number; nodes: PlaceServer[]; problem: string };
}

type Target = { kind: "dataset" | "set"; id: string };

const SPLITS = ["train", "val", "test"];
const WARM_UP_S = 15; // loading the models

/** What the page was opened for: #/autolabel/new[/fixed | /text | /set/<id> | /release/<id> | /again/<run> | /run/<run>]. */
function asked(): { what: string; id: string } {
  const [, , , what = "", id = ""] = window.location.hash.split("/");
  return { what, id };
}

const imagesOf = (d: TargetDataset | undefined, states: string[], split = "") =>
  Object.entries(d?.counts ?? {})
    .filter(([s]) => !split || s === split)
    .reduce((total, [, c]) => total + states.reduce((t, s) => t + (c[s] ?? 0), 0), 0);
const EVERY = ["labelled", "background", "unlabelled"];

/** A guess, said as one. */
function roughly(seconds: number): string {
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "1분 안쪽";
  return minutes < 60 ? `약 ${minutes}분` : `약 ${Math.floor(minutes / 60)}시간${minutes % 60 ? ` ${minutes % 60}분` : ""}`;
}

/**
 * 새 오토라벨: which images, which models, what to find, what becomes of the labels there, and go. A registered model
 * (Closed-Voca) labels the images without labels of a set; an installed labeler's models, with fixed classes or told in
 * words, look over a whole dataset together and confirm each other. What fits most is filled in, so that data, a model
 * and 시작 are enough.
 */
export function AutolabelNew({ isAdmin }: { isAdmin: boolean }) {
  const open = useRef(asked()).current;
  // the project chosen in the top bar; with 모든 프로젝트 the one picked here, which is asked for first
  const { projects, projectId: offered, choose, chosen: inOne } = useProject();
  const [asking, setAsking] = useState(""); // picked here
  const projectId = inOne || asking || projects?.length === 1 ? offered : "";
  const { engines, refresh: refreshEngines } = useEngines(15000);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { typed, reset, form } = useTyped();
  useUnsaved(typed, undefined, reset);

  // ---- 1. data
  const [target, setTarget] = useState<Target | null>(null);
  const [tab, setTab] = useState<Target["kind"]>("dataset");
  const [find, setFind] = useState("");
  const [arrived, setArrived] = useState(!["set", "release", "again", "run"].includes(open.what)); // where it was opened from is known
  const [again, setAgain] = useState<EngineRequest | null>(null); // an earlier run to start from, until its dataset is read
  const [wanted, setWanted] = useState(""); // the registered model to begin with
  const { data: targets } = usePolling(
    () => (projectId && arrived ? api<Targets>(`/autolabel/targets?project_id=${projectId}`) : Promise.resolve(null)),
    0,
    [projectId, arrived],
  );
  const lister = engines?.[0]?.name ?? "";
  const { data: infos } = usePolling(
    () => (projectId && lister && arrived ? callModule<EngineDataset[]>(lister, "datasets.list", { project: projectId }) : Promise.resolve(null)),
    0,
    [projectId, lister, arrived],
  );
  const dataset = target?.kind === "dataset" ? targets?.datasets.find((d) => d.id === target.id) : undefined;
  const set = target?.kind === "set" ? targets?.sets.find((s) => s.id === target.id) : undefined;
  const info = dataset ? infos?.find((d) => d.release === dataset.release.id) : undefined;
  const boxes = !dataset || sameTask(dataset.task, "detect");

  // ---- 2. models: one registered here, or any of one labeler's
  const [registered, setRegistered] = useState("");
  const [engineName, setEngineName] = useState("");
  const [ticked, setTicked] = useState<string[]>([]);
  const touched = useRef(false); // a person picked models: they stay when the data changes
  const query = dataset ? `release_id=${dataset.release.id}` : set ? `set_id=${set.id}` : "";
  const { data: offer, error: offerError } = usePolling(() => (query ? api<Offer>(`/autolabel/models?${query}`) : Promise.resolve(null)), 0, [query]);
  const engine = engines?.find((e) => e.name === engineName);
  const models = useMemo(() => (engine?.models ?? []).filter((m) => ticked.includes(m.id)), [engine, ticked]);
  const way = registered ? "model" : models.length ? "engine" : "";
  const [split, setSplit] = useState("");
  const without = dataset ? imagesOf(dataset, ["unlabelled"]) : (set?.todo ?? 0);
  const unlabelled = dataset ? imagesOf(dataset, ["unlabelled"], split) : (set?.todo ?? 0);
  const images = way === "engine" ? (info?.images ?? imagesOf(dataset, EVERY)) : unlabelled;
  const usable = (offer?.models ?? []).filter((m) => !m.problem);
  const pickRegistered = (id: string) => {
    setRegistered(id);
    setTicked([]);
  };
  const tick = (of: string, id: string, on: boolean) => {
    setRegistered("");
    setEngineName(of);
    // modes of one model: ticking one lets go of the other
    const all = engines?.find((e) => e.name === of)?.models ?? [];
    const mode = all.find((m) => m.id === id)?.one_of;
    const kept = ticked.filter((x) => x !== id && !(on && mode && all.find((m) => m.id === x)?.one_of === mode));
    setTicked(of === engineName ? (on ? [...kept, id] : kept) : on ? [id] : []);
  };

  // ---- 3 · 4. an engine's labels and the ones that are there
  const [labels, setLabels] = useState<Label[]>([]);
  const edited = useRef(false); // a person changed the labels: they are not made anew
  const [old, setOld] = useState<Old>({ mode: "", picks: {} });
  const classes = useMemo(() => (info?.classes ?? []).map((c) => c.name), [info]);
  const change = (next: Label[]) => {
    edited.current = true;
    setLabels(next);
  };
  const known = useMemo(() => (engines ?? []).flatMap((e) => e.models), [engines]);
  const knownKey = known.map((m) => m.id).join(",");
  useEffect(() => {
    if (!info) return;
    if (again && again.models.every((id) => known.some((m) => m.id === id))) {
      const made = fromRequest(again.labels);
      edited.current = true;
      setLabels(linkModels(made, known.filter((m) => !again.models.includes(m.id))));
      setOld({ mode: info.labelled ? (again.compare?.mode ?? "") : "", picks: again.compare ? picksFrom(again.compare.map, classes, made) : {} });
      setValues(again.settings);
      setAgain(null);
      return;
    }
    if (!edited.current) setLabels(fromClasses(classes, [], known));
    else setLabels((now) => linkModels(now, known));
  }, [info?.release, knownKey, again]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (info && !again) setOld((now) => (now.mode || !info.labelled ? { ...now, mode: info.labelled ? now.mode : "" } : { mode: "add", picks: {} }));
  }, [info?.release]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- 5. settings
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [name, setName] = useState("");
  const [keep, setKeep] = useState(0.25);
  const [accepting, setAccepting] = useState(false);
  const [accept, setAccept] = useState(0.8);
  const [partSize, setPartSize] = useState(50);
  const [review, setReview] = useState(false); // approving · sending back: asked for, not by default

  // ---- where
  const [serverId, setServerId] = useState("");
  const [gpu, setGpu] = useState<GpuChoice>("auto");
  useEffect(() => setGpu("auto"), [serverId]);
  const [dataAfter, setDataAfter] = useState<"keep" | "delete">("keep");
  const { data: engineServers } = usePolling(
    () => (engineName ? callModule<EngineServer[]>(engineName, "servers.list") : Promise.resolve(null)),
    10000,
    [engineName],
  );
  const places = (offer?.servers.nodes ?? []).map((s) => {
    if (way !== "engine" || !s.fits || engineServers?.some((e) => e.id === s.id && e.online)) return s;
    return { ...s, fits: false, why: engineServers ? "이 모델을 돌리려면 MOA 0.124.0 이상이어야 함" : "확인하는 중" };
  });
  const fitting = places.filter((s) => s.fits);
  const server = fitting.find((s) => s.id === serverId) ?? (fitting.length === 1 ? fitting[0] : undefined);
  const there = engineServers?.find((s) => s.id === server?.id);

  // ---- opened from somewhere: its project and what it names
  useEffect(() => {
    if (arrived) return;
    const go = async () => {
      if (open.what === "set") {
        const found = await api<LabelSetView>(`/label-sets/${open.id}`);
        rememberProject(found.project_id);
        setTarget({ kind: "set", id: found.id });
      } else if (open.what === "release") {
        const found = await api<ReleaseInfo>(`/releases/${open.id}`);
        rememberProject(found.project_id);
        setTarget({ kind: "dataset", id: found.dataset.id });
      } else {
        const run = await api<RunDetail>(`/autolabel/runs/${open.id}`);
        if (run.project) rememberProject(run.project.id);
        if (run.kind === "engine" && run.module) {
          const { request } = await callModule<EngineRunInfo>(run.module.name, "runs.get", { id: run.id });
          if (run.dataset) setTarget({ kind: "dataset", id: run.dataset.id });
          setEngineName(run.module.name);
          setTicked(request.models);
          setAgain(request);
        } else {
          if (run.set) setTarget({ kind: "set", id: run.set.id });
          setWanted(run.model?.id ?? "");
          setKeep(run.keep ?? 0.25);
          setAccepting(run.accept != null);
          setAccept(run.accept ?? 0.8);
        }
        touched.current = true;
      }
    };
    go()
      .catch((e) => setError(message(e)))
      .finally(() => setArrived(true));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  // another project was chosen: what was put together is of the one before
  const last = useRef("");
  useEffect(() => {
    if (arrived && last.current && last.current !== projectId) {
      setTarget(null);
      setRegistered("");
      setTicked([]);
      setLabels([]);
      setOld({ mode: "", picks: {} });
      setName("");
      setServerId("");
      edited.current = touched.current = false;
    }
    last.current = projectId;
  }, [projectId]); // eslint-disable-line react-hooks/exhaustive-deps
  // nothing named: the dataset with the most images without labels (else the first), or the set waiting
  useEffect(() => {
    if (!targets) return;
    if (target) return setTab(target.kind);
    const most = [...targets.datasets].sort((a, b) => imagesOf(b, ["unlabelled"]) - imagesOf(a, ["unlabelled"]))[0];
    if (most) setTarget({ kind: "dataset", id: most.id });
  }, [targets]); // eslint-disable-line react-hooks/exhaustive-deps
  // a model to begin with, until a person picks
  useEffect(() => {
    if (!offer || !engines) return;
    if (registered && !usable.some((m) => m.id === registered)) setRegistered("");
    if (wanted && usable.some((m) => m.id === wanted)) {
      setWanted("");
      return pickRegistered(wanted);
    }
    if (touched.current) return;
    const first = (kind: EngineModel["kind"]) => {
      for (const e of dataset && boxes ? engines : []) {
        const found = e.models.filter((m) => m.kind === kind);
        const best = found.find((m) => isReady(e, m)) ?? found[0];
        if (best) return () => (setRegistered(""), setEngineName(e.name), setTicked([best.id]));
      }
      return null;
    };
    const mine = without > 0 && usable[0] ? () => pickRegistered(usable[0].id) : null;
    const order = open.what === "text" ? [first("text"), mine] : open.what === "fixed" ? [mine, first("fixed"), first("text")] : [mine, first("text"), first("fixed")];
    order.find(Boolean)?.();
  }, [offer, engines, dataset?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  // a server that has the labeler's environment but was not asked yet: a short look, nothing is installed
  const looked = useRef(new Set<string>());
  useEffect(() => {
    if (way !== "engine" || !engine || !there?.online || !there.installed || engine.servers.includes(there.id)) return;
    if (looked.current.has(there.id)) return;
    looked.current.add(there.id);
    void callModule(engine.name, "module.describe", { server: there.id })
      .then(() => window.setTimeout(() => void refreshEngines(), 4000))
      .catch(() => undefined);
  }, [way, engine, there?.id, there?.installed]); // eslint-disable-line react-hooks/exhaustive-deps

  // the one picked is in sight in a long list
  const rows = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const [box, row] = [rows.current, rows.current?.querySelector<HTMLElement>(".on")];
    if (box && row && row.offsetTop + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = row.offsetTop - 8;
  }, [target?.id, tab, targets, infos]);

  // ---- what will run
  const run = models.filter((m) => labels.some((l) => picksOf(l, m).length > 0));
  const wantedNow = wantedLabels(labels, run, old, classes);
  const leftOut = labels.filter((l) => !wantedNow.includes(l));
  const compared = old.mode !== "" && Object.values(oldMap(old, classes, labels)).some((v) => v !== "hide");
  const text = run.some((m) => m.kind === "text");
  const settings = (engine?.settings ?? []).filter(
    (s) => !s.when || (s.when === "compare" ? compared : s.when === "text" ? text : s.when === "mixed" ? text && run.some((m) => m.kind === "fixed") : true),
  );
  // the models a setting works with, when none of them runs: it does nothing then
  const lacks = (s: EngineSetting) => (s.needs?.length && !run.some((m) => s.needs!.includes(m.id)) ? s.needs.map((id) => engine?.models.find((m) => m.id === id)?.name ?? id) : []);
  const cards = there?.gpus ?? [];
  const best = [...cards].sort((a, b) => Number(a.busy) - Number(b.busy) || (b.free_gb ?? 0) - (a.free_gb ?? 0))[0];
  const gpus = gpu === "cpu" ? [] : gpu === "auto" ? (best ? [best.index] : []) : gpu;
  const { data: runs } = usePolling(() => (projectId ? api<AutolabelRun[]>(`/autolabel/runs?project_id=${projectId}`) : Promise.resolve(null)), 0, [projectId]);
  const before = runs?.find((r) => r.model?.id === registered && r.status === "succeeded" && r.duration_s && r.result?.images);
  const seconds =
    way === "engine"
      ? gpus.length && run.length && run.every((m) => m.seconds)
        ? (run.reduce((t, m) => t + (m.seconds ?? 0), 0) * images) / gpus.length + WARM_UP_S
        : null
      : before
        ? (before.duration_s! / before.result!.images) * images
        : null;
  const setSized = target?.kind === "set";
  const servers = offer?.servers;
  const sendItems = setSized ? (servers?.items ?? images) : images;
  const sendBytes = !servers ? 0 : setSized ? servers.bytes : Math.round((servers.bytes * images) / Math.max(1, servers.items));
  const copied = copiedTo(server);
  const fetching = engine ? run.filter((m) => !isReady(engine, m, server?.id)) : [];
  const environment = way === "engine" && engine && there && !there.installed ? environmentSays(engine) : "";

  const problems = [
    !projectId && "프로젝트를 고르세요.",
    !target && "데이터를 고르세요.",
    target && !way && "모델을 고르세요.",
    way === "model" && target && images === 0 && "라벨 안 한 이미지가 없습니다.",
    way === "engine" && !dataset && "이 모델은 묶음이 아니라 데이터셋에 돌립니다. 데이터셋을 고르세요.",
    way === "engine" && labels.length === 0 && "찾을 라벨을 추가하세요.",
    way === "engine" && labels.length > 0 && run.length === 0 && "고른 모델이 찾을 것이 없습니다. 라벨에 단어나 클래스를 넣으세요.",
    offer && fitting.length > 0 && !server && "서버를 고르세요.",
    offer && !servers?.problem && fitting.length === 0 && "돌릴 수 있는 서버가 없습니다.",
    ...(server ? run.filter((m) => m.needs_gpu && gpus.length === 0).map((m) => `${m.name}은(는) GPU가 있어야 합니다.`) : []),
    accepting && way === "model" && accept < keep && "자동 승인 신뢰도는 최소 신뢰도보다 높아야 합니다.",
  ].filter((p): p is string => Boolean(p));
  const short = spaceShort(server, sendBytes);
  const tips =
    way === "engine"
      ? [
          ...models.filter((m) => !run.includes(m) && labels.length > 0).map((m) => `${m.name}: 찾을 라벨에 이 모델이 아는 것이 없어 돌리지 않습니다.`),
          leftOut.length > 0 && run.length > 0 && `찾을 모델이 없어 이번에는 빼는 라벨: ${leftOut.map((l) => l.name).join(", ")}`,
          run.length > 1 &&
            wantedNow.some((l) => familiesOf(l, run) === 1) &&
            `한 모델만 찾는 라벨은 서로 확인하지 못해 애매한 박스가 늘 수 있습니다: ${wantedNow.filter((l) => familiesOf(l, run) === 1).map((l) => l.name).join(", ")}`,
          (info?.labelled ?? 0) > 0 && !compared && "있는 라벨을 쓰지 않습니다. 결과를 작업 중에 넣으면 찾은 클래스의 라벨이 이번 결과로 바뀝니다.",
          cards.some((c) => gpus.includes(c.index) && c.busy) && "고른 GPU를 다른 일이 쓰고 있어, 비면 시작합니다.",
          server && gpus.length === 0 && "CPU로 돌리면 GPU보다 수십 배 느립니다.",
        ].filter((t): t is string => Boolean(t))
      : [];

  const start = async () => {
    setBusy(true);
    setError("");
    try {
      let id: string;
      if (way === "engine" && dataset && engine && server) {
        const request: EngineRequest = {
          release: dataset.release.id,
          server: server.id,
          gpus,
          name: name.trim(),
          models: run.map((m) => m.id),
          labels: askedLabels(wantedNow, run),
          compare: compared && old.mode ? { mode: old.mode, map: oldMap(old, classes, labels) } : null,
          settings: Object.fromEntries(settings.map((s) => [s.key, lacks(s).length ? s.default : (values[s.key] ?? s.default)])),
        };
        id = (await callModule<{ id: string }>(engine.name, "runs.start", { ...request })).id;
      } else {
        const body = {
          model_id: registered,
          keep,
          accept: accepting ? accept : null,
          node_id: server?.id ?? "",
          ...gpuBody(gpu, server),
          data_after: copied ? dataAfter : "",
          ...(set ? { set_id: set.id } : { release_id: dataset?.release.id, split, name: name.trim(), part_size: partSize, review }),
        };
        id = (await api<{ id: string }>("/autolabel", { body })).id;
      }
      reset();
      window.location.hash = `#/autolabel/run/${id}`;
    } catch (e) {
      setError(message(e));
      setBusy(false);
    }
  };

  let n = 0;
  const hasOld = way === "engine" && (info?.labelled ?? 0) > 0;
  // the models registered here; none can be picked where every image has labels: they rest under the others then
  const registeredRows = offer?.models.map((m) => {
    const why = m.problem || (without === 0 ? "라벨 안 한 이미지가 없습니다" : "");
    return (
      <label key={m.id} className={`al-pick ${registered === m.id ? "on" : ""} ${why ? "off" : ""}`} title={why || undefined}>
        <input type="radio" name="registered" checked={registered === m.id} disabled={Boolean(why)} onChange={() => ((touched.current = true), pickRegistered(m.id))} />
        <span>
          <strong>
            {m.name} v{m.version}
          </strong>{" "}
          {m.aliases.map((a) => (
            <AliasChip key={a} alias={a} />
          ))}
          <span className="muted small al-pick-about">
            등록한 모델 · {METRIC_LABEL[m.metric] ?? m.metric} {m.value != null ? m.value.toFixed(3) : "–"} · 클래스 {m.classes}종 중 {m.matched}종이 이 데이터셋에 있음
            {m.problem && ` · ${m.problem}`}
          </span>
        </span>
      </label>
    );
  });

  return (
    <div className="al-new" {...form}>
      <nav className="page-crumbs">
        <AllProjects page="autolabel">오토라벨</AllProjects>
        {projectId && <a href={`#/autolabel/project/${projectId}`}>{projects?.find((p) => p.id === projectId)?.name}</a>}
        <strong>새 오토라벨</strong>
      </nav>
      <div className="page-head">
        <div>
          <h1>새 오토라벨</h1>
          <p className="muted">데이터와 모델을 고르면 나머지는 채워져 있습니다. 필요한 것만 바꾸고 시작하세요.</p>
        </div>
        {!inOne && (projects?.length ?? 0) > 1 && (
          <div className="head-actions">
            <ProjectPicker projects={projects} projectId={projectId} blank="프로젝트를 고르세요" onChange={(id) => (setAsking(id), choose(id))} />
          </div>
        )}
      </div>

      <Step
        n={++n}
        title="데이터"
        actions={
          (targets?.sets.length ?? 0) > 0 && (
            <span className="segmented" role="radiogroup" aria-label="대상">
              {(["dataset", "set"] as const).map((k) => (
                <button key={k} type="button" className={tab === k ? "active" : ""} aria-pressed={tab === k} onClick={() => setTab(k)}>
                  {k === "dataset" ? "데이터셋" : `라벨링 묶음 ${targets!.sets.length}`}
                </button>
              ))}
            </span>
          )
        }
      >
        {projects && !projectId && <p className="small">{projects.length ? "오른쪽 위에서 프로젝트를 먼저 고르세요." : "아직 프로젝트가 없습니다. 데이터셋 화면에서 먼저 만드세요."}</p>}
        {!targets && projectId && <p className="muted small">불러오는 중…</p>}
        {targets && open.what === "set" && target?.id === open.id && !set && <div className="notice">고른 묶음에는 라벨 안 한 이미지가 없습니다. 다른 것을 고르세요.</div>}
        {targets && tab === "dataset" && targets.datasets.length === 0 && (
          <p className="small">
            이 프로젝트에는 등록이 끝난 데이터셋이 없습니다. <a href="#/datasets">데이터셋</a>을 먼저 가져오거나 다른 프로젝트를 고르세요.
          </p>
        )}
        {tab === "dataset" && (targets?.datasets.length ?? 0) > 8 && (
          <input className="al-find" value={find} onChange={(e) => setFind(e.target.value)} placeholder="데이터셋 이름으로 찾기" aria-label="데이터셋 이름으로 찾기" />
        )}
        <div className="al-picks" ref={rows} role="radiogroup" aria-label={tab === "dataset" ? "데이터셋" : "라벨링 묶음"}>
          {tab === "dataset"
            ? targets?.datasets
                .filter((d) => d.id === target?.id || d.name.toLowerCase().includes(find.trim().toLowerCase()))
                .map((d) => {
                  const raw = imagesOf(d, ["unlabelled"]);
                  const all = imagesOf(d, EVERY);
                  const names = infos?.find((i) => i.id === d.id)?.classes.map((c) => c.name) ?? [];
                  return (
                    <label key={d.id} className={`al-pick ${target?.id === d.id ? "on" : ""}`}>
                      <input
                        type="radio"
                        name="target"
                        checked={target?.id === d.id}
                        onChange={() => {
                          setTarget({ kind: "dataset", id: d.id });
                          setSplit("");
                          edited.current = false;
                          setOld({ mode: "", picks: {} });
                        }}
                      />
                      <span>
                        <strong>{d.name}</strong> <span className="tag">{d.release.draft ? "작업 중" : d.release.version}</span>
                        {!sameTask(d.task, "detect") && <span className="tag">{taskLabel(d.task)}</span>}
                        <span className="muted small al-pick-about">
                          이미지 {count(all)}장 · {raw === 0 ? "모두 라벨 있음" : raw === all ? "라벨 없음" : `라벨 안 한 이미지 ${count(raw)}장`}
                          {names.length > 0 && ` · ${names.slice(0, 5).join(", ")}${names.length > 5 ? ` 외 ${names.length - 5}종` : ""}`}
                        </span>
                      </span>
                    </label>
                  );
                })
            : targets?.sets.map((s) => (
                <label key={s.id} className={`al-pick ${target?.id === s.id ? "on" : ""}`}>
                  <input type="radio" name="target" checked={target?.id === s.id} onChange={() => setTarget({ kind: "set", id: s.id })} />
                  <span>
                    <strong>{s.name}</strong>
                    <span className="muted small al-pick-about">
                      {s.dataset?.name} · 라벨 안 한 이미지 {count(s.todo)}장 / {count(s.items)}장
                    </span>
                  </span>
                </label>
              ))}
        </div>
      </Step>

      <Step n={++n} title="모델" hint="등록한 모델은 하나만, 나머지는 여러 개를 함께 고릅니다. 계열이 다른 모델은 같은 곳을 찾으면 서로 확인해 줍니다.">
        {offerError && <div className="error">{offerError}</div>}
        <div className="al-models">
          <ModelGroup icon="box" title="Closed-Voca" about="클래스가 정해진 모델">
            {!offer && !offerError && <p className="muted small">{target ? "쓸 수 있는 모델을 찾는 중…" : "데이터를 고르면 나옵니다."}</p>}
            {without > 0 && registeredRows}
            {offer && offer.models.length === 0 && (
              <p className="muted small">
                이 프로젝트에 등록한 모델이 없습니다. <a href="#/training">학습</a>하거나 <a href="#/models">모델</a> 화면에서 가중치를 올리면 나옵니다.
              </p>
            )}
            <EngineModels kind="fixed" server={way === "engine" ? server?.id : undefined} engines={engines} picked={registered ? [] : ticked} of={engineName} off={!dataset || !boxes} onTick={(e, id, on) => ((touched.current = true), tick(e, id, on))} labels={labels} />
            {without === 0 && offer && offer.models.length > 0 && (
              <details className="al-resting">
                <summary className="muted small">등록한 모델 {offer.models.length}개는 라벨 안 한 이미지에만 돌립니다. 이 데이터에는 없습니다</summary>
                {registeredRows}
              </details>
            )}
          </ModelGroup>
          <ModelGroup icon="wand" title="Open-Voca" about="찾을 것을 글로 적는 모델">
            {engines?.length === 0 && <InstallHere isAdmin={isAdmin} onInstalled={() => void refreshEngines()} />}
            {engines
              ?.filter((e) => e.models.length === 0)
              .map((e) => <PrepareServer key={e.name} engine={e} onReady={() => void refreshEngines()} />)}
            <EngineModels kind="text" server={way === "engine" ? server?.id : undefined} engines={engines} picked={registered ? [] : ticked} of={engineName} off={!dataset || !boxes} onTick={(e, id, on) => ((touched.current = true), tick(e, id, on))} labels={labels} />
            {known.length > 0 && !boxes && <p className="muted small">박스(Det) 데이터셋에만 돌릴 수 있습니다.</p>}
            {known.length > 0 && target?.kind === "set" && (
              <p className="muted small">
                묶음이 아니라 데이터셋에 돌립니다.{" "}
                <button
                  type="button"
                  className="link"
                  onClick={() => {
                    setTab("dataset");
                    if (set?.dataset) setTarget({ kind: "dataset", id: set.dataset.id });
                  }}
                >
                  이 묶음의 데이터셋으로 바꾸기
                </button>
              </p>
            )}
          </ModelGroup>
        </div>
      </Step>

      {way === "model" && <RegisteredLabels n={++n} model={usable.find((m) => m.id === registered)} />}
      {way === "engine" && engine && (
        <LabelsStep n={++n} labels={labels} onChange={change} models={models} known={known} classes={classes} used={(info?.classes ?? []).filter((c) => c.boxes > 0).map((c) => c.name)} module={engine.name} project={projectId}
          onEarlier={(found, ids) => {
            change(linkModels(found, known));
            setTicked(engine.models.filter((m) => ids.includes(m.id)).map((m) => m.id));
          }}
        >
          {settings
            .filter((s) => s.place === "labels")
            .map((s) => (
              <BesideLabels key={s.key} setting={s} value={values[s.key]} lacks={lacks(s)} onChange={(value) => setValues({ ...values, [s.key]: value })} />
            ))}
        </LabelsStep>
      )}
      {hasOld && info && <OldLabelsStep n={++n} classes={info.classes} labels={labels} labelled={info.labelled} images={info.images} old={old} onChange={setOld} />}

      {way === "engine" && (
        <Step n={++n} title="설정" hint="바꾸지 않아도 됩니다">
          <EngineSettings settings={settings.filter((s) => s.place !== "labels")} values={values} onChange={(key, value) => setValues({ ...values, [key]: value })} />
          <label className="al-name">
            실행 이름
            <input value={name} maxLength={120} onChange={(e) => setName(e.target.value)} placeholder={`${dataset?.name ?? ""} · 비우면 데이터셋 이름과 날짜`} />
          </label>
        </Step>
      )}
      {way === "model" && (
        <Step n={++n} title="설정" hint="바꾸지 않아도 됩니다">
          <div className="al-settings">
            <label>
              최소 신뢰도
              <input type="number" min={0.05} max={0.95} step={0.05} value={keep} onChange={(e) => setKeep(Number(e.target.value) || 0.25)} />
              <span className="muted small">이보다 낮은 예측은 버립니다</span>
            </label>
            <div>
              <label className="check">
                <input type="checkbox" checked={accepting} onChange={(e) => setAccepting(e.target.checked)} /> 자동 승인
              </label>
              {accepting && <input type="number" min={keep} max={1} step={0.05} value={accept} aria-label="자동 승인 신뢰도" onChange={(e) => setAccept(Number(e.target.value) || 0.8)} />}
              <span className="muted small">
                {accepting
                  ? `예측이 모두 이 신뢰도 이상인 이미지는 바로 저장해 ${(set ? set.review : review) ? "확인으로" : "완료로"} 보냅니다`
                  : "켜면 신뢰도가 높은 이미지는 사람이 보지 않고 바로 저장합니다"}
              </span>
            </div>
            {dataset && (
              <>
                {SPLITS.filter((s) => dataset.counts[s]).length > 1 && (
                  <div>
                    <span className="al-field">split</span>
                    <span className="segmented" role="radiogroup" aria-label="split">
                      {["", ...SPLITS.filter((s) => dataset.counts[s])].map((s) => (
                        <button key={s || "all"} type="button" className={split === s ? "active" : ""} disabled={split !== s && imagesOf(dataset, ["unlabelled"], s) === 0} onClick={() => setSplit(s)}>
                          {s || "전체"} <span className="muted">{count(imagesOf(dataset, ["unlabelled"], s))}</span>
                        </button>
                      ))}
                    </span>
                  </div>
                )}
                <label>
                  새 묶음 이름
                  <input value={name} onChange={(e) => setName(e.target.value)} placeholder={`비우면 ${dataset.name} 오토라벨 날짜`} />
                  <span className="muted small">라벨 안 한 이미지로 라벨링 묶음을 만들어 돌립니다. 사람은 거기서 이어서 고칩니다</span>
                </label>
                <label>
                  일감 하나에 이미지
                  <input type="number" min={1} max={Math.max(1, images)} value={partSize} onChange={(e) => setPartSize(Math.min(Math.max(1, images), Math.max(1, Math.floor(Number(e.target.value)) || 1)))} />
                </label>
                <label className="check">
                  <input type="checkbox" checked={review} onChange={(e) => setReview(e.target.checked)} /> 다른 사람이 확인하기 (승인 · 돌려보내기)
                </label>
              </>
            )}
          </div>
        </Step>
      )}

      {way && (
        <Step n={++n} title="시작">
          {servers?.problem && <div className="error small">{servers.problem}</div>}
          {servers && !servers.problem && (
            <PlaceGrid>
              <PlaceRow label="서버">
                <ServerSelect servers={places} value={server?.id ?? ""} onChange={setServerId} />
                {fitting.length === 0 && (
                  <span className="bad-text small">
                    돌릴 수 있는 서버가 없습니다. <a href="#/nodes">서버</a> 화면에서 돌릴 서버의 설정 → 역할에 &quot;오토라벨용&quot;을 켜세요.
                  </span>
                )}
                {server && <ImagesNote server={server} holder={servers.holder?.name} items={sendItems} bytes={sendBytes} what="대상 이미지" />}
              </PlaceRow>
              {server && (server.gpu_list ?? []).length > 0 && (
                <PlaceRow label="GPU">
                  <GpuChips gpus={server.gpu_list ?? []} pick={gpu} onPick={setGpu} multi={way === "engine"} />
                </PlaceRow>
              )}
              {server && way === "model" && copied && (
                <PlaceRow label="보낸 데이터">
                  <DataAfterChoice value={dataAfter} onChange={setDataAfter} when="오토라벨이 끝나면" />
                </PlaceRow>
              )}
              {server && way === "engine" && (environment || fetching.length > 0) && (
                <PlaceRow label="처음 받을 것">
                  <ul className="al-fetch small">
                    {environment && <li>{environment} · 이 서버에 처음이라 설치합니다</li>}
                    {fetching.map((m) => (
                      <li key={m.id}>
                        {m.name}의 모델 파일{m.download_gb ? ` · ${m.download_gb} GB` : ""}
                      </li>
                    ))}
                  </ul>
                  <span className="muted small">시작하면 서버가 인터넷에서 받습니다. 서버마다 한 번만 하고, 그동안 예상 시간보다 더 걸립니다.</span>
                </PlaceRow>
              )}
              <PlaceRow label="예상 시간">
                <span>
                  {seconds !== null && images > 0
                    ? roughly(seconds)
                    : way === "engine"
                      ? server && gpus.length === 0
                        ? "CPU로는 오래 걸립니다"
                        : "돌려 봐야 압니다"
                      : "이 모델로 한 번 돌리면 다음부터 나옵니다"}
                  <span className="muted small">
                    {seconds !== null && images > 0 && ` · 이미지 ${count(images)}장${way === "model" ? ", 지난번에 걸린 시간으로 셈" : gpus.length > 1 ? `, GPU ${gpus.length}개` : ""}`}
                  </span>
                </span>
              </PlaceRow>
            </PlaceGrid>
          )}
          {tips.length > 0 && (
            <ul className="al-tips small muted">
              {tips.map((t) => (
                <li key={t}>{t}</li>
              ))}
            </ul>
          )}
        </Step>
      )}

      <div className="al-start-bar">
        <span className="small">
          {error ? (
            <span className="bad-text">{error}</span>
          ) : problems.length > 0 ? (
            <span className="muted">{problems[0]}</span>
          ) : (
            <>
              <strong>{dataset?.name ?? set?.name}</strong> <span className="muted">이미지 {count(images)}장 · {way === "engine" ? `${run.map((m) => m.name).join(", ")} · 라벨 ${wantedNow.length}종` : usable.filter((m) => m.id === registered).map((m) => `${m.name} v${m.version}`)[0]}</span>
            </>
          )}
        </span>
        <button className="primary" disabled={busy || problems.length > 0 || short || !offer} onClick={() => void start()}>
          {busy ? "시작하는 중…" : way === "model" && dataset ? "묶음 만들고 시작" : "시작"}
        </button>
      </div>
    </div>
  );
}

function ModelGroup({ icon, title, about, children }: { icon: string; title: string; about: string; children: ReactNode }) {
  return (
    <div className="al-group" role="group" aria-label={title}>
      <div className="al-group-head">
        <Icon name={icon} size={14} />
        <strong>{title}</strong>
        <span className="muted small">{about}</span>
      </div>
      {children}
    </div>
  );
}

/** The labelers' models of one kind. Models of one labeler run together; ticking another's starts anew. */
function EngineModels({
  kind,
  engines,
  picked,
  of,
  off,
  onTick,
  labels,
  server,
}: {
  kind: EngineModel["kind"];
  server?: string; // the one picked: whose files count
  engines: Engine[] | null;
  picked: string[];
  of: string;
  off: boolean;
  onTick: (engine: string, id: string, on: boolean) => void;
  labels: Label[];
}) {
  const [shown, setShown] = useState<EngineModel | null>(null);
  const several = (engines?.filter((e) => e.models.length > 0).length ?? 0) > 1;
  return (
    <>
      {engines?.flatMap((e) =>
        e.models
          .filter((m) => m.kind === kind)
          .map((m) => {
            const on = e.name === of && picked.includes(m.id);
            const facts = [
              several && e.title,
              m.kind === "text" ? "글로 찾음" : null,
              m.seconds ? `이미지당 ${m.seconds < 0.1 ? m.seconds.toFixed(2) : m.seconds.toFixed(1)}초` : null,
              m.gb ? `GPU 메모리 ${m.gb} GB` : null,
              m.needs_gpu && "GPU 필요",
              !isReady(e, m, server) && fetchSays(m),
            ].filter(Boolean);
            return (
              <div key={`${e.name}/${m.id}`} className={`al-pick ${on ? "on" : ""} ${off ? "off" : ""}`}>
                <input type="checkbox" id={`model-${e.name}-${m.id}`} checked={on} disabled={off} onChange={(x) => onTick(e.name, m.id, x.target.checked)} />
                <label htmlFor={`model-${e.name}-${m.id}`}>
                  <strong>{m.name}</strong>
                  <span className="muted small al-pick-about">{facts.join(" · ")}</span>
                  {m.about && <span className="muted small al-pick-about">{m.about}</span>}
                </label>
                {m.kind === "fixed" && (
                  <button type="button" className="link small" onClick={() => setShown(m)}>
                    클래스 {m.classes.length}종
                  </button>
                )}
              </div>
            );
          }),
      )}
      {shown && <ClassList model={shown} labels={labels} onClose={() => setShown(null)} />}
    </>
  );
}

/** What a registered model finds: its own classes, nothing to choose. */
function RegisteredLabels({ n, model }: { n: number; model: AutolabelModel | undefined }) {
  if (!model) return null;
  return (
    <Step n={n} title="찾을 라벨" hint="등록한 모델은 배운 클래스를 찾습니다">
      <p className="small al-plain">
        모델의 클래스 {model.classes}종 중 이 데이터셋에 있는 <strong>{model.matched}종</strong>으로 그립니다.
        {model.missing.length > 0 && (
          <span className="muted">
            {" "}
            없는 클래스는 버립니다: {model.missing.join(", ")}
            {model.classes - model.matched > model.missing.length && ` 외 ${model.classes - model.matched - model.missing.length}종`}
          </span>
        )}{" "}
        <span className="muted">라벨 안 한 이미지에만 그리고, 있는 라벨은 건드리지 않습니다.</span>
      </p>
    </Step>
  );
}

/** A setting that belongs to what is searched for: what is not to be taken for a label. */
function BesideLabels({ setting, value, lacks, onChange }: { setting: EngineSetting; value: unknown; lacks: string[]; onChange: (value: string) => void }) {
  return (
    <div className="al-beside">
      <label className="al-field" htmlFor={`set-${setting.key}`}>
        {setting.title}
      </label>
      <input id={`set-${setting.key}`} type="text" spellCheck={false} disabled={lacks.length > 0} value={String(value ?? setting.default ?? "")} onChange={(e) => onChange(e.target.value)} />
      {lacks.length > 0 ? <span className="small al-warn">{lacks.join(" · ")}을(를) 함께 골라야 쓸 수 있습니다.</span> : setting.help && <span className="muted small">{setting.help}</span>}
    </div>
  );
}

/** The labeler's own settings, folded: what they are set to in one line, and the fields. */
function EngineSettings({ settings, values, onChange }: { settings: EngineSetting[]; values: Record<string, unknown>; onChange: (key: string, value: unknown) => void }) {
  const [open, setOpen] = useState(false);
  const now = (s: EngineSetting) => values[s.key] ?? s.default;
  const said = (s: EngineSetting) => settingSays(s, values[s.key]);
  if (settings.length === 0) return null;
  return (
    <>
      <p className="small al-plain">
        {settings.map((s, i) => (
          <span key={s.key}>
            {i > 0 && " · "}
            <span className="muted">{s.title}</span> {said(s)}
          </span>
        ))}{" "}
        <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "접기" : "바꾸기"}
        </button>
      </p>
      {open && (
        <div className="al-settings">
          {settings.map((s) => (
            <div key={s.key}>
              <label className="al-field" htmlFor={`set-${s.key}`}>
                {s.title}
              </label>
              {s.type === "choice" ? (
                <span className="segmented" role="radiogroup" aria-label={s.title}>
                  {(s.choices ?? []).map(([value, label]) => (
                    <button key={String(value)} type="button" className={now(s) === value ? "active" : ""} aria-pressed={now(s) === value} onClick={() => onChange(s.key, value)}>
                      {label}
                    </button>
                  ))}
                </span>
              ) : (
                <input
                  id={`set-${s.key}`}
                  type={s.type === "number" ? "number" : "text"}
                  step="any"
                  spellCheck={false}
                  value={String(now(s) ?? "")}
                  onChange={(e) => onChange(s.key, s.type !== "number" ? e.target.value : e.target.value === "" ? undefined : Number(e.target.value))}
                />
              )}
              {s.help && <span className="muted small">{s.help}</span>}
            </div>
          ))}
        </div>
      )}
    </>
  );
}

