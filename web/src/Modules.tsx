import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { postClasses } from "./AddClasses";
import { rememberProject } from "./DataBoard";
import { fileSize } from "./Files";
import { LogTail } from "./Training";
import { api, apiFile } from "./api";
import { Badge, Icon, Modal, timeAgo, usePolling } from "./ui";
import "./modules.css";

/**
 * Modules (docs/MODULES.md): programs made elsewhere, installed from one file by an admin. One that is switched on
 * has a tab of its own on the 오토라벨 screen, holding its page in a frame that can do nothing but ask through
 * ``postMessage``; this file is the other end of that. A module without a page gets the plain screen below.
 */
export interface ModuleInfo {
  name: string;
  title: string;
  version: string;
  description: string;
  license: string;
  contract: number;
  bytes: number;
  enabled: boolean;
  problem: string; // why it cannot be switched on
  screen: string | null; // its page's address (null: none, or it is off)
  going: number;
  runs: number;
  installed_by: string | null;
  installed_at: string | null;
}

const CHANGED = "badamoa.modules"; // something was installed, switched or taken out: every list asks again
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The modules people can use (admins get the ones switched off too). Null until known. */
export function useModules(): ModuleInfo[] | null {
  const { data, refresh } = usePolling(() => api<ModuleInfo[]>("/modules"), 60000);
  useEffect(() => {
    const again = () => void refresh();
    window.addEventListener(CHANGED, again);
    return () => window.removeEventListener(CHANGED, again);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return data;
}

export const moduleHref = (m: ModuleInfo) => `#/autolabel/module/${m.name}`;

/** 오토라벨's tabs: the models registered here, then each module. Nothing at all while no module is on. */
export function ModuleTabs({ modules, current, isAdmin }: { modules: ModuleInfo[] | null; current?: string; isAdmin: boolean }) {
  const [managing, setManaging] = useState(false);
  const on = (modules ?? []).filter((m) => m.enabled);
  if (on.length === 0) return null;
  return (
    <div className="module-tabs">
      <nav className="tabs" aria-label="오토라벨 방식">
        <a href="#/autolabel" className={current ? "" : "active"}>
          등록한 모델로
        </a>
        {on.map((m) => (
          <a key={m.name} href={moduleHref(m)} className={current === m.name ? "active" : ""} title={m.description || undefined}>
            {m.title}
          </a>
        ))}
      </nav>
      {isAdmin && (
        <button className="small" onClick={() => setManaging(true)}>
          <Icon name="settings" size={13} /> 모듈 관리
        </button>
      )}
      {managing && <ModulesDialog onClose={() => setManaging(false)} />}
    </div>
  );
}

/** For admins while no module is on: the way to put one in. */
export function ModuleInstallButton({ modules, isAdmin }: { modules: ModuleInfo[] | null; isAdmin: boolean }) {
  const [open, setOpen] = useState(false);
  if (!isAdmin || !modules || (modules.some((m) => m.enabled) && !open)) return null;
  return (
    <>
      <button onClick={() => setOpen(true)}>
        <Icon name="upload" />
        모듈 설치
      </button>
      {open && <ModulesDialog onClose={() => setOpen(false)} />}
    </>
  );
}

function ModulesDialog({ onClose }: { onClose: () => void }) {
  return (
    <Modal title="모듈" onClose={onClose}>
      <ModulesPanel />
    </Modal>
  );
}

/** Installing, switching, replacing and taking out (admins): on 오토라벨 and in 설정. */
export function ModulesPanel() {
  const modules = useModules();
  const picker = useRef<HTMLInputElement>(null);
  const [sent, setSent] = useState<{ name: string; part: number } | null>(null);
  const [busy, setBusy] = useState("");
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const changed = () => window.dispatchEvent(new Event(CHANGED));

  const upload = async (file: File | undefined) => {
    if (!file) return;
    setSaid(null);
    setSent({ name: file.name, part: 0 });
    try {
      const m = await apiFile<ModuleInfo>("/modules", file, (done, total) => setSent({ name: file.name, part: total ? done / total : 0 }));
      setSaid(
        m.problem
          ? { ok: false, text: `${m.title} ${m.version}을(를) 올렸지만 켜지 않았습니다. ${m.problem}` }
          : { ok: true, text: `${m.title} ${m.version}을(를) 설치했습니다.${m.enabled ? " 오토라벨 화면에 탭이 생겼습니다." : " 꺼져 있습니다."}` },
      );
      changed();
    } catch (e) {
      setSaid({ ok: false, text: message(e) });
    } finally {
      setSent(null);
      if (picker.current) picker.current.value = "";
    }
  };
  const act = async (m: ModuleInfo, work: () => Promise<unknown>) => {
    setBusy(m.name);
    setSaid(null);
    try {
      await work();
      changed();
    } catch (e) {
      setSaid({ ok: false, text: message(e) });
    } finally {
      setBusy("");
    }
  };
  const remove = (m: ModuleInfo) => {
    if (!window.confirm(`${m.title} 모듈을 뺄까요? 이미 데이터셋에 넣은 라벨과 버전, 실행 기록 ${m.runs}개는 남습니다. 다시 설치하면 기록이 이어집니다.`)) return;
    void act(m, () => api(`/modules/${m.name}`, { method: "DELETE" }));
  };

  return (
    <section className="card module-panel">
      <div className="card-head">
        <div>
          <h3>모듈</h3>
          <div className="muted small">
            밖에서 만든 라벨링 프로그램을 설치 파일(.moamod) 하나로 붙입니다. 켜면 오토라벨 화면에 탭이 생기고, 오토라벨용 서버에서 따로 돕니다. 같은
            이름의 파일을 올리면 새 버전으로 바뀝니다.
          </div>
        </div>
        <div className="head-actions">
          <button className="primary" onClick={() => picker.current?.click()} disabled={sent !== null}>
            <Icon name="upload" />
            {sent ? `올리는 중 ${Math.round(sent.part * 100)}%` : "모듈 올리기"}
          </button>
          <input ref={picker} type="file" accept=".moamod" hidden onChange={(e) => void upload(e.target.files?.[0])} />
        </div>
      </div>
      {sent && (
        <div className="module-sending">
          <span className="small muted">
            {sent.name}
            {sent.part >= 1 ? " · 파일을 확인하는 중…" : ""}
          </span>
          <progress value={sent.part} max={1} />
        </div>
      )}
      {said && <div className={said.ok ? "notice ok" : "error"}>{said.text}</div>}
      {modules?.length === 0 && !sent && <p className="muted small module-none">설치한 모듈이 없습니다.</p>}
      {modules?.map((m) => (
        <div key={m.name} className="module-row">
          <div>
            <div className="module-row-head">
              <strong>{m.title}</strong>
              <span className="muted small">
                {m.name} {m.version}
              </span>
              <Badge kind={m.enabled ? "succeeded" : m.problem ? "failed" : "idle"}>{m.enabled ? "켜짐" : m.problem ? "켤 수 없음" : "꺼짐"}</Badge>
              {m.going > 0 && <Badge kind="running">도는 작업 {m.going}</Badge>}
            </div>
            {m.description && <div className="small">{m.description}</div>}
            {m.problem && <div className="bad-text small">{m.problem}</div>}
            <div className="muted small">
              {fileSize(m.bytes)} · 실행 기록 {m.runs}개{m.license ? ` · 라이선스 ${m.license}` : ""}
              {m.installed_at ? ` · ${m.installed_by ?? "?"}이(가) ${timeAgo(m.installed_at)} 올림` : ""}
            </div>
          </div>
          <div className="module-row-actions">
            <button
              className="small"
              disabled={busy === m.name || (!m.enabled && Boolean(m.problem))}
              title={m.enabled ? "탭이 사라집니다. 도는 실행은 끝까지 돕니다" : m.problem || undefined}
              onClick={() => void act(m, () => api(`/modules/${m.name}`, { method: "PATCH", body: { enabled: !m.enabled } }))}
            >
              {m.enabled ? "끄기" : "켜기"}
            </button>
            <button className="small danger" disabled={busy === m.name} onClick={() => remove(m)}>
              빼기
            </button>
          </div>
        </div>
      ))}
    </section>
  );
}

// ---- a module's own page ------------------------------------------------------------------------

/** What its page may ask of the Hub. ``hello`` is answered here; anything else is turned away. */
const CALLS = new Set([
  "projects.list",
  "datasets.list",
  "servers.list",
  "module.describe",
  "runs.start",
  "runs.list",
  "runs.get",
  "runs.stop",
  "runs.images",
  "runs.decide",
  "runs.apply",
]);

const callModule = async <T,>(name: string, what: string, args: Record<string, unknown> = {}) =>
  (await api<{ result: T }>(`/modules/${name}/call/${what}`, { body: args })).result;

interface Applied {
  as?: string;
  release: string;
  version?: string;
  images: number;
  labels: number;
  unchanged?: number;
  skipped?: number;
  painted?: number;
  unnamed?: number;
}

/** What went into the dataset, with the way there (the module's page cannot lead anywhere itself). */
function AppliedNote({ done, onClose }: { done: Applied; onClose: () => void }) {
  const n = (v: number | undefined) => (v ?? 0).toLocaleString();
  return (
    <div className="notice ok module-applied">
      <span>
        {done.version ? `새 버전 ${done.version}을(를) 만들었습니다` : "작업 중에 넣었습니다"}: 이미지 {n(done.images)}장 · 라벨 {n(done.labels)}개.
        {done.unchanged ? ` 그대로인 이미지 ${n(done.unchanged)}장.` : ""}
        {done.skipped
          ? done.version
            ? ` 결과가 없는 이미지 ${n(done.skipped)}장은 라벨 안 함으로 두었습니다.`
            : ` 사람이 고쳤거나 결과가 없는 이미지 ${n(done.skipped)}장은 건드리지 않았습니다.`
          : ""}
        {done.unnamed
          ? ` 이름을 정하지 못한 기존 라벨 ${n(done.unnamed)}개는 ${done.version ? "가릴 곳으로" : "원래 이름 그대로"} 두었습니다.`
          : ""}
        {done.painted ? ` ${n(done.painted)}장은 애매한 곳을 회색으로 칠해 학습합니다.` : ""}
      </span>
      <a className="btn small" href={`#/datasets/${done.release}`}>
        데이터셋에서 보기
      </a>
      <button className="icon-btn" onClick={onClose} aria-label="닫기">
        <Icon name="x" size={13} />
      </button>
    </div>
  );
}

function rememberedProject(): string {
  try {
    return localStorage.getItem("badamoa.project") ?? "";
  } catch {
    return "";
  }
}

const themeNow = () => (document.documentElement.dataset.theme === "dark" ? "dark" : "light");

/**
 * The module's page, in a frame without this page's origin: it cannot read this page, its storage or the network
 * (its files come with a policy that allows none). It asks by ``postMessage``; only messages from this very frame
 * are heard, and only the calls above are passed on, as the person signed in here.
 */
function ModuleFrame({ module, user, onApplied }: { module: ModuleInfo; user: string; onApplied: (done: Applied) => void }) {
  const frame = useRef<HTMLIFrameElement>(null);
  // the address is signed anew on every asking: the frame keeps the one it opened with
  const file = module.screen?.split("/")[3]; // the module file's hash: another file is another page
  const src = useMemo(() => module.screen ?? "", [file]); // eslint-disable-line react-hooks/exhaustive-deps
  const [asked, setAsked] = useState(0); // a run was started or stopped: look at once
  const [missing, setMissing] = useState<Missing | null>(null); // of the run it shows: classes the dataset lacks

  useEffect(() => {
    const send = (data: unknown) => frame.current?.contentWindow?.postMessage(data, "*"); // its origin is opaque
    const hear = (event: MessageEvent) => {
      const said = event.data as { moa?: unknown; id?: unknown; call?: unknown; args?: unknown } | null;
      if (!frame.current || event.source !== frame.current.contentWindow) return;
      if (typeof said !== "object" || said?.moa !== 1 || typeof said.call !== "string") return;
      if (typeof said.id !== "string" && typeof said.id !== "number") return;
      const { id, call } = said;
      const args = typeof said.args === "object" && said.args !== null && !Array.isArray(said.args) ? (said.args as Record<string, unknown>) : {};
      const answer = async (): Promise<unknown> => {
        if (call === "hello") {
          const wanted = rememberedProject();
          const project = (await callModule<{ id: string; name: string }[]>(module.name, "projects.list")).find((p) => p.id === wanted);
          return { contract: 1, host: "BADAMOA", theme: themeNow(), user, project: project ?? null };
        }
        if (call === "projects.pick") {
          // the page shows another project now: the other screens open with it too
          const wanted = String(args.project ?? "");
          const known = await callModule<{ id: string }[]>(module.name, "projects.list");
          if (!known.some((p) => p.id === wanted)) throw new Error("볼 수 없는 프로젝트입니다.");
          rememberProject(wanted);
          return {};
        }
        if (!CALLS.has(call)) throw new Error(`모르는 호출입니다: ${call}`);
        const result = await callModule<unknown>(module.name, call, args);
        if (call === "runs.apply") onApplied(result as Applied);
        if (call === "runs.get") setMissing(missingOf(result as PlainRun));
        else if (call === "runs.list" || call === "datasets.list") setMissing(null); // it left the run
        if (call === "runs.start" || call === "runs.stop") setAsked((n) => n + 1);
        return result;
      };
      answer().then(
        (result) => send({ moa: 1, id, result }),
        (e: unknown) => send({ moa: 1, id, error: message(e) }),
      );
    };
    window.addEventListener("message", hear);
    const theme = new MutationObserver(() => send({ moa: 1, push: "theme", data: themeNow() }));
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      window.removeEventListener("message", hear);
      theme.disconnect();
    };
  }, [module.name, user]); // eslint-disable-line react-hooks/exhaustive-deps

  // tell the page when a run of its moves: every 2 s while one goes, now and then otherwise
  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const before = new Map<string, string>();
    let first = true;
    const look = async () => {
      let going = false;
      try {
        const runs = await api<{ id: string; state: string }[]>(`/modules/${module.name}/active`);
        for (const run of runs) {
          going ||= run.state === "queued" || run.state === "running";
          const now = JSON.stringify(run);
          if (alive && before.get(run.id) !== now && !(first && run.state !== "queued" && run.state !== "running")) {
            frame.current?.contentWindow?.postMessage({ moa: 1, push: "run", data: run }, "*");
          }
          before.set(run.id, now);
        }
        first = false;
      } catch {
        /* the Hub is away for a moment, or the module was switched off */
      }
      if (alive) timer = window.setTimeout(() => void look(), going ? 2000 : 10000);
    };
    void look();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [module.name, asked]);

  return (
    <>
      {missing && (
        <MissingClasses
          missing={missing}
          onAdded={async () => {
            const run = await callModule<PlainRun>(module.name, "runs.get", { id: missing.run });
            setMissing(missingOf(run));
            frame.current?.contentWindow?.postMessage({ moa: 1, push: "run", data: run }, "*"); // its button works now
          }}
        />
      )}
      <iframe
        key={src}
        ref={frame}
        className="module-frame"
        src={src}
        title={module.title}
        sandbox="allow-scripts allow-forms allow-downloads"
        referrerPolicy="no-referrer"
      />
    </>
  );
}

interface Missing {
  run: string;
  release: string; // where the classes are added: the work in progress, or the version it will be made of
  classes: string[];
}

function missingOf(run: PlainRun): Missing | null {
  const found = run.blocked?.missing;
  return found ? { run: run.id, ...found } : null;
}

/** A result with labels the dataset has no class for: they can be added right here (``AddClasses``), and then it
 * goes into the work in progress. */
function MissingClasses({ missing, onAdded }: { missing: Missing; onAdded: () => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const add = async () => {
    setBusy(true);
    setError("");
    try {
      await postClasses(missing.release, missing.classes);
      await onAdded();
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="notice compact module-missing">
      <span>
        이 결과의 라벨 <strong>{missing.classes.join(", ")}</strong>이(가) 데이터셋의 클래스에 없습니다. 작업 중에 클래스를 더하면 결과를 작업
        중에 넣을 수 있습니다. 이 실행이 보지 않은 이미지는 새 클래스를 함께 쓰는 학습에서 빠집니다.
      </span>
      <button type="button" className="small" disabled={busy} onClick={() => void add()}>
        {busy ? "더하는 중…" : "클래스 더하기"}
      </button>
      {error && <span className="small bad-text">{error}</span>}
    </div>
  );
}

/** A module's tab on 오토라벨. */
export function ModuleScreen({ name, user, isAdmin }: { name: string; user: string; isAdmin: boolean }) {
  const modules = useModules();
  const found = modules?.find((m) => m.name === name && m.enabled);
  const [done, setDone] = useState<Applied | null>(null);
  if (!modules) return <p className="muted">불러오는 중…</p>;
  if (!found) {
    return (
      <div className="card empty">
        이 모듈은 꺼졌거나 뺐습니다. <a href="#/autolabel">오토라벨</a>로 돌아가세요.
        {isAdmin && (
          <>
            {" "}
            모듈은 <a href="#/settings/modules">설정 → 모듈</a>에서 켭니다.
          </>
        )}
      </div>
    );
  }
  return (
    <div className="module-screen">
      <ModuleTabs modules={modules} current={name} isAdmin={isAdmin} />
      {done && <AppliedNote done={done} onClose={() => setDone(null)} />}
      {found.screen ? <ModuleFrame module={found} user={user} onApplied={setDone} /> : <PlainModule module={found} onApplied={setDone} />}
    </div>
  );
}

// ---- a module without a page ---------------------------------------------------------------------

interface PlainModel {
  id: string;
  name: string;
  kind: "fixed" | "text";
  ready: boolean;
  classes: { id: number; name: string }[];
  about?: string;
}
interface PlainSetting {
  key: string;
  title: string;
  type: "choice" | "text" | "number";
  choices?: [unknown, string][];
  default?: unknown;
  help?: string;
}
interface PlainServer {
  id: string;
  name: string;
  online: boolean;
  installed: boolean;
  gpus: { index: number; name: string; busy: boolean; free_gb: number | null }[];
}
interface PlainDataset {
  id: string;
  name: string;
  version: string;
  release: string;
  images: number;
  labelled: number;
  classes: { name: string; boxes: number }[];
}
interface PlainRun {
  id: string;
  name: string;
  state: string;
  created: string;
  progress?: { stage?: string; model?: string; done?: number; total?: number; download?: boolean } | null; // download: MB
  summary: { images?: number; labels?: number; unsure?: number; findings?: number } | null;
  error?: string;
  waiting?: string;
  painted?: number; // images with places to hide: painted grey for trainings
  unnamed?: number; // labels that were there nobody could name
  /** Why a finished run cannot be put in ("": it can); ``missing``: classes to add to the dataset for it. */
  blocked?: { draft: string; version: string; missing?: { release: string; classes: string[] } } | null;
  job?: string | null;
}

const RUN_STATE: Record<string, [string, string]> = {
  queued: ["queued", "대기"],
  running: ["running", "실행 중"],
  done: ["succeeded", "끝남"],
  failed: ["failed", "실패"],
  stopped: ["idle", "멈춤"],
};

/** The plain screen of a module that brings no page: start a run with the dataset's own classes, see the runs, put
 * a result into the dataset. */
function PlainModule({ module, onApplied }: { module: ModuleInfo; onApplied: (done: Applied) => void }) {
  const ask = <T,>(what: string, args: Record<string, unknown> = {}) => callModule<T>(module.name, what, args);
  const { data: projects } = usePolling(() => ask<{ id: string; name: string }[]>("projects.list"), 60000);
  const [project, setProject] = useState(rememberedProject);
  const projectId = projects?.some((p) => p.id === project) ? project : (projects?.[0]?.id ?? "");
  const { data: runs, refresh } = usePolling(
    () => (projectId ? ask<PlainRun[]>("runs.list", { project: projectId }) : Promise.resolve([])),
    3000,
    [projectId],
  );
  const [open, setOpen] = useState("");
  const [starting, setStarting] = useState(false);
  return (
    <>
      <div className="page-head">
        <div>
          <h1>{module.title}</h1>
          <p className="muted">{module.description || "이 모듈은 자기 화면이 없어 기본 화면으로 씁니다."}</p>
        </div>
        <div className="head-actions">
          <label className="project-picker">
            <span className="eyebrow">프로젝트</span>
            <select value={projectId} onChange={(e) => setProject(e.target.value)} aria-label="프로젝트">
              {projects?.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <button className="primary" disabled={!projectId} onClick={() => setStarting(true)}>
            <Icon name="plus" />새 실행
          </button>
        </div>
      </div>
      <div className="card">
        {runs?.length === 0 && <p className="muted small module-none">아직 돌린 것이 없습니다.</p>}
        {runs?.map((r) => (
          <div key={r.id} className="module-row">
            <button className="link module-run" onClick={() => setOpen(open === r.id ? "" : r.id)} aria-expanded={open === r.id}>
              <Badge kind={RUN_STATE[r.state]?.[0] ?? "idle"}>{RUN_STATE[r.state]?.[1] ?? r.state}</Badge>
              <strong>{r.name}</strong>
              <span className="muted small">
                {timeAgo(r.created)}
                {r.summary ? ` · 이미지 ${r.summary.images ?? 0} · 라벨 ${r.summary.labels ?? 0} · 애매함 ${r.summary.unsure ?? 0}` : ""}
              </span>
            </button>
            {open === r.id && <PlainRunView id={r.id} ask={ask} onApplied={onApplied} onChanged={() => void refresh()} />}
          </div>
        ))}
      </div>
      {starting && (
        <PlainStart
          ask={ask}
          project={projectId}
          onClose={() => setStarting(false)}
          onStarted={(id) => {
            setStarting(false);
            setOpen(id);
            void refresh();
          }}
        />
      )}
    </>
  );
}

type Ask = <T>(what: string, args?: Record<string, unknown>) => Promise<T>;

function PlainRunView({ id, ask, onApplied, onChanged }: { id: string; ask: Ask; onApplied: (d: Applied) => void; onChanged: () => void }) {
  const { data: run, refresh } = usePolling(() => ask<PlainRun>("runs.get", { id }), 2000, [id]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!run) return null;
  const going = run.state === "queued" || run.state === "running";
  const act = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await work();
      await refresh();
      onChanged();
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  const apply = (as: "draft" | "version") => {
    const name = as === "version" ? window.prompt("새 버전의 이름을 적으세요.", "") : "";
    if (name === null) return;
    void act(async () => onApplied(await ask<Applied>("runs.apply", { id, as, name })));
  };
  const p = run.progress;
  const why = run.blocked ?? { draft: "", version: "" };
  return (
    <div className="module-run-view">
      {run.waiting && <p className="muted small">{run.waiting}</p>}
      {p && p.total ? (
        <div className="small">
          {p.download ? `모델 받는 중 ${p.model}` : p.model} {(p.done ?? 0).toLocaleString()} / {p.total.toLocaleString()}
          {p.download ? " MB" : "장"} <progress value={p.done ?? 0} max={p.total} />
        </div>
      ) : null}
      {run.error && <div className="error">{run.error}</div>}
      {error && <div className="error">{error}</div>}
      {run.state === "done" && run.painted ? (
        <p className="muted small">
          {run.painted.toLocaleString()}장에 애매한 곳이 있습니다. 넣으면 그 자리를 회색으로 칠해 학습합니다. 원본 이미지는 그대로입니다.
        </p>
      ) : null}
      {run.state === "done" && run.unnamed ? (
        <p className="muted small">
          이름을 정하지 못한 기존 라벨 {run.unnamed.toLocaleString()}개는 작업 중에 넣으면 원래 이름 그대로 두고, 새 버전에서는 가릴 곳으로 둡니다.
        </p>
      ) : null}
      {why.draft && why.draft === why.version && <div className="error">{why.draft}</div>}
      {why.draft && why.draft !== why.version && <p className="muted small">작업 중에 넣을 수 없음: {why.draft}</p>}
      {missingOf(run) && <MissingClasses missing={missingOf(run)!} onAdded={async () => void (await refresh())} />}
      {why.version && why.draft !== why.version && <p className="muted small">새 버전으로 만들 수 없음: {why.version}</p>}
      <div className="module-row-actions">
        {going && (
          <button className="small" disabled={busy} onClick={() => void act(() => ask("runs.stop", { id }))}>
            멈추기
          </button>
        )}
        {run.state === "done" && (
          <>
            <button className="small primary" disabled={busy || !!why.draft} onClick={() => apply("draft")}>
              {busy ? "넣는 중…" : "작업 중에 넣기"}
            </button>
            <button className="small" disabled={busy || !!why.version} onClick={() => apply("version")}>
              새 버전으로 만들기
            </button>
          </>
        )}
      </div>
      {run.job && <LogTail key={run.job} jobId={run.job} live={going} open={run.state === "failed"} />}
    </div>
  );
}

function Field({ label, help, children }: { label: string; help?: string; children: ReactNode }) {
  return (
    <label>
      {label}
      {children}
      {help && <span className="muted small">{help}</span>}
    </label>
  );
}

function PlainStart({ ask, project, onClose, onStarted }: { ask: Ask; project: string; onClose: () => void; onStarted: (id: string) => void }) {
  const { data: datasets } = usePolling(() => ask<PlainDataset[]>("datasets.list", { project }), 0, [project]);
  const { data: servers } = usePolling(() => ask<PlainServer[]>("servers.list"), 10000);
  const [datasetId, setDatasetId] = useState("");
  const [serverId, setServerId] = useState("");
  const [gpu, setGpu] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const [names, setNames] = useState<string[] | null>(null); // null: every class of the dataset
  const [old, setOld] = useState("add");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const dataset = datasets?.find((d) => d.id === datasetId) ?? datasets?.[0];
  const server = servers?.find((s) => s.id === serverId);
  const [said, setSaid] = useState<{ state: string; description: { models: PlainModel[]; settings: PlainSetting[] } | null; error: string } | null>(null);
  useEffect(() => {
    setSaid(null);
    setGpu("");
    if (!serverId) return;
    let alive = true;
    let timer: number | undefined;
    const look = async () => {
      try {
        const answer = await ask<NonNullable<typeof said>>("module.describe", { server: serverId });
        if (!alive) return;
        setSaid(answer);
        if (answer.state === "running") timer = window.setTimeout(() => void look(), 1500);
      } catch (e) {
        if (alive) setSaid({ state: "failed", description: null, error: message(e) });
      }
    };
    void look();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [serverId]); // eslint-disable-line react-hooks/exhaustive-deps
  const models = said?.description?.models ?? [];
  const classes = dataset?.classes.map((c) => c.name) ?? [];
  const wanted = names ? classes.filter((c) => names.includes(c)) : classes;

  const submit = async () => {
    if (!dataset) return;
    setBusy(true);
    setError("");
    const chosen = models.filter((m) => picked.includes(m.id));
    const labels = wanted.map((name) => ({
      name,
      words: [name],
      from: Object.fromEntries(chosen.filter((m) => m.kind === "fixed" && m.classes.some((c) => c.name === name)).map((m) => [m.id, [name]])),
    }));
    const compare = old ? { mode: old, map: Object.fromEntries(wanted.map((name) => [name, [name]])) } : null;
    try {
      const { id } = await ask<{ id: string }>("runs.start", {
        release: dataset.release,
        server: serverId,
        gpus: gpu === "" ? [] : [Number(gpu)],
        name: "",
        models: picked,
        labels,
        compare,
        settings: { ...Object.fromEntries((said?.description?.settings ?? []).map((s) => [s.key, s.default])), ...values },
      });
      onStarted(id);
    } catch (e) {
      setError(message(e));
      setBusy(false);
    }
  };

  return (
    <Modal title="새 실행" onClose={onClose}>
      <div className="module-start">
        <Field label="데이터셋">
          <select value={dataset?.id ?? ""} onChange={(e) => setDatasetId(e.target.value)}>
            {datasets?.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} {d.version} · {d.images.toLocaleString()}장 (라벨 {d.labelled.toLocaleString()})
              </option>
            ))}
          </select>
        </Field>
        {datasets?.length === 0 && <p className="muted small">이 프로젝트에는 박스(Det) 데이터셋이 없습니다.</p>}
        <Field label="서버">
          <select value={serverId} onChange={(e) => setServerId(e.target.value)}>
            <option value="">{servers?.length === 0 ? "오토라벨용 서버가 없습니다" : "서버를 고르세요"}</option>
            {servers?.map((s) => (
              <option key={s.id} value={s.id} disabled={!s.online}>
                {s.name}
                {s.online ? "" : " · 응답 없음"}
                {s.installed ? "" : " · 처음 쓸 때 환경 설치"}
              </option>
            ))}
          </select>
        </Field>
        {server && server.gpus.length > 0 && (
          <Field label="GPU">
            <select value={gpu} onChange={(e) => setGpu(e.target.value)}>
              <option value="">CPU로</option>
              {server.gpus.map((g) => (
                <option key={g.index} value={g.index}>
                  GPU {g.index} · {g.name}
                  {g.busy ? " · 사용 중" : ""}
                </option>
              ))}
            </select>
          </Field>
        )}
        {said?.state === "running" && <p className="muted small">이 서버에서 할 수 있는 것을 묻는 중… (처음에는 환경을 설치하느라 오래 걸립니다)</p>}
        {said?.error && <div className="error">{said.error}</div>}
        {models.length > 0 && (
          <fieldset>
            <legend>모델</legend>
            {models.map((m) => (
              <label key={m.id} className="check" title={m.about}>
                <input
                  type="checkbox"
                  checked={picked.includes(m.id)}
                  onChange={(e) => setPicked(e.target.checked ? [...picked, m.id] : picked.filter((x) => x !== m.id))}
                />
                {m.name} <span className="muted small">{m.kind === "text" ? "말로 찾음" : `정해진 클래스 ${m.classes.length}개`}{m.ready ? "" : " · 처음 쓸 때 받음"}</span>
              </label>
            ))}
          </fieldset>
        )}
        <fieldset>
          <legend>찾을 라벨</legend>
          {classes.map((c) => (
            <label key={c} className="check">
              <input
                type="checkbox"
                checked={wanted.includes(c)}
                onChange={(e) => setNames(e.target.checked ? [...wanted, c] : wanted.filter((x) => x !== c))}
              />
              {c}
            </label>
          ))}
        </fieldset>
        <Field label="지금 있는 라벨">
          <select value={old} onChange={(e) => setOld(e.target.value)}>
            <option value="add">두고 빠진 것을 더하기</option>
            <option value="check">두고 확인만 하기</option>
            <option value="">쓰지 않기</option>
          </select>
        </Field>
        {said?.description?.settings.map((s) => (
          <Field key={s.key} label={s.title} help={s.help}>
            {s.type === "choice" ? (
              <select
                value={String((s.choices ?? []).findIndex(([v]) => v === (values[s.key] ?? s.default)))}
                onChange={(e) => setValues({ ...values, [s.key]: s.choices?.[Number(e.target.value)]?.[0] })}
              >
                {(s.choices ?? []).map(([, name], i) => (
                  <option key={i} value={i}>
                    {name}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type={s.type === "number" ? "number" : "text"}
                step="any"
                value={String(values[s.key] ?? s.default ?? "")}
                onChange={(e) => setValues({ ...values, [s.key]: s.type === "number" ? Number(e.target.value) : e.target.value })}
              />
            )}
          </Field>
        ))}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button onClick={onClose}>취소</button>
          <button className="primary" disabled={busy || !dataset || !serverId || picked.length === 0 || wanted.length === 0} onClick={() => void submit()}>
            시작{dataset ? ` · ${dataset.images.toLocaleString()}장` : ""}
          </button>
        </div>
      </div>
    </Modal>
  );
}
