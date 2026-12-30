import { ImportTray } from "./Imports";
import { type FormEvent, useEffect, useState } from "react";
import { Agents } from "./Agents";
import { Autolabel } from "./Autolabel";
import { ApiError, type NodeInfo, type User, api, getToken, setToken } from "./api";
import { Datasets } from "./Datasets";
import { type Project, TRASH_EVENT } from "./catalogTypes";
import { Home } from "./Home";
import { Infer } from "./Infer";
import { Jobs } from "./Jobs";
import { Labeling } from "./Labeling";
import { Review } from "./Review";
import { Models } from "./Models";
import { NodeDetail } from "./NodeDetail";
import { LookPicker } from "./looks";
import { Nodes } from "./Nodes";
import { OnlineTray } from "./Online";
import { Pipelines } from "./Pipelines";
import { GuidesPage } from "./Guides";
import { Explore } from "./Explore";
import { ReleasesPage, hasUnseenRelease } from "./ReleaseNotes";
import { Settings } from "./Settings";
import { ProjectChoice, rememberProject, useChosenProject } from "./ProjectPicker";
import { PROJECT_PAGES, hrefOnChoice, projectHref, routeProject } from "./projectRoute";
import { Training } from "./Training";
import { TrashPage } from "./Trash";
import { leaving } from "./leave";
import { AwayBar, Icon, Logo, useAway, usePolling, useTheme } from "./ui";

type Page = "home" | "explore" | "datasets" | "labeling" | "review" | "autolabel" | "training" | "models" | "infer" | "pipelines" | "nodes" | "jobs" | "agents" | "settings" | "trash" | "releases" | "guides";

interface NavItem {
  label: string;
  icon: string;
  page?: Page; // set when the screen exists
  phase?: number; // otherwise: the roadmap phase that delivers it
}

/** The sidebar follows the product's own structure: the BADA pipeline stages, then MOA (operations). */
const NAV: { group?: string; hint?: string; items: NavItem[] }[] = [
  { items: [{ label: "홈", icon: "home", page: "home" }] },
  {
    group: "Build",
    hint: "데이터",
    items: [
      // every image of every dataset in one place, found by what is in it (text · similar image)
      { label: "이미지 탐색", icon: "images", page: "explore" },
      { label: "데이터셋", icon: "database", page: "datasets" },
    ],
  },
  {
    group: "Annotate",
    hint: "라벨",
    items: [
      { label: "라벨링", icon: "edit", page: "labeling" }, // labeling sets, with their review
      { label: "검수", icon: "review", page: "review" }, // finding missing and wrong labels
      { label: "오토라벨", icon: "wand", page: "autolabel" }, // models draw labels first; people fix them
    ],
  },
  {
    group: "Develop",
    hint: "모델",
    items: [
      { label: "학습", icon: "chart", page: "training" },
      { label: "모델", icon: "box", page: "models" },
      { label: "추론", icon: "eye", page: "infer" }, // a model tried on images and videos, uploaded or a dataset's
    ],
  },
  {
    group: "Automate",
    hint: "배포",
    items: [
      { label: "배포", icon: "rocket", phase: 4 },
      { label: "파이프라인", icon: "flow", page: "pipelines" }, // train → evaluate → promote, chained on the Hub
    ],
  },
  {
    group: "Management",
    hint: "운영",
    items: [
      { label: "노드", icon: "server", page: "nodes" },
      { label: "작업", icon: "activity", page: "jobs" },
      { label: "에이전트", icon: "bot", page: "agents" },
      { label: "설정", icon: "settings", page: "settings" },
    ],
  },
  // Whatever was deleted (data, runs, models, templates), one click away from every screen.
  { items: [{ label: "휴지통", icon: "trash", page: "trash" }] },
];

const PAGES = NAV.flatMap((g) => g.items.filter((i) => i.page).map((i) => ({ ...i, group: g.group })));

function pageFromHash(): Page {
  if (window.location.hash.startsWith("#/datasets/trash")) leaving.setAddress("#/trash"); // its old place
  const id = window.location.hash.replace("#/", "").split("/")[0];
  if (id === "releases") return "releases"; // reached from the version in the top bar, not the sidebar
  if (id === "guides") return "guides"; // reached from 설명서 in the top bar
  return (PAGES.find((p) => p.page === id)?.page ?? "home") as Page;
}

export function App() {
  return (
    <>
      <AwayBar />
      <Main />
    </>
  );
}

function Main() {
  const [state, setState] = useState<"loading" | "setup" | "login" | "ready">("loading");
  const [user, setUser] = useState<User | null>(null);
  const [version, setVersion] = useState("");
  const [page, setPage] = useState<Page>(pageFromHash);
  const [hash, setHash] = useState(window.location.hash);

  useEffect(() => {
    const onHash = () => {
      setPage(pageFromHash());
      setHash(window.location.hash);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const [movedTo, setMovedTo] = useState(""); // the Hub moved to another PC: shown on the sign-in screen
  useEffect(() => {
    void (async () => {
      try {
        const status = await api<{ needs_setup: boolean; version: string; migration?: Moving }>("/setup/status");
        setVersion(status.version);
        setMovedTo(status.migration?.url ?? "");
        if (status.needs_setup) return setState("setup");
        if (!getToken()) return setState("login");
        setUser(await api<User>("/auth/me"));
        setState("ready");
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) setToken(null);
        setState("login");
      }
    })();
  }, []);

  if (state === "loading") return <div className="center muted">불러오는 중…</div>;
  if (state === "setup" || state === "login" || !user) {
    return (
      <AuthForm
        mode={state === "setup" ? "setup" : "login"}
        movedTo={movedTo}
        onAuthed={(token, u) => {
          setToken(token);
          setUser(u);
          setState("ready");
        }}
      />
    );
  }

  const logout = () => {
    if (!leaving.mayLeave()) return;
    void fetch("/api/infer/ticket", { method: "DELETE" }).catch(() => undefined); // this browser shows no uploads any more
    setToken(null);
    setUser(null);
    setState("login");
  };

  const [, , sub, arg] = hash.split("/"); // #/<page>/<id>/<extra>
  return <Shell user={user} version={version} page={page} hash={hash} sub={sub || undefined} arg={arg || undefined} onLogout={logout} />;
}

/**
 * The project the screens are in. An address that names one (or the board of every project) decides, so back, forward
 * and a reload show what they did; else the last one opened or chosen. A project gone since is no choice any more.
 */
function useProjectChoice(hash: string) {
  const { data: projects, refresh } = usePolling(() => api<Project[]>("/projects"), 30000);
  const routed = routeProject(hash);
  const remembered = useChosenProject();
  const value = routed ?? remembered;
  useEffect(() => {
    if (routed !== null) rememberProject(routed);
  }, [routed]);

  const [looked, setLooked] = useState(""); // an id the list lacks: it may be newer than the list, so asked once more
  const [gone, setGone] = useState(false);
  const missing = value !== "" && projects !== null && !projects.some((p) => p.id === value);
  useEffect(() => {
    if (!missing) return;
    let alive = true;
    void api<Project[]>("/projects").then(
      (now) => alive && (now.some((p) => p.id === value) ? void refresh() : setLooked(value)),
      () => undefined, // no answer says nothing about the project
    );
    return () => {
      alive = false;
    };
  }, [missing, value]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!missing || looked !== value) return;
    setGone(true);
    rememberProject("");
    if (routed) leaving.replace(projectHref(hash.split("/")[1], ""));
  }, [missing, looked, value, routed, hash]);
  useEffect(() => {
    if (value) setGone(false);
  }, [value]);

  const choose = (id: string) => {
    const to = hrefOnChoice(hash, id);
    if (!leaving.mayLeave()) return; // also where it stays and follows: a form begins again in the other project
    rememberProject(id);
    setGone(false);
    if (to === null) return; // the screen follows the choice itself
    leaving.grant(to);
    window.location.hash = to;
  };
  return { projects, value, choose, gone, forget: () => setGone(false) };
}

/** The Hub being moved to another PC (``/setup/status``'s ``migration``). */
interface Moving {
  phase: string;
  read_only: boolean;
  url: string;
}

function Shell({
  user,
  version,
  page,
  hash,
  sub,
  arg,
  onLogout,
}: {
  user: User;
  version: string;
  page: Page;
  hash: string;
  sub?: string;
  arg?: string;
  onLogout: () => void;
}) {
  const [theme, toggleTheme] = useTheme();
  const project = useProjectChoice(hash);
  const { data: nodes } = usePolling(() => api<NodeInfo[]>("/nodes"), 10000);
  const { data: binned, refresh: recount } = usePolling(() => api<{ total: number }>("/trash/count"), 30000);
  useEffect(() => {
    const again = () => void recount();
    window.addEventListener(TRASH_EVENT, again);
    return () => window.removeEventListener(TRASH_EVENT, again);
  }, [recount]);
  // The Hub was updated while this page stayed open: its screens are the old ones until reloaded.
  const { data: running, refresh: recheck } = usePolling(
    () => api<{ version: string; migration?: Moving }>("/setup/status"),
    60000,
  );
  useEffect(() => {
    const back = () => document.visibilityState === "visible" && void recheck(); // coming back to the tab
    document.addEventListener("visibilitychange", back);
    return () => document.removeEventListener("visibilitychange", back);
  }, [recheck]);
  // The version this page was loaded with; when that first question went unanswered (the Hub was restarting
  // just then), the one the Hub gives on its next check, instead of a bare "v".
  const loaded = version || running?.version || "";
  const [unseen, setUnseen] = useState(() => hasUnseenRelease(loaded));
  useEffect(() => {
    if (loaded) setUnseen(page !== "releases" && hasUnseenRelease(loaded));
  }, [loaded, page]);
  const updated = running && loaded && running.version !== loaded ? running.version : null;
  const current =
    page === "releases"
      ? { group: undefined, label: "릴리즈" }
      : page === "guides"
        ? { group: undefined, label: "설명서" }
        : PAGES.find((p) => p.page === page);
  const online = nodes?.filter((n) => n.connected).length ?? 0;
  const resting = nodes?.filter((n) => !n.enabled).length ?? 0;
  const away = useAway();
  const isAdmin = user.role === "admin";

  return (
    <div className="shell">
      <button className="skip-link" onClick={() => document.getElementById("content")?.focus()}>
        본문으로 건너뛰기
      </button>
      <aside className="sidebar">
        <a className="brand" href="#/home">
          <Logo />
          <span>
            <strong>MLOps Orchestration</strong>
            <small>MOA</small>
          </span>
        </a>
        <nav aria-label="메뉴">
          {NAV.map((section, i) => (
            <div className="nav-group" key={section.group ?? i}>
              {section.group && (
                <div className="nav-label">
                  <b>{section.group}</b>
                  <span>{section.hint}</span>
                </div>
              )}
              {section.items.map((item) =>
                item.page ? (
                  <a
                    key={item.label}
                    href={projectHref(item.page, project.value)}
                    className={`nav-item ${page === item.page ? "active" : ""}`}
                    aria-current={page === item.page ? "page" : undefined}
                    title={item.page === "trash" ? "지운 것을 되살리거나 완전히 지웁니다" : undefined}
                  >
                    <Icon name={item.icon} />
                    {item.label}
                    {item.page === "trash" && (binned?.total ?? 0) > 0 && <span className="nav-count">{binned?.total}</span>}
                  </a>
                ) : (
                  <div
                    key={item.label}
                    className="nav-item soon"
                    title={`Phase ${item.phase}에서 추가됩니다`}
                    aria-disabled="true"
                  >
                    <Icon name={item.icon} />
                    {item.label}
                    <em>P{item.phase}</em>
                  </div>
                ),
              )}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="avatar">{user.username.slice(0, 1).toUpperCase()}</div>
          <a className="who" href="#/settings/account" title="내 계정 · 비밀번호">
            <strong>{user.username}</strong>
            <small>{isAdmin ? "관리자" : "멤버"}</small>
          </a>
          <button className="icon-btn" onClick={onLogout} aria-label="로그아웃" title="로그아웃">
            <Icon name="logout" />
          </button>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="crumbs">
            {current?.group && <span>{current.group}</span>}
            <strong>{current?.label}</strong>
            {PROJECT_PAGES.includes(page) && (
              <ProjectChoice projects={project.projects} value={project.value} onChoose={project.choose} />
            )}
          </div>
          <div className="topbar-right">
            <ImportTray />
            {isAdmin && <OnlineTray me={user.id} />}
            <a
              className={`pill ${online > 0 && !away ? "ok" : ""}`}
              href="#/nodes"
              title={resting > 0 ? `쉬는 중 ${resting}대: 새 작업을 받지 않습니다` : undefined}
            >
              <i />
              {away ? "노드 확인 못 함" : `노드 ${online}/${nodes?.length ?? 0} 온라인${resting > 0 ? ` · 쉬는 중 ${resting}` : ""}`}
            </a>
            <a className="pill plain" href="#/guides/manual" aria-label="설명서" title="사용 설명서 · 템플릿 가이드">
              <Icon name="book" size={13} />
              <span className="pill-word">설명서</span>
            </a>
            <a
              className={`pill plain ${unseen ? "new" : ""}`}
              href="#/releases"
              aria-label={`릴리즈 (v${loaded})`}
              title={unseen ? "새 버전입니다 — 무엇이 바뀌었는지 보기" : "릴리즈"}
            >
              {unseen && <i />}
              {loaded ? `v${loaded}` : "릴리즈"}
            </a>
            <LookPicker />
            <button
              className="icon-btn"
              onClick={toggleTheme}
              aria-label="테마 전환"
              title={theme === "dark" ? "밝은 테마로" : "어두운 테마로"}
            >
              <Icon name={theme === "dark" ? "sun" : "moon"} />
            </button>
          </div>
        </header>
        {running?.migration?.read_only && (
          <div className="update-bar moving" role="status">
            {running.migration.phase === "moved" ? (
              <>
                이 Hub는 새 PC로 옮겼습니다. 여기서는 읽기만 됩니다.
                <a className="btn small primary" href={running.migration.url}>
                  새 Hub로 가기
                </a>
              </>
            ) : (
              <>
                이 Hub는 새 PC로 옮기는 중이라 읽기만 됩니다.
                {isAdmin && (
                  <a className="small" href="#/settings/migrate">
                    Hub 옮기기
                  </a>
                )}
              </>
            )}
          </div>
        )}
        {updated && (
          <div className="update-bar" role="status">
            MOA가 업데이트되었습니다(v{updated}). 새로고침하면 바뀐 화면을 씁니다.
            <button className="small primary" onClick={() => window.location.reload()}>
              새로고침
            </button>
          </div>
        )}
        {project.gone && (
          <div className="update-bar" role="status">
            보던 프로젝트가 지워져 모든 프로젝트를 보여 줍니다. 휴지통에 있으면 되살릴 수 있습니다.
            <a className="btn small" href="#/trash">
              휴지통
            </a>
            <button className="small" onClick={project.forget}>
              닫기
            </button>
          </div>
        )}
        <main className="content" id="content" tabIndex={-1}>
          {page === "home" && <Home user={user} nodes={nodes} />}
          {page === "explore" && <Explore sub={sub} arg={arg} />}
          {page === "datasets" && <Datasets sub={sub} arg={arg} isAdmin={isAdmin} />}
          {page === "labeling" && <Labeling setId={sub} arg={arg} />}
          {page === "review" && <Review sub={sub} arg={arg} />}
          {page === "autolabel" && <Autolabel sub={sub} arg={arg} user={user.username} isAdmin={isAdmin} />}
          {page === "training" && <Training runId={sub} arg={arg} />}
          {page === "models" && <Models modelId={sub} arg={arg} isAdmin={isAdmin} />}
          {page === "infer" && <Infer isAdmin={isAdmin} />}
          {page === "pipelines" && <Pipelines sub={sub} arg={arg} />}
          {page === "nodes" && (sub ? <NodeDetail nodeId={sub} isAdmin={isAdmin} /> : <Nodes isAdmin={isAdmin} />)}
          {page === "jobs" && <Jobs />}
          {page === "agents" && <Agents />}
          {page === "settings" && <Settings isAdmin={isAdmin} nodes={nodes} user={user} sub={sub} />}
          {page === "trash" && <TrashPage isAdmin={isAdmin} />}
          {page === "releases" && <ReleasesPage version={loaded} selected={sub} />}
          {page === "guides" && <GuidesPage name={sub} section={arg} />}
        </main>
      </div>
    </div>
  );
}

function AuthForm({
  mode,
  movedTo,
  onAuthed,
}: {
  mode: "setup" | "login";
  movedTo: string;
  onAuthed: (token: string, user: User) => void;
}) {
  const [username, setUsername] = useState(mode === "setup" ? "admin" : "");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (mode === "setup" && password !== confirm) return setError("비밀번호가 서로 다릅니다.");
    setBusy(true);
    setError(null);
    try {
      const res = await api<{ token: string; user: User }>(mode === "setup" ? "/setup" : "/auth/login", {
        body: { username, password },
      });
      onAuthed(res.token, res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="center auth-bg">
      <form className="card auth" onSubmit={submit}>
        <div className="brand">
          <Logo size={36} />
          <span>
            <strong>MLOps Orchestration</strong>
            <small>Build · Annotate · Develop · Automate</small>
          </span>
        </div>
        <h1>{mode === "setup" ? "관리자 계정 만들기" : "로그인"}</h1>
        {movedTo && (
          <div className="notice">
            이 Hub는 새 PC로 옮겼습니다. <a href={movedTo}>{movedTo}</a>에서 같은 계정으로 로그인하세요.
          </div>
        )}
        {mode === "setup" && <p className="muted">처음 실행하셨네요. 이 Hub를 관리할 계정을 만들어 주세요.</p>}
        {mode === "setup" && (
          <details className="muted small">
            <summary>다른 PC의 Hub를 옮겨 오나요?</summary>
            예전 Hub의 설정 → Hub 옮기기에서 내보낸 파일을 이 PC로 가져와, 이 Hub를 끈 채로 <code>uv run badamoa hub import 파일 --home .badamoa/hub</code>
            (Hub를 띄울 때와 같은 --home)를 실행한 뒤 다시 켜면 계정과 기록이 모두 옵니다. 그때는 여기서 계정을 만들지 마세요.
          </details>
        )}
        <label>
          아이디
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoFocus required />
        </label>
        <label>
          비밀번호
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} />
        </label>
        {mode === "setup" && (
          <label>
            비밀번호 확인
            <input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)} required />
          </label>
        )}
        {error && <div className="error">{error}</div>}
        <button className="primary" disabled={busy}>
          {mode === "setup" ? "시작하기" : "로그인"}
        </button>
      </form>
    </div>
  );
}
