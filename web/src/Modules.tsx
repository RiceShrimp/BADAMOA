import { useEffect, useState } from "react";
import { AppliedNote } from "./EngineApply";
import { fileSize } from "./Files";
import { ModuleFrame } from "./ModuleFrame";
import { type InstallWay, ModuleInstall } from "./ModuleInstall";
import { api } from "./api";
import { type Applied, MODULES_CHANGED, message, modulesChanged } from "./engine";
import { Badge, Icon, timeAgo, usePolling } from "./ui";
import "./modules.css";

/**
 * 설정 → 모듈: looking after what was installed (docs/MODULES.md): its version, a newer one, switching it off, taking
 * it out, and its own page when it has one. Using it is part of 오토라벨 (``engine``), where it can be installed too.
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
  source?: { address: string; key: boolean } | null; // where its next version comes from (admins only)
}

/** The modules people can use (admins get the ones switched off too). Null until known. */
function useModules(): ModuleInfo[] | null {
  const { data, refresh } = usePolling(() => api<ModuleInfo[]>("/modules"), 60000);
  useEffect(() => {
    const again = () => void refresh();
    window.addEventListener(MODULES_CHANGED, again);
    return () => window.removeEventListener(MODULES_CHANGED, again);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return data;
}

/** Which module's own page the address asks for: #/settings/modules/<name>. */
const pageAsked = () => decodeURIComponent(window.location.hash.split("/")[3] ?? "");

export function ModulesPanel({ user }: { user: string }) {
  const modules = useModules();
  const [opened, setOpened] = useState(pageAsked);
  useEffect(() => {
    const again = () => setOpened(pageAsked());
    window.addEventListener("hashchange", again);
    return () => window.removeEventListener("hashchange", again);
  }, []);
  const [installing, setInstalling] = useState<{ of?: ModuleInfo; way: InstallWay } | null>(null);
  const [busy, setBusy] = useState("");
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);

  const act = async (m: ModuleInfo, work: () => Promise<unknown>) => {
    setBusy(m.name);
    setSaid(null);
    try {
      await work();
      modulesChanged();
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
  const forget = (m: ModuleInfo) => {
    if (!window.confirm(`${m.title}의 보관한 주소${m.source?.key ? "와 접근 키" : ""}를 지울까요? 설치한 모듈은 그대로입니다.`)) return;
    void act(m, () => api(`/modules/${m.name}/address`, { method: "DELETE" }));
  };

  if (opened) return <OwnPage name={opened} modules={modules} user={user} />;
  return (
    <section className="card module-panel">
      <div className="card-head">
        <div>
          <h3>모듈</h3>
          <div className="muted small">
            밖에서 만든 라벨링 프로그램을 설치 파일(.moamod) 하나로 붙입니다. 켜면 그 모델을 <a href="#/autolabel">오토라벨</a>에서 바로 쓰고, 오토라벨용
            서버에서 따로 돕니다.
          </div>
        </div>
        <div className="head-actions">
          <button className="primary" onClick={() => setInstalling({ way: "file" })}>
            <Icon name="upload" />
            설치
          </button>
        </div>
      </div>
      {said && <div className={said.ok ? "notice ok" : "error"}>{said.text}</div>}
      {modules?.length === 0 && <p className="muted small module-none">설치한 모듈이 없습니다.</p>}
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
              {m.installed_at ? ` · ${m.installed_by ?? "?"}이(가) ${timeAgo(m.installed_at)} 설치` : ""}
            </div>
            {m.source && (
              <div className="muted small module-source">
                보관한 주소 <code>{m.source.address}</code>
                {m.source.key && " · 접근 키 있음"}{" "}
                <button className="link" onClick={() => forget(m)}>
                  지우기
                </button>
              </div>
            )}
          </div>
          <div className="module-row-actions">
            {m.screen && (
              <a className="btn small" href={`#/settings/modules/${m.name}`} title="오토라벨 화면과 같은 일을 하는, 모듈이 가져온 화면입니다">
                이 모듈의 자체 화면
              </a>
            )}
            <button className="small" disabled={busy === m.name} onClick={() => setInstalling({ of: m, way: m.source ? "kept" : "file" })}>
              업데이트
            </button>
            <button
              className="small"
              disabled={busy === m.name || (!m.enabled && Boolean(m.problem))}
              title={m.enabled ? "오토라벨에서 이 모델들이 사라집니다. 도는 실행은 끝까지 돕니다" : m.problem || undefined}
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
      {installing && (
        <ModuleInstall
          of={installing.of}
          start={installing.way}
          onClose={() => setInstalling(null)}
          onInstalled={(m) => {
            setInstalling(null);
            setSaid(
              m.problem
                ? { ok: false, text: `${m.title} ${m.version}을(를) 설치했지만 켜지 않았습니다. ${m.problem}` }
                : { ok: true, text: `${m.title} ${m.version}을(를) 설치했습니다.${m.enabled ? " 오토라벨에서 쓸 수 있습니다." : " 꺼져 있습니다."}` },
            );
          }}
        />
      )}
    </section>
  );
}

/** The page a module brings, in a frame of its own. All it does is part of 오토라벨 too. */
function OwnPage({ name, modules, user }: { name: string; modules: ModuleInfo[] | null; user: string }) {
  const [done, setDone] = useState<Applied | null>(null);
  const found = modules?.find((m) => m.name === name && m.screen);
  if (!modules) return <p className="muted">불러오는 중…</p>;
  if (!found) {
    return (
      <div className="card empty">
        이 모듈은 꺼졌거나 뺐거나 자체 화면이 없습니다. <a href="#/settings/modules">모듈 목록</a>으로 돌아가세요.
      </div>
    );
  }
  return (
    <div className="module-screen">
      <nav className="page-crumbs">
        <a href="#/settings/modules">모듈</a>
        <strong>{found.title}의 자체 화면</strong>
      </nav>
      {done && <AppliedNote done={done} onClose={() => setDone(null)} />}
      <ModuleFrame module={found} user={user} onApplied={setDone} />
    </div>
  );
}
