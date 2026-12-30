import { useState } from "react";
import { ModuleInstall } from "./ModuleInstall";
import type { ModuleInfo } from "./Modules";
import { LogTail } from "./Training";
import { api } from "./api";
import { type Engine, type EngineModel, type EngineServer, callModule, message, modulesChanged } from "./engine";
import { Icon, usePolling } from "./ui";

/** What a server fetches before a labeler's first run there. */
export const environmentSays = (engine: Engine) =>
  engine.environment.packages === 0
    ? ""
    : `실행 환경(${engine.environment.torch ? "PyTorch를 포함한 " : ""}패키지 ${engine.environment.packages}개${engine.environment.torch ? ", 몇 GB" : ""})`;

/** "처음 쓸 때 받음 · 2 GB": the size only when the labeler tells it. */
export const fetchSays = (m: EngineModel) => `처음 쓸 때 받음${m.download_gb ? ` · ${m.download_gb} GB` : ""}`;

/** Open-Voca is not there yet: what it is, what it needs, and installing it on the spot (admins). */
export function InstallHere({ isAdmin, onInstalled }: { isAdmin: boolean; onInstalled?: () => void }) {
  const [open, setOpen] = useState(false);
  const [problem, setProblem] = useState("");
  // installed but switched off (admins are told of those): switching it on is what is missing
  const { data: installed } = usePolling(() => (isAdmin ? api<ModuleInfo[]>("/modules") : Promise.resolve([])), 30000, [isAdmin]);
  const off = installed?.find((m) => !m.enabled);
  const switchOn = async (m: ModuleInfo) => {
    try {
      await api(`/modules/${m.name}`, { method: "PATCH", body: { enabled: true } });
      modulesChanged();
    } catch (e) {
      setProblem(message(e));
    }
  };
  if (off && !problem) {
    return (
      <div className="engine-missing">
        <p className="small">
          설치한 <strong>{off.title}</strong>이(가) 꺼져 있습니다. {off.problem || "켜면 그 모델을 여기서 씁니다."}{" "}
          <a href="#/settings/modules">설정 → 모듈</a>
        </p>
        {!off.problem && (
          <div>
            <button type="button" className="primary small" onClick={() => void switchOn(off)}>
              켜기
            </button>
          </div>
        )}
      </div>
    );
  }
  return (
    <div className="engine-missing">
      <p className="small">
        글로 찾는 모델이 아직 설치되지 않았습니다. 받은 파일이나 주소로 설치하면 이 자리에서 바로 씁니다. 오토라벨용 서버와, 대개 NVIDIA GPU가
        있어야 합니다.
      </p>
      {isAdmin ? (
        <div>
          <button type="button" className="primary small" onClick={() => setOpen(true)}>
            <Icon name="download" size={13} /> 설치
          </button>
        </div>
      ) : (
        <p className="muted small">관리자만 설치할 수 있습니다. 관리자에게 알려 주세요.</p>
      )}
      {problem && <div className="bad-text small">{problem}</div>}
      {open && (
        <ModuleInstall
          title="Open-Voca 설치"
          onClose={() => setOpen(false)}
          onInstalled={(m: ModuleInfo) => {
            setOpen(false);
            setProblem(m.enabled ? "" : `${m.title} ${m.version}을(를) 설치했지만 켜지 않았습니다. ${m.problem || "설정 → 모듈에서 켜세요."}`);
            onInstalled?.();
          }}
        />
      )}
    </div>
  );
}

/**
 * A labeler no server was asked about yet: which models it has is known once its environment is on one. Nothing is
 * installed by looking; this says what will be fetched and starts it when told to.
 */
export function PrepareServer({ engine, onReady }: { engine: Engine; onReady: () => void }) {
  const { data: servers, error: unread } = usePolling(() => callModule<EngineServer[]>(engine.name, "servers.list"), 10000, [engine.name]);
  const [picked, setPicked] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const asking = engine.asking[0];
  const failed = engine.failed[0];
  const online = servers?.filter((s) => s.online) ?? [];
  const server = online.find((s) => s.id === picked) ?? (online.length === 1 ? online[0] : undefined);
  const begin = async () => {
    if (!server) return;
    setBusy(true);
    setError("");
    try {
      const said = await callModule<{ state: string; error: string }>(engine.name, "module.describe", { server: server.id });
      if (said.state === "failed") setError(said.error);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
      onReady();
    }
  };
  if (asking) {
    const name = servers?.find((s) => s.id === asking.server)?.name;
    return (
      <div className="engine-missing">
        <p className="small" role="status">
          {name ? `${name}에서 ` : ""}실행 환경을 갖추고 모델을 알아보는 중입니다. 처음에는 몇 분 걸리고, 이 화면을 떠나도 이어집니다.
        </p>
        <LogTail jobId={asking.job} live open={false} />
      </div>
    );
  }
  if (servers?.length === 0) {
    return (
      <p className="small engine-missing">
        <strong>{engine.title}</strong>을(를) 설치했습니다. 돌릴 서버가 아직 없습니다. <a href="#/nodes">서버</a> 화면에서 쓸 서버의 설정 → 역할에
        &quot;오토라벨용&quot;을 켜세요.
      </p>
    );
  }
  const says = environmentSays(engine);
  return (
    <div className="engine-missing">
      <p className="small">
        <strong>{engine.title}</strong>을(를) 설치했습니다. 쓸 서버를 한 번 준비하면 모델이 여기에 나옵니다.
        {says && !server?.installed ? ` 그 서버에 ${says}을 받아 설치합니다. 서버마다 한 번만 하고 몇 분 걸립니다.` : ""} 모델 파일은 그 모델을 처음 돌릴 때 받습니다.
      </p>
      <div className="engine-prepare">
        <select value={server?.id ?? ""} onChange={(e) => setPicked(e.target.value)} aria-label="준비할 서버" className={server ? "" : "unpicked"}>
          <option value="">{servers ? "서버를 고르세요" : "서버를 찾는 중…"}</option>
          {servers?.map((s) => (
            <option key={s.id} value={s.id} disabled={!s.online}>
              {s.name} · {s.gpus.length ? `GPU ${s.gpus.length}개` : "CPU"}
              {s.online ? "" : " · 응답 없음"}
            </option>
          ))}
        </select>
        <button type="button" className="primary small" disabled={!server || busy} onClick={() => void begin()}>
          서버 준비
        </button>
      </div>
      {(error || unread || failed) && (
        <div className="bad-text small">
          {error || unread || `${servers?.find((s) => s.id === failed?.server)?.name ?? "서버"}를 준비하지 못했습니다. ${failed?.error}`} 서버의 인터넷
          연결과 디스크를 확인하고 다시 누르세요.
        </div>
      )}
      {failed?.job && <LogTail jobId={failed.job} live={false} open={false} />}
    </div>
  );
}
