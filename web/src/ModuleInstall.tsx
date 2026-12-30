import { type DragEvent, useEffect, useRef, useState } from "react";
import { fileSize } from "./Files";
import type { ModuleInfo } from "./Modules";
import { api, apiFile } from "./api";
import { message, modulesChanged } from "./engine";
import { Icon, Modal } from "./ui";

export type InstallWay = "kept" | "file" | "address";

/** An install by address, as the Hub tells it while it goes on. */
interface Fetching {
  id: string;
  state: "running" | "done" | "failed";
  step: "download" | "install";
  host: string;
  bytes: number;
  total: number;
  error: string;
  inner: string; // it leads to this machine or an inner network: this host is to be confirmed
  module: ModuleInfo | null;
}

/**
 * Installing a labeler, or a newer version of the one there (``of``), where it is needed: from a file, or from an
 * address the Hub fetches it from. Both go through the same checks on the Hub, and nothing of a failed one stays.
 */
export function ModuleInstall({
  of,
  start = "file",
  title = "모듈 설치",
  onClose,
  onInstalled,
}: {
  of?: ModuleInfo;
  start?: InstallWay;
  title?: string; // where it is opened to use something, the name of that
  onClose: () => void;
  onInstalled: (module: ModuleInfo) => void;
}) {
  const [way, setWay] = useState<InstallWay>(start);
  const [file, setFile] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const [url, setUrl] = useState("");
  const [key, setKey] = useState("");
  const [keep, setKeep] = useState(false);
  const [inner, setInner] = useState<string[]>([]); // hosts of this machine or the inner network that are meant
  const [asked, setAsked] = useState(""); // the host to confirm
  const [part, setPart] = useState<{ text: string; value: number | null } | null>(null); // how far it is
  const [error, setError] = useState("");
  const going = useRef(""); // the install by address under way
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const installed = (m: ModuleInfo) => {
    modulesChanged();
    if (alive.current) onInstalled(m);
  };

  const upload = async () => {
    if (!file) return;
    setPart({ text: `${file.name}을(를) 올리는 중`, value: 0 });
    installed(
      await apiFile<ModuleInfo>("/modules", file, (done, total) => {
        const value = total ? done / total : 0;
        setPart(value >= 1 ? { text: "파일을 확인하고 설치하는 중", value: null } : { text: `${file.name}을(를) 올리는 중 ${Math.round(value * 100)}%`, value });
      }),
    );
  };

  const fetchIt = async (meant: string[]) => {
    const body = way === "kept" ? { name: of?.name, inner: meant.join(",") } : { url: url.trim(), key: key.trim(), keep, name: of?.name ?? "", inner: meant.join(",") };
    let told = await api<Fetching>("/modules/_address", { body });
    going.current = told.id;
    while (told.state === "running") {
      const size = told.total ? `${fileSize(told.bytes)} / ${fileSize(told.total)}` : told.bytes ? fileSize(told.bytes) : "";
      setPart(
        told.step === "install"
          ? { text: "파일을 확인하고 설치하는 중", value: null }
          : { text: `${told.host}에서 받는 중${size ? ` · ${size}` : ""}`, value: told.total ? told.bytes / told.total : null },
      );
      await new Promise((resolve) => window.setTimeout(resolve, 400));
      told = await api<Fetching>(`/modules/_address/${told.id}`);
      if (!alive.current) return;
    }
    going.current = "";
    if (told.module) return installed(told.module);
    setAsked(told.inner);
    setError(told.error);
  };

  const go = async (meant = inner) => {
    setError("");
    setAsked("");
    setPart({ text: "시작하는 중", value: null });
    try {
      await (way === "file" ? upload() : fetchIt(meant));
    } catch (e) {
      setError(message(e));
    } finally {
      if (alive.current) setPart(null);
    }
  };
  const close = () => {
    if (going.current) void api(`/modules/_address/${going.current}`, { method: "DELETE" }).catch(() => undefined);
    onClose();
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!part) setFile(e.dataTransfer.files[0] ?? null);
  };
  const ways: [InstallWay, string][] = [...(of?.source ? ([["kept", "보관한 주소에서"]] as [InstallWay, string][]) : []), ["file", "파일로"], ["address", "주소로"]];
  const ready = way === "kept" || (way === "file" ? file !== null : url.trim().startsWith("https://"));
  return (
    <Modal title={of ? `${of.title} 업데이트` : title} onClose={close}>
      <form
        className="module-install"
        onSubmit={(e) => {
          e.preventDefault();
          void go();
        }}
      >
        <p className="muted small">
          {of
            ? `지금 ${of.version}입니다. 새 버전으로 바꿔도 실행 기록과 라벨은 그대로입니다.`
            : "글로 찾는 모델 같은 라벨링 프로그램을 받은 파일이나 주소로 설치합니다. 설치 파일의 이름은 .moamod로 끝납니다."}{" "}
          프로그램은 오토라벨용 서버에서 돕니다. 믿을 수 있는 곳에서 만든 것만 설치하세요.
        </p>
        <div className="segmented" role="radiogroup" aria-label="설치 방법">
          {ways.map(([id, label]) => (
            <button key={id} type="button" className={way === id ? "active" : ""} aria-pressed={way === id} disabled={part !== null} onClick={() => (setWay(id), setError(""), setAsked(""))}>
              {label}
            </button>
          ))}
        </div>

        {way === "file" && (
          <button
            type="button"
            className={`module-drop ${over ? "over" : ""}`}
            disabled={part !== null}
            onClick={() => picker.current?.click()}
            onDragOver={(e) => (e.preventDefault(), setOver(true))}
            onDragLeave={() => setOver(false)}
            onDrop={drop}
          >
            <Icon name="upload" />
            {file ? (
              <span>
                <strong>{file.name}</strong> <span className="muted small">{fileSize(file.size)}</span>
              </span>
            ) : (
              <span>여기에 파일을 끌어다 놓거나 눌러서 고르세요</span>
            )}
          </button>
        )}
        <input
          ref={picker}
          type="file"
          accept=".moamod"
          hidden
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? file);
            e.target.value = "";
          }}
        />

        {way === "kept" && of?.source && (
          <p className="small">
            <code className="module-address">{of.source.address}</code>
            <span className="muted">{of.source.key ? " · 보관한 접근 키를 함께 씁니다" : ""}</span>
          </p>
        )}

        {way === "address" && (
          <>
            <label>
              파일의 주소
              <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://…" spellCheck={false} autoComplete="off" disabled={part !== null} />
              <span className="muted small">
                {url.trim() && !url.trim().startsWith("https://")
                  ? "https://로 시작하는 주소만 쓸 수 있습니다."
                  : "파일을 바로 받는 주소입니다. GitHub의 비공개 릴리스는 파일의 API 주소를 적습니다."}
              </span>
            </label>
            <label>
              접근 키 (필요할 때만)
              <input type="password" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="new-password" spellCheck={false} disabled={part !== null} />
              <span className="muted small">누구나 받을 수 있는 곳이 아닐 때 적습니다. 이 주소의 서버에만 보냅니다.</span>
            </label>
            <label className="check">
              <input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} disabled={part !== null} />
              다음 업데이트에 쓰게 주소{key.trim() ? "와 접근 키" : ""}를 Hub에 보관하기
            </label>
            {keep && key.trim() && <p className="muted small">보관한 접근 키는 Hub PC에만 있고, 화면에 다시 나오지 않습니다.</p>}
          </>
        )}

        {part && (
          <div className="module-sending" role="status">
            <span className="small muted">{part.text}</span>
            <progress value={part.value ?? undefined} max={1} />
          </div>
        )}
        {error && !asked && <div className="error">{error}</div>}
        {asked && (
          <div className="notice module-inner">
            <span>
              <strong>{asked}</strong>은(는) 이 PC나 내부망의 주소입니다. 사내 파일 서버처럼 뜻한 곳이면 이어서 받습니다.
            </span>
            <button
              type="button"
              className="small"
              onClick={() => {
                const meant = [...inner, asked];
                setInner(meant);
                void go(meant);
              }}
            >
              맞습니다, 받기
            </button>
          </div>
        )}
        <div className="modal-actions">
          <button type="button" onClick={close}>
            취소
          </button>
          <button className="primary" disabled={part !== null || !ready || asked !== ""}>
            {of ? "업데이트" : "설치"}
          </button>
        </div>
      </form>
    </Modal>
  );
}
