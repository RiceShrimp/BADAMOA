import { useEffect, useMemo, useRef, useState } from "react";
import { rememberProject } from "./DataBoard";
import { type Missing, MissingClasses, missingOf } from "./EngineApply";
import type { ModuleInfo } from "./Modules";
import { api } from "./api";
import { type Applied, type EngineRunInfo, callModule, message } from "./engine";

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
export function ModuleFrame({ module, user, onApplied }: { module: ModuleInfo; user: string; onApplied: (done: Applied) => void }) {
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
        if (call === "runs.get") setMissing(missingOf(result as EngineRunInfo));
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
            const run = await callModule<EngineRunInfo>(module.name, "runs.get", { id: missing.run });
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
