import { type KeyboardEvent as ReactKey, type ReactNode, type RefObject, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { api, hub } from "./api";
import { composing } from "./keys";
import { leaving } from "./leave";

/**
 * The Hub's address for commands that run on another machine (an agent, a template push, Prometheus).
 * Not the browser's own: opened as localhost, that would point the other machine at itself.
 * The browser's address stands in until the Hub answers.
 */
export function useHubUrl(): string {
  const [url, setUrl] = useState(window.location.origin);
  useEffect(() => {
    let alive = true;
    api<{ url: string }>("/hub-url")
      .then((r) => alive && setUrl(r.url))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  return url;
}

/** Re-run `load` every `ms` while mounted; returns the latest value, error, and a manual refresh. */
export function usePolling<T>(load: () => Promise<T>, ms: number, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;

  const refresh = async () => {
    try {
      setData(await loadRef.current());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    let alive = true;
    let asked = 0; // when the answer still to come was asked for: one at a time, unless it takes too long
    const tick = () => {
      if (!alive || (asked && (hub.quiet() || Date.now() - asked < 30000))) return;
      const mine = (asked = Date.now());
      void refresh().finally(() => asked === mine && (asked = 0));
    };
    tick();
    const id = ms > 0 ? setInterval(tick, ms) : undefined; // 0: load once, no refreshing
    const off = ms > 0 ? hub.back(tick) : undefined; // the Hub was away: read again at once
    return () => {
      alive = false;
      clearInterval(id);
      off?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, ...deps]);

  return { data, error, refresh };
}

/** Whether the Hub is out of reach: what the screens show is from before. */
export function useAway(): boolean {
  return useSyncExternalStore(hub.watch, hub.get) === "away";
}

const clock = (ms: number) => {
  const at = new Date(ms);
  return [at.getHours(), at.getMinutes(), at.getSeconds()].map((n) => String(n).padStart(2, "0")).join(":");
};

/** Over every screen while the Hub does not answer. It goes by itself. */
export function AwayBar() {
  const away = useAway();
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const now = () => void (hub.quiet() && hub.askNow()); // the network is back, or someone looks at the tab again
    window.addEventListener("online", now);
    document.addEventListener("visibilitychange", now);
    return () => {
      window.removeEventListener("online", now);
      document.removeEventListener("visibilitychange", now);
    };
  }, []);
  useEffect(() => {
    if (!away || !bar.current) return;
    const root = document.documentElement;
    const el = bar.current;
    const fit = () => root.style.setProperty("--away-h", `${el.offsetHeight}px`); // the screens move down by it
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    fit();
    root.classList.add("hub-away");
    return () => {
      observer.disconnect();
      root.classList.remove("hub-away");
      root.style.removeProperty("--away-h");
    };
  }, [away]);
  if (!away) return null;
  return (
    <div className="away-bar" role="alert" ref={bar}>
      <Icon name="alert" size={16} />
      <span>
        <strong>Hub에 연결할 수 없습니다.</strong> 다시 연결하는 중입니다. 저장하지 않은 것은 이 창에 그대로 있습니다.{" "}
        <span className="away-when">화면은 {clock(hub.answeredAt())}의 상태입니다.</span>
      </span>
      <button className="small" onClick={hub.askNow}>
        지금 다시 연결
      </button>
    </div>
  );
}

const THEME_KEY = "badamoa.theme";
type Theme = "light" | "dark";

/** Follows the OS theme until the user picks one; the choice is remembered per browser. */
export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* storage unavailable: the choice lasts until reload */
    }
  };
  return [theme, toggle];
}

const ICONS: Record<string, ReactNode> = {
  book: <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5zM4 20.5A2.5 2.5 0 0 0 6.5 23H20M8 7.5h8" />,
  download: <path d="M12 4v11M7 10l5 5 5-5M5 20h14" />,
  upload: <path d="M12 16V5M7 10l5-5 5 5M5 20h14" />,
  eye: (
    <>
      <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z" />
      <circle cx="12" cy="12" r="3" />
    </>
  ),
  "eye-off": (
    <>
      <path d="M3 3l18 18" />
      <path d="M10.6 5.1A10.6 10.6 0 0 1 12 5c6.5 0 10 7 10 7a17.6 17.6 0 0 1-3.2 4.2M6.6 6.6C3.7 8.5 2 12 2 12s3.5 7 10 7c1.9 0 3.6-.6 5-1.5" />
      <path d="M9.9 9.9a3 3 0 0 0 4.2 4.2" />
    </>
  ),
  folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />,
  trash: <path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6" />,
  filter: <path d="M4 5h16l-6 7.5V18l-4 2v-7.5z" />,
  columns: <path d="M4 5h16v14H4zM12 5v14" />,
  tiles: <path d="M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z" />,
  rows: <path d="M4 5h16v5H4zM4 14h16v5H4z" />,
  edit: <path d="M4 20h4L19 9l-4-4L4 16zM14 6l4 4" />,
  star: <path d="M12 3.6l2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8L3.6 9.7l5.8-.8z" />,
  disk: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M3 14h18" />
      <circle cx="17" cy="17" r="1" />
    </>
  ),
  home: <path d="M4 11l8-7 8 7v8a1 1 0 0 1-1 1h-4v-6H9v6H5a1 1 0 0 1-1-1z" />,
  images: (
    <>
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <circle cx="8.5" cy="10" r="1.5" />
      <path d="M21 16l-5-5-8 8" />
    </>
  ),
  database: (
    <>
      <ellipse cx="12" cy="6" rx="8" ry="3" />
      <path d="M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6" />
    </>
  ),
  wand: <path d="M5 19L16 8M14 3v3M12.5 4.5h3M19 10v3M17.5 11.5h3M6 5v2M5 6h2" />,
  review: (
    <>
      <rect x="4" y="4" width="16" height="16" rx="3" />
      <path d="M8.5 12.5l2.5 2.5 4.5-5" />
    </>
  ),
  chart: <path d="M4 20V5M4 20h16M8 16l4-5 3 3 4-6" />,
  box: <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" />,
  rocket: <path d="M12 15l-3-3c1-5 4-8 9-9-1 5-4 8-9 9zM9 12l-4 1 2-4M12 15l-1 4 4-2" />,
  flow: (
    <>
      <circle cx="6" cy="6" r="2" />
      <circle cx="18" cy="12" r="2" />
      <circle cx="6" cy="18" r="2" />
      <path d="M8 6h4a4 4 0 0 1 4 4M8 18h4a4 4 0 0 0 4-4" />
    </>
  ),
  server: (
    <>
      <rect x="3" y="4" width="18" height="7" rx="2" />
      <rect x="3" y="13" width="18" height="7" rx="2" />
      <path d="M7 7.5h.01M7 16.5h.01" />
    </>
  ),
  activity: <path d="M22 12h-4l-3 9L9 3l-3 9H2" />,
  bot: (
    <>
      <rect x="4" y="8" width="16" height="12" rx="3" />
      <path d="M12 8V4M9 14h.01M15 14h.01M2 14h2M20 14h2" />
    </>
  ),
  chip: (
    <>
      <rect x="5" y="5" width="14" height="14" rx="2" />
      <rect x="9.5" y="9.5" width="5" height="5" rx="1" />
      <path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  check: <path d="M5 12.5l4.5 4.5L19 7.5" />,
  tag: (
    <>
      <path d="M3 12.2V4a1 1 0 0 1 1-1h8.2l8.4 8.4a1.5 1.5 0 0 1 0 2.1l-7.1 7.1a1.5 1.5 0 0 1-2.1 0z" />
      <circle cx="7.6" cy="7.6" r="1.4" />
    </>
  ),
  settings: (
    <>
      <path d="M4 7h10M18 7h2M4 17h4M12 17h8" />
      <circle cx="16" cy="7" r="2" />
      <circle cx="10" cy="17" r="2" />
    </>
  ),
  alert: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 8v4.5M12 16h.01" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  x: <path d="M6 6l12 12M18 6L6 18" />,
  minus: <path d="M6 12h12" />,
  play: <path d="M8 5.5v13l10.5-6.5z" />,
  arrow: <path d="M5 12h14M13 6l6 6-6 6" />,
  sun: (
    <>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </>
  ),
  drop: <path d="M12 3.2s6.5 6.6 6.5 11.1a6.5 6.5 0 0 1-13 0C5.5 9.8 12 3.2 12 3.2zM9 14.8a3 3 0 0 0 2.7 2.9" />,
  moon: <path d="M20.5 13.5A8.5 8.5 0 1 1 10.5 3.5a6.8 6.8 0 0 0 10 10z" />,
  logout: <path d="M9 20H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h3M15 16l4-4-4-4M19 12H9" />,
  refresh: <path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7" />,
  copy: (
    <>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V6a2 2 0 0 1 2-2h9" />
    </>
  ),
};

export function Icon({ name, size = 16 }: { name: string; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {ICONS[name]}
    </svg>
  );
}

export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg className="logo-mark" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="var(--brand)" />
      <path
        d="M6 13c2.5-3 4.2-3 6.7 0s4.1 3 6.6 0 4.2-3 6.7 0M6 20c2.5-3 4.2-3 6.7 0s4.1 3 6.6 0 4.2-3 6.7 0"
        fill="none"
        stroke="#fff"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

const LIVE = ["running", "online", "queued"]; // states that hold only as long as someone keeps looking

export function Badge({ kind, children }: { kind: string; children: ReactNode }) {
  const stale = useAway() && LIVE.includes(kind);
  return (
    <span className={`badge badge-${stale ? "stale" : kind}`} title={stale ? "Hub와 연결이 끊기기 전의 상태입니다" : undefined}>
      <i />
      {children}
      {stale && " · 끊기기 전"}
    </span>
  );
}

export function Stat({ icon, label, value, sub }: { icon: string; label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="stat">
      <div className="eyebrow">
        <Icon name={icon} size={14} />
        {label}
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-sub">{sub ?? " "}</div>
    </div>
  );
}

const escapes: RefObject<() => void>[] = [];
function onEscape(e: KeyboardEvent) {
  if (e.key !== "Escape" || composing(e) || e.defaultPrevented || escapes.length === 0) return;
  e.preventDefault();
  escapes[escapes.length - 1].current();
}

/** Esc closes one thing at a time: the one opened last. */
export function useEscape(close: () => void, open = true) {
  const latest = useRef(close);
  latest.current = close;
  useEffect(() => {
    if (!open) return;
    if (escapes.length === 0) window.addEventListener("keydown", onEscape);
    escapes.push(latest);
    return () => {
      escapes.splice(escapes.indexOf(latest), 1);
      if (escapes.length === 0) window.removeEventListener("keydown", onEscape);
    };
  }, [open]);
}

const DISCARD = "적은 내용이 있습니다. 버리고 닫을까요?";
const DISCARD_LEAVE = "저장하지 않은 내용이 있습니다. 버리고 나갈까요?";

/** While ``dirty`` says so, every way out of this screen asks first. ``left``: it was agreed to give it up. */
export function useUnsaved(dirty: () => boolean, ask = DISCARD_LEAVE, left?: () => void) {
  const latest = useRef({ dirty, ask, left });
  latest.current = { dirty, ask, left };
  useEffect(
    () => leaving.guard({ dirty: () => latest.current.dirty(), ask: () => latest.current.ask, left: () => latest.current.left?.() }),
    [],
  );
}

const CHOICES = "[aria-pressed],[role=option],[role=radio],[role=checkbox],[role=switch],[data-edits]";

/**
 * Whether anything was typed or chosen in a form: put ``form`` on the element around it. Fields tell by themselves;
 * a button that changes the form is known by its role or by ``data-edits``. What only finds or shows things has
 * ``data-free``.
 */
export function useTyped() {
  const typed = useRef(false);
  const note = (e: { target: EventTarget }) => {
    const at = e.target as Element;
    if (!at.closest("[data-free]") && at.getAttribute("type") !== "search") typed.current = true;
  };
  return {
    typed: () => typed.current,
    reset: () => void (typed.current = false),
    form: {
      onChangeCapture: note,
      onClickCapture: (e: { target: EventTarget }) => (e.target as Element).closest(CHOICES) && note(e),
    },
  };
}

const REACHED = [
  "a[href]", "button", "input:not([type=hidden],[hidden])", "select", "textarea", "summary", "iframe", "[tabindex]", "[contenteditable=true]",
]
  .map((s) => `${s}:not(:disabled,[tabindex="-1"])`)
  .join(); // prettier-ignore

/** What Tab stops at inside an element, in order. One choice of a group of radio buttons: the one picked, else the first. */
function reached(box: HTMLElement): HTMLElement[] {
  const all = [...box.querySelectorAll<HTMLElement>(REACHED)].filter((el) => el.getClientRects().length > 0 && !el.closest("[inert]"));
  return all.filter((el) => {
    if (!(el instanceof HTMLInputElement) || el.type !== "radio" || !el.name) return true;
    const group = all.filter((o): o is HTMLInputElement => o instanceof HTMLInputElement && o.type === "radio" && o.name === el.name && o.form === el.form);
    return el === (group.find((o) => o.checked) ?? group[0]);
  });
}

const dialogs: RefObject<HTMLDivElement | null>[] = [];

/**
 * The keyboard belongs to the dialog opened last: focus goes into it (its first field; ``field`` false: the dialog itself),
 * Tab goes round in it, and closing it puts the focus back on what opened it. Needs ``tabIndex={-1}`` on its element.
 */
export function useDialogFocus(box: RefObject<HTMLDivElement | null>, field = true) {
  const entered = useRef<Element | null>(null); // where the focus was put here
  const acted = useRef(false); // someone typed or clicked since it opened: the focus is theirs
  const enter = () => {
    const el = box.current;
    if (!el || dialogs[dialogs.length - 1] !== box) return;
    const at = document.activeElement;
    if (acted.current && at !== el && el.contains(at)) return;
    const first = field ? reached(el).find((f) => f.matches("input,select,textarea") && !f.closest("[data-free]")) : undefined;
    const auto = !acted.current && at !== el && el.contains(at) && at !== entered.current; // an autoFocus of the form's own
    if (auto) return;
    entered.current = first ?? el;
    if (first) first.focus();
    else if (at !== el) el.focus({ preventScroll: true });
  };
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialogs.push(box);
    const el = box.current;
    // an autoFocus inside has the focus already, and then ``opener`` is that field: what had it before is told by the event
    const from = opener && el?.contains(opener) ? lastOutside : opener;
    enter();
    const act = () => void (acted.current = true);
    el?.addEventListener("pointerdown", act);
    const keys = (e: KeyboardEvent) => {
      act();
      if (e.key !== "Tab" || !box.current || dialogs[dialogs.length - 1] !== box) return;
      const stops = reached(box.current);
      const at = stops.indexOf(document.activeElement as HTMLElement);
      const inside = box.current.contains(document.activeElement);
      if (stops.length === 0) return e.preventDefault();
      if (inside && at < 0 && document.activeElement !== box.current) return; // between two stops: the browser finds the next
      const next = !inside || at < 0 ? (e.shiftKey ? stops.length - 1 : 0) : e.shiftKey ? (at === 0 ? stops.length - 1 : -1) : at === stops.length - 1 ? 0 : -1;
      if (next < 0) return;
      e.preventDefault();
      stops[next].focus();
    };
    document.addEventListener("keydown", keys);
    return () => {
      document.removeEventListener("keydown", keys);
      el?.removeEventListener("pointerdown", act);
      dialogs.splice(dialogs.indexOf(box), 1);
      const at = document.activeElement;
      if (from?.isConnected && (!at || at === document.body || el?.contains(at))) from.focus({ preventScroll: true });
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // what had the focus may be gone with a step of the dialog, or its fields came later than the dialog
  useEffect(() => {
    const at = document.activeElement;
    const el = box.current;
    if (!acted.current) enter(); // fields that came after it opened: the first of them all
    else if ((!at || at === document.body) && el && dialogs[dialogs.length - 1] === box) el.focus({ preventScroll: true });
  });
}
let lastOutside: HTMLElement | null = null;
if (typeof document !== "undefined")
  document.addEventListener("focusin", (e) => {
    if (e.target instanceof HTMLElement && !e.target.closest('[role="dialog"]')) lastOutside = e.target;
  });

/** A row of a table that opens something: with the mouse, and with Enter once Tab is on it. */
export const openRow = (open: () => void) => ({ className: "clickable", ...pressed(open) });

/** The same for anything else that is no button and does something when clicked (a column's heading that sorts). */
export function pressed(open: () => void) {
  return {
    tabIndex: 0,
    onClick: open,
    onKeyDown: (e: ReactKey) => {
      if (e.key !== "Enter" || e.target !== e.currentTarget) return; // not from a button or link in it
      e.preventDefault();
      open();
    },
  };
}

const FIELDS = ["input:not([type=hidden],[hidden])", "select", "textarea"].map((f) => `${f}:not(:disabled)`).join();

/**
 * A dialog. With something typed in it, Esc, the ×, a click outside and leaving the page ask first; untouched it
 * closes at once. One without fields any more (it shows how the work goes) has nothing to lose. ``plain``: only shows
 * or picks things, never asks. ``stay``: at work, it cannot be closed now.
 */
export function Modal({
  title,
  onClose,
  plain = false,
  stay = false,
  children,
}: {
  title: string;
  onClose: () => void;
  plain?: boolean;
  stay?: boolean;
  children: ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const { typed, form } = useTyped();
  const unsaved = () => !plain && typed() && Boolean(box.current?.querySelector(FIELDS));
  const close = () => {
    if (!stay && (!unsaved() || window.confirm(DISCARD))) onClose();
  };
  useEscape(close);
  useDialogFocus(box);
  useUnsaved(unsaved, DISCARD_LEAVE, onClose);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title} ref={box} tabIndex={-1} {...form}>
        <header>
          <h2>{title}</h2>
          <button className="icon-btn" onClick={close} aria-label="닫기">
            <Icon name="x" />
          </button>
        </header>
        {children}
      </div>
    </div>
  );
}

/**
 * Put text on the clipboard. The clipboard API only exists on https and localhost, and the Hub is
 * usually opened at its LAN address over plain http, so there a hidden text box and the older copy
 * command do it. ``near`` is where the box goes: inside an open dialog, so focus may move to it.
 */
export async function copyText(text: string, near?: HTMLElement | null): Promise<boolean> {
  if (window.isSecureContext && navigator.clipboard) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* refused: try the old way */
    }
  }
  const box = document.createElement("textarea");
  box.value = text;
  box.setAttribute("readonly", "");
  Object.assign(box.style, { position: "fixed", top: "0", left: "0", width: "1px", height: "1px", opacity: "0" });
  const host = near ?? document.body;
  const before = document.activeElement as HTMLElement | null;
  host.appendChild(box);
  box.focus();
  box.select();
  box.setSelectionRange(0, text.length);
  let done = false;
  try {
    done = document.execCommand("copy");
  } catch {
    done = false;
  }
  box.remove();
  before?.focus?.();
  return done;
}

export function CopyBlock({ label, text }: { label?: string; text: string }) {
  const [state, setState] = useState<"" | "copied" | "select">("");
  const row = useRef<HTMLDivElement>(null);
  const shown = useRef<HTMLPreElement>(null);
  const copy = async () => {
    const done = await copyText(text, row.current);
    if (!done && shown.current) window.getSelection()?.selectAllChildren(shown.current); // copying by hand is one key away
    setState(done ? "copied" : "select");
    setTimeout(() => setState(""), done ? 1500 : 4000);
  };
  return (
    <div className="copy-block">
      {label && <div className="eyebrow">{label}</div>}
      <div className="copy-row" ref={row}>
        <pre ref={shown}>{text}</pre>
        <button onClick={copy} title={state === "select" ? "브라우저가 복사를 막았습니다. 선택된 글자를 Ctrl+C로 복사하세요" : undefined}>
          <Icon name={state === "copied" ? "check" : "copy"} size={14} />
          {state === "copied" ? "복사됨" : state === "select" ? "Ctrl+C로 복사" : "복사"}
        </button>
      </div>
    </div>
  );
}

/** "↻ 새로고침" with the time of the last update; spins while the reload is under way. */
export function RefreshButton({ onRefresh, updated }: { onRefresh: () => Promise<unknown>; updated: number | null }) {
  const [busy, setBusy] = useState(false);
  const click = async () => {
    setBusy(true);
    try {
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };
  const when = updated ? new Date(updated) : null;
  const two = (n: number) => String(n).padStart(2, "0");
  return (
    <span className="refresh-now">
      {when && (
        <span className="muted small">
          {two(when.getHours())}:{two(when.getMinutes())}:{two(when.getSeconds())} 갱신
        </span>
      )}
      <button onClick={() => void click()} disabled={busy} title="지금 다시 불러옵니다">
        <span className={busy ? "spin" : ""}>
          <Icon name="refresh" size={14} />
        </span>
        새로고침
      </button>
    </span>
  );
}

/** When ``data`` last changed (for "updated at"). */
export function useUpdatedAt(data: unknown): number | null {
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    if (data != null) setAt(Date.now());
  }, [data]);
  return at;
}

export function Meter({ value, max }: { value?: number | null; max?: number | null }) {
  if (value == null || !max) return <span className="muted">–</span>;
  const pct = Math.min(100, Math.round((value / max) * 100));
  return (
    <div className="meter">
      <div className="meter-bar">
        <div className={`meter-fill ${pct >= 90 ? "hot" : ""}`} style={{ width: `${pct}%` }} />
      </div>
      <span>{pct}%</span>
    </div>
  );
}

export function gb(mb?: number | null): string {
  return mb ? `${Math.round(mb / 1024)} GB` : "–";
}

export function timeAgo(iso: string | null): string {
  if (!iso) return "–";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return `${Math.floor(s)}초 전`;
  if (s < 3600) return `${Math.floor(s / 60)}분 전`;
  if (s < 86400) return `${Math.floor(s / 3600)}시간 전`;
  return `${Math.floor(s / 86400)}일 전`;
}

export function duration(seconds: number | null): string {
  if (seconds == null) return "–";
  if (seconds < 60) return `${seconds.toFixed(1)}초`;
  return `${Math.floor(seconds / 60)}분 ${Math.round(seconds % 60)}초`;
}

export const STATUS_LABEL: Record<string, string> = {
  online: "온라인",
  offline: "오프라인",
  disabled: "쉬는 중",
  queued: "대기",
  running: "실행 중",
  succeeded: "성공",
  failed: "실패",
  canceled: "취소됨",
};

export const VIA_LABEL: Record<string, string> = { ui: "웹", mcp: "에이전트", api: "API", agent: "서버", pipeline: "파이프라인", setup: "처음 설정" };
