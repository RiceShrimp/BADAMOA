import { useEffect, useRef, useState } from "react";
import "./mixes.css";

export interface NameOption {
  name: string; // "" the images nothing is known of
  images?: number;
  site?: string;
}

/** What none known is called to the Hub (an empty value asks for nothing). */
export const NONE = "-";
const SHOWN = 200; // rows drawn at once: a list of hundreds is narrowed by looking for a name
const ROOM = 48_000; // characters of the list's address the picked names may take (the Hub reads 64 KB of one)

/** As many of the names as go in an address: some thousand short ones, some hundred long Korean ones. */
function fitting(names: string[]): string[] {
  let room = ROOM;
  const end = names.findIndex((name) => (room -= encodeURIComponent(name).length + 14) < 0);
  return end < 0 ? names : names.slice(0, end);
}

/** "cam-1", "cam-1 외 3" or the word for all of them. */
export function namesLabel(all: string, picked: string[]): string {
  const first = picked[0] === NONE ? "모름" : picked[0];
  return picked.length === 0 ? all : picked.length === 1 ? first : `${first} 외 ${picked.length - 1}`;
}

/**
 * A filter of names, several at once: cameras, videos, sites, where labels came from. ``load`` gets the names with how
 * many images each has when it opens (hundreds of cameras are asked for only then).
 */
export function NameFilter({
  label,
  all,
  picked,
  onChange,
  options,
  load,
}: {
  label: string; // 카메라
  all: string; // 모든 카메라
  picked: string[];
  onChange: (names: string[]) => void;
  options?: NameOption[];
  load?: () => Promise<NameOption[]>;
}) {
  const [open, setOpen] = useState(false);
  const [find, setFind] = useState("");
  const [loaded, setLoaded] = useState<NameOption[] | null>(null);
  const [error, setError] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const asking = useRef(load);
  asking.current = load;
  useEffect(() => {
    if (!open) return setFind("");
    let live = true;
    asking
      .current?.()
      .then((got) => live && (setLoaded(got), setError("")))
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    const away = (e: MouseEvent) => box.current && !box.current.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation(); // only this list, not the window it is in
      setOpen(false);
    };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => {
      live = false;
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  const list = (load ? loaded : options) ?? [];
  const valueOf = (o: NameOption) => o.name || NONE;
  const needle = find.trim().toLowerCase();
  const matching = needle ? list.filter((o) => o.name.toLowerCase().includes(needle) || (o.site ?? "").toLowerCase().includes(needle)) : list;
  const chosen = new Set(picked);
  const [full, setFull] = useState(false);
  const pick = (names: string[]) => {
    const fit = fitting(names);
    setFull(fit.length < names.length);
    onChange(fit);
  };
  const toggle = (value: string) => pick(chosen.has(value) ? picked.filter((p) => p !== value) : [...picked, value]);
  const counted = list.some((o) => o.images != null);
  const images = list.reduce((n, o) => n + (chosen.has(valueOf(o)) ? (o.images ?? 0) : 0), 0);
  const words = namesLabel(all, picked);
  return (
    <div className="class-filter name-filter" ref={box}>
      <button
        type="button"
        className="class-filter-button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label={`${label}: ${words}`}
        title={picked.length > 1 ? picked.slice(0, 20).join(", ") : undefined}
      >
        <span>{words}</span>
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
          <path d="M6 9l6 6 6-6" />
        </svg>
      </button>
      {open && (
        <div className="class-filter-panel" role="listbox" aria-multiselectable="true" aria-label={label}>
          {list.length > 12 && <input value={find} onChange={(e) => setFind(e.target.value)} placeholder={`${label} 찾기…`} aria-label={`${label} 찾기`} autoFocus />}
          {needle && matching.length > 0 && (
            <button type="button" className="link small" onClick={() => pick([...new Set([...picked, ...matching.map(valueOf)])])}>
              찾은 {matching.length.toLocaleString()}개 모두 고르기
            </button>
          )}
          <div className="class-filter-list">
            {!needle && (
              <label className="check all">
                <input type="checkbox" checked={picked.length === 0} onChange={() => onChange([])} />
                {all}
              </label>
            )}
            {matching.slice(0, SHOWN).map((o) => (
              <label key={valueOf(o)} className="check">
                <input type="checkbox" checked={chosen.has(valueOf(o))} onChange={() => toggle(valueOf(o))} />
                <span className="name" title={o.name}>
                  {o.name || "모름"}
                </span>
                {o.images != null && <span className="muted small num">{o.images.toLocaleString()}</span>}
              </label>
            ))}
            {matching.length > SHOWN && <span className="muted small">{(matching.length - SHOWN).toLocaleString()}개가 더 있습니다. 이름으로 찾으세요.</span>}
            {error && <span className="bad-text small">{error}</span>}
            {!error && matching.length === 0 && <span className="muted small">{load && !loaded ? "불러오는 중…" : `맞는 ${label}가 없습니다.`}</span>}
          </div>
          {picked.length > 0 && (
            <div className="muted small">
              {picked.length.toLocaleString()}개 고름{counted ? ` · 이미지 ${images.toLocaleString()}장` : ""}
              {full && " · 한 번에 고를 수 있는 만큼만 골랐습니다"}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
