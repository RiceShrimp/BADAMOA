/**
 * Leaving a screen with something unsaved, whichever way: Back, Forward, a link, another project, an address typed in,
 * a reload. And a full-screen view over a list (the image viewer) that Back closes by itself, the list staying.
 * No React here, so it can be tried alone; ``ui.tsx`` has the hooks.
 *
 * Every entry of the browser's history carries its place in the line (``moa``), so a move can be undone the way it
 * came. An address is told to the screens (``hashchange``) only once it is settled that one goes there.
 */

export interface Guard {
  /** Whether something would be lost now. */
  dirty: () => boolean;
  /** The question, asked with yes and no. */
  ask: () => string;
  /** It was agreed to leave: what was unsaved is given up. */
  left?: () => void;
}

interface Entry {
  moa?: number;
  layer?: number;
}

export interface Page {
  history: Pick<History, "state" | "pushState" | "replaceState" | "go">;
  location: { hash: string; href: string; replace: (to: string) => void };
  confirm: (text: string) => boolean;
  addEventListener: (type: string, listener: (e: never) => void, capture?: boolean) => void;
  setTimeout: (run: () => void, ms: number) => unknown;
  /** How far the line goes, kept for this tab over a reload. */
  sessionStorage?: Pick<Storage, "getItem" | "setItem">;
}

const TOP_KEY = "badamoa.history";
const JUST_SAVED_MS = 1500;

export function createLeaving(page: Page, now: () => number = Date.now) {
  const { history, location } = page;
  const guards = new Set<Guard>();
  const layers = new Map<number, () => void>(); // open full-screen views: how each closes
  let at = 0; // this entry's place in the line
  let top = 0; // the last entry's
  let address = location.hash; // where the screens are
  let told = location.hash; // the address they were told last
  let undoing = false; // on the way back from a move that was refused
  let granted: string | null = null; // an address already agreed to
  let replacing = false;
  let lastLayer = 0;
  let savedAt = -Infinity;

  const entry = (): Entry => (history.state as Entry | null) ?? {};
  const tag = (value: Entry, href?: string) => history.replaceState({ ...entry(), layer: undefined, ...value }, "", href);
  const reach = (value: number) => {
    top = value;
    try {
      page.sessionStorage?.setItem(TOP_KEY, String(value));
    } catch {
      /* only this load knows how far it goes */
    }
  };

  const dirty = () => [...guards].filter((g) => g.dirty());
  /** Ask about what is unsaved, if anything is. Yes gives it up. */
  const mayLeave = (): boolean => {
    const unsaved = dirty();
    if (unsaved.length > 0 && !page.confirm(unsaved[unsaved.length - 1].ask())) return false;
    [...guards].forEach((g) => g.left?.());
    return true;
  };
  const closeLayers = () => {
    const open = [...layers.values()];
    layers.clear();
    open.forEach((close) => close());
  };
  /** An entry of a view that is no longer open (come upon by Back or Forward) is stepped over. */
  const stepOver = (from: number) => {
    const { layer } = entry();
    if (layer === undefined || layers.has(layer)) return;
    if (at > from && at < top) history.go(1);
    else if (at > 0) history.go(-1);
    else tag({ moa: at });
  };

  /** The browser moved: settle whether the screens follow. */
  const settle = () => {
    const known = entry().moa;
    if (undoing) {
      if (known === at) undoing = false;
      return;
    }
    const pushed = known === undefined;
    const from = at;
    const to = known ?? (replacing ? at : at + 1);
    const replaced = pushed && replacing;
    replacing = false;
    if (location.hash === address) {
      if (pushed) tag({ moa: to });
      if (to === at && !pushed) return;
      if (to < at && layers.size > 0) {
        // Back, out of the view: the list behind it is where it was
        if (!mayLeave()) {
          undoing = true;
          history.go(at - to);
          return;
        }
        at = to;
        closeLayers();
      }
      at = to;
      if (pushed && !replaced) reach(to);
      stepOver(from);
      return;
    }
    // app code goes on by itself right after what was typed was saved; anything else is asked about
    const agreed = granted === location.hash || (pushed && now() - savedAt < JUST_SAVED_MS);
    granted = null;
    if (!agreed && !mayLeave()) {
      if (replaced) {
        history.replaceState({ moa: at }, "", address || "#/home");
        return;
      }
      if (pushed) tag({ moa: to }); // left ahead in the line, where Forward finds it
      if (pushed) reach(to);
      undoing = true;
      history.go(at - to);
      return;
    }
    address = location.hash;
    at = to;
    if (pushed) tag({ moa: to });
    if (pushed && !replaced) reach(to);
    closeLayers();
    stepOver(from);
  };

  const start = () => {
    const { moa, layer } = entry();
    at = moa ?? 0;
    let kept = 0;
    try {
      kept = Number(page.sessionStorage?.getItem(TOP_KEY)) || 0;
    } catch {
      /* unknown */
    }
    reach(moa === undefined ? 0 : Math.max(at, kept));
    if (moa === undefined) tag({ moa: 0 });
    page.addEventListener("popstate", settle);
    page.addEventListener(
      "hashchange",
      (e: HashChangeEvent) => {
        settle(); // where the browser tells of it only here
        if (undoing || location.hash !== address || address === told) return e.stopImmediatePropagation();
        told = address;
      },
      true,
    );
    page.addEventListener("beforeunload", (e: BeforeUnloadEvent) => {
      if (dirty().length > 0) e.preventDefault();
    });
    // A link is asked about before anything happens, so that "no" leaves every trace of it out.
    page.addEventListener(
      "click",
      (e: MouseEvent) => {
        const to = linkTo(e, location.href);
        if (to === null || to === address) return;
        if (!mayLeave()) {
          e.preventDefault();
          e.stopImmediatePropagation();
          return;
        }
        grant(to);
      },
      true,
    );
    page.addEventListener("click", (e: MouseEvent) => {
      // from inside a view: the new screen takes the view's place in the line, so Back leads to the list
      if (granted === null || e.defaultPrevented || entry().layer === undefined) return;
      e.preventDefault();
      replace(granted);
    });
    if (layer !== undefined) stepOver(at); // reloaded with a view open: it is not any more
  };

  const grant = (to: string) => {
    granted = to;
    page.setTimeout(() => {
      if (granted === to) granted = null;
    }, 500);
  };
  const replace = (to: string) => {
    if (to === location.hash) return;
    replacing = true;
    location.replace(to);
  };

  return {
    start,
    settle,
    mayLeave,
    grant,
    replace,
    unsaved: () => dirty().length > 0,
    guard(g: Guard): () => void {
      guards.add(g);
      return () => void guards.delete(g);
    },
    /** A full-screen view opened over this screen: Back closes it. The answer says that it closed another way. */
    layer(close: () => void): () => void {
      const id = ++lastLayer + now(); // not one of an earlier load
      if (entry().layer !== undefined && layers.size === 0) tag({ moa: at, layer: id }); // the place of one just closed
      else {
        at += 1;
        reach(at);
        history.pushState({ moa: at, layer: id }, "", location.href);
      }
      layers.set(id, close);
      return () => {
        if (!layers.delete(id) || granted !== null) return;
        page.setTimeout(() => entry().layer === id && !undoing && history.go(-1), 0);
      };
    },
    /** Change the address of this very screen, without going anywhere: no screen is told. */
    setAddress(to: string) {
      history.replaceState(history.state, "", to);
      address = told = location.hash;
    },
    /** Something typed was saved: where the screen goes next needs no question. */
    saved: () => {
      savedAt = now();
    },
  };
}

/** The address on this page a plain click on a link leads to (null: not one, or it opens elsewhere). */
export function linkTo(e: MouseEvent, here: string): string | null {
  if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return null;
  const link = (e.target as Element | null)?.closest?.("a[href]") as HTMLAnchorElement | null;
  if (!link || (link.target && link.target !== "_self") || link.hasAttribute("download")) return null;
  const [there, hash] = link.href.split("#");
  return hash !== undefined && there === here.split("#")[0] ? `#${hash}` : null;
}

export const leaving = createLeaving(typeof window === "undefined" ? NOWHERE() : (window as unknown as Page));

/** Outside of a browser (tests of what imports this). */
function NOWHERE(): Page {
  const nothing = () => undefined;
  return {
    history: { state: null, pushState: nothing, replaceState: nothing, go: nothing },
    location: { hash: "", href: "", replace: nothing },
    confirm: () => true,
    addEventListener: nothing,
    setTimeout: nothing,
  };
}

