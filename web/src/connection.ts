/**
 * Whether the Hub answers. One slow or lost request says nothing: the Hub is asked again by itself, and only when it
 * stays silent for a while (longer than its own restart takes) is it "away". No React here, so it can be tried alone;
 * ``ui.tsx`` has the hooks.
 */

export type Link = "ok" | "away";

export interface Outside {
  /** Ask the Hub anything small: whether it answered. */
  probe: () => Promise<boolean>;
  now: () => number;
  wait: (run: () => void, ms: number) => unknown;
}

export const AWAY_AFTER_MS = 8000; // an update restarts the Hub in a few seconds: no word about that
const AWAY_AFTER_ASKS = 3; // and a PC just woken up gets a few tries, however long it slept
const ASK_EVERY_MS = 1500;
const ASK_AWAY_EVERY_MS = 3000;

export function createConnection(outside: Outside) {
  let link: Link = "ok";
  let answeredAt = outside.now(); // when the Hub last said anything
  let silentSince: number | null = null; // no answer from here on
  let asks = 0;
  let asking = false;
  let turn = 0; // only the newest timer asks
  let waiting: (() => void)[] = [];
  const watching = new Set<() => void>();
  const onBack = new Set<() => void>();
  const onAway = new Set<() => void>();
  const tell = (whom: Set<() => void>) => [...whom].forEach((f) => f());

  /** The Hub answered something. */
  const answered = () => {
    answeredAt = outside.now();
    if (silentSince === null) return;
    const was = link;
    silentSince = null;
    asks = 0;
    turn += 1;
    link = "ok";
    const go = waiting;
    waiting = [];
    go.forEach((f) => f());
    if (was === "away") {
      tell(watching);
      tell(onBack);
    }
  };

  const ask = async () => {
    if (silentSince === null || asking) return;
    asking = true;
    const good = await outside.probe().catch(() => false);
    asking = false;
    if (good) return answered();
    if (silentSince === null) return; // something else was answered meanwhile
    asks += 1;
    if (link === "ok" && asks >= AWAY_AFTER_ASKS && outside.now() - silentSince >= AWAY_AFTER_MS) {
      link = "away";
      tell(watching);
      tell(onAway);
    }
    const mine = ++turn;
    outside.wait(() => mine === turn && void ask(), link === "away" ? ASK_AWAY_EVERY_MS : ASK_EVERY_MS);
  };

  /** A request got no answer at all: ask whether the Hub is there. */
  const silent = () => {
    if (silentSince !== null) return;
    silentSince = outside.now();
    asks = 0;
    void ask();
  };

  return {
    answered,
    silent,
    /** Whether an answer is being waited for. */
    quiet: () => silentSince !== null,
    /** Ask now instead of at the next turn. */
    askNow: () => void ask(),
    /** When the Hub answers again (at once while nothing is wrong). */
    ready: () => (silentSince === null ? Promise.resolve() : new Promise<void>((go) => waiting.push(go))),
    get: (): Link => link,
    answeredAt: () => answeredAt,
    watch: (f: () => void) => {
      watching.add(f);
      return () => void watching.delete(f);
    },
    /** The Hub is back after it was away. */
    back: (f: () => void) => {
      onBack.add(f);
      return () => void onBack.delete(f);
    },
    away: (f: () => void) => {
      onAway.add(f);
      return () => void onAway.delete(f);
    },
  };
}
