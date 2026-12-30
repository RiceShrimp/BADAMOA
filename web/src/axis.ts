/** Where a chart's axis begins and ends, and the numbers written on it. No React here, so it can be tried alone. */

export interface Axis {
  lo: number;
  hi: number;
  ticks: number[];
  /** A tick as text, with as many decimals as the step between two of them needs. */
  text: (value: number) => string;
}

/** The round step (1, 2, 2.5 or 5 times a power of ten) that cuts ``span`` into about ``parts``. */
function niceStep(span: number, parts: number): number {
  const rough = span / parts;
  const power = 10 ** Math.floor(Math.log10(rough));
  for (const m of [1, 2, 2.5, 5]) if (rough <= m * power * (1 + 1e-9)) return m * power;
  return 10 * power;
}

function decimalsOf(step: number): number {
  for (let d = 0; d < 12; d++) if (Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) < 1e-6) return d;
  return 12;
}

/**
 * An axis that fits the values, its ends rounded outwards to whole steps: 0.61 … 0.66 for curves between 0.612 and
 * 0.655, where 0 … 1 would lay them on each other. ``fromZero`` begins it at 0 all the same. Values that reach close
 * to 0 get a 0 anyway: cutting off the last bit would only look like more than it is.
 */
export function fitAxis(values: number[], fromZero = false, parts = 4): Axis {
  const known = values.filter((v) => Number.isFinite(v));
  let lo = known.length ? Math.min(...known) : 0;
  let hi = known.length ? Math.max(...known) : 1;
  if (lo === hi) {
    // one value, or a flat line: some room either side, within 0 … 1 when it is a share
    const room = lo === 0 ? 1 : Math.abs(lo) * 0.1;
    const share = lo >= 0 && lo <= 1;
    lo = lo >= 0 ? Math.max(0, lo - room) : lo - room;
    hi = share ? Math.min(1, hi + room) : hi + room;
  }
  if (fromZero || (lo > 0 && lo < hi * 0.2)) lo = Math.min(0, lo);
  if (fromZero || (hi < 0 && hi > lo * 0.2)) hi = Math.max(0, hi);
  const step = niceStep(hi - lo, parts);
  const first = Math.floor(lo / step + 1e-9);
  const last = Math.ceil(hi / step - 1e-9);
  const ticks = Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
  const decimals = decimalsOf(step);
  const largest = Math.max(Math.abs(ticks[0]), Math.abs(ticks[ticks.length - 1]));
  // learning rates and the like: 0.00005 is read better as 5e-5
  const text = (v: number) => (v === 0 ? "0" : largest < 0.01 ? short(v) : v.toFixed(decimals));
  return { lo: ticks[0], hi: ticks[ticks.length - 1], ticks, text };
}

function short(v: number): string {
  return v.toExponential(2).replace(/\.?0+e/, "e");
}

/**
 * The values an axis should fit when curves start far off and then settle: a score that climbs from 0.05 in the first
 * epochs, a loss that falls from 9. Fitted to all of it, runs that end at 0.628 and 0.642 lie on each other again. So
 * the first fifth of the epochs is left out where it is what stretches the axis (over three times); null: nothing is.
 */
export function settledValues(series: { steps: number[]; values: (number | null)[] }[]): number[] | null {
  const last = Math.max(0, ...series.flatMap((s) => s.steps));
  if (last < 10) return null; // too short to tell a start from the rest
  const span = (values: number[]) => Math.max(...values) - Math.min(...values);
  const of = (from: number) =>
    series.flatMap((s) => s.values.filter((v, i): v is number => v != null && Number.isFinite(v) && s.steps[i] > from));
  const late = of(last / 5);
  // a run that stopped early may have nothing later: its curve must not fall off the chart
  const shows = series.every((s) => s.steps.length === 0 || s.steps[s.steps.length - 1] > last / 5);
  return shows && late.length > 1 && span(late) > 0 && span(of(0)) > 3 * span(late) ? late : null;
}
