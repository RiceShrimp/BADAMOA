import { useEffect, useId, useState } from "react";
import { fitAxis, settledValues } from "./axis";

export interface EpochSeries {
  key: string;
  label: string;
  /** Palette slot 1..8; the same run keeps the same colour in every chart. */
  slot: number;
  steps: number[];
  values: (number | null)[];
}

const W = 420;
const H = 170;
const PAD = { top: 10, right: 10, bottom: 22, left: 38 };

const ZERO_KEY = "badamoa.chartFromZero";
const ZERO_EVENT = "badamoa:chart-from-zero"; // the other charts of the page follow at once

function fromZeroKept(): boolean {
  try {
    return localStorage.getItem(ZERO_KEY) === "1";
  } catch {
    return false;
  }
}

/** Whether the curves' axes begin at 0 (remembered in this browser, one choice for every chart). */
function useFromZero(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(fromZeroKept);
  useEffect(() => {
    const follow = (e: Event) => setOn((e as CustomEvent<boolean>).detail);
    window.addEventListener(ZERO_EVENT, follow);
    return () => window.removeEventListener(ZERO_EVENT, follow);
  }, []);
  const choose = (next: boolean) => {
    try {
      localStorage.setItem(ZERO_KEY, next ? "1" : "0");
    } catch {
      /* not remembered across reloads */
    }
    window.dispatchEvent(new CustomEvent(ZERO_EVENT, { detail: next }));
  };
  return [on, choose];
}

/** The switch over a group of ``EpochChart``s. */
export function FromZero() {
  const [on, setOn] = useFromZero();
  return (
    <label className="check small from-zero" title="끄면 축을 값이 있는 범위에 맞춰 작은 차이가 보입니다">
      <input type="checkbox" checked={on} onChange={(e) => setOn(e.target.checked)} />
      0부터 보기
    </label>
  );
}

/** A value in a legend or tooltip: three decimals, or scientific notation when that would show only zeros. */
function shown(value: number | null | undefined): string {
  if (value == null) return "–";
  return value !== 0 && Math.abs(value) < 0.001 ? value.toExponential(2) : value.toFixed(3);
}

/**
 * A small line chart over epochs. Several of these side by side compare runs metric by metric. The axis fits the values
 * shown (once they settled, ``settledValues``), so close runs come apart; "0부터 보기" (``FromZero``) begins it at 0 and
 * shows all of them.
 */
export function EpochChart({ title, series, legend = false }: { title: string; series: EpochSeries[]; legend?: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  const lastStep = Math.max(1, ...series.flatMap((s) => s.steps));
  const numbers = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const [fromZero] = useFromZero();
  const late = fromZero ? null : settledValues(series);
  const axis = fitAxis(late ?? numbers, fromZero);
  const cut = late != null && numbers.some((v) => v < axis.lo || v > axis.hi); // the first epochs run off the chart
  const clip = useId();
  const written = axis.ticks.map(axis.text);
  const left = Math.max(PAD.left, 12 + 6 * Math.max(...written.map((t) => t.length))); // room for "0.6421"
  const x = (step: number) => left + (lastStep === 1 ? 0.5 : (step - 1) / (lastStep - 1)) * (W - left - PAD.right);
  const y = (v: number) => PAD.top + (1 - (v - axis.lo) / (axis.hi - axis.lo)) * (H - PAD.top - PAD.bottom);
  const at = (s: EpochSeries, step: number) => {
    const i = s.steps.indexOf(step);
    return i < 0 ? null : s.values[i];
  };

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const ratio = (((e.clientX - box.left) / box.width) * W - left) / (W - left - PAD.right);
    setHover(Math.min(lastStep, Math.max(1, Math.round(1 + ratio * (lastStep - 1)))));
  };

  const xTicks = lastStep <= 4 ? Array.from({ length: lastStep }, (_, i) => i + 1) : [1, Math.round(lastStep / 2), lastStep];

  return (
    <section className="card epoch-chart">
      <div className="epoch-head">
        <h3>{title}</h3>
        {hover != null ? (
          <span className="muted small">epoch {hover}</span>
        ) : (
          cut && (
            <span className="muted small" title="0부터 보기를 켜면 처음부터 모두 보입니다">
              처음 몇 epoch은 축 밖
            </span>
          )
        )}
      </div>
      {legend && (
        <div className="legend">
          {series.map((s) => (
            <span key={s.key} className="legend-item">
              <i style={{ background: `var(--series-${s.slot})` }} />
              {s.label}
              <strong>{shown(at(s, hover ?? s.steps[s.steps.length - 1]))}</strong>
            </span>
          ))}
        </div>
      )}
      {numbers.length === 0 ? (
        <div className="chart-empty">아직 기록이 없습니다.</div>
      ) : (
        <div className="chart-plot">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} 그래프`} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
            {axis.ticks.map((v, i) => (
              <g key={v}>
                {/* the bottom line is dashed where it is not 0: the axis goes on below it */}
                <line className={`grid-line${i === 0 && v !== 0 ? " cut" : ""}`} x1={left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
                <text className="axis-text" x={left - 6} y={y(v) + 3.5} textAnchor="end">
                  {written[i]}
                </text>
              </g>
            ))}
            {xTicks.map((step, i) => (
              <text
                key={step}
                className="axis-text"
                x={x(step)}
                y={H - 5}
                textAnchor={lastStep === 1 ? "middle" : i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
              >
                {step}
              </text>
            ))}
            <clipPath id={clip}>
              <rect x={0} y={PAD.top - 4} width={W} height={H - PAD.top - PAD.bottom + 8} />
            </clipPath>
            <g clipPath={`url(#${clip})`}>
              {series.map((s) => {
                let d = "";
                let pen = false;
                s.values.forEach((v, i) => {
                  if (v == null) {
                    pen = false;
                    return;
                  }
                  d += `${pen ? "L" : "M"}${x(s.steps[i]).toFixed(1)},${y(v).toFixed(1)}`;
                  pen = true;
                });
                const only = s.values.filter((v) => v != null).length === 1;
                return (
                  <g key={s.key}>
                    <path d={d} fill="none" stroke={`var(--series-${s.slot})`} strokeWidth="2" strokeLinejoin="round" />
                    {only && <circle cx={x(s.steps[0])} cy={y(s.values[0] as number)} r="3" fill={`var(--series-${s.slot})`} />}
                  </g>
                );
              })}
            </g>
            {hover != null && (
              <g clipPath={`url(#${clip})`}>
                <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={H - PAD.bottom} />
                {series.map((s) => {
                  const v = at(s, hover);
                  return v == null ? null : (
                    <circle key={s.key} cx={x(hover)} cy={y(v)} r="3.5" fill={`var(--series-${s.slot})`} stroke="var(--surface)" strokeWidth="2" />
                  );
                })}
              </g>
            )}
          </svg>
          {hover != null && !legend && (
            <div className="chart-tip" style={{ left: `${(x(hover) / W) * 100}%` }} data-side={x(hover) > W * 0.55 ? "left" : "right"}>
              {series.map((s) => (
                <div key={s.key} className="tip-row">
                  <i style={{ background: `var(--series-${s.slot})` }} />
                  {s.label}
                  <strong>{shown(at(s, hover))}</strong>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
