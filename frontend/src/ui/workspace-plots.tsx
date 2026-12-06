import { useState } from "react";

const prettyNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 });

export function number(value: number | null | undefined) {
  return value == null || !Number.isFinite(value) ? "Unavailable" : prettyNumber.format(value);
}

export type Series<Point> = {
  name: string;
  color: string;
  read: (point: Point) => number | null;
};

export function TracePlot<Point extends { evaluations: number }>({ trace, label, unit, series }: {
  trace: Point[]; label: string; unit: string; series: Series<Point>[];
}) {
  const [selected, setSelected] = useState<number | null>(null);
  const sample = selected == null ? undefined : trace[Math.min(selected, trace.length - 1)];
  let low = Infinity;
  let high = -Infinity;
  for (const point of trace) {
    for (const item of series) {
      const value = item.read(point);
      if (value == null || !Number.isFinite(value)) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  if (low === Infinity) return null;
  const minEvaluations = trace[0].evaluations;
  const maxEvaluations = trace.at(-1)!.evaluations;
  const left = 51;
  const right = 267;
  const top = 14;
  const bottom = 105;
  const x = (value: number) => minEvaluations === maxEvaluations ? (left + right) / 2
    : left + (value - minEvaluations) / (maxEvaluations - minEvaluations) * (right - left);
  const y = (value: number) => high === low ? (top + bottom) / 2
    : bottom - (value - low) / (high - low) * (bottom - top);
  return (
    <figure className="result-plot">
      <figcaption>{label} <span className="muted">({unit})</span></figcaption>
      <svg viewBox="0 0 280 129" role="img" className="science-interactive-plot" tabIndex={0}
        aria-label={label + " by evaluation. Arrow keys inspect recorded samples."}
        onFocus={() => setSelected((previous) => previous ?? 0)}
        onBlur={() => setSelected(null)}
        onPointerLeave={(event) => { if (document.activeElement !== event.currentTarget) setSelected(null); }}
        onPointerMove={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect();
          const target = minEvaluations + Math.max(0, Math.min(1, ((event.clientX - bounds.left) / bounds.width * 280 - left) / (right - left))) * (maxEvaluations - minEvaluations);
          let nearest = 0;
          for (let index = 1; index < trace.length; index++) {
            if (Math.abs(trace[index].evaluations - target) < Math.abs(trace[nearest].evaluations - target)) nearest = index;
          }
          setSelected(nearest);
        }}
        onPointerDown={(event) => {
          const bounds = event.currentTarget.getBoundingClientRect();
          const target = minEvaluations + Math.max(0, Math.min(1, ((event.clientX - bounds.left) / bounds.width * 280 - left) / (right - left))) * (maxEvaluations - minEvaluations);
          let nearest = 0;
          for (let index = 1; index < trace.length; index++) if (Math.abs(trace[index].evaluations - target) < Math.abs(trace[nearest].evaluations - target)) nearest = index;
          setSelected(nearest);
        }}
        onKeyDown={(event) => {
          if (!["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(event.key)) return;
          event.preventDefault();
          if (event.key === "Escape") setSelected(null);
          else setSelected(event.key === "Home" ? 0 : event.key === "End" ? trace.length - 1
            : Math.max(0, Math.min(trace.length - 1, (selected ?? 0) + (event.key === "ArrowLeft" ? -1 : 1))));
        }}>
        <path d={`M${left} ${top}V${bottom}H${right}`} fill="none" stroke="var(--border)" />
        <text x={left - 5} y={high === low ? y(high) + 3 : top + 4} textAnchor="end">{number(high)}</text>
        {low !== high && <text x={left - 5} y={bottom} textAnchor="end">{number(low)}</text>}
        <text x={x(minEvaluations)} y="121" textAnchor="middle">{number(minEvaluations)}</text>
        {minEvaluations !== maxEvaluations &&
          <text x={right} y="121" textAnchor="end">{number(maxEvaluations)}</text>}
        {series.map((item) => {
          const points = trace.flatMap((point) => {
            const value = item.read(point);
            return value == null || !Number.isFinite(value) ? [] : [[x(point.evaluations), y(value)] as const];
          });
          if (points.length === 1) {
            return <circle key={item.name} cx={points[0][0]} cy={points[0][1]} r="2" fill={item.color} />;
          }
          return (
            <polyline key={item.name} points={points.map((point) => point.join(",")).join(" ")}
              fill="none" stroke={item.color} strokeWidth="1.5" />
          );
        })}
        {sample && <g>
          <path d={`M${x(sample.evaluations)} ${top}V${bottom}`} stroke="var(--muted)" strokeDasharray="2 3" />
          {series.map((item) => {
            const value = item.read(sample);
            return value == null || !Number.isFinite(value) ? null : <circle key={item.name} cx={x(sample.evaluations)} cy={y(value)} r="3" fill={item.color} />;
          })}
        </g>}
      </svg>
      <div className="science-plot-readout" aria-live="polite">{sample
        ? `Evaluation ${number(sample.evaluations)} · ${series.map((item) => `${item.name} ${number(item.read(sample))}`).join(" · ")}`
        : ""}</div>
      <div className="plot-legend">
        {series.map((item) => <span key={item.name}><i style={{ backgroundColor: item.color }} />{item.name}</span>)}
        <span>Evaluations</span>
      </div>
    </figure>
  );
}
