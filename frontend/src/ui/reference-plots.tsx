import { useState } from "react";
import type { PointerEvent } from "react";
import { number } from "./workspace-plots";

export function ResidueProfile({ label, unit, values, upper }: {
  label: string;
  unit?: string;
  values: (number | null)[];
  upper?: number;
}) {
  const [selected, setSelected] = useState<number>();
  const samples = values.flatMap((value, index) =>
    value == null || !Number.isFinite(value) ? [] : [{ index, value }]);
  if (!samples.length) return null;
  const max = upper ?? Math.max(1, ...samples.map((point) => point.value));
  const x = (index: number) => values.length === 1 ? 160 : 51 + index / (values.length - 1) * 217;
  const y = (value: number) => 105 - value / max * 91;
  const active = samples.find((point) => point.index === selected);
  function pointer(event: PointerEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const coordinate = (event.clientX - bounds.left) * 280 / bounds.width;
    const nearest = samples.reduce((best, point) =>
      Math.abs(x(point.index) - coordinate) < Math.abs(x(best.index) - coordinate) ? point : best);
    setSelected(nearest.index);
  }
  return (
    <figure className="result-plot comparison-profile">
      <figcaption>{label} {unit && <span className="muted">({unit})</span>}</figcaption>
      <svg viewBox="0 0 280 136" role="img" aria-label={label + " by residue"}
        tabIndex={0} onPointerMove={pointer} onPointerDown={pointer}
        onPointerLeave={(event) => { if (event.pointerType === "mouse" && document.activeElement !== event.currentTarget) setSelected(undefined); }}
        onFocus={() => setSelected((previous) => previous ?? samples[0].index)}
        onBlur={() => setSelected(undefined)}
        onKeyDown={(event) => {
          const index = samples.findIndex((point) => point.index === selected);
          let next: number;
          switch (event.key) {
            case "ArrowLeft": next = Math.max(0, index - 1); break;
            case "ArrowRight": next = Math.min(samples.length - 1, index + 1); break;
            case "Home": next = 0; break;
            case "End": next = samples.length - 1; break;
            case "Escape": setSelected(undefined); return;
            default: return;
          }
          event.preventDefault();
          setSelected(samples[next].index);
        }}>
        <path d="M51 14V105H268" fill="none" stroke="var(--border)" />
        <text x="46" y="18" textAnchor="end">{number(max)}</text>
        <text x="46" y="105" textAnchor="end">0</text>
        <text x={x(0)} y="121" textAnchor="middle">1</text>
        {values.length > 1 && <text x={x(values.length - 1)} y="121" textAnchor="end">{values.length}</text>}
        <text x="160" y="132" textAnchor="middle">Residue</text>
        {active && <line className="comparison-profile-guide" x1={x(active.index)} x2={x(active.index)} y1="14" y2="105" />}
        {samples.map(({ index, value }) => (
          <circle key={index} cx={x(index)} cy={y(value)} r={selected === index ? 3.5 : values.length > 30 ? 1.75 : 2.5} fill={selected === index ? "#ededed" : "#9ec9e5"}>
            <title>Residue {index + 1} · {number(value)}{unit ? " " + unit : ""}</title>
          </circle>
        ))}
      </svg>
      <output className="comparison-profile-readout" aria-live="polite">
        {active ? `Residue ${active.index + 1} · ${number(active.value)}${unit ? " " + unit : ""}` : ""}
      </output>
    </figure>
  );
}

export function AlignedErrorPlot({ matrix }: { matrix: number[][] }) {
  const size = matrix.length;
  if (!size || matrix.some((row) => row.length !== size ||
    row.some((value) => !Number.isFinite(value) || value < 0))) return null;
  const max = Math.max(...matrix.flat());
  const cell = 153 / size;
  return (
    <figure className="result-plot">
      <figcaption>Predicted aligned error <span className="muted">(Å)</span></figcaption>
      <svg viewBox="0 0 214 189" role="img" aria-label="Predicted aligned error matrix">
        {matrix.flatMap((row, first) => row.map((error, second) => (
          <rect key={first + ":" + second} x={35 + second * cell} y={10 + first * cell}
            width={cell} height={cell} fill="#9ec9e5" fillOpacity={max > 0 ? 0.15 + 0.85 * (1 - error / max) : 1}>
            <title>Row {first + 1}, column {second + 1} · {number(error)} Å</title>
          </rect>
        )))}
        <rect x="35" y="10" width="153" height="153" fill="none" stroke="var(--border)" />
        <text x="30" y="17" textAnchor="end">1</text>
        <text x="30" y="163" textAnchor="end">{size}</text>
        <text x="35" y="177" textAnchor="middle">1</text>
        <text x="188" y="177" textAnchor="middle">{size}</text>
        <text x="111" y="186" textAnchor="middle">Residue</text>
      </svg>
      <div className="plot-legend">
        <span><i style={{ backgroundColor: "#9ec9e5" }} />0 Å</span>
        {max > 0 && <span><i style={{ backgroundColor: "#9ec9e526" }} />{number(max)} Å</span>}
      </div>
    </figure>
  );
}
