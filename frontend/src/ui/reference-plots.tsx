import { number } from "./workspace-plots";

export function ResidueProfile({ label, unit, values, upper }: {
  label: string;
  unit?: string;
  values: (number | null)[];
  upper?: number;
}) {
  const samples = values.flatMap((value, index) =>
    value == null || !Number.isFinite(value) ? [] : [{ index, value }]);
  if (!samples.length) return null;
  const max = upper ?? Math.max(1, ...samples.map((point) => point.value));
  const x = (index: number) => values.length === 1 ? 160 : 51 + index / (values.length - 1) * 217;
  const y = (value: number) => 105 - value / max * 91;
  return (
    <figure className="result-plot">
      <figcaption>{label} {unit && <span className="muted">({unit})</span>}</figcaption>
      <svg viewBox="0 0 280 136" role="img" aria-label={label + " by residue"}>
        <path d="M51 14V105H268" fill="none" stroke="var(--border)" />
        <text x="46" y="18" textAnchor="end">{number(max)}</text>
        <text x="46" y="105" textAnchor="end">0</text>
        <text x={x(0)} y="121" textAnchor="middle">1</text>
        {values.length > 1 && <text x={x(values.length - 1)} y="121" textAnchor="end">{values.length}</text>}
        <text x="160" y="132" textAnchor="middle">Residue</text>
        {samples.map(({ index, value }) => (
          <circle key={index} cx={x(index)} cy={y(value)} r={values.length > 30 ? 1.75 : 2.5} fill="#9ec9e5">
            <title>Residue {index + 1} · {number(value)}{unit ? " " + unit : ""}</title>
          </circle>
        ))}
      </svg>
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
