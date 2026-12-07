import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import benchmark from "../../../docs/benchmarks/shared-target-results-v1.json";

type View = "methods" | "targets" | "references";

type BenchmarkRow = {
  label: string;
  score: number | null;
  color: string;
  missing?: string;
};

const views: { id: View; label: string }[] = [
  { id: "methods", label: "Method medians" },
  { id: "targets", label: "By target" },
  { id: "references", label: "AlphaFold" },
];

const methods: BenchmarkRow[] = benchmark.methods.map((method) => ({
  label: method.label.replace("ProteinLab-CASP", "CASP"),
  score: method.median_gdt_ts,
  color: method.id === "quark" ? "quark" : method.group,
}));

const targetMethods = [
  { id: "proteinlab", label: "ProteinLab" },
  { id: "quark", label: "QUARK QE" },
  { id: "rosetta", label: "Rosetta Abinitio" },
] as const;

function BenchmarkBars({ label, rows }: { label: string; rows: BenchmarkRow[] }) {
  const list = useRef<HTMLUListElement>(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const element = list.current;
    if (!element) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting && entry.intersectionRatio >= 0.35) {
        setVisible(true);
        observer.disconnect();
      }
    }, { threshold: 0.35 });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return (
    <ul ref={list} className="landing-benchmarks-chart" role="list" aria-label={label} data-visible={visible}>
      {rows.map(({ label: method, score, color, missing }, index) => (
        <li key={method} className="landing-benchmark-row" data-color={color} data-scored={score !== null}>
          <span className="landing-benchmark-method">{method}</span>
          <span className="landing-benchmark-track" aria-hidden="true">
            {score !== null && (
              <span className="landing-benchmark-fill" style={{
                "--benchmark-score": score / 100,
                "--benchmark-delay": `${index * 28}ms`,
              } as CSSProperties} />
            )}
          </span>
          <span className="landing-benchmark-value">{score?.toFixed(2) ?? missing ?? "No model"}</span>
        </li>
      ))}
    </ul>
  );
}

export function LandingBenchmarks() {
  const [view, setView] = useState<View>("methods");
  const [targetIndex, setTargetIndex] = useState(0);
  const target = benchmark.grouped_comparison[targetIndex];
  const targetName = target.title.split(" · ")[0];

  return (
    <section className="landing-benchmarks" aria-labelledby="landing-benchmarks-title">
      <header className="landing-benchmarks-header">
        <h3 id="landing-benchmarks-title">Benchmarks</h3>
        {view !== "references" && <span>GDT-TS · 0–100</span>}
      </header>
      <div className="landing-benchmarks-views" role="group" aria-label="Benchmark view">
        {views.map(({ id, label }) => (
          <button key={id} type="button" aria-pressed={view === id} onClick={() => setView(id)}>
            {label}
          </button>
        ))}
      </div>

      {view === "methods" && (
        <>
          <p className="landing-benchmark-caption">Median on SUMO1 and acylphosphatase</p>
          <BenchmarkBars label="Median GDT-TS by method" rows={methods} />
          <p className="landing-benchmark-note">Higher is better. Inputs and search budgets vary.</p>
        </>
      )}

      {view === "targets" && (
        <>
          <label className="landing-benchmark-target">
            <span>Target</span>
            <select value={targetIndex} onChange={(event) => setTargetIndex(Number(event.target.value))}>
              {benchmark.grouped_comparison.map(({ title }, index) => (
                <option key={title} value={index}>{title}</option>
              ))}
            </select>
          </label>
          <BenchmarkBars key={targetName} label={`GDT-TS for ${targetName}`} rows={
            targetMethods.map(({ id, label }) => ({
              label,
              color: id,
              score: target[id],
              missing: "No score",
            }))
          } />
          <p className="landing-benchmark-note">Selected models scored against the same residue mask.</p>
        </>
      )}

      {view === "references" && (
        <>
          <p className="landing-benchmark-caption">Published results from separate CASP cohorts</p>
          <dl className="landing-benchmark-references">
            {benchmark.published_references.map(({ method, event, result }) => (
              <div key={method}>
                <dt>{method}<small>{event}</small></dt>
                <dd>{result}</dd>
              </div>
            ))}
          </dl>
          <a className="landing-benchmark-note" href="https://deepmind.google/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/">
            Published AlphaFold results
          </a>
        </>
      )}
    </section>
  );
}
