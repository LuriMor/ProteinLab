import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import benchmark from "../../../docs/benchmarks/shared-target-results-v1.json";
import hybrid from "../../../docs/benchmarks/hybrid-v11-workspace.json";

type View = "hybrid" | "methods" | "targets";

type BenchmarkRow = {
  label: string;
  score: number | null;
  color: string;
  missing?: string;
  source?: { url: string; description: string };
};

const views: { id: View; label: string }[] = [
  { id: "hybrid", label: "Hybrid v11" },
  { id: "methods", label: "Method medians" },
  { id: "targets", label: "By target" },
];

const methods: BenchmarkRow[] = [
  ...benchmark.methods.map((method) => ({
    label: method.label.replace("ProteinLab-CASP", "ProteinLab"),
    score: method.median_gdt_ts,
    color: method.id === "quark" ? "quark" : method.group,
  })),
  ...benchmark.published_references.map(({ method, event, score, description, source_url }) => ({
    label: `${method} · ${event}`,
    score,
    color: "published",
    source: { url: source_url, description },
  })),
];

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
      {rows.map(({ label: method, score, color, missing, source }, index) => (
        <li key={method} className="landing-benchmark-row" data-color={color} data-scored={score !== null}>
          {source ? (
            <a className="landing-benchmark-method" href={source.url} title={source.description}>{method}</a>
          ) : <span className="landing-benchmark-method">{method}</span>}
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
  const [view, setView] = useState<View>("hybrid");
  const [targetIndex, setTargetIndex] = useState(0);
  const target = benchmark.grouped_comparison[targetIndex];
  const targetName = target.title.split(" · ")[0];

  return (
    <section className="landing-benchmarks" aria-labelledby="landing-benchmarks-title">
      <header className="landing-benchmarks-header">
        <h3 id="landing-benchmarks-title">Benchmarks</h3>
        <span>GDT-TS · 0–100</span>
      </header>
      <div className="landing-benchmarks-views" role="group" aria-label="Benchmark view">
        {views.map(({ id, label }) => (
          <button key={id} type="button" aria-pressed={view === id} onClick={() => setView(id)}>
            {label}
          </button>
        ))}
      </div>

      {view === "hybrid" && (
        <>
          <h4 className="landing-benchmark-group">
            <a href={hybrid.guided_evidence}>Learned guidance</a> · {hybrid.guided_mean_gdt_ts.toFixed(2)} mean
          </h4>
          <BenchmarkBars label="Guided GDT-TS on three retrospective CASP domains" rows={
            hybrid.guided_panel.map(({ label, gdt_ts }) => ({ label, score: gdt_ts, color: "proteinlab" }))
          } />
          <h4 className="landing-benchmark-group">
            <a href={hybrid.classical_evidence}>Classical fallback</a> · separate controls
          </h4>
          <BenchmarkBars label="Classical fallback GDT-TS on separate experimental controls" rows={
            hybrid.classical_controls.map(({ label, gdt_ts }) => ({ label, score: gdt_ts, color: "native" }))
          } />
          <h4 className="landing-benchmark-group">
            <a href={hybrid.length_evidence}>Longer guided controls</a> · one seed each
          </h4>
          <BenchmarkBars label="Guided GDT-TS on three longer experimental controls" rows={
            hybrid.length_controls.map(({ label, gdt_ts }) => ({ label, score: gdt_ts, color: "proteinlab" }))
          } />
        </>
      )}

      {view === "methods" && <BenchmarkBars label="Median GDT-TS by method" rows={methods} />}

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
        </>
      )}
    </section>
  );
}
