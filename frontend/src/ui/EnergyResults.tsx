import type { ReactNode } from "react";
import type { HybridAnalysisView, Objective, RunView } from "../api.generated";
import { Help } from "./primitives";
import { ScoreTable } from "./HybridResults";
import { MetricGrid, Reduction, ScoreComparison } from "./results-presentation";
import { number, TracePlot } from "./workspace-plots";
import { nativeEngineName } from "./native-folding";
import { isCasp } from "./casp-folding";

const terms = [
  { key: "electrostatic", label: "Electrostatic", explanation: "Screened formal-charge proxy at fixed pH, including termini." },
  { key: "hbond", label: "Hydrogen bonding", explanation: "Backbone hydrogen-bond geometry evaluated with the DSSP-based term." },
  { key: "mj", label: "MJ contacts", explanation: "Miyazawa–Jernigan residue-contact potential using side-chain centroid proxies." },
  { key: "solvation", label: "Solvation", explanation: "Backbone solvent exposure and the sourced solvation scale." },
  { key: "steric", label: "Steric", explanation: "Repulsive backbone steric overlap penalty." },
  { key: "torsion", label: "Torsion", explanation: "Sourced statistical backbone torsion preferences." },
  { key: "restraint", label: "Distance restraints", explanation: "Deviation from sparse AI-derived Cα distance observations." },
];

function EnergyBars({ score }: { score: Objective }) {
  const present = terms.filter((term) => Object.hasOwn(score.weighted_components, term.key));
  const max = Math.max(0, ...present.map((term) => Math.abs(score.weighted_components[term.key] ?? 0)));
  return <figure className="science-energy" aria-label="Weighted backbone energy contributions">
    <figcaption>Weighted contributions <span className="muted">· reduced score</span></figcaption>
    {present.map((term) => {
      const value = score.weighted_components[term.key];
      const available = value != null && Number.isFinite(value);
      const width = available && max > 0 ? Math.abs(value) / max * 50 : 0;
      return <div className="science-energy-row" key={term.key}>
        <div className="science-energy-label"><span>{term.label}<Help label={"About " + term.label}>{term.explanation} Negative values lower this objective; no term alone establishes structural accuracy.</Help></span>
          <span className="science-energy-value">{number(value)}</span></div>
        <div className="science-energy-track" role="img" aria-label={`${term.label}: ${number(value)} reduced score`}>
          <i data-negative={available && value < 0} style={{ width: `${width}%`, left: `${available && value < 0 ? 50 - width : 50}%` }} />
        </div>
      </div>;
    })}
    <div className="science-energy-scale"><span>Favorable −</span><span>0</span><span>Penalty +</span></div>
  </figure>;
}

export function EnergyResults({ run, ledger, initial, children }: {
  run: RunView; ledger?: HybridAnalysisView | null; initial?: Objective; children: ReactNode;
}) {
  const hybrid = run.snapshot.algorithm_id === "hybrid";
  const casp = isCasp(run.snapshot.algorithm_id);
  const score = hybrid ? ledger?.best_objective : run.result?.objective;
  const starting = hybrid ? ledger?.initial_objective : initial;
  const atomic = ledger?.atomic;
  const nativeEngine = nativeEngineName(run.snapshot.algorithm_id);
  if (nativeEngine) return <>
    {score && <>
      <MetricGrid items={[{ label: `${nativeEngine} score`, value: <>{number(score.total)} <small>{score.units}</small></> }]} />
      {Object.keys(score.weighted_components).length > 0 &&
        <ScoreTable score={score} label={`${nativeEngine} energy components`} />}
    </>}
    <details className="workspace-details science-technical"><summary>Structure and geometry diagnostics</summary>{children}</details>
  </>;
  return <>
    <MetricGrid items={[
      { label: "Backbone score", value: number(score?.total), hint: casp ? "Selected backbone objective in reduced units." : "Saved best backbone objective in reduced units. Lower is better for this exploratory model, not proof of structural accuracy." },
      { label: "Score reduction", value: <Reduction initial={starting?.total} best={score?.total} />,
        hint: "100 × (initial − saved score) / |initial|. Undefined at zero. A negative value indicates an increased score." },
    ]} />
    {score ? <EnergyBars score={score} /> : <p className="science-note">{run.status === "completed" ? "Saved backbone score unavailable." : "Energy components become available after a completed fold."}</p>}
    <details className="workspace-details science-technical"><summary>Energy values and parameters</summary>
      {score && <ScoreTable score={score} label="Backbone components · raw / weighted" />}
      <p className="science-note">Objective units: {score?.units ?? "Unavailable"}. Score version: {run.snapshot.science.score}.</p>
      <ScoreComparison initial={starting?.total} best={score?.total} resultLabel={casp ? "Selected" : undefined} />
      {starting && <details className="workspace-details"><summary>Initial backbone terms</summary><ScoreTable score={starting} label="Initial backbone components" /></details>}
      {!casp && <table className="score-table"><caption>Recorded energy weights</caption>
        <thead><tr><th scope="col">Term</th><th scope="col">Weight</th></tr></thead>
        <tbody>{terms.filter((term) => term.key !== "restraint").map((term) => <tr key={term.key}><th scope="row">{term.label}</th>
          <td>{number(typeof run.snapshot.parameters[term.key] === "number" ? run.snapshot.parameters[term.key] as number : undefined)}</td></tr>)}</tbody>
      </table>}
    </details>
    {hybrid && <section className="science-packing" aria-label="Heavy-atom packing objective">
      <h3>Heavy-atom packing</h3>
      {atomic ? <>
        <MetricGrid items={[
          { label: "Initial packing", value: number(atomic.reconstructed.objective.total) },
          { label: "Refined packing", value: number(atomic.refined.objective.total) },
          { label: "Packing reduction", value: <Reduction initial={atomic.reconstructed.objective.total} best={atomic.refined.objective.total} />,
            hint: "Relative decrease using the absolute initial packing score as denominator. Independent of the backbone objective." },
          { label: "Hard intersections", value: number(atomic.refined.audit.hard_sterics?.hard_intersection_count) },
        ]} />
        <Help label="About packing objective">Reduced packing units are separate from the backbone energy objective and cannot be combined with it.</Help>
        <details className="workspace-details science-technical"><summary>Packing validation and values</summary>
          <dl className="run-metrics"><dt>Invalid evaluations</dt><dd>{number(atomic.invalid)}</dd>
            <dt>Closure rejections</dt><dd>{number(atomic.closure_rejections)}</dd>
            <dt>Bondi overlap pairs</dt><dd>{number(atomic.refined.overlap_pairs)}</dd>
            <dt>Maximum overlap</dt><dd>{number(atomic.refined.max_overlap_angstrom)} Å</dd>
            <dt>Hard steric check</dt><dd>{atomic.refined.audit.hard_sterics == null ? "Unavailable" : atomic.refined.audit.hard_sterics.hard_steric_valid ? "Pass" : "Issue"}</dd>
          </dl>
          <ScoreTable score={atomic.refined.objective} label="Refined packing terms · raw / weighted" />
          <details className="workspace-details"><summary>Initial packing terms</summary><ScoreTable score={atomic.reconstructed.objective} label="Reconstructed packing terms" /></details>
          <TracePlot trace={ledger.trace.filter((point) => point.stage === "atomic_packing")} label="Packing convergence" unit="packing score" series={[
            { name: "Current", color: "#9fa5b4", read: (point) => point.current_objective },
            { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
          ]} />
          <p className="science-note">Packing {atomic.packing_version} · geometry {atomic.geometry_version} · rotamers {atomic.rotamer_version}</p>
        </details>
      </> : <p className="science-note">{ledger?.atomic_unavailable_reason?.replaceAll("_", " ") ?? "Saved packing results unavailable."}</p>}
    </section>}
    <details className="workspace-details science-technical"><summary>Structure and geometry diagnostics</summary>{children}</details>
  </>;
}
