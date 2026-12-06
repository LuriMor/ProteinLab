import type { HybridAnalysisView, HybridTracePointView, Objective, RunAnalysisView, RunView } from "../api.generated";
import { Help } from "./primitives";
import { modelStages, searchStages } from "./hybrid-stages";
import { number, TracePlot } from "./workspace-plots";
import type { Series } from "./workspace-plots";
import { MetricGrid, Reduction, ScoreComparison, StageBars } from "./results-presentation";

const scoreSeries: Series<HybridTracePointView>[] = [
  { name: "Current", color: "#9fa5b4", read: (point) => point.current_objective },
  { name: "Best in stage", color: "#f1ce8e", read: (point) => point.best_objective },
];

const componentNames: Record<string, string> = {
  steric: "Steric",
  mj: "Miyazawa–Jernigan",
  electrostatic: "Electrostatic",
  torsion: "Torsion",
  hbond: "Hydrogen bond",
  solvation: "Solvation",
  rotamer_prior: "Rotamer prior",
  rotamer_strain: "Rotamer strain",
};

function words(value: string) {
  return value.replaceAll("_", " ");
}

function scoreUnits(units: string) {
  if (units === "reduced_atomic_packing_score") return "reduced packing units";
  return units === "reduced_score" ? "reduced units" : words(units);
}

export function ScoreTable({ score, label }: { score: Objective; label: string }) {
  return (
    <table className="score-table">
      <caption>{label}</caption>
      <thead><tr><th scope="col">Term</th><th scope="col">Raw</th><th scope="col">Weighted</th></tr></thead>
      <tbody>
        {Object.entries(score.weighted_components).map(([name, value]) => (
          <tr key={name}>
            <th scope="row">{componentNames[name] ?? words(name)}</th>
            <td>{number(score.raw_components[name])}{score.raw_units?.[name] && <small>{score.raw_units[name]}</small>}</td>
            <td>{number(value)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function HybridOptimizer({ run, ledger }: { run: RunView; ledger?: HybridAnalysisView | null }) {
  const { progress } = run;
  const coarse = ledger?.stages.filter((stage) => stage.stage !== "atomic_packing") ?? [];
  const evaluations = run.evaluations ?? progress?.evaluations;
  const elapsed = run.elapsed_ms ?? progress?.elapsed_ms;
  return <>
    <div className="science-status"><span className="run-status" role="status">{run.status}</span>
      {run.cancel_requested && <span>Cancellation requested</span>}</div>
    <MetricGrid items={[
      { label: "Execution time", value: elapsed == null ? "Unavailable" : <>{number(elapsed / 1000)} <small>s</small></> },
      { label: "Total evaluations", value: number(evaluations) },
      { label: "Best backbone", value: number(ledger?.best_objective.total), hint: "Lower reduced score is better for this objective; it does not measure structural accuracy." },
      { label: "Score reduction", value: <Reduction initial={ledger?.initial_objective.total} best={ledger?.best_objective.total} />,
        hint: "100 × (initial − best) / |initial|. Undefined when initial is zero. Negative means the score increased; this is not a structural accuracy percentage." },
    ]} />
    {ledger ? <>
      <ScoreComparison initial={ledger.initial_objective.total} best={ledger.best_objective.total} />
      <StageBars stages={ledger.stages.map((stage) => ({ label: searchStages[stage.stage], elapsed: stage.elapsed_ms, evaluations: stage.evaluations }))} />
      {coarse.map((stage) => {
        const trace = ledger.trace.filter((point) => point.stage === stage.stage);
        return trace.length ? <TracePlot key={stage.stage} trace={trace} label={searchStages[stage.stage]}
          unit="reduced score" series={scoreSeries} /> : <p key={stage.stage} className="science-note">{searchStages[stage.stage]} trace unavailable.</p>;
      })}
      <details className="workspace-details science-technical">
        <summary>Stage budget and handoff</summary>
        <table className="score-table">
          <caption>Evaluations used / allocated</caption>
          <thead><tr><th scope="col">Stage</th><th scope="col">Used / cap</th><th scope="col">Time</th></tr></thead>
          <tbody>{ledger.stages.map((stage) => <tr key={stage.stage}>
            <th scope="row">{searchStages[stage.stage]}</th><td>{stage.evaluations} / {stage.allocated_evaluations}</td>
            <td>{number(stage.elapsed_ms / 1000)} s</td>
          </tr>)}</tbody>
        </table>
        {!!ledger.pending_stages.length && <p className="muted">Not reached: {ledger.pending_stages.map((stage) => searchStages[stage]).join(", ")}.</p>}
        <details className="workspace-details"><summary>Handoff provenance</summary>
          {ledger.stages.map((stage) => <dl className="run-metrics" key={stage.stage}>
            <dt>Stage</dt><dd>{searchStages[stage.stage]}</dd>
            {stage.seed != null && <><dt>Seed</dt><dd>{stage.seed}</dd></>}
            <dt>Score version</dt><dd>{stage.score_version}</dd><dt>Termination</dt><dd>{words(stage.termination)}</dd>
            <dt>Input model SHA-256</dt><dd>{stage.input_model_sha256 ?? "Unavailable"}</dd>
            <dt>Output model SHA-256</dt><dd>{stage.output_model_sha256 ?? "Unavailable"}</dd>
          </dl>)}
        </details>
      </details>
    </> : <p className="science-note">{run.status === "completed" ? "Saved stage ledger unavailable." : "Stage measurements appear as the run progresses."}</p>}
    <details className="workspace-details science-technical"><summary>Execution details</summary>
      <dl className="run-metrics">
        <dt>Evaluation cap</dt><dd>{number(run.snapshot.budget.max_evaluations)}</dd>
        <dt>Time cap</dt><dd>{number(run.snapshot.budget.max_wall_ms / 1000)} s</dd>
        {run.termination && <><dt>Termination</dt><dd>{words(run.termination)}</dd></>}
        {run.failure_code && <><dt>Failure</dt><dd>{words(run.failure_code)}</dd></>}
        {progress && <><dt>Current stage</dt><dd>{words(progress.stage)}</dd>
          <dt>Best in current stage</dt><dd>{number(progress.best_objective)} {progress.objective_units && scoreUnits(progress.objective_units)}</dd></>}
      </dl>
    </details>
  </>;
}

export function HeavyAtomChemistry({ analysis }: { analysis: RunAnalysisView }) {
  const stage = analysis.model_stage;
  const atomic = analysis.hybrid?.atomic;
  if (!atomic || (stage !== "reconstructed" && stage !== "refined")) return null;
  const model = atomic[stage];
  const { audit } = model;
  const hard = audit.hard_sterics;
  const atomLabel = (site: { residue_index: number; name: string }) => {
    const residue = analysis.residues[site.residue_index];
    return `${residue?.component_id ?? ""} ${residue?.number ?? site.residue_index + 1} ${site.name}`.trim();
  };
  const worstResidual = audit.rotamer_observations.flatMap((row) => row.periodic_residual_degrees)
    .reduce((largest, angle) => Math.max(largest, Math.abs(angle)), 0);
  const hasResiduals = audit.rotamer_observations.some((row) => row.periodic_residual_degrees.length);
  return (
    <>
      <h3>{modelStages[stage]}</h3>
      <dl className="run-metrics">
        <dt>Heavy atoms</dt><dd>{model.atom_count}</dd>
        <dt>Hydrogens</dt><dd>Implicit</dd>
        <dt>Heavy-atom bonds</dt><dd>{audit.bond_count}</dd>
        <dt>Bondi overlap pairs</dt><dd>{model.overlap_pairs}</dd>
        <dt>Maximum Bondi overlap</dt><dd>{number(model.max_overlap_angstrom)} Å</dd>
        <dt>Hard intersections</dt>
        <dd>{hard ? `${hard.hard_intersection_count} / ${hard.pairs_checked}` : "Unavailable"}</dd>
      </dl>
      <Help label="About nonbonded overlap">Overlap uses summed Bondi radii and excludes pairs within three bonds.</Help>
      <Help label="About hard intersections">A pair more than three graph bonds apart fails this check when its distance is shorter than the sum of its Cordero covalent radii.</Help>
      {hard && !hard.hard_steric_valid && (
        <p role="status">
          This heavy-atom stage fails the hard steric check. The backbone result remains available.
          {hard.worst && ` ${atomLabel(hard.worst.first)} and ${atomLabel(hard.worst.second)} are ${number(hard.worst.distance_angstrom)} Å apart (covalent sum ${number(hard.worst.covalent_sum_angstrom)} Å).`}
        </p>
      )}
      <details className="workspace-details">
        <summary>Heavy-atom geometry audit</summary>
        <dl className="run-metrics">
          <dt>Held backbone atoms</dt><dd>{audit.held_backbone_atoms}</dd>
          <dt>Template bonds checked</dt><dd>{audit.template_bonds_checked}</dd>
          {audit.template_bonds_checked > 0 && <><dt>Max template bond deviation</dt><dd>{number(audit.max_template_bond_error_angstrom)} Å</dd></>}
          <dt>Template angles checked</dt><dd>{audit.template_angles_checked}</dd>
          {audit.template_angles_checked > 0 && <><dt>Max template angle deviation</dt><dd>{number(audit.max_template_angle_error_degrees)}°</dd></>}
          <dt>Inverted α centers</dt><dd>{audit.opposite_alpha_chirality} / {audit.alpha_centers_checked}</dd>
          <dt>Inverted β centers</dt><dd>{audit.opposite_beta_chirality} / {audit.beta_centers_checked}</dd>
          <dt>Aromatic rings checked</dt><dd>{audit.aromatic_rings_checked}</dd>
          {audit.aromatic_rings_checked > 0 && <><dt>Max aromatic planarity deviation</dt><dd>{number(audit.max_aromatic_planarity_angstrom)} Å</dd></>}
          <dt>Proline rings checked</dt><dd>{audit.proline_rings_checked}</dd>
          {audit.proline_rings_checked > 0 && <><dt>Max proline closure error</dt><dd>{number(audit.max_proline_closure_error_angstrom)} Å</dd></>}
          <dt>Rotamer observations</dt><dd>{audit.rotamer_observations.length}</dd>
          {hasResiduals && <><dt>Max periodic χ residual</dt><dd>{number(worstResidual)}°</dd></>}
        </dl>
        {!!audit.rotamer_observations.length && (
          <table className="score-table">
            <caption>Rotamer assignments and periodic χ residuals (°)</caption>
            <thead><tr><th scope="col">Residue</th><th scope="col">Rotamer</th><th scope="col">Residuals</th></tr></thead>
            <tbody>{audit.rotamer_observations.map((row) => (
              <tr key={row.residue_index}>
                <th scope="row">{analysis.residues[row.residue_index]?.component_id} {analysis.residues[row.residue_index]?.number}</th>
                <td>{row.name}</td><td>{row.periodic_residual_degrees.map(number).join(", ") || "Unavailable"}</td>
              </tr>
            ))}</tbody>
          </table>
        )}
        <p className="muted">Geometry {atomic.geometry_version} · Audit {audit.version} · Rotamers {atomic.rotamer_version}</p>
      </details>
    </>
  );
}
