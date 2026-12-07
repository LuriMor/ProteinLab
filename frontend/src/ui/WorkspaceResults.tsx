import { useEffect, useRef, useState } from "react";
import { ChartNoAxesCombined, FlaskConical, GitCompareArrows } from "lucide-react";
import type { KeyboardEvent, ReactNode } from "react";
import type { AnnealingTracePointView, GeneticTracePointView, HybridAnalysisView, Objective, RunAnalysisView, RunView } from "../api.generated";
import { numeric, object } from "../parameters";
import { HeavyAtomChemistry, HybridOptimizer } from "./HybridResults";
import { Help } from "./primitives";
import { ReplicaExchangeResults } from "./ReplicaExchangeResults";
import { number, TracePlot } from "./workspace-plots";
import type { Series } from "./workspace-plots";
import { MetricGrid, Reduction, ScoreComparison, StageBars, useInitialObjective } from "./results-presentation";
import { EnergyResults } from "./EnergyResults";
import { nativeEngineName } from "./native-folding";
import { useRunElapsedMs } from "./workspace-state";
import { isCasp } from "./casp-folding";

const resultTabs = [
  { key: "optimizer", label: "Optimizer", Icon: ChartNoAxesCombined },
  { key: "chemistry", label: "Chemistry", Icon: FlaskConical },
  { key: "comparison", label: "Comparison", Icon: GitCompareArrows },
] as const;
type ResultTab = typeof resultTabs[number]["key"];


function humanize(value: string) {
  return value.replaceAll("_", " ").replaceAll("-", " ");
}

function countMetric(run: RunView, name: string) {
  const value = object(run.result?.metrics?.[name]).value;
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function NativeOptimizer({ run, engine, elapsed }: { run: RunView; engine: string; elapsed: number | null }) {
  const score = run.result?.objective;
  const decoys = countMetric(run, "decoy_count");
  const templates = countMetric(run, "template_count");
  const independentRuns = countMetric(run, "independent_runs");
  return <>
    <div className="science-status"><span className="run-status" role="status">{run.status}</span>
      {run.cancel_requested && <span>Cancellation requested</span>}</div>
    <MetricGrid items={[
      { label: "Execution time", value: elapsed == null ? "Unavailable" : <>{number(elapsed / 1000)} <small>s</small></> },
      ...(decoys == null ? [] : [{ label: "Completed decoys", value: number(decoys) }]),
      ...(templates == null ? [] : [{ label: "Templates used", value: number(templates) }]),
      ...(independentRuns == null ? [] : [{ label: "Independent runs", value: number(independentRuns) }]),
      ...(score == null ? [] : [{ label: `${engine} score`, value: <>{number(score.total)} <small>{score.units}</small></> }]),
    ]} />
    {run.progress?.stage && <p className="muted">{humanize(run.progress.stage)}</p>}
    {run.failure_code && <p className="muted">{run.failure_code === "no_template_match"
      ? "HHsearch found no suitable homolog in the installed template library."
      : humanize(run.failure_code)}</p>}
  </>;
}

const scoreSeries: Series<AnnealingTracePointView>[] = [
  { name: "Current", color: "#9fa5b4", read: (point) => point.current_objective },
  { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
];
const temperatureSeries: Series<AnnealingTracePointView>[] = [
  { name: "Temperature", color: "#9ec9e5", read: (point) => point.temperature },
];
const geneticScoreSeries: Series<GeneticTracePointView>[] = [
  { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
  { name: "Mean", color: "#9fa5b4", read: (point) => point.mean_objective },
  { name: "Worst", color: "#9ec9e5", read: (point) => point.worst_objective },
];
const geneticDiversitySeries: Series<GeneticTracePointView>[] = [
  { name: "Mean pairwise wrapped RMS", color: "#acd4ad", read: (point) => point.diversity_deg },
];

function Optimizer({ run, analysis, initial, elapsed }: {
  run: RunView; analysis?: RunAnalysisView; initial?: Objective; elapsed: number | null;
}) {
  const casp = isCasp(run.snapshot.algorithm_id);
  const genetic = run.snapshot.algorithm_id === "ga";
  const replicaExchange = run.snapshot.algorithm_id === "remc";
  const annealing = !genetic && !replicaExchange;
  const trace = annealing ? analysis?.trace : undefined;
  const last = trace?.at(-1);
  const geneticTrace = genetic ? analysis?.genetic_trace : undefined;
  const population = geneticTrace?.at(-1);
  const replicas = replicaExchange ? analysis?.replica_exchange_trace?.at(-1) : undefined;
  const score = run.result?.objective;
  const progress = run.progress;
  const evaluations = run.evaluations ?? progress?.evaluations;
  const proposals = countMetric(run, "proposals");
  const accepted = countMetric(run, "accepted");
  const invalid = countMetric(run, "invalid");
  const temperature = last?.temperature;
  const fraction = countMetric(run, "acceptance_fraction");
  const minimum = countMetric(run, "minimum_sampled_objective");
  const guidance = object(object(run.result?.metrics?.guidance).value);
  const device = object(run.result?.metrics?.compute_device).value;
  const refinement = object(run.result?.metrics?.refinement_status).value;
  const anchorFitCalls = countMetric(run, "anchor_fit_evaluations") ?? 0;
  const anchorPositions = countMetric(run, "anchor_positions") ?? 0;
  const pairSeedCalls = countMetric(run, "pair_seed_evaluations") ?? 0;
  const inferredShapeRmsd = countMetric(run, "selected_inferred_shape_rmsd");
  const guidanceInputs = object(object(run.result?.metrics?.guidance_inputs).value);
  const fragmentBootstrap = object(guidanceInputs.fragment_fusion);
  const distanceRank = numeric(object(object(run.result?.metrics?.archive_selection).value).selected_stress_angstrom);
  const selectionLabel = distanceRank != null ? "Learned-distance selection"
    : inferredShapeRmsd != null ? "Inferred-shape selection" : "Consensus selection";
  const stages = casp ? [
    { label: "Input preparation", elapsed: countMetric(run, "preparation_ms"), evaluations: 0 },
    ...(typeof fragmentBootstrap.evaluations === "number" ? [{
      label: "Fragment-distance initialization",
      elapsed: numeric(fragmentBootstrap.elapsed_ms),
      evaluations: fragmentBootstrap.evaluations,
    }] : []),
    ...(anchorFitCalls > 0 ? [{ label: "Anchor fit", elapsed: countMetric(run, "anchor_fit_ms"), evaluations: anchorFitCalls }] : []),
    ...(pairSeedCalls > 0 ? [{ label: "Pair-geometry initialization", elapsed: countMetric(run, "pair_seed_ms"), evaluations: pairSeedCalls }] : []),
    { label: "Fragment search", elapsed: countMetric(run, "sampling_ms"), evaluations: countMetric(run, "coarse_evaluations") },
    { label: selectionLabel, elapsed: countMetric(run, "selection_ms"), evaluations: 0 },
    { label: "Heavy-atom refinement", elapsed: countMetric(run, "refinement_ms"), evaluations: countMetric(run, "atomic_evaluations") },
  ] : [{ label: genetic ? "Genetic algorithm" : replicaExchange ? "Replica exchange" : "Simulated annealing", elapsed, evaluations }];
  const liveScore = genetic ? population?.mean_objective ?? progress?.current_objective
    : replicaExchange ? replicas?.slot_objectives[0] ?? progress?.current_objective
      : progress?.current_objective ?? last?.current_objective;
  const liveScoreLabel = genetic ? "Population mean" : replicaExchange ? "Cold-slot score" : "Current score";
  const generation = genetic ? population?.generation ?? progress?.step : undefined;
  const sweeps = replicaExchange ? replicas?.sweeps ?? progress?.step : undefined;
  return (
    <>
      <div className="science-status"><span className="run-status" role="status">{run.status}</span>
        {run.cancel_requested && <span>Cancellation requested</span>}</div>
      <MetricGrid items={[
        { label: "Execution time", value: elapsed == null ? "Unavailable" : <>{number(elapsed / 1000)} <small>s</small></> },
        { label: "Total evaluations", value: number(evaluations) },
        { label: casp ? "Selected backbone" : "Best backbone", value: number(casp ? score?.total : score?.total ?? progress?.best_objective), hint: distanceRank != null
          ? `The selected backbone has ${number(distanceRank)} Å weighted Cβ distance error against the learned map.`
          : inferredShapeRmsd != null
          ? `The saved backbone matches the shape inferred from pair distributions to ${number(inferredShapeRmsd)} Å Cα RMSD.`
          : casp ? "The saved model is selected by score and trajectory consensus." : "Lower reduced score is better for this objective; it is not structural accuracy." },
        { label: "Score reduction", value: <Reduction initial={initial?.total} best={score?.total} />,
          hint: "100 × (initial − best) / |initial|. Unavailable for a zero initial score; negative means the objective increased. Not an accuracy percentage." },
      ]} />
      <ScoreComparison initial={initial?.total} best={casp ? score?.total : score?.total ?? progress?.best_objective}
        resultLabel={casp ? "Selected" : undefined} />
      <StageBars stages={stages} />
      {!!trace?.length && (
        <>
          <TracePlot trace={trace} label="Objective" unit="reduced units" series={scoreSeries} />
          <details className="workspace-details"><summary>Temperature history</summary>
            <TracePlot trace={trace} label="Annealing temperature" unit="reduced units" series={temperatureSeries} />
          </details>
        </>
      )}
      {!!geneticTrace?.length && (
        <>
          <TracePlot trace={geneticTrace} label="Population objective" unit="reduced units" series={geneticScoreSeries} />
          <details className="workspace-details"><summary>Population diversity</summary>
            <TracePlot trace={geneticTrace} label="Wrapped torsion diversity" unit="degrees" series={geneticDiversitySeries} />
          </details>
        </>
      )}
      {replicaExchange && analysis && <>
        {!!analysis.replica_exchange_trace?.length && <TracePlot trace={analysis.replica_exchange_trace} label="Replica exchange objective" unit="reduced units" series={[
          { name: "Cold slot", color: "#9fa5b4", read: (point) => point.slot_objectives[0] ?? null },
          { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
        ]} />}
        <details className="workspace-details"><summary>Replica exchange diagnostics</summary><ReplicaExchangeResults analysis={analysis} /></details>
      </>}
      {analysis && !replicaExchange && !(genetic ? geneticTrace?.length : trace?.length) &&
        <p className="muted">Saved optimizer trace unavailable.</p>}
      <details className="workspace-details science-technical"><summary>Execution details</summary>
        <dl className="run-metrics">
          <dt>Status</dt><dd className="run-status" role="status">{run.status}</dd>
          {run.cancel_requested && <><dt>Cancellation</dt><dd>Requested</dd></>}
          {progress && <><dt>Stage</dt><dd>{humanize(progress.stage)}</dd></>}
          {evaluations != null && <><dt>Evaluations</dt><dd>{number(evaluations)}</dd></>}
          {elapsed != null && <><dt>Elapsed</dt><dd>{number(elapsed / 1000)} s</dd></>}
          {run.termination && <><dt>Termination</dt><dd>{humanize(run.termination)}</dd></>}
          {run.failure_code && <><dt>Failure</dt><dd>{run.failure_code === "fragment_fusion_unavailable"
            ? "A verified fragment fusion packet and compatible inputs are required." : humanize(run.failure_code)}</dd></>}
          {(score?.total ?? progress?.best_objective) != null &&
            <><dt>{casp && score ? "Selected score" : "Best score"}</dt><dd>{number(score?.total ?? progress?.best_objective)} reduced</dd></>}
          {casp && run.result && <>
            <dt>Minimum sampled score</dt><dd>{number(minimum)} reduced</dd>
            <dt>Independent starts</dt><dd>{number(countMetric(run, "independent_starts"))}</dd>
            <dt>Retained candidates</dt><dd>{number(countMetric(run, "retained_candidates"))}</dd>
            <dt>Compute device</dt><dd>{typeof device === "string" ? device.toUpperCase() : "Unavailable"}</dd>
            <dt>Refinement</dt><dd>{typeof refinement === "string" ? humanize(refinement) : "Unavailable"}</dd>
            {guidance.mode === "ai_target_guided_reconstruction" && <>
              <dt>Guidance</dt><dd>AI target-guided reconstruction{anchorPositions > 0 && <> · {number(anchorPositions)} Cα anchors</>}
                {" · "}{number(countMetric(run, "distance_restraints"))} distance restraints</dd>
            </>}
            {guidance.mode === "ai_pair_geometry" && <>
              <dt>Guidance</dt><dd>Learned distances and orientations · {number(countMetric(run, "geometry_pairs"))} pairs</dd>
            </>}
            {guidance.mode === "fragment_metric_fusion" && <>
              <dt>Guidance</dt><dd>Screened fragment distances fused with learned geometry</dd>
            </>}
            {guidance.mode === "classical_fallback" && <>
              <dt>Guidance</dt><dd>{typeof guidance.reason === "string" ? `Classical fallback · ${guidance.reason}` : "Classical fallback"}</dd>
            </>}
          </>}
          {liveScore != null && <><dt>{liveScoreLabel}</dt><dd>{number(liveScore)} reduced</dd></>}
          {generation != null && <><dt>Generation</dt><dd>{number(generation)}</dd></>}
          {sweeps != null && <><dt>Completed sweeps</dt><dd>{number(sweeps)}</dd></>}
          {replicas && <><dt>Invalid evaluations</dt><dd>{number(replicas.invalid)}</dd></>}
          {population && (
            <>
              <dt>Population size</dt><dd>{number(population.population_size)}</dd>
              <dt>Worst population score</dt><dd>{number(population.worst_objective)} reduced</dd>
              <dt>Population score variance</dt>
              <dd>{number(population.objective_variance)}{population.objective_variance != null ? " reduced²" : ""}</dd>
              <dt>Wrapped RMS torsion diversity</dt><dd>{number(population.diversity_deg)}°</dd>
              <dt>Offspring evaluated</dt><dd>{number(population.offspring)}</dd>
              <dt>Exact genotype repeats</dt><dd>{number(population.duplicate_genotypes)}</dd>
              <dt>Invalid evaluations</dt><dd>{number(population.invalid)}</dd>
            </>
          )}
          {annealing && temperature != null && <><dt>Final measured T</dt><dd>{number(temperature)} reduced</dd></>}
          {annealing && accepted != null && proposals != null && <><dt>Accepted / proposals</dt><dd>{accepted} / {proposals}</dd></>}
          {annealing && fraction != null && <><dt>Acceptance</dt><dd>{number(fraction * 100)}%</dd></>}
          {annealing && invalid != null && <><dt>Invalid evaluations</dt><dd>{invalid}</dd></>}
        </dl>
        <dl className="run-metrics"><dt>Evaluation cap</dt><dd>{number(run.snapshot.budget.max_evaluations)}</dd>
          <dt>Time cap</dt><dd>{number(run.snapshot.budget.max_wall_ms / 1000)} s</dd></dl>
      </details>
    </>
  );
}

const ramaColors = { favored: "#acd4ad", allowed: "#f1ce8e", outlier: "#eea391", unclassified: "#a5b2d0" };

function TorsionPlot({ analysis }: { analysis: RunAnalysisView }) {
  const points = analysis.residues.flatMap((residue) =>
    residue.phi_deg == null || residue.psi_deg == null ? [] : [{
      phi: residue.phi_deg,
      psi: residue.psi_deg,
      number: residue.number,
      component: residue.component_id,
      category: residue.ramachandran?.region ?? ("unclassified" as const),
    }]);
  if (!points.length) return <p className="muted">No residues with both φ and ψ.</p>;
  const classified = points.filter((point) => point.category !== "unclassified");
  const outliers = classified.filter((point) => point.category === "outlier").length;
  return (
    <figure className="result-plot">
      <figcaption>Ramachandran angles <span className="muted">(°)</span></figcaption>
      <svg viewBox="0 0 214 189" role="img" aria-label="Ramachandran plot of saved backbone torsions">
        <rect x="36" y="10" width="152" height="152" fill="none" stroke="var(--border)" />
        <path d="M112 10V162M36 86H188" stroke="var(--border)" />
        <text x="31" y="16" textAnchor="end">180</text>
        <text x="31" y="89" textAnchor="end">0</text>
        <text x="31" y="162" textAnchor="end">−180</text>
        <text x="36" y="177" textAnchor="middle">−180</text>
        <text x="112" y="177" textAnchor="middle">φ</text>
        <text x="188" y="177" textAnchor="middle">180</text>
        <text x="13" y="104">ψ</text>
        {points.map((point) => (
          <circle key={point.number} cx={36 + (point.phi + 180) * 152 / 360}
            cy={10 + (180 - point.psi) * 152 / 360} r="2.5" fill={ramaColors[point.category]}>
            <title>{point.component} {point.number}: φ {number(point.phi)}°, ψ {number(point.psi)}° ({point.category})</title>
          </circle>
        ))}
      </svg>
      <div className="plot-legend">
        {Object.entries(ramaColors).map(([label, color]) => <span key={label}><i style={{ backgroundColor: color }} />{label}</span>)}
      </div>
      <p className="muted">{points.length} / {analysis.residues.length} defined φ/ψ pairs.
        {classified.length > 0 && ` ${outliers} outliers / ${classified.length} classified.`}</p>
    </figure>
  );
}

function ContactPlot({ analysis }: { analysis: RunAnalysisView }) {
  const size = analysis.sequence.length;
  const cell = 100 / size;
  return (
    <figure className="result-plot contact-plot">
      <figcaption>Cα contacts <span className="muted">(&lt; {analysis.source.contact_cutoff_angstrom} Å)</span></figcaption>
      <svg viewBox="0 0 100 100" role="img" aria-label="Saved backbone contact map">
        <rect x="0.5" y="0.5" width="99" height="99" fill="none" stroke="var(--border)" />
        <path d="M0 0L100 100" stroke="var(--border)" />
        {analysis.contacts.flatMap((contact) => [
          [contact.first_index, contact.second_index], [contact.second_index, contact.first_index],
        ].map(([i, j]) => (
          <rect key={i + ":" + j} x={i * cell} y={j * cell} width={cell} height={cell} fill="#9ec9e5">
            <title>Residues {i + 1}, {j + 1}: {number(contact.distance_angstrom)} Å</title>
          </rect>
        )))}
      </svg>
      <div className="plot-legend"><span><i style={{ backgroundColor: "#9ec9e5" }} />Contact</span><span>Residues 1–{size} on both axes</span></div>
    </figure>
  );
}

function Chemistry({ analysis }: { analysis?: RunAnalysisView }) {
  if (!analysis) return <p className="muted">Backbone diagnostics unavailable.</p>;
  const validation = analysis.validation;
  const bonds = analysis.hydrogen_bonds;
  const unavailable = analysis.source.unavailable;
  return (
    <>
      {analysis.representation === "heavy_atom" && <HeavyAtomChemistry analysis={analysis} />}
      <dl className="run-metrics">
        <dt>Cα radius of gyration</dt><dd>{number(analysis.radius_of_gyration_angstrom)} Å</dd>
        <dt>Cα contacts</dt><dd>{analysis.contacts.length}</dd>
        <dt>Backbone H-bonds</dt><dd>{bonds ? bonds.length : "Unavailable"}</dd>
      </dl>
      {validation ? (
        <details className="workspace-details">
          <summary>Backbone geometry</summary>
          <dl className="run-metrics">
            <dt>Fixed builder checks</dt><dd>{validation.valid ? "Pass" : "Issue"}</dd>
            <dt>Bond / angle checks</dt><dd>{validation.bond_count} / {validation.angle_count}</dd>
            <dt>Peptide planes checked</dt><dd>{validation.peptide_plane_count}</dd>
            <dt>Opposite chirality</dt><dd>{validation.opposite_chirality} / {validation.chiral_centers_checked}</dd>
            <dt>Carbonyl orientation errors</dt><dd>{validation.carbonyl_orientation_errors}</dd>
            <dt>Max bond length error</dt><dd>{number(validation.max_bond_length_error_angstrom)} Å</dd>
            <dt>Max bond angle error</dt><dd>{number(validation.max_bond_angle_error_deg)}°</dd>
            <dt>Max peptide plane error</dt><dd>{number(validation.max_peptide_plane_error_angstrom)} Å</dd>
          </dl>
        </details>
      ) : <p className="muted">Fixed backbone checks unavailable.</p>}
      <TorsionPlot analysis={analysis} />
      <ContactPlot analysis={analysis} />
      {!!bonds?.length && (
        <details className="workspace-details">
          <summary>Hydrogen bond geometry</summary>
          <ul className="hbond-list">
            {bonds.map((bond) => (
              <li key={bond.donor_index + ":" + bond.acceptor_index}>
                {bond.donor_index + 1} → {bond.acceptor_index + 1} · O–N {number(bond.oxygen_nitrogen_angstrom)} Å · O–H {number(bond.oxygen_hydrogen_angstrom)} Å · {number(bond.energy_kcal_mol)} kcal/mol
              </li>
            ))}
          </ul>
        </details>
      )}
      {analysis.representation === "backbone" && <p className="muted">All-atom metrics unavailable for this backbone.</p>}
      <details className="workspace-details">
        <summary>Methods and unavailable metrics</summary>
        <p className="muted">Diagnostics {analysis.source.method_version}. Cα contacts exclude pairs fewer than {analysis.source.min_sequence_separation} residues apart.</p>
        {analysis.source.ramachandran_version && <p className="muted">Ramachandran {analysis.source.ramachandran_version}</p>}
        {analysis.source.hydropathy_scale && <p className="muted">Hydropathy {analysis.source.hydropathy_scale}</p>}
        <ul>{Object.entries(unavailable).map(([key, reason]) => <li key={key}>{reason}</li>)}</ul>
      </details>
    </>
  );
}

export function WorkspaceResults({ run, analysis, hybrid, comparisonContent, referenceSelected }: {
  run: RunView; analysis?: RunAnalysisView; hybrid?: HybridAnalysisView | null; comparisonContent: ReactNode; referenceSelected: boolean;
}) {
  const isHybrid = run.snapshot.algorithm_id === "hybrid";
  const nativeEngine = nativeEngineName(run.snapshot.algorithm_id);
  const elapsed = useRunElapsedMs(run);
  const initial = useInitialObjective(run);
  const [tab, setTab] = useState<ResultTab>(referenceSelected ? "comparison" : "optimizer");
  useEffect(() => { if (referenceSelected) setTab("comparison"); }, [referenceSelected]);
  const tablist = useRef<HTMLDivElement>(null);
  function switchTab(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowLeft": next = (index + resultTabs.length - 1) % resultTabs.length; break;
      case "ArrowRight": next = (index + 1) % resultTabs.length; break;
      case "Home": next = 0; break;
      case "End": next = resultTabs.length - 1; break;
      default: return;
    }
    event.preventDefault();
    setTab(resultTabs[next].key);
    tablist.current?.querySelectorAll("button")[next]?.focus();
  }

  return (
    <>
      <div className="workspace-result-tabs" role="tablist" aria-label="Run results" ref={tablist}>
        {resultTabs.map((item, index) => (
          <button type="button" className="text-action result-tab" key={item.key}
            id={"result-tab-" + item.key} role="tab" aria-label={item.label}
            aria-controls={"result-panel-" + item.key} tabIndex={tab === item.key ? 0 : -1}
            aria-selected={tab === item.key} onClick={() => setTab(item.key)}
            onKeyDown={(event) => switchTab(event, index)}>
            <item.Icon size={20} aria-hidden="true" />
            <span aria-hidden="true" className="result-tab-hint">{item.label}</span>
          </button>
        ))}
      </div>
      {resultTabs.map((item) => (
        <div role="tabpanel" id={"result-panel-" + item.key} key={item.key}
          aria-labelledby={"result-tab-" + item.key} hidden={tab !== item.key}>
          {tab === item.key && (
            <>
              <div className="result-panel-title">
                <h2>{tab === "chemistry" ? "Energy" : item.label}</h2>
                {tab === "optimizer" && !nativeEngine && <Help label="About the reduced score">{isHybrid
                  ? "The six-term backbone objective and three-term packing objective have separate scales."
                  : "The weighted objective uses reduced units for this backbone model."}</Help>}
              </div>
              {tab === "optimizer" && (isHybrid ? <HybridOptimizer run={run} ledger={hybrid} elapsed={elapsed} />
                : nativeEngine ? <NativeOptimizer run={run} engine={nativeEngine} elapsed={elapsed} />
                  : <Optimizer run={run} analysis={analysis} initial={initial} elapsed={elapsed} />)}
              {tab === "chemistry" && <EnergyResults run={run} ledger={hybrid} initial={initial}>
                <Chemistry analysis={analysis} />
              </EnergyResults>}
              {tab === "comparison" && comparisonContent}
            </>
          )}
        </div>
      ))}
    </>
  );
}
