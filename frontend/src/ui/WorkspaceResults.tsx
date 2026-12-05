import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import type { AnnealingTracePointView, GeneticTracePointView, RunAnalysisView, RunView } from "../api.generated";
import { object } from "../parameters";
import { Help } from "./primitives";

const resultTabs = [
  { key: "optimizer", label: "Optimizer", symbol: "trend" },
  { key: "chemistry", label: "Chemistry", symbol: "geometry" },
  { key: "comparison", label: "Comparison", symbol: "compare" },
] as const;
type ResultTab = typeof resultTabs[number]["key"];

const componentNames: Record<string, string> = {
  steric: "Steric",
  mj: "Miyazawa–Jernigan",
  electrostatic: "Electrostatic",
  torsion: "Torsion",
  hbond: "Hydrogen bond",
  solvation: "Solvation",
};

const prettyNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 });

export function number(value: number | null | undefined) {
  return value == null || !Number.isFinite(value) ? "Unavailable" : prettyNumber.format(value);
}

function humanize(value: string) {
  return value.replaceAll("_", " ").replaceAll("-", " ");
}

function countMetric(run: RunView, name: string) {
  const value = object(run.result?.metrics?.[name]).value;
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

type Series<Point> = {
  name: string;
  color: string;
  read: (point: Point) => number | null;
};

const scoreSeries: Series<AnnealingTracePointView>[] = [
  { name: "Current", color: "#9fa5b4", read: (point) => point.current_objective },
  { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
];
const temperatureSeries: Series<AnnealingTracePointView>[] = [
  { name: "Temperature", color: "#9ec9e5", read: (point) => point.temperature },
];
const geneticScoreSeries: Series<GeneticTracePointView>[] = [
  { name: "Best", color: "#f1ce8e", read: (point) => point.best_objective },
  { name: "Mean", color: "#9ec9e5", read: (point) => point.mean_objective },
  { name: "Worst", color: "#9fa5b4", read: (point) => point.worst_objective },
];
const geneticDiversitySeries: Series<GeneticTracePointView>[] = [
  { name: "Mean pairwise wrapped RMS", color: "#acd4ad", read: (point) => point.diversity_deg },
];

function TracePlot<Point extends { evaluations: number }>({ trace, label, unit, series }: {
  trace: Point[]; label: string; unit: string; series: Series<Point>[];
}) {
  let low = Infinity;
  let high = -Infinity;
  for (const point of trace) {
    for (const item of series) {
      const value = item.read(point);
      if (value == null) continue;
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
      <svg viewBox="0 0 280 129" role="img" aria-label={label + " by evaluation"}>
        <path d={`M${left} ${top}V${bottom}H${right}`} fill="none" stroke="var(--border)" />
        <text x={left - 5} y={high === low ? y(high) + 3 : top + 4} textAnchor="end">{number(high)}</text>
        {low !== high && <text x={left - 5} y={bottom} textAnchor="end">{number(low)}</text>}
        <text x={x(minEvaluations)} y="121" textAnchor="middle">{number(minEvaluations)}</text>
        {minEvaluations !== maxEvaluations &&
          <text x={right} y="121" textAnchor="end">{number(maxEvaluations)}</text>}
        {series.map((item) => {
          const points = trace.flatMap((point) => {
            const value = item.read(point);
            return value == null ? [] : [[x(point.evaluations), y(value)] as const];
          });
          if (points.length === 1) {
            return <circle key={item.name} cx={points[0][0]} cy={points[0][1]} r="2" fill={item.color} />;
          }
          return (
            <polyline key={item.name} points={points.map((point) => point.join(",")).join(" ")}
              fill="none" stroke={item.color} strokeWidth="1.5" />
          );
        })}
      </svg>
      <div className="plot-legend">
        {series.map((item) => <span key={item.name}><i style={{ backgroundColor: item.color }} />{item.name}</span>)}
        <span>Evaluations</span>
      </div>
    </figure>
  );
}

function Optimizer({ run, analysis }: { run: RunView; analysis?: RunAnalysisView }) {
  const genetic = run.snapshot.algorithm_id === "ga";
  const trace = genetic ? undefined : analysis?.trace;
  const last = trace?.at(-1);
  const geneticTrace = genetic ? analysis?.genetic_trace : undefined;
  const population = geneticTrace?.at(-1);
  const score = run.result?.objective;
  const progress = run.progress;
  const elapsed = run.elapsed_ms ?? progress?.elapsed_ms;
  const evaluations = run.evaluations ?? progress?.evaluations;
  const proposals = countMetric(run, "proposals");
  const accepted = countMetric(run, "accepted");
  const invalid = countMetric(run, "invalid");
  const temperature = last?.temperature;
  const fraction = countMetric(run, "acceptance_fraction");
  const liveScore = genetic ? population?.mean_objective ?? progress?.current_objective
    : progress?.current_objective ?? last?.current_objective;
  const generation = genetic ? population?.generation ?? progress?.step : undefined;
  return (
    <>
      <dl className="run-metrics">
        <dt>Status</dt><dd className="run-status" role="status">{run.status}</dd>
        {run.cancel_requested && <><dt>Cancellation</dt><dd>Requested</dd></>}
        {progress && <><dt>Stage</dt><dd>{humanize(progress.stage)}</dd></>}
        {evaluations != null && <><dt>Evaluations</dt><dd>{number(evaluations)}</dd></>}
        {elapsed != null && <><dt>Elapsed</dt><dd>{number(elapsed / 1000)} s</dd></>}
        {run.termination && <><dt>Termination</dt><dd>{humanize(run.termination)}</dd></>}
        {run.failure_code && <><dt>Failure</dt><dd>{humanize(run.failure_code)}</dd></>}
        {(score?.total ?? progress?.best_objective) != null &&
          <><dt>Best score</dt><dd>{number(score?.total ?? progress?.best_objective)} reduced</dd></>}
        {liveScore != null &&
          <><dt>{genetic ? "Population mean" : "Current score"}</dt><dd>{number(liveScore)} reduced</dd></>}
        {generation != null && <><dt>Generation</dt><dd>{number(generation)}</dd></>}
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
        {!genetic && temperature != null && <><dt>Final measured T</dt><dd>{number(temperature)} reduced</dd></>}
        {!genetic && accepted != null && proposals != null && <><dt>Accepted / proposals</dt><dd>{accepted} / {proposals}</dd></>}
        {!genetic && fraction != null && <><dt>Acceptance</dt><dd>{number(fraction * 100)}%</dd></>}
        {!genetic && invalid != null && <><dt>Invalid evaluations</dt><dd>{invalid}</dd></>}
      </dl>
      {!!trace?.length && (
        <>
          <TracePlot trace={trace} label="Objective" unit="reduced units" series={scoreSeries} />
          <TracePlot trace={trace} label="Annealing temperature" unit="reduced units" series={temperatureSeries} />
        </>
      )}
      {!!geneticTrace?.length && (
        <>
          <TracePlot trace={geneticTrace} label="Population objective" unit="reduced units" series={geneticScoreSeries} />
          <TracePlot trace={geneticTrace} label="Wrapped torsion diversity" unit="degrees" series={geneticDiversitySeries} />
        </>
      )}
      {analysis && !(genetic ? geneticTrace?.length : trace?.length) && <p className="muted">Saved optimizer trace unavailable.</p>}
      {score && (
        <details className="workspace-details">
          <summary>Score components</summary>
          <table className="score-table">
            <caption>Reduced score components</caption>
            <thead><tr><th scope="col">Term</th><th scope="col">Raw</th><th scope="col">Weighted</th></tr></thead>
            <tbody>
              {Object.entries(score.weighted_components).map(([name, value]) => (
                <tr key={name}>
                  <th scope="row">{componentNames[name] ?? humanize(name)}</th>
                  <td>{number(score.raw_components[name])}</td><td>{number(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">Score version {run.snapshot.science.score}</p>
        </details>
      )}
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
      <p className="muted">All-atom metrics unavailable for this backbone.</p>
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

function TabIcon({ symbol }: { symbol: typeof resultTabs[number]["symbol"] }) {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {symbol === "trend" && <path d="M3 4v16h18M6 8l5 6 4-4 5 5" />}
      {symbol === "geometry" && <><path d="m6 7 6 10 6-10Z" /><circle cx="6" cy="7" r="2" /><circle cx="18" cy="7" r="2" /><circle cx="12" cy="17" r="2" /></>}
      {symbol === "compare" && <><circle cx="9" cy="12" r="6" /><circle cx="15" cy="12" r="6" /></>}
    </svg>
  );
}

export function WorkspaceResults({ run, analysis }: { run: RunView; analysis?: RunAnalysisView }) {
  const [tab, setTab] = useState<ResultTab>("optimizer");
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
            <TabIcon symbol={item.symbol} />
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
                <h2>{item.label}</h2>
                {tab === "optimizer" && <Help label="About the reduced score">The weighted objective uses reduced units for this backbone model.</Help>}
              </div>
              {tab === "optimizer" && <Optimizer run={run} analysis={analysis} />}
              {tab === "chemistry" && <Chemistry analysis={analysis} />}
              {tab === "comparison" && <p className="muted">No reference structure available for this run.</p>}
            </>
          )}
        </div>
      ))}
    </>
  );
}
