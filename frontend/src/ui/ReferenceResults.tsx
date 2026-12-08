import type { CSSProperties } from "react";
import type { RunReferenceView } from "../api.generated";
import { modelStages } from "./hybrid-stages";
import { ResidueProfile } from "./reference-plots";
import { Help } from "./primitives";
import { number } from "./workspace-plots";
import { MetricGrid } from "./results-presentation";
import "./comparison-results.css";
import type { useRunReference } from "./use-run-reference";

type Reference = NonNullable<RunReferenceView["reference"]>;
type Comparison = NonNullable<RunReferenceView["comparison"]>;
type ReferenceStatus = ReturnType<typeof useRunReference>;

export function ReferenceModelStatus({ state, retry }: ReferenceStatus) {
  if (state.status === "loading") return <p role="status">Loading AI reference…</p>;
  if (state.status === "error") return <>
    <p role="alert">AI reference could not be loaded.</p>
    <button type="button" className="text-action" onClick={() => retry()}>Retry reference</button>
  </>;
  if (state.status !== "loaded") return null;
  const { data, paused } = state;
  if (data.status === "pending" || data.status === "not_requested") return <>
    <p role="status">{paused ? "AI reference is still pending." : "Preparing AI reference…"}</p>
    {paused && <button type="button" className="text-action" onClick={() => retry()}>Check reference</button>}
  </>;
  if (data.status === "unavailable") {
    const reason = data.reason === "sequence_limit" ? "AI reference exceeds the provider's supported sequence length."
      : data.reason === "provider_invalid_result" ? "The provider did not return a valid exact-sequence model."
        : data.reason === "esmfold_timeout" ? "ESMFold timed out after automatic retries. Try again later."
          : data.reason === "esmfold_unavailable" ? "ESMFold is currently unavailable. Try again later."
            : data.reason === "provider_timeout" ? "The AI reference request timed out."
              : data.reason === "provider_unavailable" ? "The AI reference provider is unavailable."
                : "AI reference unavailable.";
    return <>
      <p role="status">{reason}</p>
      {data.retryable && <button type="button" className="text-action" onClick={() => retry(true)}>Retry reference</button>}
    </>;
  }
  return <p className="muted">AI reference model unavailable.</p>;
}

function fraction(value: number | null | undefined) {
  return value == null || !Number.isFinite(value) ? "Unavailable" : number(value * 100) + "%";
}

function ContactAgreement({ contacts }: { contacts: Comparison["contacts_ca"] }) {
  const measurements = [
    { label: "Precision", value: contacts.precision, explanation: "Fraction of ProteinLab contacts also present in the reference." },
    { label: "Recall", value: contacts.recall, explanation: "Fraction of reference contacts recovered by ProteinLab." },
    { label: "F1", value: contacts.f1, explanation: "Harmonic mean of contact precision and recall." },
  ];
  return (
    <section className="comparison-contacts" aria-label="Contact agreement">
      <h3>Contact agreement <Help label="About contact agreement">Higher precision, recall and F1 mean stronger agreement with reference contacts, not experimentally verified accuracy.</Help></h3>
      {measurements.map(({ label, value, explanation }) => {
        const available = value != null && Number.isFinite(value);
        return <div className="comparison-contact-row" key={label} title={explanation}>
          <span>{label}</span><strong>{fraction(value)}</strong>
          <div className="comparison-contact-track" role={available ? "meter" : undefined}
            aria-label={"Contact " + label.toLowerCase()} aria-valuemin={available ? 0 : undefined}
            aria-valuemax={available ? 1 : undefined} aria-valuenow={available ? value : undefined}
            aria-valuetext={available ? fraction(value) : undefined}>
            {available && <span style={{ "--comparison-fraction": Math.min(1, Math.max(0, value)) } as CSSProperties} />}
          </div>
        </div>;
      })}
    </section>
  );
}

function Agreement({ comparison, reference }: { comparison: Comparison; reference: Reference }) {
  const { correspondence, superposition, lddt_ca: lddt, contacts_ca: contacts, tm_score: tm } = comparison;
  return (
    <>
      <div className="comparison-context">
        <span className="muted">{modelStages[comparison.stage]}</span>
        <Help label="About reference agreement">Agreement compares ProteinLab with an independent predicted structure. It is not experimentally verified accuracy. Short proteins have no universal TM-score or RMSD accuracy threshold.</Help>
      </div>
      <MetricGrid items={[
        { label: "Aligned Cα RMSD", value: superposition ? number(superposition.rmsd_angstrom) + " Å" : "Unavailable", hint: "↓ lower · after rigid alignment" },
        { label: "TM-score", value: number(tm?.score), hint: "↑ higher · reference normalized" },
        { label: "Cα lDDT", value: number(lddt.score), hint: "↑ higher · local distances, 0–1" },
        { label: "Sequence identity", value: fraction(correspondence.sequence_identity), hint: "Identity of aligned residues" },
      ]} />
      <ContactAgreement contacts={contacts} />
      {lddt.score == null ? <p className="muted">Per-residue Cα lDDT unavailable.</p> :
        <ResidueProfile label="Cα lDDT" unit="0–1" values={lddt.scores_by_reference_residue} upper={1} />}
      <ReferenceConfidence reference={reference} />
      <details className="workspace-details">
        <summary>Mapping and methods</summary>
        <dl className="run-metrics">
          <dt>Paired Cα</dt><dd>{correspondence.ca_pairs.length}</dd>
          <dt>Model Cα coverage</dt><dd>{fraction(correspondence.model_coverage)}</dd>
          <dt>Reference Cα coverage</dt><dd>{fraction(correspondence.reference_coverage)}</dd>
          <dt>Aligned model coverage</dt><dd>{fraction(correspondence.aligned_model_coverage)}</dd>
          <dt>Aligned reference coverage</dt><dd>{fraction(correspondence.aligned_reference_coverage)}</dd>
          <dt>Corresponding residues</dt><dd>{correspondence.residue_pairs.length}</dd>
          <dt>Identical residues</dt><dd>{correspondence.identical_residues}</dd>
          <dt>Model / reference length</dt><dd>{correspondence.model_length} / {correspondence.reference_length}</dd>
          <dt>Resolved model / reference Cα</dt><dd>{correspondence.model_resolved_ca} / {correspondence.reference_resolved_ca}</dd>
          <dt>lDDT reference pair radius</dt><dd>{lddt.inclusion_radius_angstrom} Å</dd>
          <dt>lDDT distance thresholds</dt><dd>{lddt.thresholds_angstrom.map(number).join(", ")} Å</dd>
          <dt>lDDT minimum separation</dt><dd>{lddt.minimum_reference_index_separation} residues</dd>
          <dt>Eligible lDDT pairs</dt><dd>{lddt.eligible_pairs}</dd>
          <dt>Observed model pairs</dt><dd>{lddt.observed_model_pairs}</dd>
          <dt>Passed lDDT threshold tests</dt><dd>{lddt.passed_threshold_tests}</dd>
          <dt>Contact cutoff</dt><dd>&lt; {contacts.cutoff_angstrom} Å</dd>
          <dt>Contact minimum separation</dt><dd>{contacts.minimum_sequence_separation} residues</dd>
          <dt>Eligible contact pairs</dt><dd>{contacts.eligible_pairs}</dd>
          <dt>Contact TP / FP / FN</dt><dd>{contacts.true_positives} / {contacts.false_positives} / {contacts.false_negatives}</dd>
        </dl>
        <p className="muted">Comparison {comparison.method_version} · coordinates {comparison.model_coordinate_format.toUpperCase()}</p>
        {superposition && <p className="muted">Aligned RMSD uses the saved rigid Cα superposition.</p>}
        {tm ? <p className="muted">US-align {tm.tool_version} · reference normalization length {tm.normalized_reference_length}</p>
          : comparison.tm_score_unavailable && <p className="muted">{comparison.tm_score_unavailable}</p>}
        <p className="muted">Model structure SHA-256 {comparison.model_structure_sha256}</p>
        <table className="score-table">
          <caption>Aligned residue mapping (zero-based indices)</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">Reference</th></tr></thead>
          <tbody>{correspondence.residue_pairs.map(([model, reference], index) =>
            <tr key={index}><td>{model}</td><td>{reference}</td></tr>)}</tbody>
        </table>
      </details>
    </>
  );
}

function ReferenceConfidence({ reference }: { reference: Reference }) {
  return <>
    <section className="comparison-confidence" aria-label="AI reference confidence">
      <h3>AI reference confidence <Help label="About AI reference confidence">pLDDT describes confidence in {reference.model}, not ProteinLab accuracy or structural agreement.</Help></h3>
      {reference.ca_plddt?.length ? <ResidueProfile label="Cα pLDDT" unit="0–100" values={reference.ca_plddt} upper={100} />
        : <p className="muted">pLDDT unavailable.</p>}
    </section>
    <p>Reference source: {reference.source_url.startsWith("https://")
      ? <a className="text-action" href={reference.provider === "esmfold" ? "https://esmatlas.com/about" : reference.source_url} target="_blank" rel="noreferrer">{reference.model}</a>
      : reference.model}</p>
  </>;
}

export function ReferenceResults({ reference, comparison, foldPending, retryComparison }: {
  reference: Reference;
  comparison?: Comparison | null;
  foldPending?: boolean;
  retryComparison?: () => void;
}) {
  return (
    <>
      <h3 className="comparison-producer">{reference.model}</h3>
      {comparison ? <Agreement comparison={comparison} reference={reference} /> : <>
        <p className="muted" role="status">{foldPending ? "Waiting for the folded structure to compare."
          : comparison === undefined ? "Loading agreement…" : "Agreement unavailable for this model."}</p>
        <ReferenceConfidence reference={reference} />
      </>}
      {retryComparison && <button type="button" className="text-action" onClick={retryComparison}>Retry agreement</button>}
    </>
  );
}
