import type { RunReferenceView } from "../api.generated";
import { modelStages } from "./hybrid-stages";
import { AlignedErrorPlot, ResidueProfile } from "./reference-plots";
import { Help } from "./primitives";
import { number } from "./workspace-plots";
import type { useRunReference } from "./use-run-reference";

type Reference = NonNullable<RunReferenceView["reference"]>;
type Comparison = NonNullable<RunReferenceView["comparison"]>;
type ReferenceStatus = ReturnType<typeof useRunReference>;

export function ReferenceModelStatus({ state, retry }: ReferenceStatus) {
  if (state.status === "waiting") return <p className="muted">AI comparison will start after a completed fold.</p>;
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
    const reason = data.reason === "sequence_limit" ? "AI reference requires at most 50 residues."
      : data.reason === "provider_invalid_result" ? "The provider did not return a valid exact-sequence model."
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
  return value == null ? "Unavailable" : number(value * 100) + "%";
}

function Agreement({ comparison }: { comparison: Comparison }) {
  const { correspondence, superposition, lddt_ca: lddt, contacts_ca: contacts, tm_score: tm } = comparison;
  return (
    <>
      <div className="result-panel-title">
        <h2>Agreement</h2>
        <Help label="About reference agreement">These metrics compare the saved ProteinLab model with an independent predicted structure.</Help>
      </div>
      <p className="muted">{modelStages[comparison.stage]}</p>
      <dl className="run-metrics">
        <dt>Paired Cα</dt><dd>{correspondence.ca_pairs.length}</dd>
        <dt>Model Cα coverage</dt><dd>{fraction(correspondence.model_coverage)}</dd>
        <dt>Reference Cα coverage</dt><dd>{fraction(correspondence.reference_coverage)}</dd>
        <dt>Sequence identity</dt><dd>{fraction(correspondence.sequence_identity)}</dd>
        <dt>Aligned Cα RMSD</dt><dd>{superposition ? number(superposition.rmsd_angstrom) + " Å" : "Unavailable"}</dd>
        <dt>Reference-normalized TM-score</dt><dd>{number(tm?.score)}</dd>
        <dt>Cα lDDT</dt><dd>{number(lddt.score)}</dd>
        <dt>Cα contact precision</dt><dd>{fraction(contacts.precision)}</dd>
        <dt>Cα contact recall</dt><dd>{fraction(contacts.recall)}</dd>
        <dt>Cα contact F1</dt><dd>{fraction(contacts.f1)}</dd>
      </dl>
      {lddt.score == null ? <p className="muted">Per-residue Cα lDDT unavailable.</p> :
        <ResidueProfile label="Cα lDDT" unit="0–1" values={lddt.scores_by_reference_residue} upper={1} />}
      <details className="workspace-details">
        <summary>Mapping and methods</summary>
        <dl className="run-metrics">
          <dt>Corresponding residues</dt><dd>{correspondence.residue_pairs.length}</dd>
          <dt>Model / reference length</dt><dd>{correspondence.model_length} / {correspondence.reference_length}</dd>
          <dt>lDDT reference pair radius</dt><dd>{lddt.inclusion_radius_angstrom} Å</dd>
          <dt>Eligible lDDT pairs</dt><dd>{lddt.eligible_pairs}</dd>
          <dt>Observed model pairs</dt><dd>{lddt.observed_model_pairs}</dd>
          <dt>Contact cutoff</dt><dd>&lt; {contacts.cutoff_angstrom} Å</dd>
          <dt>Contact minimum separation</dt><dd>{contacts.minimum_sequence_separation} residues</dd>
          <dt>Contact TP / FP / FN</dt><dd>{contacts.true_positives} / {contacts.false_positives} / {contacts.false_negatives}</dd>
        </dl>
        <p className="muted">Comparison {comparison.method_version} · coordinates {comparison.model_coordinate_format.toUpperCase()}</p>
        {tm ? <p className="muted">US-align {tm.tool_version} · reference normalization length {tm.normalized_reference_length}</p>
          : comparison.tm_score_unavailable && <p className="muted">{comparison.tm_score_unavailable}</p>}
      </details>
    </>
  );
}

export function ReferenceResults({ reference, comparison, retryComparison }: {
  reference: Reference;
  comparison?: Comparison | null;
  retryComparison?: () => void;
}) {
  const plddt = reference.ca_plddt;
  return (
    <>
      <h2>{reference.model}</h2>
      {comparison ? <Agreement comparison={comparison} /> :
        <p className="muted" role="status">{comparison === undefined ? "Loading agreement…" : "Agreement unavailable for this model."}</p>}
      {retryComparison && <button type="button" className="text-action" onClick={retryComparison}>Retry agreement</button>}
      <details className="workspace-details" open>
        <summary>Reference confidence</summary>
        {plddt?.length ? <ResidueProfile label="Cα pLDDT" unit="0–100" values={plddt} upper={100} />
          : <p className="muted">pLDDT unavailable.</p>}
        {reference.pae_angstrom?.length ? <AlignedErrorPlot matrix={reference.pae_angstrom} />
          : <p className="muted">PAE unavailable from this reference.</p>}
      </details>
      <details className="workspace-details">
        <summary>Reference source</summary>
        <dl className="run-metrics">
          <dt>Provider</dt><dd>{reference.provider === "afdb" ? "AlphaFold DB" : "ESMFold"}</dd>
          <dt>Model ID</dt><dd>{reference.model_id}</dd>
          <dt>Model version</dt><dd>{reference.model_version}</dd>
          {reference.record_version != null && <><dt>Database record revision</dt><dd>{reference.record_version}</dd></>}
          <dt>Retrieved</dt><dd>{new Date(reference.retrieved_at).toLocaleDateString()}</dd>
          <dt>Chain</dt><dd>{reference.chain_id}</dd>
          {reference.confidence_source && <><dt>Confidence source</dt><dd>{reference.confidence_source.replaceAll("_", " ")}</dd></>}
        </dl>
        {reference.source_url.startsWith("https://") && (
          <a className="text-action" href={reference.source_url} target="_blank" rel="noreferrer">Open prediction source</a>
        )}
      </details>
    </>
  );
}
