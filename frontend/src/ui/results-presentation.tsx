import type { ReactNode } from "react";
import { useEffect, useState } from "react";
import type { Objective, RunView } from "../api.generated";
import { apiRoutes } from "../api.generated";
import { resourcePath } from "../api";
import { number } from "./workspace-plots";
import { Help } from "./primitives";
import "./results-presentation.css";

export { scoreReduction } from "./score-reduction";
import { scoreReduction } from "./score-reduction";

export function MetricGrid({ items }: { items: Array<{ label: string; value: ReactNode; hint?: string }> }) {
  return <dl className="science-metrics">{items.map((item) => <div key={item.label}>
    <dt>{item.label}{item.hint && <Help label={"About " + item.label}>{item.hint}</Help>}</dt>
    <dd>{item.value}</dd>
  </div>)}</dl>;
}

export function ScoreComparison({ initial, best, label = "Backbone score", resultLabel = "Best" }: {
  initial?: number | null; best?: number | null; label?: string; resultLabel?: string;
}) {
  const maximum = Math.max(Math.abs(initial ?? 0), Math.abs(best ?? 0));
  return <figure className="science-score-comparison" aria-label={label + " comparison"}>
    <figcaption>{label}<Help label="About score comparison">Lower is better for this objective. Bars share a zero baseline, with negative scores to the left and positive scores to the right. Signed values are shown alongside.</Help></figcaption>
    {[{ label: "Initial", value: initial }, { label: resultLabel, value: best }].map((item) => <div key={item.label}>
      <span>{item.label}</span><span className="science-score-track"><i style={{ width: `${maximum && item.value != null ? Math.abs(item.value) / maximum * 50 : 0}%`, left: `${item.value != null && item.value < 0 && maximum ? 50 - Math.abs(item.value) / maximum * 50 : 50}%` }} /></span>
      <strong>{number(item.value)}</strong>
    </div>)}
  </figure>;
}

export function Reduction({ initial, best }: { initial?: number | null; best?: number | null }) {
  const value = scoreReduction(initial, best);
  return <>{value == null ? "Unavailable" : number(value) + "%"}</>;
}

// Read the already saved solver summary; no prediction or rescoring is requested.
export function useInitialObjective(run: RunView) {
  const artifact = run.snapshot.algorithm_id !== "hybrid"
    ? run.result?.artifacts.find((item) => item.kind === "metrics" && item.format === "json") : undefined;
  const path = artifact && resourcePath(resourcePath(apiRoutes.downloadArtifact.path, "run_id", run.id), "artifact_id", artifact.id);
  const [saved, setSaved] = useState<{ path: string; objective: Objective }>();
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    void fetch(path, { signal: controller.signal, cache: "no-store" }).then(async (response) => {
      if (!response.ok) return;
      const data = await response.json();
      const score = data?.initial_objective;
      if (!controller.signal.aborted && typeof score?.total === "number" && Number.isFinite(score.total) &&
          typeof score.units === "string" && score.raw_components && score.weighted_components) {
        setSaved({ path, objective: score as Objective });
      }
    }).catch(() => {});
    return () => controller.abort();
  }, [path]);
  return saved?.path === path ? saved?.objective : undefined;
}

export function StageBars({ stages }: { stages: Array<{ label: string; elapsed: number | null | undefined; evaluations: number | null | undefined }> }) {
  const max = Math.max(0, ...stages.map((stage) => stage.elapsed ?? 0));
  return <figure className="science-stages">
    <figcaption>Execution stages <span className="muted">· time / evaluations</span></figcaption>
    {stages.map((stage) => <div className="science-stage" key={stage.label}>
      <div><span>{stage.label}</span><small>{stage.elapsed == null ? "Unavailable" : number(stage.elapsed / 1000) + " s"} · {number(stage.evaluations)} eval.</small></div>
      <div className="science-stage-track"><i style={{ width: `${max ? (stage.elapsed ?? 0) / max * 100 : 0}%` }} /></div>
    </div>)}
  </figure>;
}
