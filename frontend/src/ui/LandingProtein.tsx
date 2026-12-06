import { useEffect, useRef, useState } from "react";
import { apiRoutes } from "../api.generated";
import type { EntryView, RunReferenceView, RunView } from "../api.generated";
import { loadResource, resourcePath } from "../api";

import type { WorkspaceModel } from "./workspace-molstar";

export type LandingStructure = { model: WorkspaceModel; label: string; runId: string };

// Read existing outputs only. This path never submits a fold or requests an AI prediction.
export function useLandingStructure() {
  const [source, setSource] = useState<LandingStructure>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function choose() {
      const examples = await loadResource<EntryView[]>(apiRoutes.listEntries.path + "?source=example&limit=50", controller);
      if (examples.status !== "ready") throw new Error("Examples unavailable");
      const entries = [...examples.data];
      const start = Math.floor(Math.random() * entries.length);
      for (let offset = 0; offset < entries.length && !controller.signal.aborted; offset++) {
        const entry = entries[(start + offset) % entries.length];
        const history = await loadResource<RunView[]>(resourcePath(apiRoutes.listEntryRuns.path, "entry_id", entry.id) + "?limit=50", controller);
        if (history.status !== "ready") continue;
        // Cached references only: GET never asks a provider to generate a prediction.
        const completed = history.data.filter((run) => run.status === "completed")
          .sort((a, b) => Number(["rosetta", "rosetta-cm"].includes(a.snapshot.algorithm_id)) - Number(["rosetta", "rosetta-cm"].includes(b.snapshot.algorithm_id)));
        for (const run of completed) {
          const cached = await loadResource<RunReferenceView>(resourcePath(apiRoutes.getRunReference.path, "run_id", run.id), controller);
          if (controller.signal.aborted) return;
          if (cached.status !== "ready" || cached.data.status !== "ready" || !cached.data.reference) continue;
          const reference = cached.data.reference;
          if (reference.residues.length < 3) continue;
          const model: WorkspaceModel = { sequence: reference.sequence, format: reference.format,
            structureText: reference.structure_text, representation: "reference",
            residues: reference.residues.map((residue) => ({ ...residue, chain_id: reference.chain_id })),
            atomicBonds: reference.atomic_bonds, confidence: reference.ca_plddt };
          setSource({ model, label: entry.title, runId: run.id });
          return;
        }
      }
      if (!controller.signal.aborted) setFailed(true);
    }
    void choose().catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);
  return { source, failed };
}

export function LandingProtein({ source }: { source?: LandingStructure }) {
  const host = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [awake, setAwake] = useState(!document.hidden);
  const [status, setStatus] = useState("loading");
  useEffect(() => {
    if (!host.current) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(host.current);
    const visibility = () => setAwake(!document.hidden);
    document.addEventListener("visibilitychange", visibility);
    return () => { observer.disconnect(); document.removeEventListener("visibilitychange", visibility); };
  }, []);
  useEffect(() => {
    if (!source || !visible || !awake || !host.current) return;
    const controller = new AbortController();
    let dispose: (() => void) | undefined;
    setStatus("loading");
    const target = document.createElement("div");
    target.className = "landing-canvas";
    host.current.append(target);
    const element = document.createElement("canvas");
    target.append(element);
    void import("./workspace-molstar").then(async ({ createWorkspaceViewer }) => {
      if (controller.signal.aborted) return;
      const viewer = await createWorkspaceViewer(target, element, (lost) => { if (lost && !controller.signal.aborted) setStatus("unavailable"); }, controller.signal, undefined, true);
      if (controller.signal.aborted) { viewer.dispose(); return; }
      dispose = viewer.dispose;
      try {
        await viewer.load(source.model, { representation: "cartoon", coloring: "sequence" }, controller.signal);
        if (controller.signal.aborted) return;
        const reduced = matchMedia("(prefers-reduced-motion: reduce)");
        const motion = () => viewer.setPresentationSpin(!reduced.matches);
        motion();
        reduced.addEventListener("change", motion);
        dispose = () => { reduced.removeEventListener("change", motion); viewer.dispose(); };
        setStatus("ready");
      } catch (error) { viewer.dispose(); throw error; }
    }).catch(() => { if (!controller.signal.aborted) setStatus("unavailable"); });
    return () => { controller.abort(); dispose?.(); target.remove(); };
  }, [source, visible, awake]);
  return <div className="landing-protein" ref={host} data-state={status} data-renderer="molstar" aria-hidden="true">
  </div>;
}
