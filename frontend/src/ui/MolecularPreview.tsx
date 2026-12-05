import { useEffect, useEffectEvent, useState } from "react";
import { useInitialPreview } from "../api";
import type { PreviewView } from "../api.generated";
import { previewModel } from "./preview-model";
import { useWorkspaceViewer } from "./RunMolecule";
import type { WorkspaceViewer } from "./workspace-molstar";

export function MolecularPreview({ sequence, selectedIndex, onSelectIndex }: {
  sequence: string;
  selectedIndex: number | null;
  onSelectIndex: (index: number | null) => void;
}) {
  const { resource, retry } = useInitialPreview(sequence);
  const preview = resource.status === "ready" ? resource.data : undefined;
  const [started, setStarted] = useState(false);
  const [model, setModel] = useState<{ preview: PreviewView; ready: boolean }>();
  const [selectedAtomCount, setSelectedAtomCount] = useState(0);
  const selected = selectedIndex == null ? undefined : preview?.residues[selectedIndex];
  const current = model?.preview === preview ? model : undefined;
  const { host, element, viewer, unavailable } = useWorkspaceViewer((pick) => {
    if (current?.ready && !unavailable) onSelectIndex(pick?.index ?? null);
  }, undefined, started);
  const ready = Boolean(current?.ready && !unavailable);
  const heavy = preview?.representation === "heavy_atom";
  const invalid = resource.status === "error" ? resource.invalid : undefined;
  const load = useEffectEvent((instance: WorkspaceViewer, data: PreviewView, signal: AbortSignal) =>
    instance.load(previewModel(data), { representation: "ball-and-stick", coloring: "element" }, signal, { previewOnly: true }));

  useEffect(() => { if (preview) setStarted(true); }, [preview]);

  useEffect(() => {
    if (!viewer || !preview) return;
    const controller = new AbortController();
    void load(viewer, preview, controller.signal).then(
      () => { if (!controller.signal.aborted) setModel({ preview, ready: true }); },
      () => { if (!controller.signal.aborted) setModel({ preview, ready: false }); },
    );
    return () => controller.abort();
  }, [viewer, preview]);

  useEffect(() => {
    if (ready && viewer) setSelectedAtomCount(viewer.select(selected?.index ?? null, selected?.index ?? null));
  }, [ready, selected, viewer]);

  return (
    <section className="molecular-preview" aria-label="Initial molecular preview" hidden={resource.status === "empty"}
      onKeyDown={(event) => {
        if (event.key === "Escape" && selectedIndex != null) onSelectIndex(null);
      }}>
      {resource.status === "loading" && <p className="preview-message muted" role="status">Preparing preview…</p>}
      {resource.status === "error" && (
        <div className="preview-message">
          <p role="status">{invalid || "Preview unavailable."}</p>
          {!invalid && <button type="button" className="text-action" onClick={retry}>Retry preview</button>}
        </div>
      )}
      {preview && !ready && <p className="preview-message muted" role="status">
        {unavailable || current?.ready === false ? "3D preview unavailable." : "Loading 3D preview…"}
      </p>}
      <div className="preview-toolbar" hidden={!ready}>
        <div>
          <h2>Initial model</h2>
          <p className="muted">{heavy ? "Reconstructed heavy atoms · Hydrogens implicit" : "Backbone"}</p>
          {preview?.heavy_unavailable === "proline_ring_closure" && <p className="muted">Heavy preview unavailable for this proline ring geometry.</p>}
        </div>
        <p className="muted preview-selection" role="status">
          {selected && `Chain ${selected.chain_id} · ${selected.component_id} ${selected.number}`}
          {selected && selectedAtomCount > 0 && ` · ${selectedAtomCount} atoms selected`}
        </p>
        <button className="text-action" type="button" onClick={() => viewer?.fit()}>Fit view</button>
      </div>
      {started && <div ref={host} className="preview-canvas" data-visible={ready} aria-hidden={!ready}>
        <canvas ref={element} role="img" tabIndex={ready ? 0 : -1}
          aria-label={heavy ? "3D initial heavy atoms" : "3D initial backbone"} />
      </div>}
    </section>
  );
}
