import { useEffect, useRef, useState } from "react";
import type { ResidueChemistryView } from "../api.generated";
import { Help } from "./primitives";
import type { ResidueViewer } from "./residue-molstar";
import "./ResidueMolecule.css";

export function ResidueMolecule({ residue }: { residue: ResidueChemistryView }) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [viewer, setViewer] = useState<ResidueViewer>();
  const [unavailable, setUnavailable] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [model, setModel] = useState<{ residue: ResidueChemistryView; ready: boolean }>();
  const currentModel = model?.residue === residue ? model : undefined;
  const ready = !!currentModel?.ready && !contextLost;
  const failed = unavailable || contextLost || currentModel?.ready === false;

  useEffect(() => {
    if (!host.current || !canvas.current) return;
    const parent = host.current;
    const element = canvas.current;
    const controller = new AbortController();
    let mountedViewer: ResidueViewer | undefined;

    async function initialize() {
      try {
        const { createResidueViewer } = await import("./residue-molstar");
        controller.signal.throwIfAborted();
        mountedViewer = await createResidueViewer(parent, element, setContextLost, controller.signal);
        if (controller.signal.aborted) mountedViewer.dispose();
        else setViewer(mountedViewer);
      } catch {
        if (!controller.signal.aborted) setUnavailable(true);
      }
    }

    void initialize();
    return () => {
      controller.abort();
      mountedViewer?.dispose();
    };
  }, []);

  useEffect(() => {
    if (!viewer) return;
    const controller = new AbortController();
    void viewer.load(residue, controller.signal).then(
      () => { if (!controller.signal.aborted) setModel({ residue, ready: true }); },
      () => { if (!controller.signal.aborted) setModel({ residue, ready: false }); },
    );
    return () => controller.abort();
  }, [residue, viewer]);

  const source = residue.ideal_coordinate_source;
  const coordinateSource = source && source !== "?" && source !== "." ? ` Coordinate generator: ${source}.` : "";
  const charge = residue.component_charge > 0 ? `+${residue.component_charge}` : residue.component_charge;
  return (
    <figure className="residue-molecule">
      <div className="residue-molecule-stage">
        <div ref={host} className="residue-molecule-host" aria-hidden={!ready}>
          <canvas ref={canvas} role="img" aria-label={`3D CCD ${residue.component_id} free component`} />
        </div>
        {!ready && (
          <p className="muted residue-molecule-status" role="status">
            {failed ? "3D component unavailable." : "Loading 3D component…"}
          </p>
        )}
      </div>
      <figcaption className="residue-molecule-caption field-label">
        <span>CCD free component · {residue.component_formula} · charge {charge}</span>
        <Help label="About the CCD free component">
          Ideal wwPDB coordinates in ångströms with explicit hydrogens. Formula and formal charge describe the CCD state.
          Solution pH is unspecified.
          {coordinateSource} Drag to rotate. Scroll or pinch to zoom.
        </Help>
      </figcaption>
    </figure>
  );
}
