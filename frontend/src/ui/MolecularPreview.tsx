import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { useInitialPreview } from "../api";
import type { PreviewView } from "../api.generated";
import type { PreviewViewer } from "./preview-molstar";

export function MolecularPreview({ sequence }: { sequence: string }) {
  const { resource, retry } = useInitialPreview(sequence);
  const preview = resource.status === "ready" ? resource.data : undefined;
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const [started, setStarted] = useState(false);
  const [viewer, setViewer] = useState<PreviewViewer>();
  const [viewerUnavailable, setViewerUnavailable] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [model, setModel] = useState<{ preview: PreviewView; ready: boolean }>();
  const [selection, setSelection] = useState<{ preview: PreviewView; index: number | null }>();
  const selected = selection && selection.preview === preview ? selection.index : null;
  const modelIsCurrent = model && model.preview === preview;
  const ready = !!(modelIsCurrent && model.ready && !contextLost);

  useEffect(() => {
    if (preview) setStarted(true);
  }, [preview]);

  useEffect(() => {
    if (!started || !host.current || !canvas.current) return;
    const element = canvas.current;
    const parent = host.current;
    const controller = new AbortController();
    let mountedViewer: PreviewViewer | undefined;

    async function initialize() {
      try {
        const { createPreviewViewer } = await import("./preview-molstar");
        controller.signal.throwIfAborted();
        mountedViewer = await createPreviewViewer(
          parent, element,
          (source, index) => setSelection({ preview: source, index }),
          setContextLost,
          controller.signal,
        );
        if (controller.signal.aborted) mountedViewer.dispose();
        else setViewer(mountedViewer);
      } catch {
        if (!controller.signal.aborted) setViewerUnavailable(true);
      }
    }

    void initialize();
    return () => {
      controller.abort();
      mountedViewer?.dispose();
    };
  }, [started]);

  useEffect(() => {
    if (!viewer || !preview) return;
    const controller = new AbortController();
    void viewer.load(preview, controller.signal).then(
      () => { if (!controller.signal.aborted) setModel({ preview, ready: true }); },
      () => { if (!controller.signal.aborted) setModel({ preview, ready: false }); },
    );
    return () => controller.abort();
  }, [viewer, preview]);

  useEffect(() => {
    if (!ready || !viewer || !preview) return;
    viewer.select(preview, selected);
    if (selected == null) return;
    const row = strip.current;
    const button = row?.children[selected];
    if (!row || !(button instanceof HTMLElement)) return;
    if (button.offsetLeft < row.scrollLeft) row.scrollLeft = button.offsetLeft;
    const end = button.offsetLeft + button.offsetWidth;
    if (end > row.scrollLeft + row.clientWidth) row.scrollLeft = end - row.clientWidth;
  }, [preview, ready, selected, viewer]);

  function chooseByKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (!preview) return;
    let next: number;
    switch (event.key) {
      case "ArrowLeft": next = Math.max(0, index - 1); break;
      case "ArrowRight": next = Math.min(preview.residues.length - 1, index + 1); break;
      case "Home": next = 0; break;
      case "End": next = preview.residues.length - 1; break;
      default: return;
    }
    event.preventDefault();
    setSelection({ preview, index: next });
    const button = strip.current?.children[next];
    if (button instanceof HTMLButtonElement) button.focus({ preventScroll: true });
  }

  const residue = preview && selected != null ? preview.residues[selected] : undefined;
  const invalid = resource.status === "error" ? resource.invalid : undefined;
  const unavailable = viewerUnavailable || contextLost || (modelIsCurrent && !model.ready);

  return (
    <section className="molecular-preview" aria-label="Initial backbone preview"
      hidden={resource.status === "empty"}
      onKeyDown={(event) => {
        if (event.key === "Escape" && preview && selected != null) {
          setSelection({ preview, index: null });
        }
      }}>
      {resource.status === "loading" && <p className="preview-message muted" role="status">Preparing preview…</p>}
      {resource.status === "error" && (
        <div className="preview-message">
          <p role="status">{invalid || "Preview unavailable."}</p>
          {!invalid && <button type="button" className="text-action" onClick={retry}>Retry preview</button>}
        </div>
      )}
      {preview && !ready && (
        <p className="preview-message muted" role="status">
          {unavailable ? "3D preview unavailable." : "Loading 3D preview…"}
        </p>
      )}
      <div className="preview-toolbar" hidden={!ready}>
        <h2>Initial backbone</h2>
        <p className="muted preview-selection" role="status">
          {residue && `Chain ${residue.chain_id} · ${residue.component_id} ${residue.number}`}
        </p>
        <button className="text-action" type="button" onClick={() => viewer?.fit()}>Fit view</button>
      </div>
      {started && (
        <div ref={host} className="preview-canvas" data-visible={ready} aria-hidden={!ready}>
          <canvas ref={canvas} role="img" aria-label="3D initial backbone" />
        </div>
      )}
      {ready && preview && (
        <div className="preview-sequence" ref={strip} role="group" aria-label="Preview residues">
          {preview.residues.map((item) => (
            <button key={item.index} type="button" className="text-action preview-residue"
              aria-label={`${item.component_id} ${item.number} · chain ${item.chain_id}`}
              aria-pressed={selected === item.index} tabIndex={(selected ?? 0) === item.index ? 0 : -1}
              onClick={() => setSelection({ preview, index: selected === item.index ? null : item.index })}
              onKeyDown={(event) => chooseByKey(event, item.index)}>
              {item.code}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
