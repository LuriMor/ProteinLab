import { loadResource } from "../api";
import { apiRoutes } from "../api.generated";
import type { PreviewRequest, PreviewView } from "../api.generated";
import { previewModel } from "./preview-model";
import { createWorkspaceViewer } from "./workspace-molstar";
import type { WorkspaceViewer } from "./workspace-molstar";

const width = 144, height = 96;
const cacheSize = 48;
const pictures = new Map<string, string>();
const pending = new Map<string, Promise<string | undefined>>();
let shared: { viewer: WorkspaceViewer; host: HTMLDivElement } | undefined;
let idle: number | undefined;
let queue = Promise.resolve();

async function renderer(signal: AbortSignal) {
  if (shared) return shared.viewer;
  const host = document.createElement("div");
  host.setAttribute("aria-hidden", "true");
  host.style.cssText = `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;pointer-events:none`;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  host.append(canvas);
  document.body.append(host);
  try {
    const viewer = await createWorkspaceViewer(host, canvas, (lost) => { if (lost) disposeRenderer(); }, signal);
    shared = { viewer, host };
    return viewer;
  } catch (error) {
    host.remove();
    throw error;
  }
}

function disposeRenderer() {
  if (!shared) return;
  shared.viewer.dispose();
  shared.host.remove();
  shared = undefined;
}

export function initialModelThumbnail(raw: string): Promise<string | undefined> {
  const sequence = raw.replace(/\s+/g, "").toUpperCase();
  if (!sequence) return Promise.resolve(undefined);
  const cached = pictures.get(sequence);
  if (cached) {
    pictures.delete(sequence);
    pictures.set(sequence, cached);
    return Promise.resolve(cached);
  }
  const existing = pending.get(sequence);
  if (existing) return existing;
  const task = queue.then(async () => {
    window.clearTimeout(idle);
    const control = new AbortController();
    const request: PreviewRequest = { sequence, representation: "heavy_atom" };
    const api = apiRoutes.createPreview;
    const resource = await loadResource<PreviewView>(api.path, control, {
      method: api.method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(request),
    });
    if (resource.status !== "ready") return undefined;
    const viewer = await renderer(control.signal);
    await viewer.load(previewModel(resource.data), { representation: "ball-and-stick", coloring: "element" },
      control.signal, { previewOnly: true });
    const image = await viewer.capturePNG(width, height);
    pictures.set(sequence, image);
    if (pictures.size > cacheSize) {
      const oldest = pictures.keys().next().value;
      if (oldest) pictures.delete(oldest);
    }
    return image;
  }).catch(() => undefined).finally(() => {
    pending.delete(sequence);
    if (pending.size === 0) idle = window.setTimeout(disposeRenderer, 500);
  });
  pending.set(sequence, task);
  queue = task.then(() => undefined);
  return task;
}
