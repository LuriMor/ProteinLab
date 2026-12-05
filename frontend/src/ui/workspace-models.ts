export type WorkspaceViewMode = "proteinlab" | "reference" | "both";

export function workspaceModelPath(runId: string, view: WorkspaceViewMode, stage: string | null) {
  const query = new URLSearchParams();
  if (stage) query.set("stage", stage);
  if (view !== "proteinlab") query.set("view", view);
  const search = query.toString();
  return "/workspace/" + runId + (search ? "?" + search : "");
}
