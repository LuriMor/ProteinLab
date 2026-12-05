import { useEffect, useRef, useState } from "react";
import type { EntrySource } from "../api.generated";
import { useComposerDraft } from "../draft";
import { Composer } from "./Composer";
import { StatusPage } from "./StatusPage";
import { Workspace } from "./Workspace";
import { AppLink } from "./primitives";

const runPath = /^\/workspace\/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\/?$/i;

function pathFromLocation() {
  return window.location.pathname + window.location.search;
}

export function App() {
  const [path, setPath] = useState(pathFromLocation);
  const previousPath = useRef(path);
  const navigation = useRef(0);
  const draft = useComposerDraft();
  const [library, setLibrary] = useState<EntrySource>("example");
  const [pathname, search = ""] = path.split("?", 2);

  useEffect(() => {
    function pop() {
      navigation.current++;
      if (previousPath.current.split("?", 1)[0] === "/") void draft.flush();
      setPath(pathFromLocation());
    }

    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);

  useEffect(() => {
    if (previousPath.current === path) return;
    const previous = previousPath.current.split("?", 1)[0];
    previousPath.current = path;
    if (previous === pathname) return;
    const handler = window.requestAnimationFrame(() => {
      const title = document.querySelector<HTMLElement>("h1[tabindex='-1']");
      if (title && document.activeElement === document.body) title.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(handler);
  }, [path, pathname]);

  async function navigate(next: string) {
    if (next === path) return;
    const ticket = ++navigation.current;
    if (pathname === "/") {
      const saved = await draft.flush();
      if (!saved && draft.status !== "invalid") return;
    }
    if (navigation.current !== ticket) return;
    window.history.pushState(null, "", next);
    setPath(next);
    if (next.split("?", 1)[0] !== pathname) window.scrollTo(0, 0);
  }

  function synchronizeWorkspace(next: string) {
    const normalized = (value: string) => value.split("?", 1)[0].replace(/\/$/, "");
    const location = pathFromLocation();
    if (next === location || normalized(next) !== normalized(location)) return;
    window.history.replaceState(window.history.state, "", next);
    setPath(next);
  }

  if (pathname === "/") {
    return <Composer draftState={draft} library={library} setLibrary={setLibrary} navigate={(next) => void navigate(next)} />;
  }
  if (pathname === "/status") return <StatusPage />;

  const match = runPath.exec(pathname);
  if (match || pathname === "/workspace" || pathname === "/workspace/") {
    const query = new URLSearchParams(search);
    return <Workspace runId={match?.[1]} selectedStage={query.get("stage")}
      selectedSection={query.get("view") === "reference" ? "reference" : "proteinlab"}
      navigate={(next) => void navigate(next)} synchronize={synchronizeWorkspace} onTitleSaved={draft.adoptWorkspaceTitle} />;
  }
  return (
    <main className="setup">
      <h1 tabIndex={-1}>Page not found</h1>
      <AppLink href="/" navigate={(next) => void navigate(next)} className="text-action">Back to composer</AppLink>
    </main>
  );
}
