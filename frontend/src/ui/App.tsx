import { useEffect, useRef, useState } from "react";
import type { EntrySource } from "../api.generated";
import { Composer } from "./Composer";
import type { Draft } from "./Composer";
import { StatusPage } from "./StatusPage";
import { Workspace } from "./Workspace";
import { AppLink } from "./primitives";

const runPath = /^\/workspace\/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\/?$/i;

function pathFromLocation() {
  return window.location.pathname;
}

export function App() {
  const [path, setPath] = useState(pathFromLocation);
  const previousPath = useRef(path);
  const [draft, setDraft] = useState<Draft>({ title: "", sequence: "", algorithm: "" });
  const [library, setLibrary] = useState<EntrySource>("example");

  useEffect(() => {
    function pop() {
      setPath(pathFromLocation());
    }

    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);

  useEffect(() => {
    if (previousPath.current === path) return;
    previousPath.current = path;
    const handler = window.requestAnimationFrame(() => {
      const title = document.querySelector<HTMLElement>("h1[tabindex='-1']");
      if (title && document.activeElement === document.body) title.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(handler);
  }, [path]);

  function navigate(next: string) {
    if (next === path) return;
    window.history.pushState(null, "", next);
    setPath(next);
    window.scrollTo(0, 0);
  }

  if (path === "/") {
    return <Composer draft={draft} setDraft={setDraft} library={library} setLibrary={setLibrary} navigate={navigate} />;
  }
  if (path === "/status") return <StatusPage />;

  const match = runPath.exec(path);
  if (match || path === "/workspace" || path === "/workspace/") {
    return <Workspace runId={match?.[1]} navigate={navigate} />;
  }
  return (
    <main className="setup">
      <h1 tabIndex={-1}>Page not found</h1>
      <AppLink href="/" navigate={navigate} className="text-action">Back to composer</AppLink>
    </main>
  );
}
