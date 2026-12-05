import { useEffect, useLayoutEffect, useRef } from "react";

export type WorkspaceSection = "proteinlab" | "reference";

export function workspaceSectionPath(runId: string, section: WorkspaceSection, stage: string | null) {
  const query = new URLSearchParams();
  if (stage) query.set("stage", stage);
  if (section === "reference") query.set("view", section);
  const search = query.toString();
  return "/workspace/" + runId + (search ? "?" + search : "");
}

export function useWorkspaceSections(
  selected: WorkspaceSection,
  synchronize: (section: WorkspaceSection) => void,
) {
  const referenceSection = useRef<HTMLElement>(null);
  const scrolledSection = useRef<WorkspaceSection | undefined>(undefined);

  useLayoutEffect(() => {
    if (scrolledSection.current === selected) {
      scrolledSection.current = undefined;
      return;
    }
    const section = referenceSection.current;
    if (!section) return;
    const top = selected === "reference" ? section.getBoundingClientRect().top + window.scrollY : 0;
    window.scrollTo({ top, behavior: "instant" });
  }, [selected]);

  useEffect(() => {
    let frame = 0;

    function onScroll() {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        const section = referenceSection.current;
        if (!section) return;
        const visible = section.getBoundingClientRect().top <= window.innerHeight / 2 ? "reference" : "proteinlab";
        if (visible !== selected) {
          scrolledSection.current = visible;
          synchronize(visible);
        }
      });
    }

    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.cancelAnimationFrame(frame);
    };
  }, [selected, synchronize]);

  return referenceSection;
}
