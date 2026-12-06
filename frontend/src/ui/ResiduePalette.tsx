import { useEffect, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent, PointerEvent } from "react";
import { Plus, X } from "lucide-react";
import type { ChemistryCatalogueView } from "../api.generated";
import { ResidueMolecule } from "./ResidueMolecule";

export const residueDragType = "application/x-proteinlab-residue";

function displayName(name: string) {
  return name[0].toUpperCase() + name.slice(1).toLowerCase();
}

export function ResiduePalette({
  catalogue, sequence, canInsert = true, onInsert,
}: { catalogue: ChemistryCatalogueView; sequence: string; canInsert?: boolean; onInsert: (code: string) => boolean }) {
  const residues = catalogue.residues;
  const rail = useRef<HTMLDivElement>(null);
  const wrapper = useRef<HTMLElement>(null);
  const triggers = useRef<Array<HTMLButtonElement | null>>([]);
  const [active, setActive] = useState<number>();
  const [tabStop, setTabStop] = useState(0);
  const [offset, setOffset] = useState(0);
  const [rowTop, setRowTop] = useState(0);
  const pinned = useRef(false);
  const hoverTimer = useRef<number | undefined>(undefined);
  const suppressFocus = useRef(false);
  const details = useRef<HTMLDivElement>(null);

  function position(index: number) {
    const button = triggers.current[index];
    const section = wrapper.current;
    if (!button || !section) return;
    const bounds = section.getBoundingClientRect();
    setRowTop(button.getBoundingClientRect().top - bounds.top);
    setOffset(Math.max(0, Math.min(bounds.width - Math.min(bounds.width, 272),
      button.getBoundingClientRect().left - bounds.left)));
  }

  function open(index: number) {
    position(index);
    setActive(index);
  }

  function close(returnFocus = false) {
    window.clearTimeout(hoverTimer.current);
    pinned.current = false;
    setActive(undefined);
    if (returnFocus && active !== undefined) {
      suppressFocus.current = true;
      triggers.current[active]?.focus({ preventScroll: true });
      suppressFocus.current = false;
    }
  }

  function hover(event: PointerEvent, index: number) {
    if (event.pointerType !== "mouse" || pinned.current) return;
    window.clearTimeout(hoverTimer.current);
    hoverTimer.current = window.setTimeout(() => open(index), active === undefined ? 140 : 0);
  }

  function key(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const columns = rail.current ? getComputedStyle(rail.current).gridTemplateColumns.split(" ").length : 1;
    let next: number;
    switch (event.key) {
      case "ArrowUp": next = Math.max(0, index - columns); break;
      case "ArrowDown": next = Math.min(residues.length - 1, index + columns); break;
      case "ArrowLeft": next = Math.max(0, index - 1); break;
      case "ArrowRight": next = Math.min(residues.length - 1, index + 1); break;
      case "Home": next = 0; break;
      case "End": next = residues.length - 1; break;
      default: return;
    }
    event.preventDefault();
    setTabStop(next);
    triggers.current[next]?.focus();
  }

  useEffect(() => {
    if (active === undefined) return;
    function outside(event: globalThis.PointerEvent) {
      if (event.target instanceof Node && !wrapper.current?.contains(event.target)) close();
    }
    function escape(event: globalThis.KeyboardEvent) {
      if (event.key === "Escape") close(!!wrapper.current?.contains(document.activeElement));
    }
    function onResize() { position(active!); }
    window.addEventListener("pointerdown", outside);
    window.addEventListener("keydown", escape);
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("pointerdown", outside);
      window.removeEventListener("keydown", escape);
      window.removeEventListener("resize", onResize);
    };
  }, [active]);

  useEffect(() => () => window.clearTimeout(hoverTimer.current), []);

  const residue = active === undefined ? undefined : residues[active];

  return (
    <section
      className="residue-palette"
      aria-label="Amino acid palette"
      ref={wrapper}
      onPointerLeave={(event) => {
        if (event.pointerType !== "mouse") return;
        window.clearTimeout(hoverTimer.current);
        if (!pinned.current && !wrapper.current?.contains(document.activeElement)) close();
      }}
      onBlur={(event) => {
        if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) close();
      }}
    >
      <div
        className="palette-rail"
        ref={rail}
        role="group"
        aria-label="Standard amino acids"
        onScroll={() => { if (active !== undefined) position(active); }}
      >
        {residues.map((item, index) => (
          <button
            ref={(button) => { triggers.current[index] = button; }}
            className="palette-card glass"
            type="button"
            key={item.code}
            tabIndex={index === tabStop ? 0 : -1}
            aria-expanded={active === index}
            aria-controls={active === index ? "residue-information" : undefined}
            data-present={sequence.includes(item.code)}
            aria-label={displayName(item.name)}
            draggable={canInsert}
            onPointerEnter={(event) => hover(event, index)}
            onPointerLeave={() => window.clearTimeout(hoverTimer.current)}
            onFocus={(event) => {
              setTabStop(index);
              if (!suppressFocus.current && event.currentTarget.matches(":focus-visible")) open(index);
            }}
            onKeyDown={(event) => key(event, index)}
            onClick={(event) => {
              if (active === index && pinned.current && event.detail !== 0) {
                close();
              } else {
                pinned.current = true;
                open(index);
                if (event.detail === 0) window.requestAnimationFrame(() => {
                  details.current?.querySelector("button")?.focus();
                });
              }
            }}
            onDragStart={(event) => {
              event.dataTransfer.effectAllowed = "copy";
              event.dataTransfer.setData(residueDragType, item.code);
              close();
            }}
          >
            <span className="palette-initial">{item.code}</span>
            <span className="palette-name">{displayName(item.name)}</span>
          </button>
        ))}
      </div>
      {residue && (
        <div
          id="residue-information"
          className="palette-detail glass"
          role="region"
          aria-label={displayName(residue.name) + " details"}
          style={{ "--palette-offset": offset + "px", "--palette-row-top": rowTop + "px" } as CSSProperties}
          ref={details}
        >
          <div className="palette-detail-header">
            <h3>{displayName(residue.name)}</h3>
            {canInsert && <button type="button" className="text-action" onClick={() => {
              if (onInsert(residue.code)) close();
            }}><Plus size={15} aria-hidden="true" /> Add</button>}
            <button type="button" className="text-action" aria-label="Close residue details"
              onClick={() => close(true)}><X size={16} aria-hidden="true" /></button>
          </div>
          <ResidueMolecule residue={residue} />
          <p className="muted palette-property" title={catalogue.hydropathy_scale}>
            Hydropathy ({catalogue.hydropathy_scale}) {residue.hydropathy}
          </p>
        </div>
      )}
    </section>
  );
}
