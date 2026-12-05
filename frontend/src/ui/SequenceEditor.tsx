import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import { ArrowLeft, ArrowRight, X } from "lucide-react";
import type { ChemistryCatalogueView } from "../api.generated";
import { draftSequenceLimit, parseSequencePaste, plainSequence, reorderSequence } from "../sequence";
import { MolecularPreview } from "./MolecularPreview";
import { ResiduePalette, residueDragType } from "./ResiduePalette";

const indexDragType = "application/x-proteinlab-index";
const visibleResidues = 256;

export function SequenceEditor({ value, onChange, chemistry, readOnly = false }: {
  value: string;
  onChange: (value: string) => void;
  chemistry?: ChemistryCatalogueView;
  readOnly?: boolean;
}) {
  const editor = useRef<HTMLTextAreaElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const selection = useRef({ start: 0, end: 0 });
  const [selected, setSelected] = useState<number>();
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const origin = useRef<string | undefined>(undefined);
  const normalized = plainSequence(value);
  const codes = normalized ?? "";
  const firstVisible = Math.max(0, Math.min(codes.length - visibleResidues,
    Math.floor((selected ?? 0) / visibleResidues) * visibleResidues));
  const lastVisible = Math.min(codes.length, firstVisible + visibleResidues);

  useEffect(() => {
    if (selected === undefined) return;
    const row = strip.current;
    const chip = row?.querySelector<HTMLElement>('[data-residue-index="' + selected + '"]');
    if (!row || !chip) return;
    if (chip.offsetLeft < row.scrollLeft) row.scrollLeft = chip.offsetLeft;
    const right = chip.offsetLeft + chip.offsetWidth;
    if (right > row.scrollLeft + row.clientWidth) row.scrollLeft = right - row.clientWidth;
  }, [selected]);

  function adjustCaret(start: number, end = start, focusEditor = true) {
    selection.current = { start, end };
    if (!focusEditor) return;
    window.requestAnimationFrame(() => {
      const field = editor.current;
      if (!field) return;
      field.focus({ preventScroll: true });
      field.setSelectionRange(start, end);
    });
  }

  function commit(next: string, start: number, end = start, focusEditor = true) {
    if (readOnly) return false;
    if (next.length > draftSequenceLimit) {
      setError("Maximum " + draftSequenceLimit.toLocaleString() + " characters per draft.");
      return false;
    }
    setError("");
    onChange(next);
    adjustCaret(start, end, focusEditor);
    return true;
  }

  function insert(addition: string, boundary?: number) {
    const { start, end } = selection.current;
    const base = boundary === undefined ? value : codes;
    const from = boundary ?? start;
    const to = boundary ?? end;
    const nextCaret = from + addition.length;
    const inserted = commit(base.slice(0, from) + addition + base.slice(to), nextCaret, nextCaret, boundary === undefined);
    if (inserted) setSelected(undefined);
    return inserted;
  }

  function setOrder(from: number, boundary: number) {
    const result = reorderSequence(codes, from, boundary);
    if (!result) return;
    if (commit(result.sequence, result.index, result.index + 1, false)) setSelected(result.index);
  }

  function selectChip(index: number) {
    setSelected(index);
    const positions = Array.from(value.matchAll(/[a-z]/gi));
    const after = (positions[index]?.index ?? index) + 1;
    selection.current = { start: after, end: after };
  }

  function hasPayload(event: DragEvent) {
    return !readOnly && (event.dataTransfer.types.includes(residueDragType) || event.dataTransfer.types.includes(indexDragType));
  }

  function allowDrop(event: DragEvent) {
    if (!hasPayload(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = event.dataTransfer.types.includes(indexDragType) ? "move" : "copy";
  }

  function drop(event: DragEvent, boundary?: number) {
    if (!hasPayload(event)) return;
    event.preventDefault();
    event.stopPropagation();
    setDragging(false);
    const code = event.dataTransfer.getData(residueDragType);
    if (code && chemistry?.residues.some((residue) => residue.code === code)) {
      if (boundary !== undefined && normalized === undefined) return;
      insert(code, boundary);
      return;
    }
    const index = event.dataTransfer.getData(indexDragType);
    if (!/^\d+$/.test(index) || origin.current !== value) return;
    const destination = boundary ?? plainSequence(value.slice(0, selection.current.start))?.length;
    if (destination !== undefined) setOrder(Number(index), destination);
    origin.current = undefined;
  }

  return (
    <>
      <label className="sequence-field">
        <span className="field-label">Sequence</span>
        <textarea
          ref={editor}
          name="sequence"
          value={value}
          placeholder="Type or paste a sequence"
          spellCheck={false}
          autoCapitalize="characters"
          readOnly={readOnly}
          aria-invalid={normalized === undefined || value.length > draftSequenceLimit || !!error}
          aria-describedby={error ? "sequence-error" : undefined}
          onSelect={(event) => {
            const { selectionStart, selectionEnd } = event.currentTarget;
            selection.current = { start: selectionStart, end: selectionEnd };
            const start = plainSequence(value.slice(0, selectionStart))?.length;
            const end = plainSequence(value.slice(0, selectionEnd))?.length;
            setSelected(start !== undefined && start < codes.length && (start === end || end === start + 1) ? start : undefined);
          }}
          onChange={(event) => {
            const text = event.currentTarget.value;
            selection.current = { start: event.currentTarget.selectionStart, end: event.currentTarget.selectionEnd };
            setSelected(undefined);
            setError("");
            onChange(text);
          }}
          onPaste={(event) => {
            if (readOnly) return;
            event.preventDefault();
            selection.current = { start: event.currentTarget.selectionStart, end: event.currentTarget.selectionEnd };
            const parsed = parseSequencePaste(event.clipboardData.getData("text/plain"));
            if ("error" in parsed) setError(parsed.error);
            else insert(parsed.sequence);
          }}
          onDragOver={allowDrop}
          onDrop={(event) => drop(event)}
        />
      </label>
      {error && <p className="sequence-feedback" id="sequence-error" role="alert">{error}</p>}
      <div className="sequence-preview-drop"
        onDragOver={(event) => { if (event.dataTransfer.types.includes(residueDragType)) allowDrop(event); }}
        onDrop={(event) => {
          if (event.dataTransfer.types.includes(residueDragType)) drop(event, selected === undefined ? codes.length : selected + 1);
        }}>
        <MolecularPreview sequence={value} selectedIndex={selected != null && selected < codes.length ? selected : null}
          onSelectIndex={(index) => {
            if (index == null) setSelected(undefined);
            else if (index < codes.length) selectChip(index);
          }} />
      </div>
      {codes.length > 0 && (
        <div className="sequence-order">
          <div className="sequence-chips" role="group" aria-label="Residue sequence" ref={strip}
            data-dragging={dragging} onDragOver={allowDrop} onDrop={(event) => drop(event, codes.length)}>
            {Array.from(codes.slice(firstVisible, lastVisible), (code, offset) => {
              const index = firstVisible + offset;
              return (
              <button className="text-action sequence-chip" type="button" key={index}
                tabIndex={index === (selected ?? firstVisible) ? 0 : -1} data-residue-index={index}
                draggable={!readOnly} aria-label={code + " " + (index + 1)} aria-pressed={selected === index}
                onClick={() => { if (selected === index) setSelected(undefined); else selectChip(index); }}
                onKeyDown={(event) => {
                  let next: number;
                  switch (event.key) {
                    case "ArrowLeft": next = Math.max(0, index - 1); break;
                    case "ArrowRight": next = Math.min(codes.length - 1, index + 1); break;
                    case "Home": next = 0; break;
                    case "End": next = codes.length - 1; break;
                    case "Escape":
                      event.preventDefault();
                      setSelected(undefined);
                      return;
                    default: return;
                  }
                  event.preventDefault();
                  selectChip(next);
                  window.requestAnimationFrame(() => strip.current?.querySelector<HTMLButtonElement>(
                    '[data-residue-index="' + next + '"]',
                  )?.focus());
                }}
                onDragStart={(event) => {
                  origin.current = value;
                  setDragging(true);
                  event.dataTransfer.effectAllowed = "move";
                  event.dataTransfer.setData(indexDragType, String(index));
                }}
                onDragEnd={() => { setDragging(false); origin.current = undefined; }}
                onDragOver={allowDrop}
                onDrop={(event) => {
                  const bounds = event.currentTarget.getBoundingClientRect();
                  drop(event, index + Number(event.clientX >= bounds.left + bounds.width / 2));
                }}
              >{code}</button>
              );
            })}
          </div>
          {codes.length > visibleResidues && <p className="muted sequence-count">
            Showing {firstVisible + 1}–{lastVisible} of {codes.length} residues
          </p>}
          {!readOnly && selected !== undefined && selected < codes.length && (
            <div className="sequence-tools" role="group" aria-label="Selected residue actions">
              <button type="button" className="text-action" aria-label="Earlier" title="Move earlier" disabled={selected === 0}
                onClick={() => setOrder(selected, selected - 1)}><ArrowLeft size={16} aria-hidden="true" /></button>
              <button type="button" className="text-action" aria-label="Later" title="Move later" disabled={selected === codes.length - 1}
                onClick={() => setOrder(selected, selected + 2)}><ArrowRight size={16} aria-hidden="true" /></button>
              <button type="button" className="text-action" aria-label="Remove" title="Remove residue" onClick={() => {
                if (commit(codes.slice(0, selected) + codes.slice(selected + 1), selected, selected, false)) setSelected(undefined);
              }}><X size={16} aria-hidden="true" /></button>
            </div>
          )}
        </div>
      )}
      {chemistry && <ResiduePalette catalogue={chemistry} sequence={codes} canInsert={!readOnly} onInsert={insert} />}
    </>
  );
}
