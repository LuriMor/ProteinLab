import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Info } from "lucide-react";
import type { ComponentPropsWithoutRef, MouseEvent, ReactNode } from "react";

export type Navigate = (path: string) => void;

export function AppLink({
  href,
  navigate,
  children,
  ...props
}: Omit<ComponentPropsWithoutRef<"a">, "onClick" | "href"> & { href: string; navigate: Navigate }) {
  function follow(event: MouseEvent<HTMLAnchorElement>) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(href);
  }

  return <a {...props} href={href} onClick={follow}>{children}</a>;
}

export function Card({ className, ...props }: ComponentPropsWithoutRef<"article">) {
  return <article {...props} className={className ? "card glass " + className : "card glass"} />;
}

export function Help({ label, children }: { label: string; children: ReactNode }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const region = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const tooltip = useRef<HTMLSpanElement>(null);

  useLayoutEffect(() => {
    const tip = tooltip.current;
    const trigger = button.current;
    if (!open || !tip || !trigger) return;

    tip.showPopover();
    function position() {
      if (!tip || !trigger) return;
      const viewport = window.visualViewport;
      const leftEdge = (viewport?.offsetLeft ?? 0) + 8;
      const topEdge = (viewport?.offsetTop ?? 0) + 8;
      const rightEdge = leftEdge + (viewport?.width ?? innerWidth) - 16;
      const bottomEdge = topEdge + (viewport?.height ?? innerHeight) - 16;
      const anchor = trigger.getBoundingClientRect();
      const above = Math.max(0, anchor.top - topEdge - 6);
      const below = Math.max(0, bottomEdge - anchor.bottom - 6);
      tip.style.maxWidth = `${Math.min(224, rightEdge - leftEdge)}px`;
      tip.style.maxHeight = `${bottomEdge - topEdge}px`;
      const useAbove = tip.offsetHeight <= above || above > below;
      tip.style.maxHeight = `${Math.max(0, useAbove ? above : below)}px`;
      const left = Math.max(leftEdge, Math.min(anchor.right - tip.offsetWidth, rightEdge - tip.offsetWidth));
      const top = useAbove ? anchor.top - tip.offsetHeight - 6 : anchor.bottom + 6;
      tip.style.left = `${left}px`;
      tip.style.top = `${Math.max(topEdge, Math.min(top, bottomEdge - tip.offsetHeight))}px`;
    }
    position();
    const observer = new ResizeObserver(position);
    observer.observe(trigger);
    observer.observe(tip);
    window.addEventListener("resize", position);
    window.addEventListener("scroll", position, true);
    window.visualViewport?.addEventListener("resize", position);
    window.visualViewport?.addEventListener("scroll", position);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", position);
      window.removeEventListener("scroll", position, true);
      window.visualViewport?.removeEventListener("resize", position);
      window.visualViewport?.removeEventListener("scroll", position);
      tip.hidePopover();
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;

    function outside(event: PointerEvent) {
      if (event.target instanceof Node && !region.current?.contains(event.target)) setOpen(false);
    }

    function dismiss(event: KeyboardEvent) {
      if (event.key === "Escape") setOpen(false);
    }

    window.addEventListener("pointerdown", outside);
    window.addEventListener("keydown", dismiss);
    return () => {
      window.removeEventListener("pointerdown", outside);
      window.removeEventListener("keydown", dismiss);
    };
  }, [open]);

  return (
    <span
      ref={region}
      className="help"
      onPointerEnter={(event) => { if (event.pointerType === "mouse") setOpen(true); }}
      onPointerLeave={(event) => {
        if (event.pointerType === "mouse" && !button.current?.matches(":focus-visible")) setOpen(false);
      }}
    >
      <button
        ref={button}
        className="text-action help-trigger"
        type="button"
        aria-label={label}
        aria-describedby={id}
        onFocus={(event) => { if (event.currentTarget.matches(":focus-visible")) setOpen(true); }}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((previous) => !previous)}
      ><Info size={15} aria-hidden="true" /></button>
      <span ref={tooltip} id={id} className="tooltip" role="tooltip" popover="manual">{children}</span>
    </span>
  );
}

export function dismissModalOnBackdrop(event: MouseEvent<HTMLDialogElement>) {
  if (event.target !== event.currentTarget) return;
  const dialog = event.currentTarget;
  const bounds = dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
}

export function ModalAction({ title, description, children }: {
  title: string;
  description?: string;
  children?: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const id = useId();

  return (
    <>
      <button
        ref={trigger}
        type="button"
        className="text-action"
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >{title}</button>
      <dialog
        ref={dialog}
        className="glass modal"
        aria-labelledby={id + "-title"}
        aria-describedby={description ? id + "-description" : undefined}
        onClose={() => trigger.current?.focus()}
        onClick={dismissModalOnBackdrop}
      >
        <h2 id={id + "-title"}>{title}</h2>
        <div className="modal-body">
          {description && <p id={id + "-description"} className="muted">{description}</p>}
          {children}
        </div>
        <form method="dialog" className="modal-footer">
          <button type="submit" autoFocus className="text-action">Close</button>
        </form>
      </dialog>
    </>
  );
}
