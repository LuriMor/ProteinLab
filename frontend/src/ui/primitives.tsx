import { useEffect, useId, useRef, useState } from "react";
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
      <span id={id} className="tooltip" role="tooltip" hidden={!open}>{children}</span>
    </span>
  );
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
      >
        <h2 id={id + "-title"}>{title}</h2>
        {description && <p id={id + "-description"} className="muted">{description}</p>}
        {children}
        <form method="dialog">
          <button type="submit" autoFocus className="text-action">Close</button>
        </form>
      </dialog>
    </>
  );
}
