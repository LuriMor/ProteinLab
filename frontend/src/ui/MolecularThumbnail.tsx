import { useEffect, useRef, useState } from "react";
import "./MolecularThumbnail.css";

export function MolecularThumbnail({ sequence, className }: {
  sequence: string;
  className?: string;
}) {
  const holder = useRef<HTMLSpanElement>(null);
  const [thumbnail, setThumbnail] = useState<{ sequence: string; source: string }>();
  useEffect(() => {
    if (!holder.current || !sequence) return;
    const target = holder.current;
    let active = true;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      void import("./molecular-thumbnails").then(({ initialModelThumbnail }) => initialModelThumbnail(sequence)).then((source) => {
        if (active && source) setThumbnail({ sequence, source });
      }).catch(() => undefined);
    }, { rootMargin: "32px" });
    observer.observe(target);
    return () => { active = false; observer.disconnect(); };
  }, [sequence]);

  return <span className={["molecular-thumbnail", className].filter(Boolean).join(" ")} ref={holder} aria-hidden="true">
    {thumbnail?.sequence === sequence && <img src={thumbnail.source} alt="" draggable={false} title="Initial model preview" />}
  </span>;
}
