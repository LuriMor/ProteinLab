import { useEffect, useRef, useState } from "react";
import { ArrowDown, ArrowLeft, ArrowRight, Dna } from "lucide-react";
import { useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type { AlgorithmView } from "../api.generated";
import { AppLink } from "./primitives";
import type { Navigate } from "./primitives";
import { LandingProtein, useLandingStructure } from "./LandingProtein";
import "./landing.css";

const asset = (name: string) => `/landing/${name}.webp`;
const features = [
  { name: "Sequence", title: "Every structure begins with a sequence.", description: "Build with amino acids. Explore the chain that connects them.", image: "sequence", alt: "ProteinLab’s Villin sequence editor, molecular preview and amino acid palette", caption: "The sequence builder · Villin headpiece", kind: "sequence" },
  { name: "Classical folding", title: "Explore the algorithms behind the fold.", description: "From computational search to structural optimization.", image: "extended", alt: "The actual extended Villin heavy-atom chain before optimization", caption: "Extended chain → conformational search → structure", kind: "algorithms" },
  { name: "AI references", title: "A different approach. A new perspective.", description: "Compare classical methods with independently generated AI structures.", image: "overlay", alt: "Superposition of the saved Villin prediction and its ESMFold reference", caption: "AI references are predictions, not experimental ground truth.", kind: "references" },
  { name: "Molecular visualization", title: "See proteins in three dimensions.", description: "Rotate. Inspect residues. Explore the bonds behind the structure.", image: "visualization", alt: "The real Mol* workspace showing the Villin prediction and AI reference", caption: "Mol* · Cartoon & atoms · Residue selection · Structural overlays", kind: "visualization" },
  { name: "Scientific evaluation", title: "Measure the structure. Understand the results.", description: "Look beyond the fold with structural comparisons and recorded optimization.", image: "evaluation", alt: "Actual Villin results with RMSD, TM-score, Cα lDDT and contact agreement", caption: "A recorded example · Agreement with an ESMFold prediction, not measured accuracy", kind: "evaluation" },
  { name: "Your workspace", title: "From amino acids to insight.", description: "One connected space for the questions that come next.", image: "sequence", alt: "The existing ProteinLab workspace for building a sequence and selecting a folding method", caption: "Build a sequence. Choose a method. Generate. Explore.", kind: "workflow" },
] as const;

function Algorithms() {
  const { resource } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  if (resource.status !== "ready") return <p className="landing-note">{resource.status === "error" ? "Open the workspace for current method availability." : "Checking available methods…"}</p>;
  return <div className="landing-methods">
    <p>{resource.data.filter((method) => method.available && method.versions.some((v) => v.enabled && v.available))
      .map((method) => method.id === "hybrid" ? "ProteinLab Hybrid" : method.name.replace(/ \(.+\)$/, "")).join(" · ")}</p>
    {resource.data.some((method) => method.id === "quark" && !method.available) && <small>QUARK · Provisioning, currently unavailable</small>}
    <small>Experimental computational methods. Native-fold accuracy is not established.</small>
  </div>;
}

export function LandingPage({ navigate }: { navigate: Navigate }) {
  const { source, failed } = useLandingStructure();
  const section = useRef<HTMLElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(0);
  const [scrolled, setScrolled] = useState(false);
  const touch = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const region = section.current;
    const rail = track.current;
    if (!region || !rail) return;
    const reduced = matchMedia("(prefers-reduced-motion: reduce), (max-width: 900px) and (max-height: 650px)");
    let frame = 0;
    let travel = 0;
    function update() {
      frame = 0;
      if (!region || !rail) return;
      setScrolled(scrollY > 24);
      if (reduced.matches) return;
      const distance = Math.max(0, Math.min(travel, -region.getBoundingClientRect().top));
      rail.style.setProperty("--rail-offset", `${-distance}px`);
      setActive(Math.min(features.length - 1, Math.round(distance / (travel / (features.length - 1) || 1))));
    }
    function schedule() { if (!frame) frame = requestAnimationFrame(update); }
    function measure() {
      if (!region || !rail) return;
      travel = Math.max(0, rail.scrollWidth - rail.clientWidth);
      region.style.setProperty("--rail-travel", `${travel}px`);
      update();
    }
    function horizontal(event: WheelEvent) {
      if (reduced.matches || Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
      const bounds = region!.getBoundingClientRect();
      if (bounds.top > 0 || bounds.bottom < innerHeight) return;
      // Let the document carry horizontal trackpad gestures through the same scroll path.
      event.preventDefault();
      window.scrollBy({ top: event.deltaX, behavior: "instant" });
    }
    const observer = new ResizeObserver(measure);
    observer.observe(rail);
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", measure);
    region.addEventListener("wheel", horizontal, { passive: false });
    reduced.addEventListener("change", measure);
    measure();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", measure);
      region.removeEventListener("wheel", horizontal);
      reduced.removeEventListener("change", measure);
    };
  }, []);

  function goTo(index: number) {
    const region = section.current;
    const rail = track.current;
    if (!region || !rail) return;
    const next = Math.max(0, Math.min(features.length - 1, index));
    if (matchMedia("(prefers-reduced-motion: reduce), (max-width: 900px) and (max-height: 650px)").matches) {
      rail.children[next]?.scrollIntoView({ block: "center" });
    } else {
      const distance = (rail.scrollWidth - rail.clientWidth) * next / (features.length - 1);
      window.scrollTo({ top: scrollY + region.getBoundingClientRect().top + distance, behavior: "instant" });
    }
    setActive(next);
  }

  return <div className="landing">
    <a className="landing-skip" href="#landing-features">Explore the science</a>
    <a className="landing-skip" href="#landing-footer">Skip showcase</a>
    <header className="landing-nav" data-scrolled={scrolled}>
      <AppLink className="landing-brand" href="/" navigate={navigate} aria-label="ProteinLab home"><Dna size={24} aria-hidden="true" />ProteinLab</AppLink>
      <AppLink className="landing-launch" href="/workspace" navigate={navigate}>Launch Workspace <ArrowRight size={16} aria-hidden="true" /></AppLink>
    </header>
    <main>
      <section className="landing-hero" aria-labelledby="landing-title">
        <LandingProtein source={source} />
        <div className="landing-hero-copy">
          <h1 id="landing-title" tabIndex={-1}>ProteinFold</h1>
          <p className="landing-description">Predict, visualize and evaluate protein structures through classical algorithms and AI references.</p>
          <AppLink className="landing-launch" href="/workspace" navigate={navigate}>Launch Workspace <ArrowRight size={18} aria-hidden="true" /></AppLink>
        </div>
        <a className="landing-explore" href="#landing-features">Explore the science <ArrowDown size={17} aria-hidden="true" /></a>
        <span className="landing-hero-caption">{source?.label ?? (failed ? "Saved example unavailable" : "Loading saved example…")}</span>
      </section>
      <section className="landing-showcase" ref={section} id="landing-features" aria-label="Explore ProteinLab">
        <div className="landing-sticky">
          <div className="landing-showcase-heading"><a href="#landing-footer">Skip showcase <ArrowDown size={14} aria-hidden="true" /></a></div>
          <div className="landing-track" ref={track}
            onTouchStart={(event) => { touch.current = { x: event.touches[0].clientX, y: event.touches[0].clientY }; }}
            onTouchEnd={(event) => {
              if (!touch.current) return;
              const dx = touch.current.x - event.changedTouches[0].clientX;
              const dy = touch.current.y - event.changedTouches[0].clientY;
              if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy) * 1.5) goTo(active + Math.sign(dx));
              touch.current = null;
            }}>
            {features.map((feature, index) => <article key={feature.name} className={`landing-card landing-card--${feature.kind}`}
              aria-labelledby={`landing-feature-${index}`} tabIndex={0}
              onFocus={(event) => { if (event.currentTarget === event.target) goTo(index); }}
              onKeyDown={(event) => {
                const next = event.key === "ArrowRight" ? index + 1 : event.key === "ArrowLeft" ? index - 1 : event.key === "Home" ? 0 : event.key === "End" ? features.length - 1 : null;
                if (next === null) return;
                event.preventDefault();
                const target = Math.max(0, Math.min(features.length - 1, next));
                (track.current?.children[target] as HTMLElement)?.focus({ preventScroll: true });
              }}>
              <div className="landing-card-copy">
                <span className="landing-card-label">{String(index + 1).padStart(2, "0")} / {feature.name}</span>
                <h2 id={`landing-feature-${index}`}>{feature.title}</h2>
                <p>{feature.description}</p>
                {feature.kind === "algorithms" && <Algorithms />}
                {feature.kind === "references" && <dl className="landing-sources"><div><dt>AlphaFold Database</dt><dd>Retrieve precomputed predictions.</dd></div><div><dt>ESMFold</dt><dd>Generate predictions through the integration.</dd></div></dl>}
                {feature.kind === "workflow" && <ol className="landing-steps"><li>Build a sequence</li><li>Choose a method</li><li>Generate a structure</li><li>Visualize & evaluate</li></ol>}
              </div>
              <figure className="landing-card-visual">
                {feature.kind === "algorithms" ? <div className="landing-folding-stages"><img src={asset("extended")} alt={feature.alt} width="1024" height="512" loading="lazy" /><ArrowRight aria-hidden="true" /><img src={asset("protein")} alt="Folded Villin ESMFold reference, shown as a destination for comparison, not a classical solver result" width="1024" height="1024" loading="lazy" /></div>
                  : <img src={asset(feature.image)} alt={feature.alt} width={feature.kind === "references" ? 1024 : 1440} height={feature.kind === "references" ? 1024 : 960} loading="lazy" decoding="async" />}
                <figcaption>{feature.caption}{feature.kind === "algorithms" && " · Folded structure: AI reference"}</figcaption>
              </figure>
            </article>)}
          </div>
          <div className="landing-pagination" aria-label="Showcase navigation">
            <span aria-live="polite" aria-atomic="true">{String(active + 1).padStart(2, "0")} <span>/ 06</span></span>
            <div>{features.map((feature, index) => <button type="button" key={feature.name} aria-label={`Show ${feature.name}`} aria-current={active === index ? "step" : undefined} onClick={() => goTo(index)} />)}</div>
            <div><button type="button" aria-label="Previous feature" disabled={active === 0} onClick={() => goTo(active - 1)}><ArrowLeft size={18} /></button><button type="button" aria-label="Next feature" disabled={active === features.length - 1} onClick={() => goTo(active + 1)}><ArrowRight size={18} /></button></div>
          </div>
        </div>
      </section>
    </main>
    <footer className="landing-footer" id="landing-footer" tabIndex={-1}>
      <LandingProtein source={source} />
      <div className="landing-footer-copy"><Dna size={32} aria-hidden="true" /><h2>ProteinLab</h2><p>Exploring the intersection of computation,<br />biology and artificial intelligence.</p><p className="landing-credit">Designed and developed by <strong>Luri Morina</strong>.</p><div className="landing-socials"><a href="https://www.linkedin.com/in/luri-morina-b49aa2281/" target="_blank" rel="noreferrer" aria-label="Luri Morina on LinkedIn"><svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M20 2H4a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2ZM8 19H5V9h3ZM6.5 7.7A1.7 1.7 0 1 1 6.5 4.3a1.7 1.7 0 0 1 0 3.4ZM19 19h-3v-5.2c0-1.4-.5-2.1-1.5-2.1s-1.5.7-1.5 2.1V19h-3V9h3v1.3c.6-1 1.6-1.6 2.8-1.6 2.2 0 3.2 1.5 3.2 4.2Z" /></svg></a><a href="https://github.com/LuriMor" target="_blank" rel="noreferrer" aria-label="Luri Morina on GitHub"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-1-2.6c3.3-.4 6.7-1.6 6.7-7.3A5.7 5.7 0 0 0 20.2 4a5.3 5.3 0 0 0-.1-3.9S18.9-.3 16 1.6a13.4 13.4 0 0 0-7 0C6.1-.3 4.9.1 4.9.1A5.3 5.3 0 0 0 4.8 4a5.7 5.7 0 0 0-1.5 4.2c0 5.7 3.4 6.9 6.7 7.3a3.4 3.4 0 0 0-1 2.6V22" transform="translate(0 1) scale(.95)" /></svg></a></div></div>
      <small>© 2026 ProteinLab. All rights reserved.</small>
    </footer>
  </div>;
}
