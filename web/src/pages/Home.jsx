import { useEffect, useRef, useState } from "react";
import { ScanSearch, SlidersHorizontal, Layers, Images, BarChart3, FlaskConical, Cpu, Calculator, Info, ShieldCheck, Zap, ArrowUpRight } from "lucide-react";
import { Card } from "../ui";
import { LineChart } from "../ui/charts";
import { CountUp, SectionCard } from "../kit2.jsx";
import { swatch } from "../components.jsx";
import { decodeToGray, grayImage, overlayImage, rleDecode, useModel } from "../engine/client.js";
import { CLASS_NAMES, W } from "../engine/pipeline.js";
import { animate, reducedMotion } from "../lib/anim";
import EXAMPLES from "../data/examples.json";
import project from "../data/project.json";

export const SECTIONS = [
  { to: "/analyse", icon: ScanSearch, title: "Analyse a strip", text: "Upload or paste a strip and get four pixel masks.", tone: "#f2c94c" },
  { to: "/playground", icon: SlidersHorizontal, title: "Rule playground", text: "Move the thresholds and watch the masks change.", tone: "#f08a4b" },
  { to: "/batch", icon: Layers, title: "Batch → CSV", text: "Turn a folder of strips into a submission file.", tone: "#e07b39" },
  { to: "/gallery", icon: Images, title: "Gallery", text: "Ten unseen strips: model vs. ground truth.", tone: "#c76bdb" },
  { to: "/insights", icon: BarChart3, title: "Dataset insights", text: "Imbalance, shapes and the train–test shift.", tone: "#9b5de5" },
  { to: "/experiments", icon: FlaskConical, title: "Experiments", text: "Nineteen versions from 0.273 to 0.721.", tone: "#7b6cf0" },
  { to: "/model", icon: Cpu, title: "Model card", text: "Architecture, decision rules and quality.", tone: "#5a7ff7" },
  { to: "/scoring", icon: Calculator, title: "How scoring works", text: "Try the competition metric on one pair.", tone: "#3a86ff" },
  { to: "/about", icon: Info, title: "About", text: "Project, milestones, stack and links.", tone: "#4ea8ff" },
];
const HERO_IDS = ["BEZ01EMFYN", "I47VQYAGEX", "FIGS33Z2GF", "1MNVTOA0IH"];

function HeroScanner() {
  const [idx, setIdx] = useState(0);
  const [found, setFound] = useState([]);
  const [shownId, setShownId] = useState(null);   // the strip actually drawn (the next one may still be loading)
  const stage = useRef(null), base = useRef(null), over = useRef(null);
  const ex = EXAMPLES.find((e) => e.id === HERO_IDS[idx]);

  useEffect(() => {
    let live = true, anim = null, timer = null;
    const masks = CLASS_NAMES.map((c) => (ex.truth_rle[c] ? rleDecode(ex.truth_rle[c]) : null));
    // first column (as % of the width) where each class appears
    const firstCol = CLASS_NAMES.map((c, k) => {
      const m = masks[k];
      if (!m) return null;
      let minX = W;
      for (let i = 0; i < m.length; i++) if (m[i]) { const x = i % W; if (x < minX) minX = x; }
      return (minX / W) * 100;
    });
    decodeToGray(ex.file).then((d) => {
      if (!live) return;
      base.current.getContext("2d").putImageData(grayImage(d.gray), 0, 0);
      over.current.getContext("2d").putImageData(overlayImage(d.gray, masks, 0.62), 0, 0);
      const el = stage.current;
      el.style.setProperty("--scan", "0%");
      setShownId(ex.id);
      setFound([]);
      if (reducedMotion()) { el.style.setProperty("--scan", "100%"); setFound(CLASS_NAMES.filter((_, k) => firstCol[k] !== null)); return; }
      const o = { s: 0 };
      anim = animate(o, {
        s: 100, duration: 2800, ease: "inOutSine",
        onUpdate: () => {
          el.style.setProperty("--scan", `${o.s}%`);
          const now = CLASS_NAMES.filter((_, k) => firstCol[k] !== null && o.s >= firstCol[k]);
          setFound((f) => (f.length === now.length ? f : now));
        },
        onComplete: () => { timer = setTimeout(() => live && setIdx((i) => (i + 1) % HERO_IDS.length), 1700); },
      });
    });
    return () => { live = false; anim?.pause?.(); clearTimeout(timer); };
  }, [idx]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="scanner">
      <div className="scanner-stage" ref={stage}>
        <canvas ref={base} width={800} height={128} className="strip" aria-label="Steel strip" />
        <canvas ref={over} width={800} height={128} className="strip scanner-over" aria-hidden="true" />
        <span className="scanner-beam" aria-hidden="true" />
      </div>
      <div className="scanner-read">
        <span className="small text-2">Holdout strip <span className="mono">{shownId || "…"}</span></span>
        <span className="row wrap" style={{ gap: 6 }}>
          {found.length ? found.map((c) => <span key={c} className="chip sm pop"><i className="dot-sw" style={swatch(c)} />{c}</span>)
            : <span className="tiny muted">scanning…</span>}
        </span>
      </div>
    </div>
  );
}

export default function Home() {
  const model = useModel();
  const journey = project.journey.map((j) => ({ v: j.v, lb: j.lb }));
  return (
    <div className="home">
      <section className="hero">
        <div className="hero-copy">
          <span className="hero-kicker"><ShieldCheck size={15} />Steel-surface inspection, in your browser</span>
          <h1 className="hero-title">Find every defect on a steel strip, pixel by pixel.</h1>
          <p className="hero-sub">A ConvNeXt-Tiny U-Net from the SurfaceGuard Kaggle project marks four defect types on 128 × 800 line-scan strips. It runs on your own device: nothing is uploaded.</p>
          <div className="row wrap" style={{ gap: 10 }}>
            <a className="btn primary lg" href="#/analyse"><ScanSearch size={18} />Analyse a strip</a>
            <a className="btn lg ghost" href="#/gallery"><Images size={18} />Open the gallery</a>
          </div>
          <span className="tiny muted row" style={{ gap: 6 }}>
            <Zap size={13} />{model.phase === "ready" ? `Model ready on ${model.backend === "webgpu" ? "your GPU (WebGPU)" : "your CPU"}.` : "The model (64 MB) loads in the background and is cached after the first visit."}
          </span>
        </div>
        <HeroScanner />
      </section>

      <section className="stat-strip">
        <div><CountUp value={0.7209} decimals={4} /><span>final Kaggle leaderboard score</span></div>
        <div><CountUp value={0.7576} decimals={4} /><span>official score on 600 unseen strips</span></div>
        <div><CountUp value={31.93} decimals={2} suffix=" M" /><span>parameters in the network</span></div>
        <div><CountUp value={19} /><span>Kaggle versions to get here</span></div>
      </section>

      <h2 className="home-h2">Explore the project</h2>
      <div className="section-grid">
        {SECTIONS.map((s) => <SectionCard key={s.to} {...s} />)}
      </div>

      <div className="grid g-12" style={{ marginTop: 18 }}>
        <Card className="span-7" title="From 0.273 to 0.721" icon={FlaskConical} right={<a className="small link" href="#/experiments">All experiments</a>}>
          <LineChart data={journey} xKey="v" fmtX={(v) => v} fmtY={(v) => v.toFixed(2)} height={180} yMin={0.2} yMax={0.8}
            lines={[{ key: "lb", label: "Leaderboard", color: "#e07b39", fill: true, glow: true }]} />
          <p className="small text-2" style={{ marginTop: 8 }}>The biggest steps: Dice computed only on defective pairs (+0.10), 2× input resolution (+0.03) and self-training on the unlabelled test strips (+0.02).</p>
        </Card>
        <Card className="span-5" title="Four defect types" icon={Layers}>
          <div className="stack-sm">
            {project.dataset.classes.map((c) => {
              const ex = EXAMPLES.find((e) => e.truth.length === 1 && e.truth[0] === c.id);
              return (
                <a key={c.id} className="class-link" href={ex ? `#/analyse?example=${ex.id}` : "#/gallery"} style={{ "--tone": swatch(c.id).background }}>
                  <i className="dot-sw lg" style={swatch(c.id)} />
                  <span className="grow"><b>{c.id}</b> <span className="text-2">{c.shape}</span><span className="tiny muted cl-sub">{c.pct}% of training strips</span></span>
                  <span className="tiny cl-go">Analyse an example <ArrowUpRight size={13} /></span>
                </a>
              );
            })}
            <p className="small text-2" style={{ marginTop: 6 }}>84% of (strip, class) pairs are empty, so deciding <em>whether</em> a defect exists matters as much as its outline.</p>
          </div>
        </Card>
      </div>
    </div>
  );
}
