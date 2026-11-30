// Native, theme-aware diagram of the ConvNeXt-Tiny U-Net; blocks fade in, then the data flow and skips draw themselves.
import { useEffect, useRef } from "react";
import { Hud } from "./ui";
import { drawDiagram } from "./lib/anim";

const W = 132, BH = 68;
const L = [22, 116, 210, 304, 398];              // y of each resolution level (1/1 ... 1/32)
const N = {
  input: { x: 12, y: L[0], kind: "io", t: "Input strip", s: "1 × 128 × 800", d: "grayscale, z-scored" },
  stem: { x: 12, y: L[1], kind: "enc", t: "Patchify stem", s: "96 × 32 × 200", d: "4×4 conv, stride 4" },
  s1: { x: 166, y: L[1], kind: "enc", t: "Stage 1 · 3 blocks", s: "96 × 32 × 200", d: "ConvNeXt blocks" },
  s2: { x: 272, y: L[2], kind: "enc", t: "Stage 2 · 3 blocks", s: "192 × 16 × 100", d: "down ×2 first" },
  s3: { x: 378, y: L[3], kind: "enc", t: "Stage 3 · 9 blocks", s: "384 × 8 × 50", d: "down ×2 first" },
  s4: { x: 512, y: L[4], kind: "mid", t: "Stage 4 · 3 blocks", s: "768 × 4 × 25", d: "bottleneck" },
  pres: { x: 700, y: L[4], kind: "head", t: "Presence head", s: "4 probabilities", d: "pool · dropout · linear" },
  d1: { x: 646, y: L[3], kind: "dec", t: "Decoder 1", s: "256 × 8 × 50", d: "up ×2 + skip" },
  d2: { x: 780, y: L[2], kind: "dec", t: "Decoder 2", s: "128 × 16 × 100", d: "up ×2 + skip" },
  d3: { x: 914, y: L[1], kind: "dec", t: "Decoder 3", s: "64 × 32 × 200", d: "up ×2 + skip" },
  d45: { x: 914, y: L[0], kind: "dec", t: "Decoders 4–5", s: "16 × 128 × 800", d: "up ×2 twice, no skip" },
  seg: { x: 1068, y: L[0], kind: "head", t: "Mask head", s: "4 × 128 × 800", d: "3×3 conv · sigmoid" },
};
const cx = (n) => N[n].x + W / 2, cy = (n) => N[n].y + BH / 2;
const top = (n) => [cx(n), N[n].y], bot = (n) => [cx(n), N[n].y + BH];
const left = (n) => [N[n].x, cy(n)], right = (n) => [N[n].x + W, cy(n)];

function Flow({ a, b, curve = true }) {
  const [x1, y1] = a, [x2, y2] = b;
  const d = curve ? `M${x1},${y1} C${x1},${(y1 + y2) / 2} ${x2},${(y1 + y2) / 2} ${x2},${y2 - 2}` : `M${x1},${y1} L${x2 - 2},${y2}`;
  return <path className="flow" d={d} markerEnd="url(#arch-arrow)" />;
}

function Skip({ from, to, label = "skip · concat" }) {
  const [x1, y] = right(from), [x2] = left(to);
  return (
    <g>
      <path className="skip" d={`M${x1},${y} L${x2 - 3},${y}`} markerEnd="url(#arch-arrow-skip)" />
      <text className="skip-label" x={(x1 + x2) / 2} y={y - 7} textAnchor="middle">{label}</text>
    </g>
  );
}

function Node({ id }) {
  const n = N[id];
  return (
    <g className={`node ${n.kind}`} transform={`translate(${n.x},${n.y})`}>
      <rect width={W} height={BH} rx="12" />
      <rect className="bar" width={W} height="4" rx="2" />
      <text className="t" x={W / 2} y="24" textAnchor="middle">{n.t}</text>
      <text className="s" x={W / 2} y="42" textAnchor="middle">{n.s}</text>
      <text className="d" x={W / 2} y="58" textAnchor="middle">{n.d}</text>
    </g>
  );
}

export default function ArchitectureDiagram() {
  const levels = [["1/1", L[0]], ["1/4", L[1]], ["1/8", L[2]], ["1/16", L[3]], ["1/32", L[4]]];
  const svgRef = useRef(null);
  useEffect(() => {
    // play once when the diagram scrolls into view
    const el = svgRef.current;
    if (!el) return undefined;
    let tl = null;
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { tl = drawDiagram(el); io.disconnect(); }
    }, { threshold: 0.25 });
    io.observe(el);
    return () => { io.disconnect(); tl?.revert?.(); };
  }, []);
  return (
    <div className="stack">
      <div className="arch-scroll">
        <svg ref={svgRef} className="arch-svg" viewBox="0 0 1250 482" role="img" aria-label="ConvNeXt-Tiny U-Net architecture: encoder stages down to a 768-channel bottleneck, three skip connections, five decoder blocks up to full resolution, a mask head and a presence head">
          <defs>
            <marker id="arch-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" className="arrow-head" /></marker>
            <marker id="arch-arrow-skip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" className="arrow-head skip-head" /></marker>
          </defs>
          {levels.map(([lab, y]) => (
            <g key={lab}>
              <line className="level" x1="34" x2="1250" y1={y + BH / 2} y2={y + BH / 2} />
              <text className="level-label" x="2" y={y + BH / 2 + 4}>{lab}</text>
            </g>
          ))}
          <g transform="translate(36,0)">
          <text className="zone" x="230" y="476" textAnchor="middle">ENCODER · ImageNet ConvNeXt-Tiny</text>
          <text className="zone" x="900" y="476" textAnchor="middle">DECODER · U-Net</text>
          <Skip from="s1" to="d3" />
          <Skip from="s2" to="d2" />
          <Skip from="s3" to="d1" />
          <Flow a={bot("input")} b={top("stem")} curve={false} />
          <Flow a={right("stem")} b={left("s1")} curve={false} />
          <Flow a={bot("s1")} b={top("s2")} />
          <Flow a={bot("s2")} b={top("s3")} />
          <Flow a={bot("s3")} b={top("s4")} />
          <Flow a={top("s4")} b={bot("d1")} />
          <Flow a={top("d1")} b={bot("d2")} />
          <Flow a={top("d2")} b={bot("d3")} />
          <Flow a={top("d3")} b={bot("d45")} curve={false} />
          <Flow a={right("d45")} b={left("seg")} curve={false} />
          <Flow a={right("s4")} b={left("pres")} curve={false} />
          {Object.keys(N).map((id) => <Node key={id} id={id} />)}
          </g>
        </svg>
      </div>
      <div className="arch-notes grid g3">
        <div className="arch-note">
          <Hud tone="cyan">ConvNeXt block</Hud>
          <div className="block-flow">
            {["7×7 depthwise conv", "LayerNorm", "1×1 conv · C → 4C", "GELU", "1×1 conv · 4C → C", "× layer scale, + input"].map((s, i) => (
              <span key={s} className="row" style={{ gap: 6 }}>{i > 0 && <span className="muted">→</span>}<span className="chip sm">{s}</span></span>
            ))}
          </div>
          <p className="tiny muted">A ResNet block modernised with transformer ideas: large depthwise kernels, LayerNorm instead of BatchNorm, an inverted bottleneck and GELU.</p>
        </div>
        <div className="arch-note">
          <Hud tone="violet">Why only 3 skip connections</Hud>
          <p className="small text-2">The patchify stem jumps straight to 1/4 resolution, so there is no 1/2-resolution encoder feature. Decoder blocks 4 and 5 upsample to full size without a skip; the mask head then works at 128 × 800.</p>
        </div>
        <div className="arch-note">
          <Hud tone="amber">Parameters · 31.93 M</Hud>
          <div className="stack-sm small">
            <div className="row between"><span className="text-2">Encoder (ImageNet, stem summed to 1 channel)</span><b className="num">27.82&nbsp;M</b></div>
            <div className="row between"><span className="text-2">Decoder + heads (trained from scratch)</span><b className="num">4.11&nbsp;M</b></div>
            <div className="row between"><span className="text-2">Exported model (float16 storage)</span><b className="num">64&nbsp;MB</b></div>
          </div>
        </div>
      </div>
    </div>
  );
}
