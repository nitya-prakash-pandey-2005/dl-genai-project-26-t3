// App-specific building blocks on top of the kit components.
import { useEffect, useRef, useState } from "react";
import { UploadCloud, Cpu, Zap, AlertTriangle, Loader2 } from "lucide-react";
import { Badge, Progress } from "./ui";
import { CLASS_NAMES } from "./engine/pipeline.js";
import { CLASS_RGB, CLASS_INFO, useModel } from "./engine/client.js";

export function StripCanvas({ image, label, className = "" }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!image || !ref.current) return;
    ref.current.getContext("2d").putImageData(image, 0, 0);
  }, [image]);
  return (
    <div className={`strip-frame ${className}`}>
      {image ? <canvas ref={ref} width={800} height={128} className="strip" aria-label={label} /> : <div className="strip strip-empty" />}
    </div>
  );
}

export function DropZone({ multiple = false, onFiles, children }) {
  const [over, setOver] = useState(false);
  const input = useRef(null);
  useEffect(() => {
    if (multiple) return undefined;
    const onPaste = (e) => {
      const f = [...(e.clipboardData?.files || [])].filter((x) => x.type.startsWith("image/"));
      if (f.length) onFiles(f);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [multiple, onFiles]);
  const take = (list) => {
    const f = [...(list || [])].filter((x) => x.type.startsWith("image/") || /\.(jpe?g|png|bmp|webp)$/i.test(x.name));
    if (f.length) onFiles(f);
  };
  return (
    <button
      type="button"
      className={`dropzone ${over ? "over" : ""}`}
      onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files); }}
    >
      <UploadCloud size={26} />
      <span className="t">{children || (multiple ? "Drop strip images here or click to choose" : "Drop a strip here, click to choose, or paste")}</span>
      <span className="hud">{multiple ? "jpg · png · up to 200 files" : "128 × 800 grayscale · jpg or png"}</span>
      <input ref={input} type="file" accept="image/*" multiple={multiple} hidden onChange={(e) => { take(e.target.files); e.target.value = ""; }} />
    </button>
  );
}

export function Legend({ compact = false }) {
  return (
    <div className="legend">
      {CLASS_NAMES.map((c) => (
        <span key={c} className="legend-item">
          <i style={{ background: `rgb(${CLASS_RGB[c].join(",")})` }} />{c}{!compact && <span className="muted"> · {CLASS_INFO[c]}</span>}
        </span>
      ))}
    </div>
  );
}

export const swatch = (c) => ({ background: `rgb(${CLASS_RGB[c].join(",")})` });

export function ModelStatus() {
  const m = useModel();
  if (m.phase === "ready") {
    const Icon = m.backend === "webgpu" ? Zap : Cpu;
    return (
      <span className="mode-pill" title={m.backend === "webgpu" ? "Running on your GPU (WebGPU)" : `Running on your CPU (WebAssembly, ${m.threads} thread${m.threads > 1 ? "s" : ""})`}>
        <span className="pulse-dot" /><Icon size={14} />{m.backend === "webgpu" ? "WebGPU" : <>CPU<span className="pill-extra"> · {m.threads} thread{m.threads > 1 ? "s" : ""}</span></>}
      </span>
    );
  }
  if (m.phase === "error") return <span className="mode-pill"><AlertTriangle size={14} color="var(--rose)" />Model error</span>;
  return <span className="mode-pill"><Loader2 size={14} className="spin" />{m.phase === "compiling" ? "Preparing model" : `Loading model ${Math.round((m.progress || 0) * 100)}%`}</span>;
}

export function ModelBanner() {
  const m = useModel();
  if (m.phase === "ready") return null;
  if (m.phase === "error") {
    return (
      <div className="callout banner"><AlertTriangle size={18} color="var(--rose)" />
        <div><b>The model could not start.</b> <span className="muted">{m.error}</span><div className="small muted">Try reloading the page or another browser (Chrome or Edge recommended).</div></div>
      </div>
    );
  }
  return (
    <div className="callout banner">
      <Loader2 size={18} className="spin" />
      <div className="grow">
        <b>{m.phase === "compiling" ? "Preparing the model…" : m.cached ? "Loading the model from your browser cache…" : "Downloading the model (64 MB, once)…"}</b>
        <div className="small muted">Everything runs in your browser: images never leave your device.</div>
        <div style={{ marginTop: 8 }}><Progress value={m.phase === "compiling" ? 100 : (m.progress || 0) * 100} /></div>
      </div>
    </div>
  );
}

export function Verdict({ rows }) {
  const found = rows.filter((r) => r.present);
  if (!found.length) {
    return <div className="callout good-callout"><Badge tone="green" dot>Clean</Badge><span>No defect detected: all four masks are empty.</span></div>;
  }
  return (
    <div className="callout alert-callout">
      <Badge tone="rose" dot>{found.length} defect type{found.length > 1 ? "s" : ""}</Badge>
      <span className="row wrap" style={{ gap: 8 }}>
        {found.map((r) => <span key={r.defect} className="chip"><i className="dot-sw" style={swatch(r.defect)} />{r.defect} · {r.areaPct.toFixed(2)}%</span>)}
      </span>
    </div>
  );
}
