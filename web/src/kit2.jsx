// Extra UI components for SurfaceGuard, built on the kit tokens.
import { useEffect, useRef, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { useCountUp, useGrowBars } from "./lib/anim";
import { THEMES, getTheme, setTheme } from "./lib/theme";

export function CountUp({ value, decimals = 0, prefix = "", suffix = "", className = "" }) {
  const ref = useCountUp(value, { decimals });
  return <span className={`num ${className}`}>{prefix}<span ref={ref}>{value}</span>{suffix}</span>;
}

// Horizontal bars that grow in; rows: [{ label, value (0..max), display, color, sub }]
export function Bars({ rows, max = 100, height = 10, labelWidth = 120 }) {
  const ref = useGrowBars([JSON.stringify(rows.map((r) => r.value)), max]);
  return (
    <div className="bars" ref={ref} style={{ "--lw": `${labelWidth}px` }}>
      {rows.map((r) => (
        <div className="bars-row" key={r.label}>
          <span className="bars-label">{r.swatch && <i className="dot-sw" style={{ background: r.swatch }} />}<span className="truncate">{r.label}</span></span>
          <span className="bars-track" style={{ height }}>
            <i data-w={Math.max(0, Math.min(100, (r.value / max) * 100)).toFixed(2)} style={{ background: r.color || "var(--grad)" }} />
          </span>
          <span className="bars-val num">{r.display ?? r.value}</span>
          {r.sub && <span className="bars-sub tiny muted">{r.sub}</span>}
        </div>
      ))}
    </div>
  );
}

// Two images of the same strip; drag (or use the arrow keys) to compare them.
export function CompareSlider({ before, after, labelBefore = "Input", labelAfter = "Prediction" }) {
  const [pos, setPos] = useState(50);
  const box = useRef(null);
  const a = useRef(null), b = useRef(null);
  useEffect(() => { if (before && a.current) a.current.getContext("2d").putImageData(before, 0, 0); }, [before]);
  useEffect(() => { if (after && b.current) b.current.getContext("2d").putImageData(after, 0, 0); }, [after]);
  const move = (clientX) => {
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  };
  return (
    <div className="compare" ref={box}
      onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); move(e.clientX); }}
      onPointerMove={(e) => { if (e.buttons) move(e.clientX); }}>
      <canvas ref={a} width={800} height={128} className="strip" aria-label={labelBefore} />
      <div className="compare-top" style={{ clipPath: `inset(0 0 0 ${pos}%)` }}>
        <canvas ref={b} width={800} height={128} className="strip" aria-label={labelAfter} />
      </div>
      <div className="compare-handle" style={{ left: `${pos}%` }} role="slider" tabIndex={0} aria-label="Compare input and prediction"
        aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pos)}
        onKeyDown={(e) => { if (e.key === "ArrowLeft") setPos((p) => Math.max(0, p - 5)); if (e.key === "ArrowRight") setPos((p) => Math.min(100, p + 5)); }}>
        <span />
      </div>
      <span className="compare-tag left">{labelBefore}</span>
      <span className="compare-tag right">{labelAfter}</span>
    </div>
  );
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="tabs-line" role="tablist">
      {tabs.map((t) => (
        <button key={t.value} role="tab" aria-selected={value === t.value} className={value === t.value ? "on" : ""} onClick={() => onChange(t.value)}>
          {t.icon && <t.icon size={15} />}{t.label}
        </button>
      ))}
    </div>
  );
}

export function RangeField({ label, value, min, max, step, onChange, fmt = (v) => v, hint }) {
  return (
    <label className="range-field">
      <span className="row between"><span className="small text-2">{label}</span><b className="num small">{fmt(value)}</b></span>
      <input type="range" className="slider" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <span className="tiny muted">{hint}</span>}
    </label>
  );
}

export function SectionCard({ to, icon: Icon, title, text, tone = "var(--pink)" }) {
  return (
    <a className="section-card" href={`#${to}`} style={{ "--tone": tone }}>
      <span className="section-ic"><Icon size={19} /></span>
      <span className="grow">
        <b>{title}</b>
        <span className="small text-2">{text}</span>
      </span>
      <ArrowUpRight size={16} className="section-go" />
    </a>
  );
}

export function Timeline({ items }) {
  return (
    <ol className="timeline">
      {items.map((it) => (
        <li key={it.key || it.title}>
          <span className="tl-dot" style={it.color ? { background: it.color } : undefined} />
          <div className="tl-body">
            <div className="row between wrap" style={{ gap: 8 }}><b>{it.title}</b>{it.right}</div>
            {it.text && <div className="small text-2">{it.text}</div>}
            {it.extra}
          </div>
        </li>
      ))}
    </ol>
  );
}

export function ThemePicker() {
  const [cur, setCur] = useState(getTheme());
  return (
    <div className="theme-picker">
      {THEMES.map((t) => (
        <button key={t.id} className={`theme-sw ${cur === t.id ? "on" : ""}`} onClick={() => { setTheme(t.id); setCur(t.id); }} aria-pressed={cur === t.id}>
          <i style={{ background: t.swatch }} />{t.label}
        </button>
      ))}
    </div>
  );
}
