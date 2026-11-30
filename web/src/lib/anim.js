// anime.js helpers. Every animation is skipped (final state shown at once) when the visitor prefers reduced motion.
import { useEffect, useRef } from "react";
import { animate, createTimeline, stagger, svg } from "animejs";

export const reducedMotion = () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

// Number that counts up to `value` when it appears.
export function useCountUp(value, { decimals = 0, duration = 1400, delay = 0 } = {}) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const fmt = (v) => Number(v).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
    if (reducedMotion()) { el.textContent = fmt(value); return undefined; }
    const o = { v: 0 };
    el.textContent = fmt(0);
    const a = animate(o, { v: value, duration, delay, ease: "outExpo", onUpdate: () => { el.textContent = fmt(o.v); } });
    return () => a.revert?.();
  }, [value, decimals, duration, delay]);
  return ref;
}

// Bars inside `root` with data-w="0..100" grow to that width (staggered), re-run when `deps` change.
export function useGrowBars(deps = []) {
  const ref = useRef(null);
  useEffect(() => {
    const root = ref.current;
    if (!root) return undefined;
    const bars = [...root.querySelectorAll("[data-w]")];
    if (!bars.length) return undefined;
    if (reducedMotion()) { bars.forEach((b) => { b.style.width = `${b.dataset.w}%`; }); return undefined; }
    bars.forEach((b) => { b.style.width = "0%"; });
    const a = animate(bars, { width: (el) => `${el.dataset.w}%`, duration: 1100, delay: stagger(45), ease: "outQuart" });
    return () => a.revert?.();
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps
  return ref;
}

// Draw SVG paths (stroke) then pop the nodes in: used by the architecture diagram.
export function drawDiagram(root) {
  if (!root || reducedMotion()) return null;
  const tl = createTimeline({ defaults: { ease: "inOutQuad" } });
  const nodes = root.querySelectorAll(".node");
  const flows = root.querySelectorAll(".flow");
  const skips = root.querySelectorAll(".skip");
  tl.add(nodes, { opacity: { from: 0 }, duration: 520, delay: stagger(55), ease: "outQuad" })
    .add(svg.createDrawable(flows), { draw: ["0 0", "0 1"], duration: 700, delay: stagger(60) }, "-=500")
    .add(svg.createDrawable(skips), { draw: ["0 0", "0 1"], duration: 900, delay: stagger(140) }, "-=300");
  return tl;
}

// One-off "scan" sweep across an element (result reveal): a bright line passes over it.
export function scanSweep(el) {
  if (!el || reducedMotion()) return null;
  el.style.opacity = "1";
  return animate(el, { left: ["-4%", "102%"], duration: 950, ease: "inOutSine", onComplete: () => { el.style.opacity = "0"; } });
}

export { animate, createTimeline, stagger };
