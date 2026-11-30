// Main-thread side of the inference worker: model status store, analyse() promise API, image decoding helpers.
// Robustness: if WebGPU fails (device lost, out of GPU memory, a run that never finishes), the worker is restarted on
// the WebAssembly backend and the unfinished jobs are sent again, so the user still gets a result.
import { useSyncExternalStore } from "react";
import { H, W, N_PIX, CLASS_NAMES, rgbaToGray } from "./pipeline.js";
import { toast } from "../ui";

let worker = null;
let state = { phase: "idle", progress: 0, backend: "", threads: 1, error: "", cached: false, fellBack: false };
const listeners = new Set();
const pending = new Map();                 // id -> { job, resolve, reject, onStep, timer }
let seq = 0;
let forceCpu = new URLSearchParams(window.location.search).get("cpu") === "1";   // ?cpu=1 forces WebAssembly
const set = (patch) => { state = { ...state, ...patch }; listeners.forEach((f) => f()); };
const GPU_LIMIT_MS = 45000, CPU_LIMIT_MS = 300000;

function spawn() {
  set({ phase: "loading", progress: 0 });
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "progress") set(m.phase === "model" ? { phase: "loading", progress: m.value, cached: !!m.cached } : { phase: "compiling" });
    else if (m.type === "ready") {
      set({ phase: "ready", backend: m.backend, threads: m.threads, progress: 1 });
      for (const [id, p] of pending) send(id, p);              // jobs interrupted by a restart
    } else if (m.type === "step") pending.get(m.id)?.onStep?.(m.value);
    else if (m.type === "result") { const p = pending.get(m.id); if (p) { clearTimeout(p.timer); pending.delete(m.id); p.resolve(m); } }
    else if (m.type === "gpu-lost") fallBackToCpu(m.message);
    else if (m.type === "error") {
      if (m.id && pending.has(m.id)) {
        if (state.backend === "webgpu") return fallBackToCpu(m.message);
        const p = pending.get(m.id); clearTimeout(p.timer); pending.delete(m.id); p.reject(new Error(m.message));
      } else set({ phase: "error", error: m.message });
    }
  };
  worker.onerror = (e) => (state.backend === "webgpu" ? fallBackToCpu(e.message) : set({ phase: "error", error: e.message || "the inference worker crashed" }));
  worker.postMessage({ type: "init", base: new URL(".", window.location.href).href, forceCpu });
}

function send(id, p) {
  clearTimeout(p.timer);
  const limit = state.backend === "webgpu" ? GPU_LIMIT_MS : CPU_LIMIT_MS;
  p.timer = setTimeout(() => {
    if (state.backend === "webgpu") fallBackToCpu("the GPU did not answer");
    else if (pending.has(id)) { pending.delete(id); p.reject(new Error("Inference took too long. Try the Fast mode.")); }
  }, limit);
  worker.postMessage(p.job);
}

function fallBackToCpu(reason) {
  if (forceCpu) return;
  forceCpu = true;
  console.warn("WebGPU failed, switching to the CPU backend:", reason);
  toast("Your GPU could not run the model, switched to the CPU (slower).", "warn");
  for (const p of pending.values()) clearTimeout(p.timer);
  try { worker?.terminate(); } catch { /* already gone */ }
  set({ fellBack: true, backend: "" });
  spawn();
}

export function startModel() {
  if (!worker) spawn();
}

export function useModel() {
  return useSyncExternalStore((f) => { listeners.add(f); return () => listeners.delete(f); }, () => state);
}

export function analyse(gray, { tta, rules }, onStep) {
  if (state.phase !== "ready") return Promise.reject(new Error("The model is still loading."));
  const id = ++seq;
  return new Promise((resolve, reject) => {
    const p = { job: { type: "run", id, gray, tta, rules }, resolve, reject, onStep, timer: null };
    pending.set(id, p);
    send(id, p);
  });
}

// ---------- images ----------
export async function decodeToGray(source) {
  const blob = typeof source === "string" ? await (await fetch(source)).blob() : source;
  const bmp = await createImageBitmap(blob);
  const ow = bmp.width, oh = bmp.height;
  const canvas = new OffscreenCanvas(W, H);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, W, H);
  bmp.close?.();
  const gray = rgbaToGray(ctx.getImageData(0, 0, W, H).data, W, H);
  const note = ow === W && oh === H ? "" : `The image was ${ow} × ${oh} px and was resized to ${W} × ${H}. The model was trained on ${W} × ${H} steel strips, so results on other images are not reliable.`;
  return { gray, note, width: ow, height: oh };
}

export const CLASS_RGB = { defect_a: [42, 120, 214], defect_b: [235, 104, 52], defect_c: [27, 175, 122], defect_d: [237, 161, 0] };
export const CLASS_INFO = {
  defect_a: "small spots", defect_b: "thin vertical lines", defect_c: "tall bands", defect_d: "wide patches",
};

export function grayImage(gray) {
  const img = new ImageData(W, H);
  for (let i = 0, j = 0; i < N_PIX; i++, j += 4) { img.data[j] = img.data[j + 1] = img.data[j + 2] = gray[i]; img.data[j + 3] = 255; }
  return img;
}

export function overlayImage(gray, masks, alpha = 0.45) {
  const img = grayImage(gray);
  CLASS_NAMES.forEach((name, c) => {
    const m = masks[c];
    if (!m) return;
    const [r, g, b] = CLASS_RGB[name];
    for (let i = 0; i < N_PIX; i++) {
      if (!m[i]) continue;
      const y = (i / W) | 0, x = i - y * W;
      const edge = (x === 0 || !m[i - 1]) || (x === W - 1 || !m[i + 1]) || (y === 0 || !m[i - W]) || (y === H - 1 || !m[i + W]);
      const j = i * 4, a = edge ? 1 : alpha;
      img.data[j] = (1 - a) * img.data[j] + a * r;
      img.data[j + 1] = (1 - a) * img.data[j + 1] + a * g;
      img.data[j + 2] = (1 - a) * img.data[j + 2] + a * b;
    }
  });
  return img;
}

export function heatImage(seg, c) {
  const [r, g, b] = CLASS_RGB[CLASS_NAMES[c]];
  const img = new ImageData(W, H);
  const off = c * N_PIX;
  for (let i = 0, j = 0; i < N_PIX; i++, j += 4) {
    const p = seg[off + i];
    img.data[j] = 24 + p * (r - 24); img.data[j + 1] = 24 + p * (g - 24); img.data[j + 2] = 28 + p * (b - 28); img.data[j + 3] = 255;
  }
  return img;
}

export function rleDecode(rle) {
  const m = new Uint8Array(N_PIX);
  if (!rle || !rle.trim()) return m;
  const s = rle.trim().split(/\s+/).map(Number);
  for (let k = 0; k < s.length; k += 2) for (let p = s[k] - 1; p < s[k] - 1 + s[k + 1]; p++) m[(p % H) * W + Math.floor(p / H)] = 1;
  return m;
}

export function downloadText(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function toCsv(rows) {
  const q = (v) => `"${String(v).replace(/"/g, '""')}"`;
  return ["image_id,defect_type,mask_rle", ...rows.map((r) => [r.image_id, r.defect_type, r.mask_rle].map(q).join(","))].join("\n") + "\n";
}
