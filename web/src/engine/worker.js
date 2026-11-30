// Inference worker: downloads (and caches) the ONNX model, runs the ConvNeXt-Tiny U-Net with ONNX Runtime Web on
// WebGPU when available (WASM otherwise), and applies the competition pipeline from pipeline.js.
import { WIN_X, upscaled, windowBatch, newAccumulator, addWindow, finish, applyRules, summarise, PLAIN_RULES } from "./pipeline.js";

const MODEL_FILE = "model/surfaceguard_convnext_unet.onnx";
const CACHE = "surfaceguard-model-v1";
let ort = null, session = null, backend = "", threads = 1;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function fetchModel(url) {
  try {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) { post({ type: "progress", phase: "model", value: 1, cached: true }); return new Uint8Array(await hit.arrayBuffer()); }
  } catch { /* Cache API unavailable (e.g. private mode) */ }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model download failed (HTTP ${res.status})`);
  const total = Number(res.headers.get("content-length")) || 64001208;
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > buf.length) throw new Error("model size mismatch");
    buf.set(value, got);
    got += value.length;
    if (got - last > 1 << 20) { last = got; post({ type: "progress", phase: "model", value: got / total }); }
  }
  const bytes = got === buf.length ? buf : buf.slice(0, got);
  try { const cache = await caches.open(CACHE); await cache.put(url, new Response(bytes.slice())); } catch { /* ignore */ }
  post({ type: "progress", phase: "model", value: 1 });
  return bytes;
}

async function init(base, forceCpu) {
  let gpu = false;
  if (!forceCpu) {
    try { gpu = !!(self.navigator.gpu && (await self.navigator.gpu.requestAdapter())); } catch { gpu = false; }
  }
  // the bundles locate their .wasm files (emitted by Vite next to them) on their own
  ort = gpu ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm");
  ort.env.logLevel = "error";                     // node-placement notices are informational, keep the console clean
  threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 4) - 1)) : 1;
  ort.env.wasm.numThreads = threads;
  const model = await fetchModel(new URL(MODEL_FILE, base).href);
  post({ type: "progress", phase: "compile", value: 0 });
  if (gpu) {
    try {
      session = await ort.InferenceSession.create(model, { executionProviders: ["webgpu"], graphOptimizationLevel: "all", logSeverityLevel: 3 });
      backend = "webgpu";
    } catch (e) { console.warn("WebGPU session failed, falling back to WASM:", e); session = null; }
  }
  if (!session) {
    session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], graphOptimizationLevel: "all", logSeverityLevel: 3 });
    backend = "wasm";
  }
  if (backend === "webgpu") {
    // a lost GPU device (driver reset, out of GPU memory) is reported so the app can switch to the CPU backend
    try {
      const dev = await Promise.resolve(ort.env.webgpu?.device);
      dev?.lost?.then((info) => post({ type: "gpu-lost", message: info?.message || "the GPU device was lost" }));
    } catch { /* device handle not exposed */ }
    // compile the GPU kernels once so the first click is fast; a GPU that cannot do this falls back to WASM here
    try {
      const z = new ort.Tensor("float32", new Float32Array(256 * 800), [1, 1, 256, 800]);
      await Promise.race([session.run({ x: z }), new Promise((_, rej) => setTimeout(() => rej(new Error("GPU warm-up timed out")), 30000))]);
    } catch (e) {
      console.warn("WebGPU warm-up failed, using WASM:", e?.message || e);
      session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"], graphOptimizationLevel: "all", logSeverityLevel: 3 });
      backend = "wasm";
    }
  }
  post({ type: "ready", backend, threads });
}

async function run({ id, gray, tta, rules }) {
  const t0 = performance.now();
  const up = upscaled(gray);
  const acc = newAccumulator();
  for (let k = 0; k < WIN_X.length; k++) {
    const b = windowBatch(up, WIN_X[k], tta);
    const out = await session.run({ x: new ort.Tensor("float32", b.data, b.dims) });
    addWindow(acc, WIN_X[k], out.seg.data, out.cls.data, b.dims[0]);
    post({ type: "step", id, value: (k + 1) / WIN_X.length });
  }
  const { seg, cls } = finish(acc);
  const masks = applyRules(seg, cls, rules || PLAIN_RULES);
  const rows = summarise(seg, cls, masks);
  const ms = performance.now() - t0;
  post({ type: "result", id, seg, cls, masks, rows, ms }, [seg.buffer, ...masks.map((m) => m.buffer)]);
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") await init(msg.base, msg.forceCpu);
    else if (msg.type === "run") await run(msg);
  } catch (err) {
    post({ type: "error", id: msg.id, message: err?.message || String(err) });
  }
};
