// JS pipeline + ONNX Runtime Web (WASM, in Node) against the Python reference results.
//   node test/pipeline.test.mjs <model.onnx> <fixtures.json>
import fs from "node:fs";
import * as ort from "onnxruntime-web";
import { CLASS_NAMES, WIN_X, upscaled, windowBatch, newAccumulator, addWindow, finish, applyRules, rleEncode, PLAIN_RULES, H, W } from "../src/engine/pipeline.js";

const [modelPath, fixPath] = process.argv.slice(2);
const fx = JSON.parse(fs.readFileSync(fixPath, "utf8"));
ort.env.wasm.numThreads = 4;
const session = await ort.InferenceSession.create(fs.readFileSync(modelPath), { executionProviders: ["wasm"] });

function decode(rle) {
  const m = new Uint8Array(H * W);
  if (!rle.trim()) return m;
  const s = rle.split(" ").map(Number);
  for (let k = 0; k < s.length; k += 2) for (let p = s[k] - 1; p < s[k] - 1 + s[k + 1]; p++) m[(p % H) * W + Math.floor(p / H)] = 1;
  return m;
}
function iou(a, b) {
  let i = 0, u = 0;
  for (let k = 0; k < a.length; k++) { i += a[k] & b[k]; u += a[k] | b[k]; }
  return u ? i / u : 1;
}

let identical = 0, total = 0, worst = 1, maxCls = 0;
for (const s of fx.strips) {
  const gray = Uint8Array.from(Buffer.from(s.gray_b64, "base64"));
  for (const mode of ["tta", "fast"]) {
    const t0 = Date.now();
    const up = upscaled(gray);
    const acc = newAccumulator();
    for (const x0 of WIN_X) {
      const b = windowBatch(up, x0, mode === "tta");
      const out = await session.run({ x: new ort.Tensor("float32", b.data, b.dims) });
      addWindow(acc, x0, out.seg.data, out.cls.data, b.dims[0]);
    }
    const { seg, cls } = finish(acc);
    const ms = Date.now() - t0;
    for (let c = 0; c < 4; c++) maxCls = Math.max(maxCls, Math.abs(cls[c] - s[mode].cls[c]));
    for (const [rname, rules] of [["competition", fx.rules], ["plain", PLAIN_RULES]]) {
      const masks = applyRules(seg, cls, rules);
      masks.forEach((m, c) => {
        const mine = rleEncode(m), ref = s[mode].rle[rname][c];
        total++;
        if (mine === ref) identical++;
        else {
          const q = iou(m, decode(ref));
          worst = Math.min(worst, q);
          console.log(`  differs: ${s.name} ${mode} ${rname} ${CLASS_NAMES[c]} mask IoU ${q.toFixed(4)}`);
        }
      });
    }
    if (mode === "tta") console.log(`${s.name}: ${ms} ms (3 windows x 3 flips, WASM in Node)`);
  }
}
console.log(`identical RLE strings: ${identical}/${total} | worst IoU of the differing masks: ${worst.toFixed(4)} | max presence diff: ${maxCls.toExponential(2)}`);
// RLE round trip on a synthetic mask
const m = new Uint8Array(H * W); m[0] = 1; m[W * H - 1] = 1; for (let x = 10; x < 20; x++) m[5 * W + x] = 1;
console.log("RLE round trip:", iou(decode(rleEncode(m)), m) === 1 ? "ok" : "FAILED", "|", rleEncode(m).split(" ").slice(0, 6).join(" "), "...");
