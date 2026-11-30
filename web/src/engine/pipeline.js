// SurfaceGuard inference pipeline, a line-by-line port of hf_space/inference.py (the v19 notebook's predict_with and
// apply_rule). Pure functions on typed arrays: runs in the browser worker and in Node tests.
export const CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"];
export const H = 128, W = 800, N_PIX = H * W;
export const NORM_MEAN = 0.344, NORM_STD = 0.1857;
export const SCALE = 2, CROP_W = 800, WIN_X = [0, 400, 800];
const H2 = H * SCALE, W2 = W * SCALE;

export const PLAIN_RULES = Object.fromEntries(CLASS_NAMES.map((c) => [c, { cls_threshold: 0.5, pixel_threshold: 0.5, component_threshold: 0, min_area: 0 }]));

// ---------- 1. normalise + 2x bilinear upscaling (torch: align_corners=False) ----------
function srcIndex(o, inSize) {
  let s = (o + 0.5) / SCALE - 0.5;
  if (s < 0) s = 0;
  const i0 = Math.min(Math.floor(s), inSize - 1);
  const i1 = Math.min(i0 + 1, inSize - 1);
  return [i0, i1, s - i0];
}

export function upscaled(gray) {
  const x = new Float32Array(N_PIX);
  for (let i = 0; i < N_PIX; i++) x[i] = (gray[i] / 255 - NORM_MEAN) / NORM_STD;
  const rows = Array.from({ length: H2 }, (_, o) => srcIndex(o, H));
  const cols = Array.from({ length: W2 }, (_, o) => srcIndex(o, W));
  const out = new Float32Array(H2 * W2);
  for (let oy = 0; oy < H2; oy++) {
    const [y0, y1, ly] = rows[oy];
    const r0 = y0 * W, r1 = y1 * W;
    for (let ox = 0; ox < W2; ox++) {
      const [x0, x1, lx] = cols[ox];
      const top = (1 - lx) * x[r0 + x0] + lx * x[r0 + x1];
      const bot = (1 - lx) * x[r1 + x0] + lx * x[r1 + x1];
      out[oy * W2 + ox] = (1 - ly) * top + ly * bot;
    }
  }
  return out;
}

// ---------- 2. one window -> network input batch (original, horizontal flip, vertical flip) ----------
export function windowBatch(up, x0, tta) {
  const n = tta ? 3 : 1, plane = H2 * CROP_W;
  const out = new Float32Array(n * plane);
  for (let y = 0; y < H2; y++) {
    for (let x = 0; x < CROP_W; x++) {
      const v = up[y * W2 + x0 + x];
      out[y * CROP_W + x] = v;
      if (tta) {
        out[plane + y * CROP_W + (CROP_W - 1 - x)] = v;            // flip width  (torch dim -1)
        out[2 * plane + (H2 - 1 - y) * CROP_W + x] = v;            // flip height (torch dim -2)
      }
    }
  }
  return { data: out, dims: [n, 1, H2, CROP_W] };
}

// ---------- 3. accumulate one window's outputs (flips undone, averaged) ----------
export function newAccumulator() {
  return { seg: new Float32Array(4 * H2 * W2), count: new Float32Array(W2), cls: new Float32Array(4) };
}

export function addWindow(acc, x0, seg, cls, n) {
  // seg: (n, 4, H2, CROP_W) probabilities, cls: (n, 4) probabilities
  const plane = H2 * CROP_W;
  for (let c = 0; c < 4; c++) {
    for (let y = 0; y < H2; y++) {
      for (let x = 0; x < CROP_W; x++) {
        let v = seg[(0 * 4 + c) * plane + y * CROP_W + x];
        if (n === 3) {
          v += seg[(1 * 4 + c) * plane + y * CROP_W + (CROP_W - 1 - x)];
          v += seg[(2 * 4 + c) * plane + (H2 - 1 - y) * CROP_W + x];
        }
        acc.seg[c * H2 * W2 + y * W2 + x0 + x] += v / n;
      }
    }
  }
  for (let x = 0; x < CROP_W; x++) acc.count[x0 + x] += 1;
  for (let c = 0; c < 4; c++) {
    let m = 0;
    for (let k = 0; k < n; k++) m += cls[k * 4 + c];
    acc.cls[c] = Math.max(acc.cls[c], m / n);
  }
}

// round half to even, like numpy.rint
function rint(v) {
  const r = Math.round(v);
  return Math.abs(v - Math.trunc(v)) === 0.5 ? 2 * Math.round(v / 2) : r;
}

// ---------- 4. stitch windows, 2x average pool back to 128 x 800, store in 1/255 steps ----------
export function finish(acc) {
  const seg = new Float32Array(4 * N_PIX);
  for (let c = 0; c < 4; c++) {
    const base = c * H2 * W2;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const a = base + (2 * y) * W2 + 2 * x, b = a + W2;
        const p = (acc.seg[a] / acc.count[2 * x] + acc.seg[a + 1] / acc.count[2 * x + 1]
          + acc.seg[b] / acc.count[2 * x] + acc.seg[b + 1] / acc.count[2 * x + 1]) / 4;
        seg[c * N_PIX + y * W + x] = Math.min(255, Math.max(0, rint(p * 255))) / 255;
      }
    }
  }
  return { seg, cls: Float32Array.from(acc.cls) };
}

// ---------- 5. decision rules ----------
// 8-connected components of `binary`; keeps those with area >= minArea and (compT > 0) a pixel with prob > compT
export function filterComponents(binary, prob, minArea, compT) {
  let any = false;
  for (let i = 0; i < N_PIX; i++) if (binary[i]) { any = true; break; }
  if (!any || (minArea <= 0 && compT <= 0)) return binary;
  const labels = new Int32Array(N_PIX).fill(-1);
  const out = new Uint8Array(N_PIX);
  const stack = new Int32Array(N_PIX);
  for (let start = 0; start < N_PIX; start++) {
    if (!binary[start] || labels[start] !== -1) continue;
    let sp = 0, n = 0, peak = false;
    const members = [];
    stack[sp++] = start;
    labels[start] = start;
    while (sp) {
      const i = stack[--sp];
      members.push(i);
      n++;
      if (prob[i] > compT) peak = true;
      const y = (i / W) | 0, x = i - y * W;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if ((dx === 0 && dy === 0) || xx < 0 || xx >= W) continue;
          const j = yy * W + xx;
          if (binary[j] && labels[j] === -1) { labels[j] = start; stack[sp++] = j; }
        }
      }
    }
    if (n >= minArea && (compT <= 0 || peak)) for (const i of members) out[i] = 1;
  }
  return out;
}

export function applyRules(seg, cls, rules) {
  return CLASS_NAMES.map((name, c) => {
    const p = rules[name];
    if (cls[c] < p.cls_threshold) return new Uint8Array(N_PIX);
    const prob = seg.subarray(c * N_PIX, (c + 1) * N_PIX);
    const t = p.pixel_threshold;
    const binary = new Uint8Array(N_PIX);
    for (let i = 0; i < N_PIX; i++) binary[i] = prob[i] > t ? 1 : 0;
    return filterComponents(binary, prob, p.min_area, p.component_threshold || 0);
  });
}

// ---------- 6. masks -> numbers, RLE ----------
export function countRegions(mask) {
  const seen = new Uint8Array(N_PIX);
  const stack = new Int32Array(N_PIX);
  let regions = 0;
  for (let s = 0; s < N_PIX; s++) {
    if (!mask[s] || seen[s]) continue;
    regions++;
    let sp = 0;
    stack[sp++] = s; seen[s] = 1;
    while (sp) {
      const i = stack[--sp];
      const y = (i / W) | 0, x = i - y * W;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        const j = yy * W + xx;
        if (mask[j] && !seen[j]) { seen[j] = 1; stack[sp++] = j; }
      }
    }
  }
  return regions;
}

export function rleEncode(mask) {
  // 1-based start + length over the column-major flattening; empty mask -> " "
  const runs = [];
  let prev = 0, start = 0, pos = 0;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const v = mask[y * W + x];
      pos++;
      if (v && !prev) start = pos;
      if (!v && prev) runs.push(start, pos - start);
      prev = v;
    }
  }
  if (prev) runs.push(start, pos + 1 - start);
  return runs.length ? runs.join(" ") : " ";
}

export function summarise(seg, cls, masks) {
  return CLASS_NAMES.map((name, c) => {
    const m = masks[c];
    let area = 0;
    for (let i = 0; i < N_PIX; i++) area += m[i];
    let maxP = 0;
    const prob = seg.subarray(c * N_PIX, (c + 1) * N_PIX);
    for (let i = 0; i < N_PIX; i++) if (prob[i] > maxP) maxP = prob[i];
    return { defect: name, present: area > 0, presence: cls[c], maxPixel: maxP, regions: area ? countRegions(m) : 0,
      area, areaPct: (100 * area) / N_PIX, rle: rleEncode(m) };
  });
}

// ---------- 7. input image -> 128 x 800 grayscale (RGBA pixels from a canvas) ----------
export function rgbaToGray(rgba, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    const r = rgba[j], gg = rgba[j + 1], b = rgba[j + 2];
    g[i] = r === gg && gg === b ? r : Math.round(0.299 * r + 0.587 * gg + 0.114 * b);
  }
  return g;
}
