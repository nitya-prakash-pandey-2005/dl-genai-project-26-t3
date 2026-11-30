# SurfaceGuard AI web app (Hugging Face Space)

Live: **https://huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai**
(direct: https://nitya-prakash-pandey-surfaceguard-ai.static.hf.space)

A static web app that runs the v19 **ConvNeXt-Tiny U-Net** in the browser with ONNX Runtime Web: WebGPU when
available, multi-threaded WebAssembly otherwise (with automatic fallback if the GPU fails). Images never leave the
visitor's device. Ten sections: Home, Analyse a strip, Rule playground, Batch → `submission.csv`, Gallery (ten
holdout strips with ground truth), Dataset insights, Experiments, Model card, How scoring works and About. The
"temper" theme (steel heat-tint colours) is the default; animations use anime.js and respect reduced motion.

| File | Role |
|---|---|
| `src/engine/pipeline.js` | the competition pipeline in JavaScript (2× upscaling, 3 windows × 3 flips, stitching, rules, components, RLE), a line-by-line port of `hf_space/inference.py` |
| `src/engine/worker.js` | web worker: downloads and caches the ONNX model, picks WebGPU or WASM, runs the pipeline |
| `src/engine/client.js` | worker client (status store, watchdog and CPU fallback), image decoding, overlays, CSV |
| `src/pages/*.jsx` | the ten sections (UI kit: `src/ui`, `src/shell`, `src/styles`; extra components in `src/kit2.jsx`, animations in `src/lib/anim.js`) |
| `src/data/project.json` | dataset facts, version history and model pool for the Insights/Experiments pages, made by `hf_space/make_project_data.py` |
| `test/pipeline.test.mjs` | Node test: JS pipeline + ONNX Runtime against the Python reference |
| `deploy_space.py` | uploads `dist/` with `space/README.md` as a static Space |

**Checks done:** ONNX vs. PyTorch probabilities within 0.0016; JS pipeline (Node) vs. Python: 151/160 identical RLE
strings, the rest IoU ≥ 0.998; browser (WebGPU, browser JPEG decoding) vs. Python on the 10 examples: 35/40 identical
masks, the rest IoU ≥ 0.9993. On 600 holdout strips the same model and rules score 0.7576 official / 0.7453 strict.

**Build and deploy**

```bash
python hf_space/export_onnx.py models/convnext_unet.pth web/public/model/surfaceguard_convnext_unet.onnx
# web/public/examples/*.jpg and src/data/{meta,examples}.json come from the holdout evaluation (see hf_space/)
cd web && npm install && npx vite build && cd ..
python web/deploy_space.py            # needs `hf auth login` with a write token
```

Why static: Hugging Face now hosts Gradio/Docker Spaces on CPU only for PRO accounts; static Spaces are free, and
in-browser inference needs no server. `hf_space/app.py` is the equivalent Gradio (server) version.
