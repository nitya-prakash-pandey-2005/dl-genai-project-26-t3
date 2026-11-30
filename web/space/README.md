---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
pinned: false
short_description: Steel surface defect segmentation in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# SurfaceGuard AI — Industrial Surface Defect Segmentation

Upload a **128 × 800 grayscale steel strip** and the app marks, pixel by pixel, four kinds of surface defects
(`defect_a` small spots, `defect_b` thin vertical lines, `defect_c` tall bands, `defect_d` wide patches).

- **Model:** U-Net with an ImageNet-pretrained **ConvNeXt-Tiny** encoder and a presence head (31.93 M parameters), the
  best single model of the project. Its ensemble scored **0.72090 on the final Kaggle leaderboard**; on 600 holdout
  strips the app reaches an official score of 0.7576 (strict 0.7453).
- **Runs entirely in your browser** with ONNX Runtime Web (WebGPU when available, WebAssembly otherwise). Images never
  leave your device. The 64 MB model is downloaded once and cached.
- **Same pipeline as the competition:** 2× upscaling, three overlapping windows × three flips (test-time
  augmentation), per-class presence gate, pixel threshold and region filter, run-length encoding.
- **Pages:** analyse one strip (overlay, per-class results, probability maps, RLE/CSV), batch → `submission.csv`,
  ten holdout examples with ground truth, and a model card.

Tip: open the app in its own tab (the ↗ button) for multi-threaded CPU inference; `?cpu=1` forces the CPU backend.

Code, notebooks and report:
[github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3](https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3)
· Introduction to Deep Learning & GenAI project (T3-2026) · Nitya Prakash Pandey (24f1001238).
