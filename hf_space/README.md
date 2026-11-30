---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Steel surface defect segmentation with a ConvNeXt U-Net
---

# SurfaceGuard AI — Industrial Surface Defect Segmentation

> **Server (Gradio) version.** The deployed Space is the static, in-browser version in `web/` (Hugging Face now requires PRO for Gradio Spaces on CPU). This folder also holds the Python reference pipeline (`inference.py`), the ONNX export, the holdout evaluation and the example selection.

Upload a **128 × 800 grayscale steel strip** and the app marks, pixel by pixel, four kinds of surface defects
(`defect_a` small spots, `defect_b` thin vertical lines, `defect_c` tall bands, `defect_d` wide patches).

- **Model:** U-Net with an ImageNet-pretrained **ConvNeXt-Tiny** encoder and a presence head (31.93 M parameters),
  the best single model of the project (holdout strict score 0.7245). Its ensemble scored **0.72090 on the final
  Kaggle leaderboard**.
- **Inference:** exactly the competition pipeline — 2× upscaling, three overlapping windows × three flips (test-time
  augmentation), per-class presence gate, pixel threshold and connected-region filter, run-length encoding.
- **Tabs:** analyse one strip (overlay, per-class table, probability maps, RLE), **batch → `submission.csv`** in the
  competition format, and a model card with the measured holdout scores.

Runs on the free CPU hardware: about 4 s per strip with full test-time augmentation, about 1.5 s in fast mode.

Project repository (notebooks, report, training code):
[github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3](https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3)
· Introduction to Deep Learning & GenAI project (T3-2026) · Nitya Prakash Pandey (24f1001238).
