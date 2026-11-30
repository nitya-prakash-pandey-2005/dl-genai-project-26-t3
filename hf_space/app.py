"""SurfaceGuard AI — Hugging Face Space: steel-surface defect segmentation with the v19 ConvNeXt-Tiny U-Net."""
import glob
import json
import os
import tempfile

import cv2
import gradio as gr
import numpy as np
import pandas as pd

import inference as inf

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS, RULES = inf.default_paths()
MODEL = inf.SurfaceGuard(WEIGHTS, RULES, threads=int(os.environ.get("SG_THREADS", "0")) or None)
EVAL_PATH = os.path.join(HERE, "models", "app_evaluation.json")
EVAL = json.load(open(EVAL_PATH, encoding="utf-8")) if os.path.exists(EVAL_PATH) else None
EXAMPLES = sorted(glob.glob(os.path.join(HERE, "examples", "*.jpg")))
RULE_CHOICES = {"Competition rules (tuned in v19)": "competition", "Plain (presence ≥ 0.5, pixel > 0.5)": "plain"}
NICE = {"defect_a": "defect_a · small spots", "defect_b": "defect_b · thin vertical lines",
        "defect_c": "defect_c · tall bands", "defect_d": "defect_d · wide patches"}


def legend_html():
    chips = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:18px">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:rgb{inf.CLASS_COLORS[c]}"></span>{NICE[c]}</span>'
        for c in inf.CLASS_NAMES)
    return f'<div style="font-size:0.92em;line-height:2">{chips}</div>'


def upscale(img, k=2):
    return cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def image_id_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def analyse_one(path, tta=True, rule_label=None):
    if path is None:
        raise gr.Error("Please upload a strip image (or click one of the examples).")
    gray, note = inf.read_strip(path)
    rules = RULE_CHOICES.get(rule_label, "competition")
    res = MODEL.analyse(gray, tta=tta, rules=rules)
    img_id = image_id_of(path)
    found = [r for r in res["rows"] if r["present"]]
    if found:
        parts = [f"**{r['defect']}** ({r['regions']} region{'s' if r['regions'] != 1 else ''}, "
                 f"{r['area_px']:,} px = {r['area_pct']:.2f}% of the strip)" for r in found]
        verdict = "### Defects detected\n" + "\n".join(f"- {p}" for p in parts)
    else:
        verdict = "### No defect detected\nAll four masks are empty — the strip is predicted to be clean."
    verdict += (f"\n\n<sub>{'3 windows × 3 flips (full TTA)' if tta else '3 windows, no flips (fast)'} · "
                f"{res['seconds']:.1f} s on CPU · image id `{img_id}`</sub>")
    if note:
        verdict += f"\n\n> ⚠️ {note}"
    table = pd.DataFrame([{
        "Defect": r["defect"], "Detected": "yes" if r["present"] else "no",
        "Presence probability": round(r["presence_prob"], 3), "Max pixel probability": round(r["max_pixel_prob"], 3),
        "Regions": r["regions"], "Area (px)": r["area_px"], "Area (% of strip)": round(r["area_pct"], 2)}
        for r in res["rows"]])
    heat = [(upscale(inf.heatmap(res["seg"][c], n)), f"{n}: pixel probability (max {res['seg'][c].max():.2f})")
            for c, n in enumerate(inf.CLASS_NAMES)]
    rle_rows = pd.DataFrame([{"image_id": img_id, "defect_type": r["defect"], "mask_rle": r["rle"]} for r in res["rows"]])
    csv_path = os.path.join(tempfile.mkdtemp(), f"{img_id}_prediction.csv")
    rle_rows.to_csv(csv_path, index=False)
    rle_text = rle_rows.to_csv(index=False)
    return upscale(inf.overlay(gray, res["masks"])), verdict, table, heat, rle_text, csv_path


def analyse_example(path):
    return analyse_one(path, True, list(RULE_CHOICES)[0])


def analyse_batch(files, tta, rule_label, progress=gr.Progress()):
    if not files:
        raise gr.Error("Please upload one or more strip images.")
    paths = [f if isinstance(f, str) else f.name for f in files]
    if len(paths) > 100:
        raise gr.Error(f"{len(paths)} files uploaded; the free CPU Space handles up to 100 per batch.")
    rules = RULE_CHOICES.get(rule_label, "competition")
    sub_rows, summary, gallery = [], [], []
    for path in progress.tqdm(paths, desc="Segmenting strips"):
        gray, note = inf.read_strip(path)
        res = MODEL.analyse(gray, tta=tta, rules=rules)
        img_id = image_id_of(path)
        for r in res["rows"]:
            sub_rows.append({"image_id": img_id, "defect_type": r["defect"], "mask_rle": r["rle"]})
        found = [r["defect"] for r in res["rows"] if r["present"]]
        summary.append({"image_id": img_id, "Defects": ", ".join(found) if found else "none (clean)",
                        **{f"{r['defect']} area %": round(r["area_pct"], 2) for r in res["rows"]},
                        "Note": "resized" if note else ""})
        if len(gallery) < 30:
            gallery.append((upscale(inf.overlay(gray, res["masks"])), f"{img_id}: {', '.join(found) or 'clean'}"))
    sub = pd.DataFrame(sub_rows)
    csv_path = os.path.join(tempfile.mkdtemp(), "submission.csv")
    sub.to_csv(csv_path, index=False)
    summ = pd.DataFrame(summary)
    n_def = int((summ["Defects"] != "none (clean)").sum())
    head = (f"### {len(paths)} strips processed\n{n_def} with at least one defect, {len(paths) - n_def} clean. "
            f"`submission.csv` has {len(sub):,} rows (one per strip and defect type, empty mask = `\" \"`).")
    return head, summ, gallery, csv_path


def about_markdown():
    m = MODEL.meta["models"]["ns_cnx_s301"]
    lines = [
        "## The model",
        "A **U-Net with an ImageNet-pretrained ConvNeXt-Tiny encoder** (31.93 M parameters) and a presence head on the "
        "bottleneck. It is the best single model of the project: **holdout strict score "
        f"{m['best_strict']:.4f}** (default rule, best epoch {m['best_epoch']} of {m['epochs_run']}), trained on the "
        f"9,114 training strips plus {m['pseudo_labelled']:,} pseudo-labelled test strips (third self-training round).",
        "",
        "The ensemble this model belongs to scored **0.72090 on the final Kaggle leaderboard** (all test data). This Space "
        "runs the single model with the same test-time augmentation and the per-class rules that were tuned for that "
        "submission.",
        "",
        "## How a strip is processed",
        "1. Grayscale strip, z-score normalised with the training statistics (mean 0.344, std 0.186).",
        "2. Upscaled 2× to 256 × 1600; three overlapping 256 × 800 windows; each window predicted as is, flipped "
        "horizontally and flipped vertically; flips undone and averaged; back to 128 × 800.",
        "3. Per class: the presence probability gates the class, pixels above the class threshold are kept, and connected "
        "regions that are too small or never confident enough are removed.",
        "4. Each mask is written as run-length encoding (1-based, column-major), the competition's submission format.",
        "",
        "| Class | Presence gate | Pixel threshold | Region peak | Min area (px) |",
        "|---|---|---|---|---|",
    ]
    for c in inf.CLASS_NAMES:
        p = MODEL.competition_rules[c]
        lines.append(f"| {c} | {p['cls_threshold'] or '—'} | {p['pixel_threshold']} | "
                     f"{p['component_threshold'] or '—'} | {p['min_area'] or '—'} |")
    if EVAL:
        comp, plain = EVAL["competition"], EVAL["plain"]
        lines += [
            "",
            f"## Measured on {EVAL['n_strips']} holdout strips (never used for training)",
            "| Rules | Strict score | Official score | Foreground Dice | Empty accuracy |",
            "|---|---|---|---|---|",
            f"| Competition rules | {comp['strict']:.4f} | {comp['official']:.4f} | {comp['fg_dice']:.4f} | {comp['empty_acc']:.4f} |",
            f"| Plain 0.5 / 0.5 | {plain['strict']:.4f} | {plain['official']:.4f} | {plain['fg_dice']:.4f} | {plain['empty_acc']:.4f} |",
            "",
            "Official = 0.7 × foreground Dice + 0.2 × false-positive score + 0.1 × empty accuracy; strict = 0.7 × "
            "foreground Dice + 0.3 × empty accuracy. Clean holdout strips (the test strips are noisier).",
        ]
    lines += [
        "",
        "## Architecture",
        "![ConvNeXt-Tiny U-Net](https://raw.githubusercontent.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3/main/"
        "assets/architectures/convnext_unet_architecture.png)",
        "",
        "## Project",
        "Code, notebooks, report and every Kaggle version: "
        "[github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3]"
        "(https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3) · "
        "Introduction to Deep Learning & GenAI project (T3-2026) · Nitya Prakash Pandey (24f1001238).",
        "",
        "**Limits:** trained only on 128 × 800 grayscale steel strips from one line-scan camera; other images are resized "
        "and the predictions are not meaningful. The thin, rare classes (`defect_a`, `defect_b`) are the hardest.",
    ]
    return "\n".join(lines)


CSS = """
#title h1 {margin-bottom: 0.2em}
.strip img {image-rendering: pixelated}
"""

with gr.Blocks(title="SurfaceGuard AI", theme=gr.themes.Soft(primary_hue="blue"), css=CSS) as demo:
    gr.Markdown(
        "# SurfaceGuard AI — Industrial Surface Defect Segmentation\n"
        "Upload a **128 × 800 grayscale steel strip**. A ConvNeXt-Tiny U-Net marks every pixel of four defect types "
        "and returns the masks in the competition's run-length format. Final leaderboard score of the project: "
        "**0.72090**.", elem_id="title")
    gr.HTML(legend_html())
    with gr.Tabs():
        with gr.Tab("Analyse a strip"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="filepath", label="Steel strip (128 × 800, grayscale)", height=220,
                                   sources=["upload", "clipboard"])
                    tta = gr.Checkbox(value=True, label="Full test-time augmentation (3 flips, ~3× slower, as in "
                                                        "the competition)")
                    rule = gr.Radio(list(RULE_CHOICES), value=list(RULE_CHOICES)[0], label="Decision rules")
                    btn = gr.Button("Segment defects", variant="primary")
                with gr.Column(scale=2):
                    out_img = gr.Image(label="Detected defects (coloured masks with outlines)", elem_classes="strip",
                                       interactive=False)
                    verdict = gr.Markdown()
                    table = gr.Dataframe(label="Per-class result", interactive=False, wrap=True)
            with gr.Accordion("Probability maps (per class, before the decision rules)", open=False):
                heat = gr.Gallery(label="Pixel probabilities", columns=1, height="auto", object_fit="contain",
                                  elem_classes="strip")
            with gr.Accordion("Run-length encoding (competition submission format)", open=False):
                rle = gr.Code(label="image_id,defect_type,mask_rle", language=None, lines=6)
                csv_one = gr.File(label="Download as CSV")
            outputs = [out_img, verdict, table, heat, rle, csv_one]
            btn.click(analyse_one, [inp, tta, rule], outputs)
            if EXAMPLES:
                gr.Examples(examples=[[p] for p in EXAMPLES], inputs=[inp], outputs=outputs, fn=analyse_example,
                            run_on_click=True, cache_examples=False, examples_per_page=12,
                            label="Example strips from the holdout split (click one to run it)")
        with gr.Tab("Batch → submission.csv"):
            gr.Markdown("Upload many strips at once (up to 100). The file names become the `image_id`s of a "
                        "`submission.csv` in the competition format (4 rows per strip).")
            with gr.Row():
                with gr.Column(scale=1):
                    files = gr.File(file_count="multiple", file_types=["image"], label="Strip images")
                    tta_b = gr.Checkbox(value=False, label="Full test-time augmentation (slower)")
                    rule_b = gr.Radio(list(RULE_CHOICES), value=list(RULE_CHOICES)[0], label="Decision rules")
                    btn_b = gr.Button("Segment all", variant="primary")
                with gr.Column(scale=2):
                    head_b = gr.Markdown()
                    csv_b = gr.File(label="submission.csv")
                    summ_b = gr.Dataframe(label="Per-strip summary", interactive=False, wrap=True)
            gal_b = gr.Gallery(label="Overlays (first 30 strips)", columns=1, height="auto", object_fit="contain",
                               elem_classes="strip")
            btn_b.click(analyse_batch, [files, tta_b, rule_b], [head_b, summ_b, gal_b, csv_b])
        with gr.Tab("About the model"):
            gr.Markdown(about_markdown())

demo.queue(max_size=32, default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch()
