<p align="center">
  <a href="https://huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai">
    <img src="assets/brand/banner.jpg" alt="SurfaceGuard AI: pixel-level steel-surface defect segmentation that runs in your browser" width="100%">
  </a>
</p>

<h1 align="center">SurfaceGuard AI: Industrial Surface Defect Segmentation</h1>

<p align="center"><i>Nitya Prakash Pandey · Roll No. 24f1001238 · Introduction to DL & GenAI Project (T3-2026)</i></p>

<p align="center">
  <a href="https://huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md-dark.svg" alt="Open the live app in Hugging Face Spaces"></a>
</p>

> Pixel-level segmentation of four industrial surface-defect classes on `128 × 800` grayscale steel strips,
> under heavy class imbalance, a noisier test set and a test set that contains far more defects than the training set.

**Best leaderboard score: `0.72090`** (Kaggle v19, final leaderboard on all test data; previous best `0.71737`) ·
course cutoff `0.65` · leaderboard top `0.77545` ·
W&B project: [24f1001238-t32026](https://forge.coreweave.com/wandb/24f1001238-dl-genai-project/24f1001238-t32026)

---

## Problem

Each training image has four rows in `train.csv` (one per class, `defect_a`–`defect_d`) with a 1-indexed, column-major
run-length-encoded mask; an empty mask means the class is absent. 11,393 training strips, 3,000 test strips
(12,000 image–class pairs to predict).

**Metric**, computed per (image, class) pair:

```text
Score = 0.70 × Foreground Dice (pairs with a defect)
      + 0.20 × False Positive Score + 0.10 × Empty Accuracy (pairs without a defect)
```

A single stray pixel on a clean mask costs that pair, so deciding *whether* a mask is empty matters as much as its shape.

## Live demo

**[huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai](https://huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai)**
— upload a strip (or click one of ten holdout examples) and the best single model, the v19 **ConvNeXt-Tiny U-Net**,
segments it with the competition's full pipeline: 2× upscaling, 3 windows × 3 flips, per-class rules, run-length
encoding. It runs **in the browser** with ONNX Runtime Web (WebGPU, or multi-threaded WebAssembly with automatic
fallback), so images never leave the device. Ten sections: Home (live scanner), Analyse a strip (before/after
slider, per-class results, probability maps, RLE/CSV), Rule playground (move the per-class thresholds and watch the
masks and the score against ground truth change), Batch → `submission.csv`, Gallery (ten holdout strips, model vs.
ground truth), Dataset insights, Experiments (v1 → v19), Model card (animated architecture), How scoring works
(interactive metric) and About. On 600 holdout strips the deployed model
and rules score **0.7576** official / 0.7453 strict. Source: [`web/`](web/) (app) and [`hf_space/`](hf_space/)
(Python reference pipeline, ONNX export, holdout evaluation).

## Approach at a glance

<p align="center"><img src="assets/architectures/pipeline_overview.png" width="900" alt="Pipeline from train.csv through RLE decoding, EDA, stratified split, data pipeline, training, rule tuning to submission.csv"></p>

The **final notebook** [`notebooks/surfaceguard-final.ipynb`](notebooks/surfaceguard-final.ipynb) is the executed
Kaggle v19 run that produced the best score (0.72090): problem statement, EDA (8 figures with key findings), metric
baselines, the model families (including the new ConvNeXt-Tiny U-Net), the full self-training pipeline, W&B logging,
results and conclusions. The three required models (scratch, pretrained, own choice) are compared under identical
settings in [`notebooks/surfaceguard-three-models.ipynb`](notebooks/surfaceguard-three-models.ipynb). The full
write-up is the **final report** [`reports/24f1001238_DG_T32026.pdf`](reports/24f1001238_DG_T32026.pdf).

## Models

Three U-Nets, all with a 1-channel input, 4 mask logits per pixel and a classification head whose presence
probabilities gate the masks:

| Model | Encoder | Start weights | Parameters | Role |
|---|---|---|---|---|
| Scratch U-Net | 3 conv stages (32 → 64 → 128), 256-channel bottleneck | random | 1.93 M | built from scratch (Kaggle v2, Milestone 2 baseline) |
| ResNet-34 U-Net | ResNet-34 (3/4/6/3 residual blocks) | ImageNet | 24.43 M | pretrained backbone of every leaderboard version |
| scSE U-Net | ResNet-34 + scSE attention in every decoder block | ImageNet | 24.55 M | own choice; half of the v17 ensemble |
| ConvNeXt-Tiny U-Net | ConvNeXt-Tiny (`timm`: 4×4 patchify stem, 7×7 depthwise convs, LayerNorm, GELU) | ImageNet | 31.93 M | added in v19; best single model of the project (0.7245 holdout) |

Weights of the ConvNeXt-Tiny U-Net: [`models/convnext_unet.pth`](models/convnext_unet.pth) (fp16, 64 MB; load with
`src.models.build_model("tu-convnext_tiny", weights=None)` after converting the tensors to float). The tuned per-class
rules and the full v19 model list are in [`models/v19_best_params.json`](models/v19_best_params.json); its `params`
were tuned for the submitted 6-model ensemble (`new+hi`), not for this single model.

**Comparison on the same 2,279-strip holdout** (three-model notebook, identical settings: native 128 × 800, 10 epochs, AdamW,
warmup + cosine, AMP, EMA; each model with its own tuned rules and flip TTA). W&B runs: `final-scratch_unet`,
`final-resnet34_unet`, `final-scse_unet` (group `final-notebook`).

| Model | Strict (default rule) | Strict (tuned) | Official | F1 (Dice) | Presence F1 | Presence accuracy | Weights | Submission |
|---|---|---|---|---|---|---|---|---|
| Scratch U-Net | 0.471 | 0.608 | 0.650 | 0.532 | 0.577 | 0.799 | [3.9 MB](models/scratch_unet.pth) | [csv](results/scratch_unet/submission.csv) |
| ResNet-34 U-Net | 0.676 | 0.700 | 0.716 | 0.606 | **0.757** | **0.911** | [49 MB](models/resnet34_unet.pth) | [csv](results/resnet34_unet/submission.csv) |
| **scSE U-Net** | **0.677** | **0.710** | **0.730** | **0.628** | 0.744 | 0.902 | [49 MB](models/scse_unet.pth) | [csv](results/scse_unet/submission.csv) |

Pretraining is worth about +0.1: after one epoch the ResNet-34 U-Net (0.550) already beats the scratch U-Net after ten
(0.471). scSE attention adds +0.010 tuned strict and the best Dice. Pixel accuracy is 99.4–99.6% for all three
models and cannot separate them, which is why F1/Dice and the competition score are used.

<p align="center"><img src="assets/final-notebook/model_comparison.png" width="820" alt="Official, strict, Dice, presence F1 and presence accuracy of the three models"></p>
<p align="center"><img src="assets/final-notebook/training_curves.png" width="900" alt="Loss, Dice and strict score per epoch for the three models"></p>

<details open><summary><b>Architecture diagrams</b></summary>

<p align="center"><img src="assets/architectures/scratch_unet_architecture.png" width="900" alt="Scratch U-Net architecture"></p>
<p align="center"><img src="assets/architectures/resnet34_unet_architecture.png" width="900" alt="ResNet-34 U-Net architecture"></p>
<p align="center"><img src="assets/architectures/scse_unet_architecture.png" width="900" alt="scSE U-Net architecture"></p>
<p align="center"><img src="assets/architectures/convnext_unet_architecture.png" width="900" alt="ConvNeXt-Tiny U-Net architecture: patchify stem, four ConvNeXt stages, three skip connections, five decoder blocks"></p>
</details>

## Results

<p align="center"><img src="assets/results/leaderboard_by_version.png" width="860" alt="Leaderboard score rising from 0.273 (v1) to 0.717 (v17) and 0.721 (v19), above the 0.65 cutoff and below the 0.775 leaderboard top"></p>

| Kaggle version | Model / change | Public LB | Notebook |
|---|---|---|---|
| v1 | Dataset check, sample submission as baseline | 0.27337 | [v1](notebooks/versions/v1_sample-submission-baseline_0.27337.ipynb) |
| v2 | U-Net built from scratch, BCE + Dice, tuned thresholds | 0.57943 | [v2](notebooks/versions/v2_scratch-unet_0.57943.ipynb) |
| v6 | Milestone 1 notebook: EDA, metric study, Q1–Q12, ResNet-34 U-Net baseline | 0.56054 | [v6](notebooks/versions/v6_milestone1-resnet34-unet_0.56054.ipynb) |
| v7 | Dice on positive pairs only, image-level classification gate, strict-score rule tuning | 0.66399 | [v7](notebooks/versions/v7_resnet34-unet-cls-gate_0.66399.ipynb) |
| v8 | Test-like noise augmentation and test-like holdout | 0.65978 | [v8](notebooks/versions/v8_resnet34-noise-robust-aug_0.65978.ipynb) |
| v9 | Label-shift-aware rules, EMA weights, rare-class oversampling | 0.66634 | [v9](notebooks/versions/v9_resnet34-labelshift-ema-oversampling_0.66634.ipynb) |
| v10 | 2× input resolution: crop training + sliding-window inference | 0.69627 | [v10](notebooks/versions/v10_resnet34-unet-2x-resolution_0.69627.ipynb) |
| v13 | Ensemble of ResNet-34, ResNet-50 and a second-seed ResNet-34, each trained in its own process | 0.69762 | [v13](notebooks/versions/v13_resnet34-resnet50-ensemble-isolated-training_0.69762.ipynb) |
| v14 | 2 teachers → pseudo-labels on 1,470 confident test images → 2 students; 4-model ensemble | 0.70442 | [v14](notebooks/versions/v14_teacher-student-pseudolabel-ensemble_0.70442.ipynb) |
| v16 | Per-class pseudo-labels (uncertain classes ignored by the loss) → round-2 fine-tuning on round-1 ensemble pseudo-labels; all inference in subprocesses with disk-backed caches | 0.70904 | [v16](notebooks/versions/v16_selftraining-ensemble-memory-safe_0.70904.ipynb) |
| v17 | Starts from the v16 models: 4 noisy students (U-Net and scSE U-Net) on precision/NPV-thresholded pseudo-labels → 7 models fine-tuned on refreshed pseudo-labels; hysteresis post-processing, `uint8` data cache, W&B tracking | 0.71737 | [v17](notebooks/versions/v17_noisy-student-fast-pipeline-wandb_0.71737.ipynb) |
| **v19** | **Final notebook. Starts from the 7 v17 models: round-3 students on their pseudo-labels (a new ConvNeXt-Tiny U-Net + 3 ResNet-34 U-Nets), 3× resolution fine-tunes of the best v17 U-Net and scSE U-Net, test-matched noise, ensemble and rules chosen on a holdout re-weighted by texture similarity to the training strips** | **0.72090** | [v19](notebooks/versions/v19_convnext-round3-similarity-weighted_0.72090.ipynb) |

Versions 3–5 were not scored: v3 was not submitted, v4 was cancelled, and v5 produced a submission-format error
(empty masks must be written as `" "`, as in `sample_submission.csv`). That bug was fixed in v6.
Versions 11 and 12 (EfficientNet-B3 + ResNet-34 ensemble) were killed by Kaggle: EfficientNet-B3 ran at 6 s/step and
consumed ~110 MB of RAM per step on this setup. v13 drops EfficientNet and trains every model in a separate process.
Version 15 (the v16 method) was killed after round 1: the notebook process kept full-size ensemble predictions in RAM
(90–99% at the start of round 2) and no submission was written. v16 moves all inference into subprocesses that write
`uint8` memory-mapped arrays, writes a fallback submission right after round 1, and was verified with a full-size
memory test before submission (peak notebook RAM 3.1 GB).
Version 18 (round-3 students and the similarity-weighted holdout without ConvNeXt) was built and tested locally but
never run on Kaggle; v19 is v18 plus the ConvNeXt student and the presentation sections.

## Key findings

1. **Masks never overlap.** Classes co-occur on 10.5% of strips but never share a pixel (0 of 1,198 multi-label strips),
   so a 4-channel sigmoid head and a 5-class softmax are both valid.
2. **Naive Dice is misleading.** 84% of pairs are empty: predicting nothing scores 0.842 on mean Dice but only 0.300 on
   the competition metric. Models and rules are always selected with the competition score.
3. **Do not resize to a square.** `128×800 → 256×256` distorts shapes 6.25× and erases small defects. All models
   work at native or 2× resolution.
4. **`defect_d` is invisible to brightness** (Cohen's d = −0.04 against its background) but clear in texture
   (d = 0.84 on local standard deviation).
5. **Training collapse.** A soft Dice averaged over all pairs (v6) rewards empty predictions; computing Dice only on
   positive pairs fixed it (v7: +0.10 LB).
6. **The leaderboard punishes stray pixels.** Tuning with "an empty pair is correct only if completely empty" matched
   the LB (v2: 0.587 vs. 0.579); the pixel-fraction FP score overrated v6 by 0.09.
7. **Label shift.** Test strips contain far more defects than training strips (estimated `defect_d` ~35% vs. 15%,
   `defect_b` ~7–9% vs. 2.8%). The class frequencies are estimated without labels (black-box label-shift estimation)
   and the per-class rules are tuned for them.
8. **Resolution matters for thin defects.** 2× input lifted `defect_b` FG Dice from 0.33 to 0.46 and the LB to 0.696.
9. **Similar models do not ensemble well.** In v13, ResNet-34 alone and the 3-model ensemble scored the same on the
   holdout (0.7255 vs. 0.7253).
10. **Pseudo-labelling helps, but mostly on easy cases.** Students trained with 1,470 pseudo-labelled test images beat
    the teachers on the holdout (best single model 0.706 vs. 0.693 with a fixed rule) and lifted the LB to 0.704. The
    confident test images are skewed towards easy strips (`defect_a` in 4% of pseudo-labels vs. ~15% of test strips).
11. **Per-class pseudo-labels use almost every test image.** Requiring all four classes to be confident kept 1,470
    images; labelling each (image, class) pair separately and giving uncertain pairs zero loss weight uses ~2,970.
    The rare classes stay under-represented: confident `defect_a` positives cover ~5% of test strips against an
    estimated ~14%, `defect_b` ~2.8% against ~7%.
12. **A second self-training round adds a little.** Fine-tuning the four round-1 models for 5 epochs on pseudo-labels
    from the round-1 ensemble raised the holdout from 0.7292 to 0.7314 (0.7357 at the estimated test prior) and the
    LB from 0.70442 to 0.70904.
13. **Host memory is the real constraint on Kaggle.** Training memory grows (~0.45 GB/epoch for ResNet-34), and
    ensemble predictions for the holdout and test sets take several GB. Training runs in resumable 6-epoch chunks in
    fresh processes; inference runs in subprocesses that write averaged probabilities to disk.
14. **Noisy students beat their teachers again.** Four models trained from scratch (34 epochs) on the training data +
    pseudo-labels of the v16 ensemble raised the holdout from 0.7328 to 0.7419. Pseudo-label thresholds chosen per
    class for ≥ 90% precision / ≥ 98% NPV on the holdout labelled `defect_a` on 6–8% of test strips (v16: ~5%).
    A further 5-epoch fine-tuning round of all 7 models kept the holdout level (0.7409) and was submitted: LB 0.71737.
15. **Pooled rules, not per-class averages.** The leaderboard pools all 12,000 pairs: the same v17 ensemble scored
    0.71737 with rules tuned on the pooled score and 0.71135 with rules tuned on the per-class (macro) average.
16. **The holdout is easier than the test set.** 194 of 2,279 holdout strips (8.5%) have a near-copy in the training
    split (band-pass texture correlation ≥ 0.5, 83% with identical labels), against 10 of 3,000 test strips (0.3%).
    More generally, holdout strips resemble training strips more than test strips do (median best-match correlation
    0.175 vs. 0.116, 90th percentile 0.47 vs. 0.23), as if holdout and training strips came from the same coils.
    Together with the label shift this explains part of the steady 0.024–0.03 gap between holdout and leaderboard.
17. **The test strips are noisier, not differently compressed.** Every training and test file is a JPEG with the
    same quantization tables (quality ≈ 90). After re-weighting the training strips to the estimated test class mix,
    the test strips still carry more noise (median noise σ 3.7 vs. 2.5) and weaker 8×8 block edges at the same noise
    level, consistent with additive noise (σ up to ~6) before the final JPEG save. The v8–v17 corruption
    (σ 1.5–7 + JPEG q65–92) has a similar noise level but much stronger compression than the test set.
18. **A modern encoder beats more self-training.** Trained on exactly the same data and pseudo-labels, the ConvNeXt-Tiny
    U-Net reached 0.7245 holdout strict, the three round-3 ResNet-34 students 0.7075–0.7114 — no better than the seven
    v17 models (0.7039–0.7113). It also learns fastest (0.580 after one epoch vs. 0.531–0.550).
19. **The similarity-weighted holdout predicts the leaderboard.** The ensemble it selected (round-3 students + 3×
    fine-tunes) was expected at 0.7213 at the estimated test class mix and scored 0.72090; the unweighted holdout, which
    preferred a different ensemble, has been 0.024–0.030 too optimistic in every version. On the v17 base ensemble,
    holdout strips with little similarity to the training strips score 0.7209 against 0.7332 for near-copies.
20. **The test set has far more rare defects.** Estimated test shares: `defect_b` 12.0% of strips (2.4% in the
    holdout), `defect_d` 33.6% (21.8%), `defect_a` 16.5% (10.7%).

## Final pipeline (v19)

<p align="center"><img src="assets/v19/results_models.png" width="760" alt="Holdout strict score of every model in the v19 pool: ConvNeXt-Tiny student 0.7245 first, ResNet-34 students and v17 models 0.704-0.711, 3x fine-tunes 0.693-0.699"></p>

| Stage | Choice |
|---|---|
| Base | the 7 fine-tuned v17 models (attached as a dataset) → rules, fallback `submission.csv`, per-class pseudo-labels for the test strips (2,918 used) |
| Round-3 students | ConvNeXt-Tiny U-Net (28 epochs, batch 16) + U-Net / scSE U-Net / U-Net with ResNet-34 (34 epochs, batch 24), from ImageNet weights on training data + pseudo-labels, with test-matched noise (σ 0–6 + JPEG q90) |
| 3× fine-tunes | the best v17 U-Net and scSE U-Net fine-tuned 6 epochs at 3× resolution (384 × 2400, 384 × 800 crops) |
| Holdout weighting | every holdout and test strip gets its best band-pass texture correlation with a training strip; holdout strips are re-weighted so this similarity matches the test set (effective size 1,555 of 2,279; [`src/similarity.py`](src/similarity.py)) |
| Final choice | all 7 combinations of {base, students, 3×} scored on the weighted and the unweighted holdout; `submission.csv` = best on the weighted holdout (`new+hi`: 0.7334, expected 0.7213 at the test mix) |
| Budget | 8.52 h of Kaggle's 12 h on 2 × T4; notebook RAM below 3 GB; 39 W&B logging calls (run `v19-pipeline`) |

<p align="center"><img src="assets/v19/results_candidates.png" width="760" alt="Candidate ensembles on the similarity-weighted and the unweighted holdout"></p>
<p align="center"><img src="assets/v19/results_per_class.png" width="860" alt="Per-class foreground Dice, detection rate and false-alarm rate of the final ensemble"></p>

## The v17 self-training pipeline (base of v19)

<p align="center"><img src="assets/architectures/selftraining_v17.png" width="900" alt="v17 self-training: v16 ensemble, test pseudo-labels, four noisy students, refreshed pseudo-labels, seven fine-tuned models, ensemble inference, rules, submission"></p>

| Stage | Choice |
|---|---|
| Input | 1 channel, dataset z-score (μ = 0.344, σ = 0.186), **upscaled 2× to 256×1600** |
| Model | U-Net with ImageNet ResNet-34 encoder + classification head on the bottleneck (`segmentation_models_pytorch`) |
| Training | random 256×800 crops, flips, test-like noise/JPEG corruption (p = 0.5), rare-class oversampling, AdamW + warm-up/cosine, EMA weights, mixed precision; images and per-pixel class bitmasks decoded once into `uint8` memory-mapped arrays, normalisation and cropping on the GPU; one model per T4 GPU, trained in resumable 6-epoch chunks |
| Loss | positive-weighted pixel BCE + soft Dice on positive pairs + 0.5 × image-level BCE |
| Self-training, v16 | 2 teachers (28 epochs) → per-class pseudo-labels → 2 students (30 epochs) → all 4 fine-tuned for 5 epochs on pseudo-labels of the 4-model ensemble (the v17 base ensemble) |
| Self-training, v17 | the base ensemble labels the test images per class: present if p ≥ the lowest threshold with ≥ 90% holdout precision, absent if p ≤ the highest threshold with ≥ 98% NPV (both at the estimated test prior), otherwise ignored by the loss; 4 noisy students (2 U-Net, 2 scSE U-Net; 34 epochs from ImageNet weights) train on training data + these pseudo-labels; their ensemble re-labels the test set and the 4 students + 3 v16 models are fine-tuned for 5 epochs (lr 1e-4) |
| Inference | 3 overlapping windows × 3 flips; class probability = max over windows; average of the 7 fine-tuned models (chosen among 7 candidate ensembles on the holdout) |
| Rules | per class: classifier gate × pixel threshold × component peak threshold (hysteresis) × minimum component area, tuned on a test-like holdout re-weighted to the estimated test class prior |

<p align="center"><img src="assets/results/v10_training_curves.png" width="820" alt="v10 training loss and holdout metrics by epoch"></p>

## Where it stands

**Final score 0.72090** (v19) against a leaderboard top of 0.77545. Up to v17 the leaderboard stayed 0.024–0.03 below
the unweighted holdout estimate (v14: 0.7347 expected, 0.70442; v16: 0.7357, 0.70904; v17: 0.7411, 0.71737). v19
selected its ensemble on the similarity-weighted holdout, which expected 0.7213 — the leaderboard gave 0.72090, so
model selection is now honest. The remaining gap is in the rare, thin classes: on the weighted holdout the final
ensemble reaches foreground Dice 0.46 for `defect_a` (74% of defective strips detected) and 0.41 for `defect_b` (60%),
and `defect_c` raises false alarms on 15% of clean strips. The best single model and its rules are deployed as the
[SurfaceGuard AI Space](https://huggingface.co/spaces/Nitya-Prakash-Pandey/surfaceguard-ai).

## Repository structure

```text
dl-genai-project-26-t3/
├── notebooks/
│   ├── surfaceguard-final.ipynb       # final notebook = the executed Kaggle v19 run (best score 0.72090), fully explained;
│   │                                  # §6.1 shows the U-Net trained from scratch (code + parameter count)
│   ├── surfaceguard-three-models.ipynb     # scratch vs. pretrained ResNet-34 vs. scSE U-Net under identical settings
│   ├── final-notebook-wandb-logging.ipynb  # logs the three-model notebook's runs to W&B from its training history
│   ├── milestone-deliverables/
│   │   ├── milestone-1.ipynb          # Milestone 1: EDA, metrics, Q1–Q12 with outputs (= Kaggle v6)
│   │   ├── milestone-2.ipynb          # Milestone 2: RLE mechanics, EDA, Dataset design, baseline U-Net, Q1–Q8
│   │   ├── milestone-3.ipynb          # Milestone 3: encoder geometry, backbones, ASPP, loss design, 5-epoch study, Q1–Q9
│   │   ├── milestone-4.ipynb          # Milestone 4: imbalance, sampler, LR schedule, early stopping, AMP, metric governance, OFAT, Q1–Q10
│   │   └── milestone-5.ipynb          # Milestone 5: thresholds, connected components, TTA, ensembling, inference budget, Q1–Q9
│   └── versions/                      # every scored Kaggle version, named vN_<change>_<public LB>.ipynb
├── web/                               # the deployed Hugging Face Space: in-browser app (React + ONNX Runtime Web)
├── hf_space/                          # Python reference pipeline, ONNX export, holdout evaluation, Gradio version
├── models/                            # fp16 weights: the three-model notebook (scratch, ResNet-34, scSE U-Net) and the
│                                      # v19 ConvNeXt-Tiny U-Net; v19_best_params.json = v19 rules + model list
├── results/                           # three-model notebook: per model submission.csv, tuned rules + holdout metrics;
│                                      # v19/: model pool, candidate ensembles, per-class results, similarity weights
├── src/
│   ├── config.py                      # constants and the training configuration
│   ├── dataset.py                     # RLE, combination split, test-like corruption, dataset, sampler, pseudo-label loading
│   ├── models.py                      # U-Net / scSE U-Net + classification head, EMA, scratch U-Net
│   ├── losses.py                      # BCE + positive-pair Dice + classification BCE
│   ├── metrics.py                     # strict / Q8 competition score, component filtering (min area + hysteresis)
│   ├── postprocess.py                 # rule sweeps, label-shift estimation, prior-corrected tuning, PL thresholds
│   ├── train.py                       # trains one teacher or student, tunes rules, writes a submission
│   ├── pseudo_label.py                # teacher ensemble -> per-class confident pseudo-labels (CSV)
│   ├── similarity.py                  # v19: texture similarity to the training strips -> holdout weights
│   └── inference.py                   # sliding-window TTA, ensemble averaging, submission writer
├── reports/
│   ├── 24f1001238_DG_T32026.pdf       # final project report
│   ├── milestone-1.pdf                # Milestone 1 report
│   ├── milestone-2.pdf                # Milestone 2 report
│   ├── milestone-3.pdf                # Milestone 3 report
│   ├── milestone-4.pdf                # Milestone 4 report
│   └── milestone-5.pdf                # Milestone 5 report
├── assets/
│   ├── brand/                         # logo (logo-mark.svg), README banner, social preview, app icon
│   ├── architectures/                 # diagrams of the three models, the pipeline and the v17 self-training
│   ├── eda/                           # exploratory-analysis figures
│   ├── final-notebook/                # every figure of the three-model notebook
│   ├── v19/                           # results figures of the final (v19) notebook
│   ├── milestone-1/ … milestone-5/    # figures of each milestone report
│   └── results/                       # leaderboard progress and training curves
├── requirements.txt
└── README.md
```

## Milestones

| Milestone | Branch | Deliverables |
|---|---|---|
| 1. Data understanding, defect exploration & metrics | [`milestone-1`](../../tree/milestone-1) | [notebook](notebooks/milestone-deliverables/milestone-1.ipynb) · [report](reports/milestone-1.pdf) |
| 2. RLE mechanics, EDA (co-occurrence vs. correlation, pixel exclusivity) & baseline segmentation pipeline | [`milestone-2`](../../tree/milestone-2) | [notebook](notebooks/milestone-deliverables/milestone-2.ipynb) · [report](reports/milestone-2.pdf) |
| 3. Encoder geometry, pretrained backbones (parameter audit, grayscale adaptation), ASPP, loss design & scratch vs. pretrained study | [`milestone-3`](../../tree/milestone-3) | [notebook](notebooks/milestone-deliverables/milestone-3.ipynb) · [report](reports/milestone-3.pdf) |
| 4. Multi-level class imbalance & square-root sampling, optimization dynamics (warmup + cosine, early stopping, AMP, accumulation), metric governance & OFAT experiments | [`milestone-4`](../../tree/milestone-4) | [notebook](notebooks/milestone-deliverables/milestone-4.ipynb) · [report](reports/milestone-4.pdf) |
| 5. Probability maps to masks (thresholds, strict inequality), connected-component filtering and its recall cost, flip TTA, ensembling, inference under memory/time limits | [`milestone-5`](../../tree/milestone-5) | [notebook](notebooks/milestone-deliverables/milestone-5.ipynb) · [report](reports/milestone-5.pdf) |

Each milestone is developed on its own branch and merged into `main`; milestone branches are kept.

## How to run

**Kaggle (as submitted):** import a notebook from `notebooks/versions/`, attach the competition data, choose
*GPU T4 x2* with *Internet on* (ImageNet weights), and *Save & Run All* / *Submit*. The v16 notebook needs about 6.2 h;
v17 needs about 9 h and the output of v16 attached as an input dataset (its trained models are the starting point).
The final notebook (v19) needs about 8.5 h and the output of v17 attached as an input dataset; the W&B API key is read
from the Kaggle secret `WANDB_API_KEY`.

**Locally / scripts** (the v16 recipe step by step, then the v17 noisy students; the data folder must contain
`train.csv`, `sample_submission.csv`, `train/` and `test/`):

```bash
pip install -r requirements.txt
D=path/to/public
# 1. two teachers (v10 recipe)
python -m src.train --data-dir $D --out-dir outputs/teacher_a --seed 42 --epochs 28
python -m src.train --data-dir $D --out-dir outputs/teacher_b --seed 2024 --epochs 28
# 2. per-class pseudo-labels for the test images
python -m src.pseudo_label --data-dir $D --params outputs/teacher_a/best_params.json --out outputs/pseudo_labels.csv \
       --weights outputs/teacher_a/resnet34_unet_cls.pth outputs/teacher_b/resnet34_unet_cls.pth
# 3. two students on training data + pseudo-labels
python -m src.train --data-dir $D --out-dir outputs/student_a --seed 7 --epochs 30 --pl-csv outputs/pseudo_labels.csv
python -m src.train --data-dir $D --out-dir outputs/student_b --seed 11 --epochs 30 --pl-csv outputs/pseudo_labels.csv
# 4. round 2: the 4-model ensemble re-labels the test set, then each model is fine-tuned from its own weights
python -m src.pseudo_label --data-dir $D --params outputs/student_a/best_params.json --out outputs/pseudo_labels_r2.csv \
       --weights outputs/teacher_*/resnet34_unet_cls.pth outputs/student_*/resnet34_unet_cls.pth
for m in teacher_a teacher_b student_a student_b; do
  python -m src.train --data-dir $D --out-dir outputs/r2_$m --pl-csv outputs/pseudo_labels_r2.csv --epochs 5 \
         --lr 1e-4 --warmup-epochs 0.3 --init-weights outputs/$m/resnet34_unet_cls.pth
done
# 5. ensemble submission of the round-2 models
python -m src.inference --data-dir $D --params outputs/r2_student_a/best_params.json --out submission.csv \
       --weights outputs/r2_*/resnet34_unet_cls.pth
# 6. v17: noisy students from scratch (plain and scSE decoders) on per-class pseudo-labels of the round-2 ensemble;
#    pseudo_label.py uses the precision / NPV thresholds that train.py stores in best_params.json
python -m src.pseudo_label --data-dir $D --params outputs/r2_student_a/best_params.json --out outputs/pseudo_labels_r3.csv \
       --weights outputs/r2_*/resnet34_unet_cls.pth
python -m src.train --data-dir $D --out-dir outputs/ns_a --seed 101 --arch unet_scse --epochs 34 \
       --pl-csv outputs/pseudo_labels_r3.csv
# 7. v19: the ConvNeXt-Tiny student uses the same script with another encoder
python -m src.train --data-dir $D --out-dir outputs/ns_cnx --seed 301 --encoder tu-convnext_tiny --epochs 28 \
       --batch-size 16 --pl-csv outputs/pseudo_labels_r3.csv
# quick smoke test of a single model on a few images
python -m src.train --data-dir $D --limit 64 --epochs 1
# any training run can log to Weights & Biases (API key in the WANDB_API_KEY environment variable)
python -m src.train --data-dir $D --out-dir outputs/teacher_a --wandb-project 24f1001238-t32026 --wandb-name teacher_a
```

All runs use the same 80/20 combination-stratified holdout (seed 42), so holdout scores are comparable across versions.
No test labels and no external data are used; encoders are ImageNet-pretrained. v14–v17 train on pseudo-labels
predicted for the unlabeled test images. The notebook tunes the final rules on the ensemble's own holdout predictions;
the script steps above reuse one model's rules for simplicity.
