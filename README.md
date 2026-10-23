<h1 align="center">SurfaceGuard AI: Industrial Surface Defect Segmentation</h1>

<p align="center"><i>Nitya Prakash Pandey · Roll No. 24f1001238 · Introduction to DL & GenAI Project (T3-2026)</i></p>

> Pixel-level segmentation of four industrial surface-defect classes on `128 × 800` grayscale steel strips,
> under heavy class imbalance, a noisier test set and a test set that contains far more defects than the training set.

**Best public leaderboard score: `0.69762`** (Kaggle Version 13) · course cutoff `0.65` ·
W&B project: [24f1001238-t32026](https://forge.coreweave.com/wandb/24f1001238-dl-genai-project/24f1001238-t32026)

---

## Problem

Each training image has four rows in `train.csv` (one per class, `defect_a`–`defect_d`) with a 1-indexed, column-major
run-length-encoded mask; an empty mask means the class is absent. 11,393 training strips, 3,000 test strips
(12,000 image–class pairs to predict).

**Metric**, computed per (image, class) pair:

```
Score = 0.70 × Foreground Dice (pairs with a defect)
      + 0.20 × False Positive Score + 0.10 × Empty Accuracy (pairs without a defect)
```

A single stray pixel on a clean mask costs that pair, so deciding *whether* a mask is empty matters as much as its shape.

## Results

<p align="center"><img src="assets/results/leaderboard_by_version.png" width="820" alt="Public leaderboard score rising from 0.273 (v1) to 0.696 (v10), above the 0.65 cutoff"></p>

| Kaggle version | Model / change | Public LB | Notebook |
|---|---|---|---|
| v1 | Dataset check, sample submission as baseline | 0.27337 | [v1](notebooks/versions/v1_sample-submission-baseline_0.27337.ipynb) |
| v2 | U-Net built from scratch, BCE + Dice, tuned thresholds | 0.57943 | [v2](notebooks/versions/v2_scratch-unet_0.57943.ipynb) |
| v6 | Milestone 1 notebook: EDA, metric study, Q1–Q12, ResNet-34 U-Net baseline | 0.56054 | [v6](notebooks/versions/v6_milestone1-resnet34-unet_0.56054.ipynb) |
| v7 | Dice on positive pairs only, image-level classification gate, strict-score rule tuning | 0.66399 | [v7](notebooks/versions/v7_resnet34-unet-cls-gate_0.66399.ipynb) |
| v8 | Test-like noise augmentation and test-like holdout | 0.65978 | [v8](notebooks/versions/v8_resnet34-noise-robust-aug_0.65978.ipynb) |
| v9 | Label-shift-aware rules, EMA weights, rare-class oversampling | 0.66634 | [v9](notebooks/versions/v9_resnet34-labelshift-ema-oversampling_0.66634.ipynb) |
| v10 | 2× input resolution: crop training + sliding-window inference | 0.69627 | [v10](notebooks/versions/v10_resnet34-unet-2x-resolution_0.69627.ipynb) |
| **v13** | **Ensemble of ResNet-34, ResNet-50 and a second-seed ResNet-34, each trained in its own process** | **0.69762** | [v13](notebooks/versions/v13_resnet34-resnet50-ensemble-isolated-training_0.69762.ipynb) |

Versions 3–5 were not scored: v3 was not submitted, v4 was cancelled, and v5 produced a submission-format error
(empty masks must be written as `" "`, as in `sample_submission.csv`). That bug was fixed in v6.
Versions 11 and 12 (EfficientNet-B3 + ResNet-34 ensemble) were killed by Kaggle: EfficientNet-B3 ran at 6 s/step and
consumed ~110 MB of RAM per step on this setup. v13 drops EfficientNet and trains every model in a separate process.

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
7. **Label shift.** Test strips contain far more defects than training strips (estimated `defect_d` 35–37% vs. 15%,
   `defect_b` ~9.5% vs. 2.8%). The class frequencies are estimated without labels (black-box label-shift estimation)
   and the per-class rules are tuned for them.
8. **Resolution matters for thin defects.** 2× input lifted `defect_b` FG Dice from 0.33 to 0.46 and the LB to 0.696.

## Best pipeline (v10)

| Stage | Choice |
|---|---|
| Input | 1 channel, dataset z-score (μ = 0.344, σ = 0.186), **upscaled 2× to 256×1600** |
| Model | U-Net with ImageNet ResNet-34 encoder + classification head on the bottleneck (`segmentation_models_pytorch`) |
| Training | random 256×800 crops, flips, test-like noise/JPEG corruption (p = 0.5), rare-class oversampling, 30 epochs, AdamW + warm-up/cosine, EMA weights, mixed precision on 2 × T4 |
| Loss | positive-weighted pixel BCE + soft Dice on positive pairs + 0.5 × image-level BCE |
| Inference | 3 overlapping windows × 3 flips; class probability = max over windows; probabilities pooled back to 128×800 |
| Rules | per class: classifier gate × pixel threshold × minimum component area, tuned on a test-like holdout re-weighted to the estimated test class prior |

<p align="center"><img src="assets/v10/training_curves.png" width="820" alt="v10 training loss and holdout metrics by epoch"></p>

## Repository structure

```
dl-genai-project-26-t3/
├── notebooks/
│   ├── milestone-deliverables/
│   │   └── milestone-1.ipynb          # Milestone 1: EDA, metrics, Q1–Q12 with outputs (= Kaggle v6)
│   └── versions/                      # every scored Kaggle version, named vN_<change>_<public LB>.ipynb
├── src/
│   ├── config.py                      # constants and the v10 configuration
│   ├── dataset.py                     # RLE, combination split, test-like corruption, dataset, sampler
│   ├── models.py                      # U-Net + classification head, EMA, scratch U-Net
│   ├── losses.py                      # BCE + positive-pair Dice + classification BCE
│   ├── metrics.py                     # strict / Q8 competition score, component filtering
│   ├── postprocess.py                 # rule sweeps, label-shift estimation, prior-corrected tuning
│   ├── train.py                       # end-to-end training + rule tuning + submission (v10 recipe)
│   └── inference.py                   # sliding-window TTA inference and submission writer
├── reports/
│   └── milestone-1.pdf                # Milestone 1 report
├── assets/                            # figures used in this README and the reports
├── data/                              # dataset location (git-ignored)
├── models/                            # trained weights (git-ignored; saved as Kaggle notebook outputs)
├── requirements.txt
└── README.md
```

## Milestones

| Milestone | Branch | Deliverables |
|---|---|---|
| 1. Data understanding, defect exploration & metrics | [`milestone-1`](../../tree/milestone-1) | [notebook](notebooks/milestone-deliverables/milestone-1.ipynb) · [report](reports/milestone-1.pdf) |

Each milestone is developed on its own branch and merged into `main`; milestone branches are kept.

## How to run

**Kaggle (as submitted):** import a notebook from `notebooks/versions/`, attach the competition data, choose
*GPU T4 x2* with *Internet on* (ImageNet weights), and *Save & Run All* / *Submit*.

**Locally / scripts:**

```bash
pip install -r requirements.txt
# data folder must contain train.csv, sample_submission.csv, train/ and test/
python -m src.train --data-dir path/to/public --out-dir outputs          # trains v10, tunes rules, writes submission
python -m src.inference --data-dir path/to/public --weights outputs/resnet34_unet_cls.pth \
                        --params outputs/best_params.json --out submission.csv
python -m src.train --data-dir path/to/public --limit 64 --epochs 1      # quick smoke test
```

All runs use seed 42 and the same 80/20 combination-stratified holdout, so holdout scores are comparable across versions.
No test labels, pseudo-labels or external data are used; encoders are ImageNet-pretrained.
