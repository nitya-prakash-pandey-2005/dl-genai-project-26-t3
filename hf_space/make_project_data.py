"""web/src/data/project.json: dataset facts, experiment log and model comparisons for the web app (from results/ + report)."""
import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(REPO, "results", "v19")
members = pd.read_csv(os.path.join(R, "members.csv"))
cands = pd.read_csv(os.path.join(R, "candidate_ensembles.csv"))
subs = pd.read_csv(os.path.join(R, "submissions.csv"))

project = {
    "dataset": {
        "train_strips": 11393, "test_strips": 3000, "rows": 45572, "masks": 7201,
        "clean_strips": 5516, "clean_pct": 48.4, "multi_strips": 1198, "multi_pct": 10.5, "empty_pairs_pct": 84.2,
        "classes": [
            {"id": "defect_a", "strips": 1081, "pct": 9.5, "pixel_pct": 0.07, "median_area": 472, "shape": "small spots",
             "texture_d": 1.16, "brightness_d": -0.04},
            {"id": "defect_b", "strips": 313, "pct": 2.7, "pixel_pct": 0.018, "median_area": 620, "shape": "thin vertical lines",
             "texture_d": 0.61, "brightness_d": -0.41},
            {"id": "defect_c", "strips": 4100, "pct": 36.0, "pixel_pct": 1.95, "median_area": 2313, "shape": "tall bands",
             "texture_d": 1.17, "brightness_d": 0.16},
            {"id": "defect_d", "strips": 1707, "pct": 15.0, "pixel_pct": 1.05, "median_area": 5143, "shape": "wide patches",
             "texture_d": 0.85, "brightness_d": -0.41},
        ],
        "shift": {"holdout": {"defect_a": 10.7, "defect_b": 2.4, "defect_c": 34.5, "defect_d": 21.8},
                  "test": {"defect_a": 16.5, "defect_b": 12.0, "defect_c": 46.9, "defect_d": 33.6}},
        "noise": {"train": 2.33, "test": 3.68}, "jpeg_kb": {"train": 24.2, "test": 29.9}, "brightness_median": 93,
        "similarity": {"holdout_median": 0.175, "test_median": 0.114, "holdout_near_copies": 195, "test_near_copies": 8},
        "baselines": [
            {"name": "All masks empty", "official": 0.3000, "naive_dice": 0.842},
            {"name": "Whole strip painted", "official": 0.0597, "naive_dice": 0.0135},
            {"name": "Perfect presence, whole strip", "official": 0.3597, "naive_dice": 0.8555},
        ],
    },
    "journey": [
        {"v": "v1", "change": "Sample submission: every mask empty", "holdout": None, "lb": 0.27337, "lesson": "The floor: empty pairs alone score 0.3."},
        {"v": "v2", "change": "U-Net from scratch, BCE + Dice, tuned thresholds", "holdout": 0.600, "lb": 0.57943, "lesson": "A small scratch model already clears 0.5."},
        {"v": "v6", "change": "ResNet-34 U-Net, soft Dice over all pairs", "holdout": 0.633, "lb": 0.56054, "lesson": "Dice over all pairs collapses to empty masks."},
        {"v": "v7", "change": "Dice on defective pairs, presence gate, strict-score tuning", "holdout": 0.715, "lb": 0.66399, "lesson": "Largest single gain: +0.10."},
        {"v": "v8", "change": "Test-like noise and JPEG augmentation", "holdout": 0.711, "lb": 0.65978, "lesson": "Robustness alone did not move the score."},
        {"v": "v9", "change": "Label-shift-aware rules, EMA weights, rare-class oversampling", "holdout": 0.709, "lb": 0.66634, "lesson": "Matching the test class mix helps a little."},
        {"v": "v10", "change": "2× input resolution", "holdout": 0.720, "lb": 0.69627, "lesson": "Thin defects need pixels: +0.03."},
        {"v": "v13", "change": "Ensemble of ResNet-34, ResNet-50 and a second seed", "holdout": 0.725, "lb": 0.69762, "lesson": "Similar models barely ensemble."},
        {"v": "v14", "change": "Teachers label the test strips, students learn from them", "holdout": 0.729, "lb": 0.70442, "lesson": "Self-training adapts to the test domain."},
        {"v": "v16", "change": "Per-class pseudo-labels and a second round", "holdout": 0.731, "lb": 0.70904, "lesson": "Uses almost every test strip."},
        {"v": "v17", "change": "Noisy students and a fine-tuned 7-model ensemble", "holdout": 0.741, "lb": 0.71737, "lesson": "Self-training keeps paying."},
        {"v": "v19", "change": "ConvNeXt-Tiny student, 3× fine-tunes, similarity-weighted holdout", "holdout": 0.733, "lb": 0.72090, "lesson": "The weighted holdout predicts the leaderboard within 0.0004."},
    ],
    "three_models": [
        {"name": "U-Net from scratch", "params_m": 1.93, "s_epoch": 158, "default": 0.471, "tuned": 0.608, "official": 0.650, "dice": 0.532, "pres_f1": 0.577, "pres_acc": 0.799},
        {"name": "ResNet-34 U-Net", "params_m": 24.43, "s_epoch": 132, "default": 0.676, "tuned": 0.700, "official": 0.716, "dice": 0.606, "pres_f1": 0.757, "pres_acc": 0.911},
        {"name": "scSE U-Net", "params_m": 24.55, "s_epoch": 175, "default": 0.677, "tuned": 0.710, "official": 0.730, "dice": 0.628, "pres_f1": 0.744, "pres_acc": 0.902},
    ],
    "pool": [{"model": r.model, "group": r.group, "arch": r.arch, "encoder": r.encoder,
              "strict": round(float(r.best_holdout_strict_default_rule), 4)} for r in members.itertuples()],
    "candidates": [{"ensemble": r.ensemble, "weighted": r.strict_similarity_weighted, "unweighted": r.strict_unweighted}
                   for r in cands.itertuples()],
    "final": {"expected": 0.7213, "lb": 0.72090, "unweighted_gap": [0.024, 0.030]},
    "milestones": [
        {"date": "20 Oct", "title": "Repository, RLE pipeline, U-Net from scratch", "detail": "Kaggle v2 scores 0.579."},
        {"date": "24 Oct", "title": "Ensembles and pseudo-labelling", "detail": "v13 to v16: self-training on the test strips."},
        {"date": "30 Oct", "title": "Milestone 2", "detail": "RLE mechanics, EDA and the baseline segmentation pipeline."},
        {"date": "4 Nov", "title": "v17 and Milestone 3", "detail": "Noisy students, 7-model ensemble: 0.71737."},
        {"date": "11 Nov", "title": "Milestone 4", "detail": "Imbalance, sampling, optimisation and OFAT experiments."},
        {"date": "26 Nov", "title": "Three-model notebook and final report", "detail": "Scratch vs. ResNet-34 vs. scSE under identical settings."},
        {"date": "27 Nov", "title": "Milestone 5", "detail": "Thresholds, connected components, TTA and ensembling."},
        {"date": "30 Nov", "title": "v19 and this app", "detail": "ConvNeXt-Tiny student, 0.72090 on the final leaderboard."},
    ],
}
out = os.path.join(REPO, "web", "src", "data", "project.json")
json.dump(project, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written", out, "| pool", len(project["pool"]), "| candidates", len(project["candidates"]))
