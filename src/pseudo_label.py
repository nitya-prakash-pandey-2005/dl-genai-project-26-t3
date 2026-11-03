"""
Pseudo-labelling of the unlabeled test images (Kaggle v14 -> v17, public LB 0.70442 -> 0.71737).

A teacher ensemble predicts every test image. Since v15 the selection is per (image, class): a class is a pseudo-label
only where the ensemble is confident about it - absent if its probability is <= --lo, present if it is >= --hi and the
tuned rule gives a non-empty mask. Uncertain classes get valid = 0 and are ignored by the loss, so every test image
with at least one confident class is used (v14 kept only images where all four classes were confident: 1,470 of
3,000; v16 used ~2,970). The CSV has the train.csv columns plus "valid" and is read by `src.train --pl-csv`.
Since v17 the thresholds are per class: src/train.py stores, in best_params.json, the lowest "present" probability
with >= 90% holdout precision and the highest "absent" probability with >= 98% NPV (at the estimated test prior); they
are used unless --lo / --hi are given. --whole-image reproduces the v14 selection. No test labels are used.

Usage:
    python -m src.pseudo_label --weights outputs/teacher_a/resnet34_unet_cls.pth outputs/teacher_b/resnet34_unet_cls.pth                                --params outputs/teacher_a/best_params.json --out outputs/pseudo_labels.csv
"""
import argparse
import json
import os

import numpy as np

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import CFG, CLASS_NAMES, find_data_dir
from src.dataset import DefectDataset, load_tables, rle_encode
from src.inference import apply_rule, load_nets, load_params, predict_ensemble


def select_pseudo_labels(image_ids, seg, cls, params, lo=0.15, hi=0.85, whole_image=False):
    """
    seg (N, 4, H, W) / cls (N, 4) probabilities -> long DataFrame (image_id, defect_type, mask_rle, valid).
    Per class: present if p >= hi with a non-empty mask, absent if p <= lo, otherwise valid = 0 (ignored in training).
    lo / hi: one value for all classes or one per class. whole_image=True keeps an image only if all four classes
    are valid (v14).
    """
    lo, hi = np.broadcast_to(lo, (len(CLASS_NAMES),)), np.broadcast_to(hi, (len(CLASS_NAMES),))
    rows = []
    for i, img_id in enumerate(image_ids):
        masks = apply_rule(seg[i], cls[i], params)
        rec = []
        for c, name in enumerate(CLASS_NAMES):
            present = bool(cls[i, c] >= hi[c] and masks[c].any())
            valid = present or bool(cls[i, c] <= lo[c])
            rec.append({"image_id": img_id, "defect_type": name, "mask_rle": rle_encode(masks[c]) if present else "",
                        "valid": int(valid)})
        n_valid = sum(r["valid"] for r in rec)
        if n_valid == len(CLASS_NAMES) or (n_valid and not whole_image):
            rows.extend(rec)
    return pd.DataFrame(rows, columns=["image_id", "defect_type", "mask_rle", "valid"])


def main():
    ap = argparse.ArgumentParser(description="Pseudo-label confident test images with a teacher ensemble")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--weights", required=True, nargs="+")
    ap.add_argument("--params", required=True, help="tuned per-class rules of the teacher ensemble")
    ap.add_argument("--encoder", default=CFG["encoder"])
    ap.add_argument("--lo", type=float, default=None, help="one absent threshold for all classes (default: per class "
                    "from --params, else 0.15)")
    ap.add_argument("--hi", type=float, default=None, help="one present threshold (default: per class, else 0.85)")
    ap.add_argument("--whole-image", action="store_true", help="v14 selection: all four classes must be confident")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test images (smoke test)")
    ap.add_argument("--out", default="outputs/pseudo_labels.csv")
    args = ap.parse_args()

    data_dir = find_data_dir(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = load_nets(args.weights, args.encoder, device)
    params = load_params(args.params)
    per_class = json.load(open(args.params)).get("pl_thresholds", {})
    lo = args.lo if args.lo is not None else [per_class.get(c, {}).get("lo", 0.15) for c in CLASS_NAMES]
    hi = args.hi if args.hi is not None else [per_class.get(c, {}).get("hi", 0.85) for c in CLASS_NAMES]
    print("pseudo-label thresholds (absent if p <= lo, present if p >= hi):",
          dict(zip(CLASS_NAMES, zip(np.broadcast_to(lo, (4,)).tolist(), np.broadcast_to(hi, (4,)).tolist()))))
    _, sub_df, _, _ = load_tables(data_dir)
    test_ids = sub_df["image_id"].unique()[:args.limit or None]
    loader = DataLoader(DefectDataset(test_ids, os.path.join(data_dir, "test")), batch_size=CFG["batch_size"],
                        shuffle=False, num_workers=CFG["num_workers"])
    frames = []
    for imgs, ids in loader:
        seg, cls = predict_ensemble(nets, imgs.to(device))
        frames.append(select_pseudo_labels(list(ids), seg.cpu().numpy(), cls.cpu().numpy(), params, lo, hi,
                                           args.whole_image))
    pl = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pl.to_csv(args.out, index=False)
    kept = pl["image_id"].nunique()
    print(f"{args.out}: {kept:,} of {len(test_ids):,} test images have at least one confident class")
    if len(pl):
        per_class = pl.assign(present=pl["mask_rle"].str.strip() != "").groupby("defect_type")[["valid", "present"]].sum()
        print(per_class.rename(columns={"valid": "confident pairs", "present": "pseudo-positive pairs"}).to_string())


if __name__ == "__main__":
    main()
