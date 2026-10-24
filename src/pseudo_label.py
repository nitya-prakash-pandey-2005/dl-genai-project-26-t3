"""
Pseudo-labelling of the unlabeled test images (Kaggle v14, public LB 0.70442).

A teacher ensemble predicts every test image; an image is kept only if EVERY class probability is confidently low
(<= --lo) or high (>= --hi) and every confidently present class has a non-empty mask under the tuned rules. The kept
masks are written in the train.csv format and used by `src.train --pl-csv` to train student models. No test labels
are used.

Usage:
    python -m src.pseudo_label --weights outputs/teacher_a/resnet34_unet_cls.pth outputs/teacher_b/resnet34_unet_cls.pth \
                               --params outputs/teacher_a/best_params.json --out outputs/pseudo_labels.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import CFG, CLASS_NAMES, find_data_dir
from src.dataset import DefectDataset, load_tables, rle_encode
from src.inference import apply_rule, load_nets, load_params, predict_ensemble


def select_pseudo_labels(image_ids, seg, cls, params, lo=0.15, hi=0.85):
    """seg (N, 4, H, W) / cls (N, 4) probabilities -> long DataFrame (image_id, defect_type, mask_rle) of confident images."""
    rows = []
    for i, img_id in enumerate(image_ids):
        if not np.all((cls[i] <= lo) | (cls[i] >= hi)):
            continue
        masks = apply_rule(seg[i], cls[i], params)
        if any(cls[i, c] >= hi and masks[c].sum() == 0 for c in range(len(CLASS_NAMES))):
            continue
        for c, name in enumerate(CLASS_NAMES):
            rows.append({"image_id": img_id, "defect_type": name, "mask_rle": rle_encode(masks[c]) if masks[c].any() else ""})
    return pd.DataFrame(rows, columns=["image_id", "defect_type", "mask_rle"])


def main():
    ap = argparse.ArgumentParser(description="Pseudo-label confident test images with a teacher ensemble")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--weights", required=True, nargs="+")
    ap.add_argument("--params", required=True, help="tuned per-class rules of the teacher ensemble")
    ap.add_argument("--encoder", default=CFG["encoder"])
    ap.add_argument("--lo", type=float, default=0.15)
    ap.add_argument("--hi", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0, help="only the first N test images (smoke test)")
    ap.add_argument("--out", default="outputs/pseudo_labels.csv")
    args = ap.parse_args()

    data_dir = find_data_dir(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = load_nets(args.weights, args.encoder, device)
    params = load_params(args.params)
    _, sub_df, _, _ = load_tables(data_dir)
    test_ids = sub_df["image_id"].unique()[:args.limit or None]
    loader = DataLoader(DefectDataset(test_ids, os.path.join(data_dir, "test")), batch_size=CFG["batch_size"],
                        shuffle=False, num_workers=CFG["num_workers"])
    frames = []
    for imgs, ids in loader:
        seg, cls = predict_ensemble(nets, imgs.to(device))
        frames.append(select_pseudo_labels(list(ids), seg.cpu().numpy(), cls.cpu().numpy(), params, args.lo, args.hi))
    pl = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pl.to_csv(args.out, index=False)
    kept = pl["image_id"].nunique()
    print(f"{args.out}: {kept:,} of {len(test_ids):,} test images pseudo-labelled ({100 * kept / max(len(test_ids), 1):.1f}%)")


if __name__ == "__main__":
    main()
