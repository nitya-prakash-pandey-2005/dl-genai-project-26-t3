"""
Inference: 2x upscaling, sliding windows + flip TTA, ensemble averaging, per-class rules (gate, pixel threshold,
component peak threshold, minimum area) and the Kaggle submission file. U-Net and scSE U-Net weights can be mixed in
one ensemble; the architecture of every weight file is detected from its parameters.

Usage (weights + rules from src/train.py; several --weights are averaged as an ensemble):
    python -m src.inference --weights outputs/teacher/resnet34_unet_cls.pth outputs/student/resnet34_unet_cls.pth \
                            --params outputs/student/best_params.json --out submission.csv
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import CFG, CLASS_NAMES, find_data_dir
from src.dataset import DefectDataset, load_tables, rle_encode
from src.metrics import filter_components


@torch.no_grad()
def predict_with(net, imgs, cfg=CFG, tta=True, use_amp=True):
    """Upscale -> sliding windows (+ flips) -> seg probs pooled back to native size, class prob = max over windows."""
    s, cw = cfg["scale"], cfg["crop_w"]
    x = F.interpolate(imgs, scale_factor=s, mode="bilinear", align_corners=False)
    seg_sum = torch.zeros((x.shape[0], len(CLASS_NAMES)) + x.shape[-2:], device=x.device)
    count = torch.zeros(x.shape[-1], device=x.device)
    cls_max = torch.zeros((x.shape[0], len(CLASS_NAMES)), device=x.device)
    flips = (None, -1, -2) if tta else (None,)
    for x0 in cfg["win_x"]:
        win = x[..., x0:x0 + cw]
        seg_w, cls_w = 0, 0
        for flip in flips:
            inp = win if flip is None else win.flip(flip)
            with torch.autocast(device_type=x.device.type, enabled=use_amp and x.device.type == "cuda"):
                s_logit, c_logit = net(inp)
            p = torch.sigmoid(s_logit.float())
            seg_w = seg_w + (p if flip is None else p.flip(flip))
            cls_w = cls_w + torch.sigmoid(c_logit.float())
        seg_sum[..., x0:x0 + cw] += seg_w / len(flips)
        count[x0:x0 + cw] += 1
        cls_max = torch.maximum(cls_max, cls_w / len(flips))
    return F.avg_pool2d(seg_sum / count, s), cls_max


def load_nets(weight_paths, encoder, device):
    """Loads one or more trained models (same encoder, U-Net or scSE U-Net) for inference."""
    from src.models import arch_of_weights, build_model
    nets = []
    for path in weight_paths:
        state = torch.load(path, map_location="cpu")
        net = build_model(encoder, weights=None, arch=arch_of_weights(state, encoder))
        net.load_state_dict(state)
        net = net.to(device).eval()
        nets.append(nn.DataParallel(net) if torch.cuda.device_count() > 1 else net)
    return nets


def predict_ensemble(nets, imgs, cfg=CFG):
    """Average of the members' segmentation and class probabilities."""
    preds = [predict_with(net, imgs, cfg) for net in nets]
    return torch.stack([p[0] for p in preds]).mean(0), torch.stack([p[1] for p in preds]).mean(0)


def apply_rule(seg, cls, params):
    """seg (4, H, W) and cls (4,) probabilities of one image -> list of 4 binary masks under the per-class rules."""
    out = []
    for c, name in enumerate(CLASS_NAMES):
        p = params[name]
        if cls[c] < p["cls_threshold"]:
            out.append(np.zeros(seg.shape[-2:], dtype=np.uint8))
        else:
            out.append(filter_components(seg[c] > float(p["pixel_threshold"]), seg[c], p["min_area"],
                                         p.get("component_threshold", 0.0)))
    return out


def masks_from_probs(seg, cls, params):
    """seg (4, H, W) and cls (4,) probabilities of one image -> list of 4 RLE strings (" " = empty)."""
    return [rle_encode(m) for m in apply_rule(seg, cls, params)]


def write_submission(predict, sub_df, test_dir, params, out_path, cfg=CFG):
    loader = DataLoader(DefectDataset(sub_df["image_id"].unique(), test_dir), batch_size=cfg["batch_size"],
                        shuffle=False, num_workers=cfg["num_workers"])
    rle_map = {}
    for imgs, ids in loader:
        seg, cls = predict(imgs)
        seg, cls = seg.cpu().numpy(), cls.cpu().numpy()
        for b, img_id in enumerate(ids):
            for name, rle in zip(CLASS_NAMES, masks_from_probs(seg[b], cls[b], params)):
                rle_map[(img_id, name)] = rle
    submission = sub_df.copy()
    submission["mask_rle"] = [rle_map[(i, d)] for i, d in zip(submission["image_id"], submission["defect_type"])]
    submission.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL)

    # Same format as sample_submission.csv: same rows/columns/order, no missing masks, empty = " "
    check = pd.read_csv(out_path, keep_default_na=False)
    assert list(check.columns) == list(sub_df.columns) and len(check) == len(sub_df)
    assert (check["ID"].values == sub_df["ID"].values).all()
    assert not (check["mask_rle"] == "").any()
    rates = (submission["mask_rle"].str.strip() != "").groupby(submission["defect_type"]).mean().mul(100).round(2)
    print(f"{out_path}: {len(submission):,} rows | predicted defect rate (%): {rates.to_dict()}")
    return submission


def load_params(path):
    params = json.load(open(path))
    return params.get("params", params)         # accepts src/train.py output or a plain per-class dict


def main():
    ap = argparse.ArgumentParser(description="Write a Kaggle submission from trained weights and tuned rules")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--weights", required=True, nargs="+", help="one or more weight files (averaged as an ensemble)")
    ap.add_argument("--params", required=True,
                    help="JSON with per-class cls_threshold / pixel_threshold / component_threshold / min_area")
    ap.add_argument("--encoder", default=CFG["encoder"])
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    data_dir = find_data_dir(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = load_nets(args.weights, args.encoder, device)
    _, sub_df, _, _ = load_tables(data_dir)
    write_submission(lambda imgs: predict_ensemble(nets, imgs.to(device)), sub_df, os.path.join(data_dir, "test"),
                     load_params(args.params), args.out)


if __name__ == "__main__":
    main()
