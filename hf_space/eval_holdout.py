"""Validate the Space's inference module on real holdout strips (parity with v19 code + metrics + example selection)."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "hf_space"))
import inference as inf                                        # noqa: E402
from src.dataset import combination_split, load_tables         # noqa: E402

OUT = os.path.join(REPO, "hf_space", "eval")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(REPO, "industrial-surface-defect-detection", "public")
N_EVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 600
torch.set_num_threads(10)

sg = inf.SurfaceGuard(os.path.join(REPO, "models", "convnext_unet.pth"), os.path.join(REPO, "models", "v19_best_params.json"))
train_df, _, pivot_df, presence_df = load_tables(DATA)
_, val_ids = combination_split(presence_df)
print("holdout strips:", len(val_ids), flush=True)


@torch.no_grad()
def predict_with_original(net, imgs):
    """Verbatim logic of the v19 notebook's predict_with (scale 2, windows 0/400/800, flips None/-1/-2)."""
    s, cw = 2, 800
    x = F.interpolate(imgs, scale_factor=s, mode="bilinear", align_corners=False)
    seg_sum = torch.zeros((x.shape[0], 4) + x.shape[-2:])
    count = torch.zeros(x.shape[-1])
    cls_max = torch.zeros((x.shape[0], 4))
    flips = (None, -1, -2)
    for x0 in (0, 400, 800):
        win = x[..., x0:x0 + cw]
        seg_w, cls_w = 0, 0
        for flip in flips:
            inp = win if flip is None else win.flip(flip)
            s_logit, c_logit = net(inp)
            p = torch.sigmoid(s_logit.float())
            seg_w = seg_w + (p if flip is None else p.flip(flip))
            cls_w = cls_w + torch.sigmoid(c_logit.float())
        seg_sum[..., x0:x0 + cw] += seg_w / len(flips)
        count[x0:x0 + cw] += 1
        cls_max = torch.maximum(cls_max, cls_w / len(flips))
    return F.avg_pool2d(seg_sum / count, s), cls_max


# 1) parity with the notebook code on 3 real strips
for img_id in val_ids[:3]:
    gray, _ = inf.read_strip(os.path.join(DATA, "train", f"{img_id}.jpg"))
    seg_a, cls_a = sg.predict_probs(gray)
    x = ((torch.from_numpy(gray.astype(np.float32) / 255.0) - inf.NORM_MEAN) / inf.NORM_STD)[None, None]
    seg_b, cls_b = predict_with_original(sg.net, x)
    seg_b = np.clip(np.rint(seg_b[0].numpy() * 255), 0, 255) / 255.0
    print(f"parity {img_id}: max |seg diff| {np.abs(seg_a - seg_b).max():.4f} (1 step = 0.0039) | "
          f"max |cls diff| {np.abs(cls_a - cls_b[0].numpy()).max():.2e}", flush=True)

# 2) app pipeline on a random holdout subset
rng = np.random.default_rng(0)
ids = rng.choice(val_ids, size=min(N_EVAL, len(val_ids)), replace=False)
rules = {"competition": sg.competition_rules, "plain": inf.PLAIN_RULES}
stats = {k: {"pred": [], "true": [], "inter": []} for k in rules}
per_image = []
t0 = time.time()
for k, img_id in enumerate(ids):
    gray, _ = inf.read_strip(os.path.join(DATA, "train", f"{img_id}.jpg"))
    seg, cls = sg.predict_probs(gray)
    gts = [inf.rle_decode(pivot_df.at[img_id, c]) for c in inf.CLASS_NAMES]
    rec = {"image_id": str(img_id), "true": [int(g.sum()) for g in gts]}
    for name, r in rules.items():
        masks = inf.apply_rules(seg, cls, r)
        pa = [int(m.sum()) for m in masks]
        it = [int((m.astype(bool) & g.astype(bool)).sum()) for m, g in zip(masks, gts)]
        stats[name]["pred"].append(pa)
        stats[name]["true"].append(rec["true"])
        stats[name]["inter"].append(it)
        rec[name] = {"pred": pa, "inter": it}
    per_image.append(rec)
    if (k + 1) % 50 == 0:
        print(f"{k + 1}/{len(ids)} strips | {(time.time() - t0) / (k + 1):.2f} s per strip", flush=True)


def metrics(pred, true, inter):
    pred, true, inter = (np.asarray(a, dtype=np.float64).ravel() for a in (pred, true, inter))
    fg = true > 0
    dice = (2 * inter[fg] + 1e-6) / (pred[fg] + true[fg] + 1e-6)
    empty_acc = float(np.mean(pred[~fg] == 0))
    fp = float(1 - np.mean(pred[~fg] / inf.N_PIX))
    return {"strict": 0.7 * dice.mean() + 0.3 * empty_acc, "official": 0.7 * dice.mean() + 0.2 * fp + 0.1 * empty_acc,
            "fg_dice": float(dice.mean()), "empty_acc": empty_acc, "pairs": int(len(pred)), "defective_pairs": int(fg.sum())}


report = {"n_strips": len(ids)}
for name in rules:
    s = stats[name]
    report[name] = metrics(s["pred"], s["true"], s["inter"])
    report[name]["per_class"] = {}
    for c, cn in enumerate(inf.CLASS_NAMES):
        p, t, i = (np.asarray(s[x])[:, c] for x in ("pred", "true", "inter"))
        fg = t > 0
        report[name]["per_class"][cn] = {
            "fg_dice": float(np.mean((2 * i[fg] + 1e-6) / (p[fg] + t[fg] + 1e-6))) if fg.any() else None,
            "detected": float(np.mean(p[fg] > 0)) if fg.any() else None,
            "false_alarm": float(np.mean(p[~fg] > 0)), "positives": int(fg.sum())}
json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=2)
json.dump(per_image, open(os.path.join(OUT, "per_image.json"), "w"))
print(json.dumps({k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in report[k].items() if m != "per_class"}
                  for k in rules}, indent=1))
for name in rules:
    print(name, {c: {m: (round(v, 3) if isinstance(v, float) else v) for m, v in d.items()}
                 for c, d in report[name]["per_class"].items()})
print(f"done in {(time.time() - t0) / 60:.1f} min")
