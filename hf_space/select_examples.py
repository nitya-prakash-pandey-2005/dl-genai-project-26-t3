"""Pick 10 holdout strips for the Space examples from the evaluation results (2 per class, 1 multi-defect, 1 clean)."""
import json
import os
import shutil

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "industrial-surface-defect-detection", "public", "train")
OUT = os.path.join(REPO, "hf_space", "examples")
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
recs = json.load(open(os.path.join(REPO, "hf_space", "eval", "per_image.json")))
for f in os.listdir(OUT):
    os.remove(os.path.join(OUT, f))


def dice(r, c):
    p, t, i = r["competition"]["pred"][c], r["true"][c], r["competition"]["inter"][c]
    return 2 * i / (p + t) if p + t else 1.0


def clean_elsewhere(r, c):
    return all(r["competition"]["pred"][k] == 0 for k in range(4) if k != c and r["true"][k] == 0)


picked = []
for c, name in enumerate(CLASSES):
    cands = [r for r in recs if r["true"][c] > 0 and sum(t > 0 for t in r["true"]) == 1 and clean_elsewhere(r, c)
             and dice(r, c) >= 0.6]
    cands.sort(key=lambda r: -dice(r, c))
    take = [cands[1], cands[min(4, len(cands) - 1)]] if len(cands) >= 2 else cands
    for r in take:
        picked.append((name, r, dice(r, c)))
multi = [r for r in recs if sum(t > 0 for t in r["true"]) >= 2
         and all(r["competition"]["pred"][k] > 0 for k in range(4) if r["true"][k] > 0)]
multi.sort(key=lambda r: -np.mean([dice(r, k) for k in range(4) if r["true"][k] > 0]))
if multi:
    m = multi[0]
    picked.append(("+".join(CLASSES[k].split("_")[1] for k in range(4) if m["true"][k] > 0), m,
                   float(np.mean([dice(m, k) for k in range(4) if m["true"][k] > 0]))))
clean = [r for r in recs if sum(r["true"]) == 0 and sum(r["competition"]["pred"]) == 0]
picked.append(("clean", clean[0], 1.0))

for k, (label, r, d) in enumerate(picked, 1):
    dst = os.path.join(OUT, f"{k:02d}_{label}_{r['image_id']}.jpg")
    shutil.copy2(os.path.join(DATA, r["image_id"] + ".jpg"), dst)
    print(f"{os.path.basename(dst):40s} dice {d:.3f} | true px {r['true']} | pred px {r['competition']['pred']}")
