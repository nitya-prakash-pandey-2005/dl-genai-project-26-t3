"""Data files for the web app: src/data/meta.json and src/data/examples.json, public/examples/*.jpg, public/architecture.png."""
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(REPO, "web")
params = json.load(open(os.path.join(REPO, "models", "v19_best_params.json")))
ev = json.load(open(os.path.join(REPO, "hf_space", "eval", "report.json")))
per_image = {r["image_id"]: r for r in json.load(open(os.path.join(REPO, "hf_space", "eval", "per_image.json")))}
import pandas as pd  # noqa: E402

train = pd.read_csv(os.path.join(REPO, "industrial-surface-defect-detection", "public", "train.csv"))
cnx = params["models"]["ns_cnx_s301"]
meta = {
    "rules": params["params"],
    "estimated_test_prior": params["estimated_test_prior"],
    "model": {"name": "ConvNeXt-Tiny U-Net", "params_m": 31.93, "encoder_m": 27.82, "best_strict": cnx["best_strict"],
              "best_epoch": cnx["best_epoch"], "epochs": cnx["epochs_run"], "pseudo_labelled": cnx["pseudo_labelled"]},
    "evaluation": ev,
    "leaderboard": {"final": 0.72090, "top": 0.77545, "cutoff": 0.65},
    "journey": [["v1", 0.27337], ["v2", 0.57943], ["v6", 0.56054], ["v7", 0.66399], ["v8", 0.65978], ["v9", 0.66634],
                ["v10", 0.69627], ["v13", 0.69762], ["v14", 0.70442], ["v16", 0.70904], ["v17", 0.71737], ["v19", 0.72090]],
}
os.makedirs(os.path.join(WEB, "src", "data"), exist_ok=True)
json.dump(meta, open(os.path.join(WEB, "src", "data", "meta.json"), "w"), indent=1)

src_ex = os.path.join(REPO, "hf_space", "examples")
dst_ex = os.path.join(WEB, "public", "examples")
os.makedirs(dst_ex, exist_ok=True)
examples = []
for f in sorted(os.listdir(src_ex)):
    img_id = os.path.splitext(f)[0].split("_")[-1]
    rows = train[train["image_id"] == img_id]
    gt = {r.defect_type: r.mask_rle for r in rows.itertuples() if isinstance(r.mask_rle, str) and r.mask_rle.strip()}
    shutil.copy2(os.path.join(src_ex, f), os.path.join(dst_ex, img_id + ".jpg"))
    pi = per_image[img_id]
    examples.append({"id": img_id, "file": f"examples/{img_id}.jpg", "truth": sorted(gt),
                     "truth_rle": gt, "truth_px": dict(zip(["defect_a", "defect_b", "defect_c", "defect_d"], pi["true"]))})
json.dump(examples, open(os.path.join(WEB, "src", "data", "examples.json"), "w"), indent=1)
shutil.copy2(os.path.join(REPO, "assets", "architectures", "convnext_unet_architecture.png"),
             os.path.join(WEB, "public", "architecture.png"))
print(len(examples), "examples |", [e["truth"] for e in examples])
