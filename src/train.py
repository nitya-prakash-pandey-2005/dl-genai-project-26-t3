"""
Training script for one model of the best pipeline (Kaggle v10 recipe; v14-v17 add pseudo-labelled students):
ResNet-34 U-Net (optionally with scSE decoder attention, v17) + classification gate, 2x-resolution crop training, EMA,
rare-class sampling, test-like corruption, then label-shift-aware per-class rule tuning on the test-like holdout
(with the v17 hysteresis component threshold), pseudo-label thresholds for src/pseudo_label.py and the submission file.

Usage:
    python -m src.train --data-dir industrial-surface-defect-detection/public --out-dir outputs/teacher_a --seed 42
    python -m src.train ... --out-dir outputs/student_a --seed 7 --pl-csv outputs/pseudo_labels.csv   # student (v14)
    python -m src.train ... --out-dir outputs/student_c --seed 101 --arch unet_scse --epochs 34 --pl-csv ...  # v17
    python -m src.train ... --out-dir outputs/round2_a --pl-csv outputs/pseudo_labels_r2.csv                         --init-weights outputs/student_a/resnet34_unet_cls.pth --epochs 5 --lr 1e-4 --warmup-epochs 0.3
                                                       # round-2 fine-tuning on round-1 ensemble pseudo-labels (v15/v16)
    python -m src.train --limit 64 --epochs 1          # quick smoke test on a few images
    python -m src.train ... --wandb-project 24f1001238-t32026   # also log to Weights & Biases (needs WANDB_API_KEY)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import CFG, CLASS_NAMES, SEED, find_data_dir
from src.dataset import DefectDataset, combination_split, load_pseudo_labels, load_tables, rare_class_sampler
from src.inference import predict_with, write_submission
from src.losses import SegClsLoss
from src.metrics import scores
from src.models import ModelEMA, build_model
from src.postprocess import RuleTuner, rule_to_params, sweep


def start_wandb(args, cfg):
    """W&B run for this training job, or None; any W&B problem only disables logging."""
    if not args.wandb_project:
        return None
    try:
        import wandb
        return wandb.init(project=args.wandb_project, entity=args.wandb_entity or None, name=args.wandb_name or None,
                          config={**cfg, **vars(args)})
    except Exception as e:
        print(f"W&B disabled ({type(e).__name__}: {e})")
        return None


def wandb_log(run, values):
    if run is not None:
        try:
            run.log(values)
        except Exception as e:
            print(f"W&B log failed ({type(e).__name__}: {e})")


def seed_everything(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def upscale_and_crop(imgs, masks, cfg=CFG):
    """Upscale (bilinear image, nearest mask), then an independent random crop of width crop_w per sample."""
    s, cw = cfg["scale"], cfg["crop_w"]
    imgs = F.interpolate(imgs, scale_factor=s, mode="bilinear", align_corners=False)
    masks = F.interpolate(masks, scale_factor=s, mode="nearest")
    x0 = torch.randint(0, imgs.shape[-1] - cw + 1, (imgs.shape[0],)).tolist()
    imgs = torch.stack([im[..., x:x + cw] for im, x in zip(imgs, x0)])
    masks = torch.stack([m[..., x:x + cw] for m, x in zip(masks, x0)])
    return imgs, masks, (masks.flatten(2).amax(-1) > 0).float()


def main():
    ap = argparse.ArgumentParser(description="Train the v10 pipeline and write tuned rules + submission")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--encoder", default=CFG["encoder"])
    ap.add_argument("--arch", default="unet", choices=["unet", "unet_scse"], help="unet_scse: scSE decoder attention (v17)")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--batch-size", type=int, default=CFG["batch_size"], help="16 for ConvNeXt-Tiny on a T4 (v19)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pl-csv", default="", help="pseudo-labels from src/pseudo_label.py (trains a student, v14)")
    ap.add_argument("--init-weights", default="", help="start from these weights instead of ImageNet (round 2, v15/v16)")
    ap.add_argument("--lr", type=float, default=CFG["lr"])
    ap.add_argument("--warmup-epochs", type=float, default=CFG["warmup_epochs"])
    ap.add_argument("--limit", type=int, default=0, help="use only N train / N holdout / N test images (smoke test)")
    ap.add_argument("--wandb-project", default="", help="log to this W&B project (API key from WANDB_API_KEY)")
    ap.add_argument("--wandb-entity", default="")
    ap.add_argument("--wandb-name", default="")
    args = ap.parse_args()

    cfg = dict(CFG, encoder=args.encoder, epochs=args.epochs, lr=args.lr, warmup_epochs=args.warmup_epochs,
               batch_size=args.batch_size)
    data_dir = find_data_dir(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    _, sub_df, pivot_df, presence_df = load_tables(data_dir)
    train_ids, val_ids = combination_split(presence_df)
    if args.limit:
        train_ids, val_ids = train_ids[:args.limit], val_ids[:args.limit]
        sub_df = sub_df[sub_df["image_id"].isin(sub_df["image_id"].unique()[:args.limit])].reset_index(drop=True)
    train_dir, test_dir = os.path.join(data_dir, "train"), os.path.join(data_dir, "test")
    fit_ids, img_dirs, pivot_fit, presence_fit, pl_ids, valid_map = list(train_ids), train_dir, pivot_df, presence_df, [], None
    if args.pl_csv:
        pl_pivot, pl_presence, valid_map = load_pseudo_labels(args.pl_csv)
        pl_ids = list(pl_pivot.index)
        fit_ids += pl_ids
        img_dirs = {**{i: train_dir for i in train_ids}, **{i: test_dir for i in pl_ids}}
        pivot_fit, presence_fit = pd.concat([pivot_df, pl_pivot]), pd.concat([presence_df, pl_presence])
    run = start_wandb(args, cfg)
    print(f"train {len(train_ids):,} (+{len(pl_ids):,} pseudo-labelled) | holdout {len(val_ids):,} | "
          f"test {sub_df['image_id'].nunique():,} | device {device}")

    kw = dict(num_workers=cfg["num_workers"], pin_memory=use_amp)
    train_loader = DataLoader(DefectDataset(fit_ids, img_dirs, pivot_fit, augment=True, corrupt="random", cfg=cfg,
                                            no_corrupt=pl_ids, valid_map=valid_map),
                              batch_size=cfg["batch_size"], sampler=rare_class_sampler(presence_fit, fit_ids),
                              drop_last=len(fit_ids) > cfg["batch_size"], **kw)
    val_loader = DataLoader(DefectDataset(val_ids, train_dir, pivot_df, corrupt="fixed", cfg=cfg),
                            batch_size=cfg["batch_size"], shuffle=False, **kw)

    core = build_model(cfg["encoder"], weights=None if args.init_weights else "imagenet", arch=args.arch).to(device)
    if args.init_weights:
        core.load_state_dict(torch.load(args.init_weights, map_location=device))
    model = nn.DataParallel(core) if torch.cuda.device_count() > 1 else core
    ema = ModelEMA(core, build_model(cfg["encoder"], weights=None, arch=args.arch).to(device), cfg["ema_decay"])
    criterion = SegClsLoss(cfg["pos_weights"], cfg["cls_loss_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = cfg["epochs"] * len(train_loader)
    warmup_steps = max(1, int(round(cfg["warmup_epochs"] * len(train_loader))))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights_path = os.path.join(args.out_dir, f"{cfg['encoder']}_unet_cls.pth")

    best = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        t0, running = time.time(), 0.0
        model.train()
        for batch in train_loader:
            imgs, masks, labels = upscale_and_crop(batch[0].to(device), batch[1].to(device), cfg)
            valid = batch[3].to(device) if len(batch) > 3 else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                seg_logits, cls_logits = model(imgs)
            loss = criterion(seg_logits, cls_logits, masks, labels, valid)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(core)
            running += loss.item()
        if epoch < cfg["val_from_epoch"] and epoch not in (1, cfg["epochs"]):
            print(f"epoch {epoch:02d} | train {running / len(train_loader):.4f} | {time.time() - t0:.0f}s")
            wandb_log(run, {"epoch": epoch, "train_loss": running / len(train_loader), "lr": scheduler.get_last_lr()[0]})
            continue
        ps, ts, it = [], [], []
        for imgs, masks, _ in val_loader:
            seg, cls = predict_with(ema.module, imgs.to(device), cfg, tta=False, use_amp=use_amp)
            pred = ((seg > 0.5).float() * (cls >= 0.5)[..., None, None]).cpu()
            pred = pred * (pred.sum((2, 3), keepdim=True) >= 200)
            ps.append(pred.sum((2, 3)))
            ts.append(masks.sum((2, 3)))
            it.append((pred * masks).sum((2, 3)))
        s = scores(*(torch.cat(x).flatten().numpy() for x in (ps, ts, it)))
        flag = ""
        if s["strict"] > best:
            best = s["strict"]
            torch.save(ema.module.state_dict(), weights_path)
            flag = "  * best"
        print(f"epoch {epoch:02d} | train {running / len(train_loader):.4f} | strict {s['strict']:.4f} | "
              f"FG {s['fg_dice']:.4f} | empty {s['empty_acc']:.4f} | {time.time() - t0:.0f}s{flag}")
        wandb_log(run, {"epoch": epoch, "train_loss": running / len(train_loader), "lr": scheduler.get_last_lr()[0],
                        **{f"val_{k}": v for k, v in s.items()}})

    # Rule tuning with label-shift estimation (best EMA weights, 3 windows x 3 flips)
    core.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    def predict(imgs):
        return predict_with(model, imgs.to(device), cfg, tta=True, use_amp=use_amp)

    test_loader = DataLoader(DefectDataset(sub_df["image_id"].unique(), test_dir, cfg=cfg),
                             batch_size=cfg["batch_size"], shuffle=False, **kw)
    sw_pred, sw_inter, true_v, cls_v = sweep(predict, val_loader)
    tw_pred, _, _, cls_t = sweep(predict, test_loader, with_labels=False)
    tuner = RuleTuner(sw_pred, sw_inter, true_v, cls_v, tw_pred, cls_t)
    prior, rule, log = tuner.estimate_label_shift()
    print(pd.DataFrame(log).set_index("iteration").round(4).to_string())
    tuned = tuner.evaluate(rule)
    print("holdout:", {k: round(v, 4) for k, v in tuned.items()},
          "| strict at estimated test prior:", round(tuner.evaluate(rule, prior)["strict"], 4))
    params = rule_to_params(rule)
    macro_rule = tuner.tune_macro()
    print("macro (per-class average) rules:", {k: round(v, 4) for k, v in tuner.evaluate_macro(macro_rule).items()})
    pl_lo, pl_hi = tuner.pl_thresholds(rule, prior)
    print("pseudo-label thresholds (absent if p <= lo, present if p >= hi):",
          {c: (float(a), float(b)) for c, a, b in zip(CLASS_NAMES, pl_lo, pl_hi)})
    with open(os.path.join(args.out_dir, "best_params.json"), "w") as fh:
        json.dump({"params": params, "macro_params": rule_to_params(macro_rule),
                   "estimated_test_prior": dict(zip(CLASS_NAMES, map(float, prior))),
                   "pl_thresholds": {c: {"lo": float(a), "hi": float(b)} for c, a, b in zip(CLASS_NAMES, pl_lo, pl_hi)}},
                  fh, indent=2)
    write_submission(predict, sub_df, test_dir, params, os.path.join(args.out_dir, "submission.csv"), cfg)
    if run is not None:
        try:
            run.summary.update({**{f"tuned_{k}": v for k, v in tuned.items()}, "best_val_strict": best,
                                "strict_at_est_prior": tuner.evaluate(rule, prior)["strict"],
                                **{f"prior_{c}": float(p) for c, p in zip(CLASS_NAMES, prior)}})
            run.finish()
        except Exception as e:
            print(f"W&B finish failed ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
