"""
Per-class decision rules and label-shift-aware tuning.

A rule per class = (classifier gate, pixel threshold, minimum component area). The holdout sweep records, for every
grid point, the predicted area and intersection of every (image, class) pair; the test sweep records the predicted
area only (no labels). RuleTuner then
1. estimates the test class prior with black-box label-shift estimation (Lipton et al., 2018):
   prior_c = (test detection rate - FPR_c) / (TPR_c - FPR_c), TPR/FPR measured on the holdout under the current rule,
2. importance-weights holdout pairs to that prior and picks, per class, the rule maximising its additive share of the
   strict score, iterating until the rules stop changing.
tune_macro / evaluate_macro give the alternative per-class (macro-averaged) rules written by v16 as submission_macro.csv.
"""
import time

import numpy as np

from src.config import CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, N_PIX
from src.metrics import component_sweep, scores

PIX_T = np.round(np.arange(0.3, 0.81, 0.05), 2)
MIN_AREAS = np.array([0, 100, 200, 300, 500, 800, 1200, 1800, 2500])
CLS_T = np.round(np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]), 2)    # 0.0 = no gating


def sweep(predict, loader, with_labels=True):
    """Runs predict(imgs) -> (seg probs, class probs) over a loader and records areas for every (threshold, min area)."""
    n = len(loader.dataset)
    sw_pred = np.zeros((4, len(PIX_T), len(MIN_AREAS), n))
    sw_inter = np.zeros_like(sw_pred) if with_labels else None
    true_v = np.zeros((4, n)) if with_labels else None
    cls_v = np.zeros((4, n))
    no_gt = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=bool)
    t0, idx = time.time(), 0
    for batch in loader:
        seg, cls = predict(batch[0])
        seg, cls = seg.cpu().numpy(), cls.cpu().numpy()
        gt = batch[1].numpy().astype(bool) if with_labels else None
        for b in range(seg.shape[0]):
            for c in range(4):
                cls_v[c, idx + b] = cls[b, c]
                if with_labels:
                    true_v[c, idx + b] = gt[b, c].sum()
                for ti, t in enumerate(PIX_T):
                    ps, it = component_sweep(seg[b, c] > t, gt[b, c] if with_labels else no_gt, MIN_AREAS)
                    sw_pred[c, ti, :, idx + b] = ps
                    if with_labels:
                        sw_inter[c, ti, :, idx + b] = it
        idx += seg.shape[0]
    print(f"sweep over {n:,} images done in {time.time() - t0:.0f}s")
    return sw_pred, sw_inter, true_v, cls_v


class RuleTuner:
    def __init__(self, sw_pred, sw_inter, true_v, cls_v, tw_pred=None, cls_t=None):
        self.sw_pred, self.sw_inter, self.true_v, self.cls_v = sw_pred, sw_inter, true_v, cls_v
        self.tw_pred, self.cls_t = tw_pred, cls_t
        self.hold_prev = (true_v > 0).mean(1)

    def pair_weights(self, prior):
        return prior / self.hold_prev, (1 - prior) / (1 - self.hold_prev)

    def class_share(self, c, prior):
        """Additive share of class c in the prior-weighted pooled strict score for every (gate, threshold, area)."""
        w_pos, w_neg = self.pair_weights(prior)
        n_fg = sum(w_pos[j] * (self.true_v[j] > 0).sum() for j in range(4))
        n_bg = sum(w_neg[j] * (self.true_v[j] == 0).sum() for j in range(4))
        fg = self.true_v[c] > 0
        out = np.zeros((len(CLS_T), len(PIX_T), len(MIN_AREAS)))
        for k, ct in enumerate(CLS_T):
            keep = self.cls_v[c] >= ct
            ps, it = self.sw_pred[c] * keep, self.sw_inter[c] * keep
            dice_sum = ((2 * it[..., fg] + 1e-6) / (ps[..., fg] + self.true_v[c][fg] + 1e-6)).sum(-1)
            empty_ok = (ps[..., ~fg] == 0).sum(-1)
            out[k] = 0.7 * w_pos[c] * dice_sum / n_fg + 0.3 * w_neg[c] * empty_ok / n_bg
        return out

    def tune(self, prior=None):
        prior = self.hold_prev if prior is None else prior
        return [tuple(int(x) for x in np.unravel_index(np.argmax(s), s.shape))
                for s in (self.class_share(c, prior) for c in range(4))]

    def evaluate(self, rule, prior=None):
        """Pooled scores of a rule on the holdout; with a prior, pairs are importance-weighted to that prior."""
        w_pos, w_neg = self.pair_weights(self.hold_prev if prior is None else prior)
        ps, it, w = [], [], []
        for c, (k, ti, ai) in enumerate(rule):
            keep = self.cls_v[c] >= CLS_T[k]
            ps.append(self.sw_pred[c, ti, ai] * keep)
            it.append(self.sw_inter[c, ti, ai] * keep)
            w.append(np.where(self.true_v[c] > 0, w_pos[c], w_neg[c]))
        ps, it, w, ts = np.concatenate(ps), np.concatenate(it), np.concatenate(w), self.true_v.reshape(-1)
        fg = ts > 0
        fg_dice = float(np.average((2 * it[fg] + 1e-6) / (ps[fg] + ts[fg] + 1e-6), weights=w[fg]))
        empty_acc = float(np.average(ps[~fg] == 0, weights=w[~fg]))
        fp_pixel = float(np.average(1 - ps[~fg] / N_PIX, weights=w[~fg]))
        return {"strict": 0.7 * fg_dice + 0.3 * empty_acc, "q8": 0.7 * fg_dice + 0.2 * fp_pixel + 0.1 * empty_acc,
                "fg_dice": fg_dice, "empty_acc": empty_acc, "fp_pixel_score": fp_pixel}

    def tune_macro(self):
        """Rules maximising each class's own score 0.7 FG Dice + 0.2 (1 - FP pixel fraction) + 0.1 empty accuracy."""
        rule = []
        for c in range(4):
            fg, best = self.true_v[c] > 0, (-1.0, None)
            for k, ct in enumerate(CLS_T):
                keep = self.cls_v[c] >= ct
                ps, it = self.sw_pred[c] * keep, self.sw_inter[c] * keep
                fgd = ((2 * it[..., fg] + 1e-6) / (ps[..., fg] + self.true_v[c][fg] + 1e-6)).mean(-1) if fg.any() else 1.0
                obj = 0.7 * fgd + 0.2 * (1 - ps[..., ~fg] / N_PIX).mean(-1) + 0.1 * (ps[..., ~fg] == 0).mean(-1)
                ti, ai = np.unravel_index(np.argmax(obj), obj.shape)
                if obj[ti, ai] > best[0]:
                    best = (obj[ti, ai], (k, int(ti), int(ai)))
            rule.append(best[1])
        return rule

    def evaluate_macro(self, rule):
        """Per-class scores of a rule averaged over the four classes (unweighted holdout)."""
        per = []
        for c, (k, ti, ai) in enumerate(rule):
            keep = self.cls_v[c] >= CLS_T[k]
            per.append(scores(self.sw_pred[c, ti, ai] * keep, self.true_v[c], self.sw_inter[c, ti, ai] * keep))
        return {key: float(np.mean([p[key] for p in per])) for key in ["strict", "q8", "fg_dice", "empty_acc"]}

    def detection_rates(self, rule):
        tpr, fpr, q = np.zeros(4), np.zeros(4), np.zeros(4)
        for c, (k, ti, ai) in enumerate(rule):
            det = (self.sw_pred[c, ti, ai] * (self.cls_v[c] >= CLS_T[k])) > 0
            pos = self.true_v[c] > 0
            tpr[c], fpr[c] = det[pos].mean(), det[~pos].mean()
            q[c] = ((self.tw_pred[c, ti, ai] * (self.cls_t[c] >= CLS_T[k])) > 0).mean()
        return tpr, fpr, q

    def estimate_label_shift(self, max_iter=5):
        """Iterates prior estimate <-> rule tuning; returns (estimated test prior, rule, log rows)."""
        prior, rule, log = self.hold_prev.copy(), self.tune(), []
        for it_no in range(1, max_iter + 1):
            tpr, fpr, q = self.detection_rates(rule)
            reliable = (tpr - fpr) > 0.2          # the estimator is unstable when the detector barely separates classes
            new_prior = np.where(reliable, np.clip((q - fpr) / np.maximum(tpr - fpr, 1e-3), 0.005, 0.95), self.hold_prev)
            log.append({"iteration": it_no, **{f"prior_{c}": float(v) for c, v in zip(CLASS_NAMES, new_prior)},
                        **{f"test_det_{c}": float(v) for c, v in zip(CLASS_NAMES, q)}})
            new_rule = self.tune(new_prior)
            converged = new_rule == rule and np.allclose(new_prior, prior, atol=0.005)
            prior, rule = new_prior, new_rule
            if converged:
                break
        return prior, rule, log


def rule_to_params(rule):
    return {name: {"cls_threshold": float(CLS_T[k]), "pixel_threshold": float(PIX_T[ti]), "min_area": int(MIN_AREAS[ai])}
            for name, (k, ti, ai) in zip(CLASS_NAMES, rule)}
