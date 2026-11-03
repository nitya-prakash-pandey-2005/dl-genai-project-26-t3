"""
Per-class decision rules and label-shift-aware tuning.

A rule per class = (classifier gate, pixel threshold, component peak threshold, minimum component area); the component
threshold is the hysteresis of v17 (0 = none). The holdout sweep records, for every grid point, the predicted area and
intersection of every (image, class) pair; the test sweep records the predicted area only (no labels). RuleTuner then
1. estimates the test class prior with black-box label-shift estimation (Lipton et al., 2018):
   prior_c = (test detection rate - FPR_c) / (TPR_c - FPR_c), TPR/FPR measured on the holdout under the current rule,
2. importance-weights holdout pairs to that prior and picks, per class, the rule maximising its additive share of the
   strict score, iterating until the rules stop changing.
Holdout strips can carry weights (img_w), e.g. to match the test set's similarity to the training strips.
pl_thresholds gives the per-class pseudo-label thresholds of v17 (precision / NPV at the estimated test prior).
tune_macro / evaluate_macro give the alternative per-class (macro-averaged) rules written by v16 as submission_macro.csv.
"""
import time

import numpy as np

from src.config import CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, N_PIX
from src.metrics import component_sweep, scores

PIX_T = np.round(np.arange(0.2, 0.81, 0.05), 2)
COMP_T = np.array([0.0, 0.6, 0.75, 0.9])                                 # 0.0 = no peak requirement
MIN_AREAS = np.array([0, 100, 200, 300, 500, 800, 1200, 1800, 2500])
CLS_T = np.round(np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]), 2)    # 0.0 = no gating
PL_HI_GRID = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
PL_LO_GRID = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def sweep(predict, loader, with_labels=True):
    """Runs predict(imgs) -> (seg probs, class probs) over a loader and records areas for every grid point."""
    n = len(loader.dataset)
    sw_pred = np.zeros((4, len(PIX_T), len(COMP_T), len(MIN_AREAS), n), dtype=np.float32)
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
                prob = seg[b, c]
                for ti, t in enumerate(PIX_T):
                    # Python float threshold: compared in float32 like apply_rule (a NumPy float64 scalar would not be)
                    ps, it = component_sweep(prob > float(t), prob, gt[b, c] if with_labels else no_gt, MIN_AREAS, COMP_T)
                    sw_pred[c, ti, :, :, idx + b] = ps
                    if with_labels:
                        sw_inter[c, ti, :, :, idx + b] = it
        idx += seg.shape[0]
    print(f"sweep over {n:,} images done in {time.time() - t0:.0f}s")
    return sw_pred, sw_inter, true_v, cls_v


class RuleTuner:
    """rule per class = (gate index, pixel threshold index, component threshold index, min area index)"""
    def __init__(self, sw_pred, sw_inter, true_v, cls_v, tw_pred=None, cls_t=None, img_w=None):
        self.sw_pred, self.sw_inter, self.true_v, self.cls_v = sw_pred, sw_inter, true_v, cls_v
        self.tw_pred, self.cls_t = tw_pred, cls_t
        self.uniform = img_w is None
        self.img_w = np.ones(true_v.shape[1]) if img_w is None else np.asarray(img_w, dtype=np.float64)
        self.hold_prev = np.average(true_v > 0, axis=1, weights=self.img_w)

    def wsel(self, mask):
        # weights of the selected strips (1.0 when unweighted, so the unweighted arithmetic is unchanged)
        return 1.0 if self.uniform else self.img_w[mask]

    def wmean(self, values, mask):
        return float(values[mask].mean()) if self.uniform else float(np.average(values[mask], weights=self.img_w[mask]))

    def pair_weights(self, prior):
        return prior / self.hold_prev, (1 - prior) / (1 - self.hold_prev)

    def pair_values(self, c, rule_c, test=False):
        k, ti, ci, ai = rule_c
        if test:
            return self.tw_pred[c, ti, ci, ai] * (self.cls_t[c] >= CLS_T[k]), None
        keep = self.cls_v[c] >= CLS_T[k]
        return self.sw_pred[c, ti, ci, ai] * keep, self.sw_inter[c, ti, ci, ai] * keep

    def class_share(self, c, prior):
        """Additive share of class c in the prior-weighted pooled strict score for every grid point."""
        w_pos, w_neg = self.pair_weights(prior)
        n_fg = sum(w_pos[j] * self.img_w[self.true_v[j] > 0].sum() for j in range(4))
        n_bg = sum(w_neg[j] * self.img_w[self.true_v[j] == 0].sum() for j in range(4))
        fg = self.true_v[c] > 0
        wf, wb = self.wsel(fg), self.wsel(~fg)
        out = np.zeros((len(CLS_T), len(PIX_T), len(COMP_T), len(MIN_AREAS)))
        sp_fg, si_fg, sp_bg = self.sw_pred[c][..., fg], self.sw_inter[c][..., fg], self.sw_pred[c][..., ~fg]
        tv_fg = self.true_v[c][fg]
        for k, ct in enumerate(CLS_T):
            keep_fg, keep_bg = self.cls_v[c][fg] >= ct, self.cls_v[c][~fg] >= ct
            dice_sum = (((2 * si_fg * keep_fg + 1e-6) / (sp_fg * keep_fg + tv_fg + 1e-6)) * wf).sum(-1)
            empty_ok = (((sp_bg * keep_bg) == 0) * wb).sum(-1)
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
        for c, rc in enumerate(rule):
            p, i = self.pair_values(c, rc)
            ps.append(p)
            it.append(i)
            w.append(np.where(self.true_v[c] > 0, w_pos[c], w_neg[c]) * self.img_w)
        ps, it, w = (np.concatenate(x).astype(np.float64) for x in (ps, it, w))
        ts = self.true_v.reshape(-1)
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
                idx = np.unravel_index(np.argmax(obj), obj.shape)
                if obj[idx] > best[0]:
                    best = (obj[idx], (k,) + tuple(int(x) for x in idx))
            rule.append(best[1])
        return rule

    def evaluate_macro(self, rule):
        """Per-class scores of a rule averaged over the four classes (unweighted holdout)."""
        per = []
        for c, rc in enumerate(rule):
            p, i = self.pair_values(c, rc)
            per.append(scores(p, self.true_v[c], i))
        return {key: float(np.mean([p[key] for p in per])) for key in ["strict", "q8", "fg_dice", "empty_acc"]}

    def detection_rates(self, rule):
        tpr, fpr, q = np.zeros(4), np.zeros(4), np.zeros(4)
        for c, rc in enumerate(rule):
            det = self.pair_values(c, rc)[0] > 0
            pos = self.true_v[c] > 0
            tpr[c], fpr[c] = self.wmean(det, pos), self.wmean(det, ~pos)
            q[c] = (self.pair_values(c, rc, test=True)[0] > 0).mean()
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

    def pl_thresholds(self, rule, prior, precision=0.90, npv=0.98):
        """
        Per-class pseudo-label thresholds (v17): the lowest "present" class probability whose detections reach the
        given precision and the highest "absent" probability with the given negative predictive value, both measured
        on the holdout and re-weighted to the estimated test prior -> (lo (4,), hi (4,)).
        """
        lo, hi = np.full(4, min(PL_LO_GRID)), np.full(4, max(PL_HI_GRID))
        for c in range(4):
            pos, cls, pi = self.true_v[c] > 0, self.cls_v[c], float(prior[c])
            det = self.pair_values(c, rule[c])[0] > 0
            for h in sorted(PL_HI_GRID):
                sel = (cls >= h) & det
                tpr, fpr = self.wmean(sel, pos) if pos.any() else 0.0, self.wmean(sel, ~pos)
                if sel[pos].sum() >= 5 and tpr * pi / max(tpr * pi + fpr * (1 - pi), 1e-9) >= precision:
                    hi[c] = h
                    break
            for low in sorted(PL_LO_GRID, reverse=True):
                neg_sel = cls <= low
                tnr, fnr = self.wmean(neg_sel, ~pos), self.wmean(neg_sel, pos) if pos.any() else 0.0
                if tnr * (1 - pi) / max(tnr * (1 - pi) + fnr * pi, 1e-9) >= npv:
                    lo[c] = low
                    break
        return lo, hi


def rule_to_params(rule):
    return {name: {"cls_threshold": float(CLS_T[k]), "pixel_threshold": float(PIX_T[ti]),
                   "component_threshold": float(COMP_T[ci]), "min_area": int(MIN_AREAS[ai])}
            for name, (k, ti, ci, ai) in zip(CLASS_NAMES, rule)}
