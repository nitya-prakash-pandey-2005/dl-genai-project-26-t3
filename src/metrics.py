"""
Competition metric (per (image, class) pair) and connected-component post-processing.

Score = 0.70 x Foreground Dice + 0.20 x False Positive Score + 0.10 x Empty Accuracy
- "strict": FP score = empty accuracy (an empty pair counts only if no pixel is predicted); tracks the public LB best
- "q8":     FP score = 1 - mean false-positive pixel fraction (definition from Milestone 1, Q8)

Post-processing per class: components smaller than a minimum area are removed, and (hysteresis, v17) components whose
peak probability does not exceed a component threshold, so a low pixel threshold can grow true masks while weak,
isolated blobs are dropped.
"""
import cv2
import numpy as np

from src.config import N_PIX


def scores(pred_sum, true_sum, inter, smooth=1e-6):
    pred_sum, true_sum, inter = (np.asarray(a, dtype=np.float64) for a in (pred_sum, true_sum, inter))
    fg = true_sum > 0
    fg_dice = float(np.mean((2 * inter[fg] + smooth) / (pred_sum[fg] + true_sum[fg] + smooth))) if fg.any() else 1.0
    empty_acc = float(np.mean(pred_sum[~fg] == 0)) if (~fg).any() else 1.0
    fp_pixel = float(1 - np.mean(pred_sum[~fg] / N_PIX)) if (~fg).any() else 1.0
    return {"strict": 0.7 * fg_dice + 0.3 * empty_acc, "q8": 0.7 * fg_dice + 0.2 * fp_pixel + 0.1 * empty_acc,
            "fg_dice": fg_dice, "empty_acc": empty_acc, "fp_pixel_score": fp_pixel}


def component_sweep(binary, prob, gt_bool, min_areas, comp_ts=(0.0,)):
    """
    Predicted area and intersection with the ground truth after removing components smaller than each minimum area
    and components whose peak probability is not above each component threshold -> (len(comp_ts), len(min_areas)).
    """
    out_p = np.zeros((len(comp_ts), len(min_areas)))
    out_i = np.zeros_like(out_p)
    if not binary.any():
        return out_p, out_i
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    comp_inter = np.bincount(labels[gt_bool], minlength=n)[1:].astype(np.float64)
    big = areas[None, :] >= np.asarray(min_areas)[:, None]
    lab_in, prob_in = labels[binary], prob[binary]
    for h, t in enumerate(comp_ts):
        t = float(t)                           # Python float: compared in prob's dtype, exactly as in filter_components
        keep = big if t <= 0 else big & (np.bincount(lab_in[prob_in > t], minlength=n)[1:] > 0)[None, :]
        out_p[h], out_i[h] = keep @ areas, keep @ comp_inter
    return out_p, out_i


def filter_components(binary, prob, min_area, comp_t=0.0):
    """The decision rule used for submissions; identical to what component_sweep measures."""
    binary, comp_t = np.asarray(binary, dtype=bool), float(comp_t)
    if not binary.any() or (min_area <= 0 and comp_t <= 0):
        return binary.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if comp_t > 0:
        keep[1:] &= np.bincount(labels[binary & (prob > comp_t)], minlength=n)[1:] > 0
    return keep[labels].astype(np.uint8)


def remove_small_components(binary, min_area):
    return filter_components(binary, None, min_area)
