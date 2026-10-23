"""
Competition metric (per (image, class) pair) and connected-component post-processing.

Score = 0.70 x Foreground Dice + 0.20 x False Positive Score + 0.10 x Empty Accuracy
- "strict": FP score = empty accuracy (an empty pair counts only if no pixel is predicted); tracks the public LB best
- "q8":     FP score = 1 - mean false-positive pixel fraction (definition from Milestone 1, Q8)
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


def component_sweep(binary, gt_bool, min_areas):
    """Predicted area and intersection after removing components smaller than each value in min_areas."""
    if not binary.any():
        return np.zeros(len(min_areas)), np.zeros(len(min_areas))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    comp_inter = np.bincount(labels[gt_bool], minlength=n)[1:].astype(np.float64)
    keep = areas[None, :] >= np.asarray(min_areas)[:, None]
    return keep @ areas, keep @ comp_inter


def remove_small_components(binary, min_area):
    if min_area <= 0 or not binary.any():
        return binary.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8)
