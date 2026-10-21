"""
Competition evaluation metrics and mixed-precision training utilities.
"""
import numpy as np


def compute_competition_metrics(pred_masks, true_masks, smooth=1e-6):
    """
    Computes Official Weighted Competition Score:
    0.70 * Foreground Dice + 0.20 * False Positive Score + 0.10 * Empty Accuracy
    """
    pred_flat = pred_masks.reshape(pred_masks.shape[0] * pred_masks.shape[1], -1).astype(np.float32)
    true_flat = true_masks.reshape(true_masks.shape[0] * true_masks.shape[1], -1).astype(np.float32)

    pred_sum = pred_flat.sum(axis=1)
    true_sum = true_flat.sum(axis=1)

    fg_mask = true_sum > 0
    if np.any(fg_mask):
        inter = (pred_flat[fg_mask] * true_flat[fg_mask]).sum(axis=1)
        fg_dice = float(np.mean((2.0 * inter + smooth) / (pred_sum[fg_mask] + true_sum[fg_mask] + smooth)))
    else:
        fg_dice = 1.0

    bg_mask = true_sum == 0
    if np.any(bg_mask):
        correct_empty = (pred_sum[bg_mask] == 0).astype(np.float32)
        fp_score = float(np.mean(correct_empty))
        empty_acc = float(np.mean(correct_empty))
    else:
        fp_score, empty_acc = 1.0, 1.0

    return {
        "final_score": 0.70 * fg_dice + 0.20 * fp_score + 0.10 * empty_acc,
        "fg_dice": fg_dice,
        "fp_score": fp_score,
        "empty_acc": empty_acc,
    }
