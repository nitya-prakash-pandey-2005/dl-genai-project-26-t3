"""
Post-processing connected-component filter and Test-Time Augmentation (TTA) inference.
"""
import cv2
import numpy as np


def post_process_mask(prob_mask, threshold=0.50, min_area=60):
    """Applies probability thresholding and removes connected components smaller than min_area."""
    binary = (prob_mask > threshold).astype(np.uint8)
    if np.sum(binary) < min_area:
        return np.zeros_like(binary, dtype=np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == idx] = 1
    return cleaned
