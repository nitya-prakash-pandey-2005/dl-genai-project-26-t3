"""
Similarity-weighted holdout (v18/v19).

The holdout strips resemble the training strips more than the test strips do (194 of 2,279 holdout strips have a
near-copy in the training split, against 8 of 3,000 test strips), so an unweighted holdout over-estimates the
leaderboard. Every holdout and test strip gets its best band-pass texture correlation with any training-split strip
(or one of its flips); holdout strips are then re-weighted so that the distribution of this similarity matches the
test set. In v19 the ensemble chosen on the weighted holdout predicted 0.7213 at the estimated test class mix and
scored 0.72090 on the leaderboard.

- texture_descriptor: difference-of-Gaussians texture, area-resized to 64 x 400, zero mean, unit norm
- best_similarity: best correlation of each query strip (and its 3 flips) with the reference descriptors
- similarity_weights: per-strip holdout weights from a histogram ratio test / holdout over similarity bins
"""
import cv2
import numpy as np
import pandas as pd
import torch

from src.config import IMG_HEIGHT, IMG_WIDTH

SIM_BINS = [0, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5, 1.01]


def texture_descriptor(img):
    x = np.asarray(img, dtype=np.float32)
    b = cv2.GaussianBlur(x, (0, 0), 1.2) - cv2.GaussianBlur(x, (0, 0), 6)
    d = cv2.resize(b, (IMG_WIDTH // 2, IMG_HEIGHT // 2), interpolation=cv2.INTER_AREA).ravel()
    d = d - d.mean()
    return d / (np.linalg.norm(d) + 1e-6)


def reference_descriptors(train_imgs, device):
    ref = np.stack([texture_descriptor(x) for x in train_imgs])
    return torch.from_numpy(ref.astype(np.float16 if device.type == "cuda" else np.float32)).to(device)


def best_similarity(ref, query_imgs, device, batch=256):
    out = []
    for i in range(0, len(query_imgs), batch):
        d = np.stack([texture_descriptor(x) for x in query_imgs[i:i + batch]]).reshape(-1, IMG_HEIGHT // 2, IMG_WIDTH // 2)
        best = None
        for f in (d, d[:, :, ::-1], d[:, ::-1, :], d[:, ::-1, ::-1]):
            q = torch.from_numpy(np.ascontiguousarray(f).reshape(len(f), -1)).to(device, ref.dtype)
            s = (q @ ref.T).float().amax(1)
            best = s if best is None else torch.maximum(best, s)
        out.append(best.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def similarity_weights(hold_sim, test_sim, bins=SIM_BINS):
    """Holdout weights (mean 1) and the bin table: weight = test share / holdout share of the strip's bin."""
    bins = np.asarray(bins, dtype=np.float64)
    hb = np.clip(np.digitize(hold_sim, bins) - 1, 0, len(bins) - 2)
    tb = np.clip(np.digitize(test_sim, bins) - 1, 0, len(bins) - 2)
    h = np.bincount(hb, minlength=len(bins) - 1) / len(hb)
    t = np.bincount(tb, minlength=len(bins) - 1) / len(tb)
    ratio = np.where(h > 0, t / np.maximum(h, 1e-12), 0.0)
    w = ratio[hb]
    scale = w.mean()
    table = pd.DataFrame({"holdout %": 100 * h, "test %": 100 * t, "weight": ratio / scale},
                         index=[f"{a:.2f}-{b:.2f}" for a, b in zip(bins[:-1], bins[1:])]).round(2)
    return w / scale, table.rename_axis("best texture correlation with a training-split strip")


def effective_size(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    train = rng.integers(0, 256, (40, IMG_HEIGHT, IMG_WIDTH)).astype(np.uint8)
    hold = np.concatenate([train[:10], rng.integers(0, 256, (10, IMG_HEIGHT, IMG_WIDTH)).astype(np.uint8)])
    test = rng.integers(0, 256, (20, IMG_HEIGHT, IMG_WIDTH)).astype(np.uint8)
    dev = torch.device("cpu")
    ref = reference_descriptors(train, dev)
    hs, ts = best_similarity(ref, hold, dev), best_similarity(ref, test, dev)
    w, table = similarity_weights(hs, ts)
    print(table[table["holdout %"] + table["test %"] > 0])
    print(f"near-copies: holdout {(hs >= 0.5).sum()} / test {(ts >= 0.5).sum()} | effective holdout size "
          f"{effective_size(w):.1f} of {len(w)}")
