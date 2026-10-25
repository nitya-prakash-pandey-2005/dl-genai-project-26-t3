"""
Data utilities: column-major RLE, table loading, combination-stratified split,
test-like corruption, the PyTorch dataset and the rare-class sampler.
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler

from src.config import CFG, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, NORM_MEAN, NORM_STD, SEED


def rle_decode(mask_rle, shape=(IMG_HEIGHT, IMG_WIDTH)):
    """1-indexed, column-major RLE string -> binary mask (empty / NaN -> all zeros)."""
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if isinstance(mask_rle, str) and mask_rle.strip():
        nums = np.asarray(mask_rle.split(), dtype=np.int64)
        for start, length in zip(nums[0::2] - 1, nums[1::2]):
            flat[start:start + length] = 1
    return flat.reshape(shape, order="F")


def rle_encode(mask):
    """Binary mask -> column-major RLE; an empty mask is a single space, as in sample_submission.csv."""
    pixels = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if pixels.sum() == 0:
        return " "
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def image_path(img_id, folder):
    img_id = str(img_id)
    return os.path.join(folder, img_id if img_id.endswith(".jpg") else f"{img_id}.jpg")


def pivot_masks(df):
    """Long (image_id, defect_type, mask_rle) table -> pivot_df (image x class RLE) and presence_df (image x class 0/1)."""
    pivot_df = df.pivot(index="image_id", columns="defect_type", values="mask_rle")[CLASS_NAMES]
    presence_df = (pivot_df.notna() & pivot_df.astype(str).apply(lambda s: s.str.strip() != "")).astype(int)
    return pivot_df, presence_df


def load_tables(data_dir):
    """Returns train_df, sub_df, pivot_df (image x class RLE) and presence_df (image x class 0/1)."""
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    sub_df = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
    train_df["image_id"] = train_df["image_id"].astype(str)
    sub_df["image_id"] = sub_df["image_id"].astype(str)
    pivot_df, presence_df = pivot_masks(train_df)
    return train_df, sub_df, pivot_df, presence_df


def load_pseudo_labels(pl_csv):
    """
    Pseudo-label CSV written by src/pseudo_label.py -> (pivot_df, presence_df, valid_map) indexed by test image id.
    valid_map is {image_id: (4,) 0/1 array} when the CSV has a per-class "valid" column (v15+), else None.
    """
    pl_df = pd.read_csv(pl_csv)
    pl_df["image_id"] = pl_df["image_id"].astype(str)
    pivot_df, presence_df = pivot_masks(pl_df)
    valid_map = None
    if "valid" in pl_df.columns:
        vp = pl_df.pivot(index="image_id", columns="defect_type", values="valid")[CLASS_NAMES].fillna(0)
        valid_map = {i: vp.loc[i].values.astype(np.float32) for i in vp.index}
        presence_df = presence_df * (vp.loc[presence_df.index].values > 0)
    return pivot_df, presence_df, valid_map


def combination_split(presence_df, val_size=0.20, seed=SEED):
    """80/20 split stratified on each image's multi-label combination string (Milestone 1, Q11)."""
    ids = presence_df.index.to_numpy()
    combo = presence_df.apply(lambda r: "+".join(c for c in CLASS_NAMES if r[c]) or "clean", axis=1)
    train_ids, val_ids = train_test_split(ids, test_size=val_size, random_state=seed, stratify=combo.loc[ids].to_numpy())
    return np.array(sorted(train_ids)), np.array(sorted(val_ids))


def test_like_corruption(img, rng, cfg=CFG):
    """Contrast/brightness jitter + Gaussian noise + JPEG re-encoding, fitted to the test-set noise statistics."""
    x = img.astype(np.float32) * rng.uniform(*cfg["contrast"]) + rng.uniform(-cfg["brightness"], cfg["brightness"])
    x = x + rng.normal(0, rng.uniform(*cfg["noise_sigma"]), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    quality = int(rng.integers(cfg["jpeg_quality"][0], cfg["jpeg_quality"][1] + 1))
    _, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


class DefectDataset(Dataset):
    """
    Grayscale strips (z-score normalised) with optional 4-class masks and image-level labels.
    img_dir: one folder, or {image_id: folder} when training images and pseudo-labelled test images are mixed.
    corrupt: None (clean), "random" (training, p = corrupt_p) or "fixed" (test-like holdout, identical every run);
    images listed in no_corrupt (pseudo-labelled test images, already noisy) are never corrupted.
    valid_map: {image_id: (4,) 0/1 array}; classes with 0 are ignored by the loss (uncertain pseudo-labels, v15+).
    idx_offset keeps the fixed holdout corruption identical when the holdout is processed in index ranges.
    """
    def __init__(self, image_ids, img_dir, pivot_df=None, augment=False, corrupt=None, cfg=CFG, no_corrupt=(),
                 valid_map=None, idx_offset=0):
        self.valid_map = valid_map
        self.idx_offset = idx_offset
        self.image_ids = [str(i) for i in image_ids]
        self.img_dir = img_dir
        self.pivot_df = pivot_df
        self.augment = augment
        self.corrupt = corrupt
        self.cfg = cfg
        self.no_corrupt = set(no_corrupt)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        folder = self.img_dir[img_id] if isinstance(self.img_dir, dict) else self.img_dir
        img = cv2.imread(image_path(img_id, folder), cv2.IMREAD_GRAYSCALE)
        if img_id not in self.no_corrupt:
            if self.corrupt == "random" and torch.rand(1).item() < self.cfg["corrupt_p"]:
                img = test_like_corruption(img, np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item())), self.cfg)
            elif self.corrupt == "fixed":
                img = test_like_corruption(img, np.random.default_rng(SEED * 100_000 + self.idx_offset + idx), self.cfg)
        img = ((img.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD).astype(np.float32)
        if self.pivot_df is None:
            return torch.from_numpy(img[None]), img_id
        masks = np.stack([rle_decode(self.pivot_df.at[img_id, c]) for c in CLASS_NAMES]).astype(np.float32)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img, masks = img[:, ::-1], masks[:, :, ::-1]
            if torch.rand(1).item() < 0.5:
                img, masks = img[::-1, :], masks[:, ::-1, :]
        labels = (masks.reshape(len(CLASS_NAMES), -1).max(1) > 0).astype(np.float32)
        out = (torch.from_numpy(np.ascontiguousarray(img)[None]), torch.from_numpy(np.ascontiguousarray(masks)),
               torch.from_numpy(labels))
        if self.valid_map is not None:
            valid = self.valid_map.get(img_id)
            out = out + (torch.from_numpy(np.ones(len(CLASS_NAMES), np.float32) if valid is None else valid),)
        return out


def rare_class_sampler(presence_df, train_ids, oversample=None):
    """WeightedRandomSampler: weight = 1 + sum of the extra weights of the classes present in the image."""
    oversample = CFG["oversample"] if oversample is None else oversample
    weights = 1.0 + sum(w * presence_df.loc[train_ids, c].values for c, w in oversample.items())
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(train_ids), replacement=True)
