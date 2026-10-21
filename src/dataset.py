"""
Modular dataset utilities: RLE decoding/encoding, stratified splitting,
and PyTorch SurfaceDefectDataset for 128x800 industrial strip images.
"""
import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMG_HEIGHT, IMG_WIDTH = 128, 800
CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def rle_decode(mask_rle, shape=(IMG_HEIGHT, IMG_WIDTH)):
    """Decodes a column-major RLE string into a 2D binary mask."""
    if pd.isna(mask_rle) or str(mask_rle).strip() == "":
        return np.zeros(shape, dtype=np.uint8)
    s = str(mask_rle).split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        flat[lo:hi] = 1
    return flat.reshape(shape, order="F")


def rle_encode(mask):
    """Encodes a 2D binary mask into a column-major RLE string."""
    if np.sum(mask) == 0:
        return " "
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


class SurfaceDefectDataset(Dataset):
    """PyTorch Dataset for loading grayscale industrial strips and 4-class RLE masks."""
    def __init__(self, image_ids, rle_pivot_df, img_dir, transform=None, is_test=False):
        self.image_ids = list(image_ids)
        self.rle_pivot_df = rle_pivot_df
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = str(self.image_ids[idx])
        filename = img_id if img_id.endswith(".jpg") else f"{img_id}.jpg"
        img_path = os.path.join(self.img_dir, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if self.is_test:
            img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
            return img_tensor, img_id

        masks = np.zeros((IMG_HEIGHT, IMG_WIDTH, len(CLASS_NAMES)), dtype=np.float32)
        for c_idx, cls_name in enumerate(CLASS_NAMES):
            masks[:, :, c_idx] = rle_decode(self.rle_pivot_df.loc[img_id, cls_name])

        if self.transform is not None:
            augmented = self.transform(image=img, mask=masks)
            img, masks = augmented["image"], augmented["mask"]

        img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        mask_tensor = torch.from_numpy(masks.transpose(2, 0, 1).astype(np.float32))
        return img_tensor, mask_tensor
