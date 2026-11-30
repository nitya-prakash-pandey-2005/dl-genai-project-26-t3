"""
SurfaceGuard AI inference: the v19 ConvNeXt-Tiny U-Net with exactly the competition pipeline's test-time augmentation
and per-class decision rules.

Pipeline for one 128 x 800 grayscale strip:
1. z-score normalisation with the training statistics (mean 0.3440, std 0.1857 after /255)
2. 2x bilinear upscaling to 256 x 1600, three overlapping 256 x 800 windows (x = 0, 400, 800)
3. per window: original + horizontal flip + vertical flip (TTA), sigmoid, flips undone, averaged
4. windows averaged where they overlap, 2x average-pooled back to 128 x 800; presence = max over windows
5. per class: presence gate -> pixel threshold -> drop components below the minimum area or whose peak probability
   is not above the component threshold -> binary mask -> run-length encoding (1-based, column-major)
"""
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
CLASS_COLORS = {"defect_a": (42, 120, 214), "defect_b": (235, 104, 52), "defect_c": (27, 175, 122),
                "defect_d": (237, 161, 0)}
IMG_HEIGHT, IMG_WIDTH = 128, 800
N_PIX = IMG_HEIGHT * IMG_WIDTH
NORM_MEAN, NORM_STD = 0.3440, 0.1857
SCALE, CROP_W, WIN_X = 2, 800, (0, 400, 800)

PLAIN_RULES = {c: {"cls_threshold": 0.5, "pixel_threshold": 0.5, "component_threshold": 0.0, "min_area": 0}
               for c in CLASS_NAMES}


def build_model():
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name="tu-convnext_tiny", encoder_weights=None, in_channels=1, classes=len(CLASS_NAMES),
                    aux_params={"classes": len(CLASS_NAMES), "pooling": "avg", "dropout": 0.3})


def read_strip(path):
    """Image file -> (uint8 grayscale 128 x 800 array, note). Other sizes are resized (with a note)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:                                   # formats OpenCV cannot read (e.g. some WebP/GIF)
        from PIL import Image
        img = np.array(Image.open(path).convert("L"))
    return to_strip(img)


def to_strip(img):
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    note = ""
    if img.shape != (IMG_HEIGHT, IMG_WIDTH):
        note = (f"The image was {img.shape[1]} x {img.shape[0]} px and was resized to {IMG_WIDTH} x {IMG_HEIGHT}; "
                f"the model was trained on {IMG_WIDTH} x {IMG_HEIGHT} steel strips, so results on other images are "
                f"not reliable.")
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    return img, note


def filter_components(binary, prob, min_area, comp_t):
    """Keep 8-connected components with area >= min_area and (if comp_t > 0) a pixel with probability > comp_t."""
    binary, comp_t = np.asarray(binary, dtype=bool), float(comp_t)
    if not binary.any() or (min_area <= 0 and comp_t <= 0):
        return binary.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if comp_t > 0:
        keep[1:] &= np.bincount(labels[binary & (prob > comp_t)], minlength=n)[1:] > 0
    return keep[labels].astype(np.uint8)


def apply_rules(seg, cls, rules):
    """seg (4, H, W) probabilities, cls (4,) presence probabilities -> list of 4 binary uint8 masks."""
    out = []
    for c, name in enumerate(CLASS_NAMES):
        p = rules[name]
        if cls[c] < p["cls_threshold"]:
            out.append(np.zeros(seg.shape[-2:], dtype=np.uint8))
        else:
            out.append(filter_components(seg[c] > float(p["pixel_threshold"]), seg[c], p["min_area"],
                                         p.get("component_threshold", 0.0)))
    return out


def rle_encode(mask):
    """Binary mask -> '1-based start length ...' over the column-major flattening; empty mask -> ' '."""
    p = np.concatenate([[0], np.asarray(mask, dtype=np.uint8).flatten(order="F"), [0]])
    runs = np.where(p[1:] != p[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if len(runs) else " "


def rle_decode(rle, shape=(IMG_HEIGHT, IMG_WIDTH)):
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(s[0::2] - 1, s[1::2]):
            flat[start:start + length] = 1
    return flat.reshape(shape, order="F")


class SurfaceGuard:
    def __init__(self, weights_path, rules_path, threads=None):
        if threads:
            torch.set_num_threads(threads)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
        self.net = build_model()
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        with open(rules_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        self.competition_rules = meta["params"]
        self.meta = meta

    @torch.inference_mode()
    def predict_probs(self, gray, tta=True):
        """uint8 (128, 800) -> seg (4, 128, 800) float32 in 1/255 steps (as stored by the pipeline), cls (4,)."""
        x = torch.from_numpy(gray.astype(np.float32) / 255.0)
        x = ((x - NORM_MEAN) / NORM_STD)[None, None]
        x = F.interpolate(x, scale_factor=SCALE, mode="bilinear", align_corners=False)
        seg_sum = torch.zeros((1, len(CLASS_NAMES)) + tuple(x.shape[-2:]))
        count = torch.zeros(x.shape[-1])
        cls_max = torch.zeros((1, len(CLASS_NAMES)))
        flips = (None, -1, -2) if tta else (None,)
        for x0 in WIN_X:
            win = x[..., x0:x0 + CROP_W]
            batch = torch.cat([win if f is None else win.flip(f) for f in flips])
            s_logit, c_logit = self.net(batch)
            p = torch.sigmoid(s_logit.float())
            seg_w = sum(p[k:k + 1] if f is None else p[k:k + 1].flip(f) for k, f in enumerate(flips)) / len(flips)
            cls_w = torch.sigmoid(c_logit.float()).mean(0, keepdim=True)
            seg_sum[..., x0:x0 + CROP_W] += seg_w
            count[x0:x0 + CROP_W] += 1
            cls_max = torch.maximum(cls_max, cls_w)
        seg = F.avg_pool2d(seg_sum / count, SCALE)[0].numpy()
        seg = np.clip(np.rint(seg * 255.0), 0, 255).astype(np.uint8).astype(np.float32) / 255.0
        return seg, cls_max[0].numpy().astype(np.float32)

    def analyse(self, gray, tta=True, rules="competition"):
        t0 = time.time()
        seg, cls = self.predict_probs(gray, tta=tta)
        r = self.competition_rules if rules == "competition" else PLAIN_RULES
        masks = apply_rules(seg, cls, r)
        rows = []
        for c, name in enumerate(CLASS_NAMES):
            m = masks[c].astype(bool)
            n_regions = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1 if m.any() else 0
            rows.append({"defect": name, "present": bool(m.any()), "presence_prob": float(cls[c]),
                         "max_pixel_prob": float(seg[c].max()), "regions": int(n_regions), "area_px": int(m.sum()),
                         "area_pct": 100.0 * float(m.sum()) / N_PIX, "rle": rle_encode(masks[c])})
        return {"seg": seg, "cls": cls, "masks": masks, "rows": rows, "seconds": time.time() - t0}


def overlay(gray, masks, alpha=0.45):
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for c, name in enumerate(CLASS_NAMES):
        m = masks[c].astype(bool)
        if not m.any():
            continue
        col = np.array(CLASS_COLORS[name], dtype=np.float32)
        rgb[m] = (1 - alpha) * rgb[m] + alpha * col
        contours, _ = cv2.findContours(masks[c].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tmp = np.clip(rgb, 0, 255).astype(np.uint8)
        cv2.drawContours(tmp, contours, -1, tuple(int(v) for v in CLASS_COLORS[name]), 1)
        rgb = tmp.astype(np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def heatmap(prob, name):
    """Probability map of one class as an RGB image (dark = 0, class colour = 1)."""
    col = np.array(CLASS_COLORS[name], dtype=np.float32)
    base = np.array([24, 24, 28], dtype=np.float32)
    img = base + prob[..., None] * (col - base)
    return np.clip(img, 0, 255).astype(np.uint8)


def default_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "models", "convnext_unet.pth"), os.path.join(here, "models", "v19_best_params.json")
