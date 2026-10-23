"""
Constants and the default configuration of the best single-model pipeline
(Kaggle Version 10: 2x-resolution ResNet-34 U-Net + classification gate, public LB 0.69627).
"""
import glob
import os

IMG_HEIGHT, IMG_WIDTH = 128, 800
N_PIX = IMG_HEIGHT * IMG_WIDTH
CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
NORM_MEAN, NORM_STD = 0.3440, 0.1857      # dataset pixel mean / std after /255 (Milestone 1, Section 2)
SEED = 42

CFG = {
    "encoder": "resnet34",
    "epochs": 30,
    "batch_size": 24,
    "scale": 2,                           # input upscaling factor
    "crop_w": 800,                        # training crop width on the upscaled image (height = 128 * scale)
    "win_x": [0, 400, 800],               # inference windows on the 1600-px-wide upscaled image
    "val_from_epoch": 10,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "warmup_epochs": 1,
    "pos_weights": [2.0, 4.0, 1.2, 1.8],  # pixel BCE positive weights (rarer classes higher)
    "cls_loss_weight": 0.5,
    "num_workers": min(4, os.cpu_count() or 2),
    "corrupt_p": 0.5,                     # share of training images given the test-like corruption
    "oversample": {"defect_a": 1.5, "defect_b": 3.0, "defect_d": 0.5},
    "ema_decay": 0.998,
    "noise_sigma": [1.5, 7.0],
    "jpeg_quality": [65, 92],
    "contrast": [0.92, 1.08],
    "brightness": 6.0,
}


def find_data_dir(explicit=None):
    """Folder containing train.csv: explicit path, $DATA_DIR, the Kaggle input folder, or ./data."""
    candidates = [
        explicit or "",
        os.environ.get("DATA_DIR", ""),
        "/kaggle/input/competitions/industrial-surface-defect-detection/public",
        "/kaggle/input/industrial-surface-defect-detection/public",
        "industrial-surface-defect-detection/public",
        "data",
    ]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "train.csv")):
            return c
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("train.csv not found: pass --data-dir or set DATA_DIR")
