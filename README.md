# SurfaceGuard AI: Industrial Surface Defect Segmentation

## Student Details
- **Name:** Nitya Prakash Pandey
- **Roll Number:** 24f1001238
- **Term:** T3-2026
- **W&B Project:** https://forge.coreweave.com/wandb/24f1001238-dl-genai-project/24f1001238-t32026
- **Kaggle Notebook:** `DL-24f1001238-notebook-t32026`

## Task
Pixel-level segmentation of four industrial surface defect classes (`defect_a`–`defect_d`) on
`128 × 800` grayscale strips. Masks are given as column-major run-length encodings (RLE), and
predictions are submitted as one RLE per `(image, defect class)` pair.

## Repository Structure
```
dl-genai-project-26-t3/
│
├── notebooks/
│   └── milestone-1.ipynb   # Data understanding, defect EDA, metrics, Q1-Q12, starter baseline (executed on Kaggle)
│
├── src/
│   ├── dataset.py      # RLE encode/decode + PyTorch dataset
│   ├── models.py       # ScratchUNet + BCE-Dice loss
│   ├── train.py        # Competition metric
│   └── inference.py    # Post-processing (threshold + min-area filter)
│
├── reports/
│   └── milestone-1.pdf # Milestone 1 report
│
├── models/             # Saved weights (git-ignored, kept out of the repo)
├── data/               # Dataset location (git-ignored; data lives on Kaggle)
├── requirements.txt
└── README.md
```

## Results
| Milestone | Model | Decision rule | Holdout score | Public LB |
|---|---|---|---|---|
| 1 | ResNet-34 U-Net (ImageNet encoder, 1-channel), 10 epochs, native `128 × 800` | per-class threshold + min-area, hflip TTA | 0.6538 | **0.57943** |

Score = 0.70 × Foreground Dice + 0.20 × False Positive Score + 0.10 × Empty Accuracy, computed per `(image, class)` pair.

## Branching Workflow
- `main` holds the latest stable notebook, scripts, reports and README.
- Each milestone is developed on its own branch (`milestone-1`, `milestone-2`, ...), pushed, and then
  merged into `main`. Milestone branches are never deleted.

| Branch | Content |
|---|---|
| `milestone-1` | Data understanding, defect exploration, RLE, co-occurrence, aspect ratio, intensity vs. texture defects, naive Dice vs. competition metric, min-area filtering, stratified split, starter baseline + threshold study |

## Running
The notebooks are written for Kaggle (GPU T4, competition data attached). To run elsewhere, set the
`DATA_DIR` environment variable to the folder containing `train.csv`, `sample_submission.csv`,
`train/` and `test/`.

```bash
pip install -r requirements.txt
```
