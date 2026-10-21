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
│   ├── milestone-1.ipynb                     # Data understanding, defect EDA, metrics, starter baseline
│   └── dl-24f1001238-notebook-t32026.ipynb   # Latest working Kaggle notebook
│
├── src/
│   ├── dataset.py      # RLE encode/decode + PyTorch dataset
│   ├── models.py       # ScratchUNet + BCE-Dice loss
│   ├── train.py        # Competition metric
│   └── inference.py    # Post-processing (threshold + min-area filter)
│
├── reports/            # Milestone reports (PDF)
├── models/             # Saved weights (git-ignored, kept out of the repo)
├── data/               # Dataset location (git-ignored; data lives on Kaggle)
├── requirements.txt
└── README.md
```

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
