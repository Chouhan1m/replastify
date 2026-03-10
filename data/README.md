# Replastify — Dataset

## Overview

This directory contains the plastic classification dataset used to train and evaluate the Replastify model.

- `raw/` — original images organized by class folder
- `processed/` — train/val/test splits ready for model training

Both directories are gitignored (`/data/**` in `.gitignore`) due to size.

---

## Source

Curated academic/research plastic classification dataset. Images were collected under controlled conditions (studio lighting, isolated backgrounds, clean items). This is a standard limitation to keep in mind when evaluating real-world performance — see `docs/phase2_results_analysis.md` §3.2.

---

## Classes

The raw dataset originally had **7 class folders**. The `Other` class was excluded during splitting because it had only **4 images**, which is below the minimum threshold (`MIN_IMAGES_PER_CLASS = 10` in `02_split_dataset.py`). The trained model therefore classifies into **6 classes only**.

---

## Image Counts

### Raw (per class folder)

| Class | Images | Notes |
|---|---|---|
| LDPE | 516 | Largest class |
| HDPE | 504 | |
| PS | 495 | |
| PET | 406 | |
| PVC | 225 | |
| PP | 149 | Smallest class — contributes to lower PP accuracy |
| Other | 4 | Excluded from training |
| **Total used** | **2,295** | |

### Processed Splits (train / val / test)

| Class | Train | Val | Test |
|---|---|---|---|
| HDPE | 403 | 50 | 51 |
| LDPE | 412 | 51 | 53 |
| PET | 324 | 40 | 42 |
| PP | 119 | 14 | 16 |
| PS | 396 | 49 | 50 |
| PVC | 180 | 22 | 23 |
| **Total** | **1,834** | **226** | **235** |

Split ratio: 80 / 10 / 10 — random seed 42, shuffled before splitting.

---

## Class Imbalance

PP has 3.5× fewer images than LDPE. This imbalance is handled during training via `WeightedRandomSampler`, which oversamples minority classes so each class appears equally in each training batch. Despite this, PP remains the weakest class (F1 = 0.606) due to the fundamental scarcity of training examples.

---

## Preprocessing

Applied at **training time** (in `03_train_model.py`):

| Step | Train | Val / Test |
|---|---|---|
| Resize | RandomResizedCrop(224, scale=0.8–1.0) | Resize(256) |
| Crop | — | CenterCrop(224) |
| Flip | RandomHorizontalFlip(p=0.5) | — |
| Rotation | RandomRotation(±15°) | — |
| ColorJitter | brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1 | — |
| Normalize | ImageNet mean/std | ImageNet mean/std |

ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

---

## Image Dimensions (raw)

- Width/height range: ~524–640 px
- Mean: ~587×586 px
- All images are RGB

See `notebooks/outputs/dimension_distribution.png` for the scatter plot, and `notebooks/outputs/class_distribution.png` for the class balance chart.

---

## Recreating the Split

```bash
cd replastify
source .venv/bin/activate
python notebooks/02_split_dataset.py
```

This will re-create `data/processed/train`, `data/processed/val`, and `data/processed/test` from `data/raw/`.
