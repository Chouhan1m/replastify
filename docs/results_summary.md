# Model Results Summary

**Run date:** 2026-05-22 | **GPU:** Tesla T4 | **Training time:** 14.4 min

> For the full analysis (metric interpretation, training dynamics, per-class deep dive, limitations), see `phase2_results_analysis.md`.

---

## Dataset

| Class | Total | Train | Val | Test |
|---|---|---|---|---|
| HDPE | 504 | 403 | 50 | 51 |
| LDPE | 516 | 412 | 51 | 53 |
| PET | 406 | 324 | 40 | 42 |
| PP | 149 | 119 | 14 | 16 |
| PS | 495 | 396 | 49 | 50 |
| PVC | 225 | 180 | 22 | 23 |
| **Total** | **2,295** | **1,834** | **226** | **235** |

Split: 80/10/10, seed=42. The "Other" class (4 images) was excluded — below minimum threshold.  
Class imbalance handled via `WeightedRandomSampler` during training.

---

## Model Comparison

| Metric | EfficientNet-B0 | ResNet50 |
|---|---|---|
| Test Accuracy | 88.94% | 87.23% |
| **Macro F1** | **0.8641** | 0.8278 |
| Weighted F1 | 0.8909 | 0.8703 |
| Cohen's Kappa | 0.8636 | 0.8422 |
| Top-3 Accuracy | 97.45% | 97.87% |
| Worst-class F1 (PP) | 0.6061 | 0.4286 |
| Model size | ~17 MB | ~96 MB |

**Winner: EfficientNet-B0** — better Macro F1, smaller size, more stable training. Deployed.

> Macro F1 is the primary metric. It weights all 6 classes equally, which matters on this imbalanced dataset — accuracy alone is misleading because it over-rewards good performance on the majority classes (LDPE, HDPE, PS).

---

## Per-Class Performance — EfficientNet-B0

| Class | F1 | Precision | Recall | Assessment |
|---|---|---|---|---|
| PVC | 0.9778 | 1.000 | 0.957 | Excellent — zero false PVC predictions |
| LDPE | 0.9623 | 0.962 | 0.962 | Excellent — distinctive visual signature |
| HDPE | 0.9038 | 0.887 | 0.922 | Good |
| PS | 0.9032 | 0.977 | 0.840 | Good — high precision, moderate recall |
| PET | 0.8315 | 0.787 | 0.878 | Acceptable — low precision (over-predicts PET for transparent items) |
| PP | 0.6061 | 0.769 | 0.500 | Problematic — data starvation (119 training images) |

---

## Key Observations

**Why EfficientNet-B0 performs well overall:**  
Transfer learning from ImageNet gives the model useful texture and surface priors. Plastics share visual properties with many ImageNet categories, so fine-tuning converges quickly even on a ~2,300-image dataset.

**PP is the main weakness:**  
PP (polypropylene) has diverse physical forms — yogurt tubs, bottle caps, straws — with no single visual signature as distinct as LDPE film. With only 119 training images, the model cannot generalize reliably. This is a data problem, not an architecture problem. PP F1 on 16 test images (0.606) also carries high variance.

**Overfitting is present:**  
Stage 2 fine-tuning shows a growing train-val gap (train ~98%, val ~91% at best checkpoint). Early stopping (patience=7) caught it, but more training data is the long-term fix.

**Test set is small:**  
235 images total. The 95% CI on 88.94% accuracy is approximately ±2–3%. Per-class metrics — especially PP on 16 samples — should be interpreted with caution.

---

## Confidence Thresholds in Production

The deployed API (`backend/app/config.py`) uses:

- **Confidence threshold: 0.70** — predictions below this set `is_uncertain: true` and return a message telling the user to verify via the resin code
- **PP extra warning** — always appended for PP predictions regardless of confidence, acknowledging the class's reduced accuracy
- **Top-3 probabilities** are returned with every prediction so the frontend can show the full distribution

These thresholds were chosen based on the Phase 2 analysis: PP F1=0.606 and the observed train-val gap both suggest the model should not present results with high confidence for marginal predictions.
