# Replastify — Project Details

## 1. Project Overview

**Replastify** is an image-based plastic identification system powered by Machine Learning. Users upload or capture an image of a plastic item, and the system:

1. **Identifies the plastic type** (6 common resin types: HDPE, LDPE, PET, PP, PS, PVC)
2. **Displays detailed information** about that plastic — properties, common uses, and health/safety concerns
3. **Highlights environmental impact** — recyclability, pollution contribution, and decomposition timeline
4. **Suggests recycling/reuse methods** specific to that plastic type
5. **Recommends eco-friendly alternatives** to replace that plastic

---

## 2. Problem Statement & Motivation

### Why This Matters

- **450 million tonnes** of plastic are produced globally each year (2025 estimate)
- **Less than 10%** of all plastic ever produced has been recycled
- **130 million tonnes** of plastic pollute the environment (land, air, water) annually
- **8–23 million tonnes** of plastic leak into oceans every year — equivalent to a garbage truck every minute
- **75–199 million tonnes** of plastic currently circulate in the ocean; 92% of it is microplastics
- Over **1 million seabirds** and **100,000 marine mammals** die annually from plastic pollution
- By **2050**, plastic could outweigh all fish in the ocean if trends continue

### The Core Problem

Most people **cannot identify the type of plastic** they're holding. Without knowing the resin code, they don't know:
- Whether it's actually recyclable in their area
- If it's safe for food contact or reuse
- What the environmental consequences are
- What sustainable alternatives exist

**Replastify bridges this knowledge gap** by making plastic identification instant and actionable.

---

## 3. Plastic Types — Detailed Reference

### 3.1 — PET / PETE (Polyethylene Terephthalate)

| Property | Details |
|---|---|
| **Resin Code** | #1 |
| **Common Uses** | Water/soda bottles, food jars, polyester clothing fibers |
| **Recyclability** | ✅ Widely recycled (curbside accepted almost everywhere) |
| **Health Concerns** | Best for single use only; can harbor bacteria and leach antimony if reused or heated |
| **Decomposition** | ~450 years |
| **Recycling Method** | Rinse, remove cap, flatten, place in recycling bin. Recycled into fiber, carpet, new bottles |
| **Eco Alternatives** | Glass bottles, stainless steel bottles, aluminum cans |

### 3.2 — HDPE (High-Density Polyethylene)

| Property | Details |
|---|---|
| **Resin Code** | #2 |
| **Common Uses** | Milk jugs, detergent bottles, shampoo bottles, plastic lumber |
| **Recyclability** | ✅ Widely recycled |
| **Health Concerns** | Considered one of the safest plastics; non-toxic, durable |
| **Decomposition** | ~500 years |
| **Recycling Method** | Rinse container, recycle curbside. Recycled into pens, plastic lumber, fencing |
| **Eco Alternatives** | Glass containers, stainless steel, refillable systems |

### 3.3 — PVC (Polyvinyl Chloride)

| Property | Details |
|---|---|
| **Resin Code** | #3 |
| **Common Uses** | Pipes, shower curtains, cling wrap, some food packaging, vinyl flooring |
| **Recyclability** | ❌ Difficult to recycle (rarely accepted curbside) |
| **Health Concerns** | ⚠️ Contains harmful phthalates and can release dioxins when burned. Avoid for food/drink contact |
| **Decomposition** | ~1,000 years |
| **Recycling Method** | Specialized facilities only. Often downcycled into decking, flooring, or speed bumps |
| **Eco Alternatives** | Beeswax wraps (for cling wrap), silicone, glass, metal pipes |

### 3.4 — LDPE (Low-Density Polyethylene)

| Property | Details |
|---|---|
| **Resin Code** | #4 |
| **Common Uses** | Grocery bags, bread bags, food wraps, squeezable bottles |
| **Recyclability** | ⚠️ Limited (not typically curbside; drop-off at grocery stores) |
| **Health Concerns** | Generally considered safe; does not leach harmful chemicals under normal use |
| **Decomposition** | ~500 years |
| **Recycling Method** | Return to store drop-off bins. Recycled into trash can liners, shipping envelopes, furniture |
| **Eco Alternatives** | Cloth/canvas tote bags, silicone food bags, beeswax wraps |

### 3.5 — PP (Polypropylene)

| Property | Details |
|---|---|
| **Resin Code** | #5 |
| **Common Uses** | Yogurt tubs, bottle caps, straws, microwave-safe containers, medicine bottles |
| **Recyclability** | ✅ Increasingly accepted in curbside programs |
| **Health Concerns** | Considered safe; heat-resistant, does not leach chemicals at normal temperatures |
| **Decomposition** | ~20–30 years |
| **Recycling Method** | Check local acceptance. Recycled into brooms, brushes, auto parts, trays |
| **Eco Alternatives** | Glass jars, stainless steel containers, ceramic, bamboo straws |

### 3.6 — PS (Polystyrene / Styrofoam)

| Property | Details |
|---|---|
| **Resin Code** | #6 |
| **Common Uses** | Disposable cups, plates, takeout containers, packing peanuts, CD cases |
| **Recyclability** | ❌ Difficult to recycle (rarely accepted; breaks into microplastics easily) |
| **Health Concerns** | ⚠️ Can leach styrene (a possible carcinogen), especially when heated |
| **Decomposition** | ~500+ years |
| **Recycling Method** | Very limited specialized facilities. Most ends up in landfill |
| **Eco Alternatives** | Paper/fiber-based containers, compostable plates, stainless steel, reusable cups |

### 3.7 — Other (Mixed / Specialty Plastics)

> **Note:** This class (#7) is documented here for reference but was **excluded from the trained model** — only 4 images were available in the dataset, far below the minimum threshold for reliable classification.

| Property | Details |
|---|---|
| **Resin Code** | #7 |
| **Common Uses** | Polycarbonate (water cooler jugs, baby bottles), bioplastics (PLA), multi-layer packaging |
| **Recyclability** | ❌ Rarely recyclable (catch-all category; too varied for standard processing) |
| **Health Concerns** | ⚠️ Some contain BPA (bisphenol-A), an endocrine disruptor. Bio-plastics may be safer but require industrial composting |
| **Decomposition** | Varies widely (100–1,000+ years) |
| **Recycling Method** | Typically not recyclable through conventional means |
| **Eco Alternatives** | Stainless steel, glass, wood, natural fibers (cotton, hemp, jute) |

---

## 4. ML / Deep Learning Approach

### 4.1 Problem Type

**Multi-class image classification** — Given an input image of a plastic item, predict which of the 6 supported plastic types it belongs to.

### 4.2 Model Architectures Considered

| Model | Why Consider It | Trade-off |
|---|---|---|
| **MobileNetV2** | Lightweight, fast inference, ideal for web/mobile deployment | Slightly lower accuracy than heavier models |
| **ResNet50** | Strong feature extraction, well-proven for image classification | Larger model size, slower inference |
| **EfficientNet** | Best accuracy-to-compute ratio, state-of-the-art performance | Can be complex to fine-tune |
| **YOLOv8/v9** | Real-time object detection + classification in one pass | More complex setup; overkill if only classifying single images |
| **VGG19** | Simple architecture, easy to implement for beginners | Very large model, slow training |

> [!TIP]
> **EfficientNet-B0 was selected** for deployment — best accuracy-to-size ratio (~17 MB). ResNet50 was trained as a baseline comparison. See `docs/results_summary.md` for the full comparison.

### 4.3 Datasets

| Dataset | Description | Size |
|---|---|---|
| **WaDaBa Dataset** | Benchmark with RGB images of PET, HDPE, PP, PS | Thousands of images |
| **Recyclable & Household Waste (Kaggle)** | 15,000 images across 30 categories including plastic sub-types | 15K images |
| **Plastic Recycling Codes (Kaggle)** | Focused on 7 RIC codes specifically | Varies |
| **Garbage Classification (Kaggle)** | Plastic, glass (green/brown/white) separation | ~2.5K images |
| **Plastic Waste Images (Kaggle)** | 8,000 annotated images (bottles, bags, cups) | 8K images |
| **Roboflow Universe** | Pre-labeled plastic detection datasets, exportable for YOLO | Various |

> [!IMPORTANT]
> You may need to **combine multiple datasets** or **augment existing ones** to get sufficient coverage across all 6 plastic types. Consider also collecting a small custom dataset for underrepresented categories (e.g., PP had only 119 training images).

### 4.4 Training Pipeline (As Implemented)

```
1. Data Collection & Preparation
   ├── Curated academic dataset (2,295 images, 6 classes)
   ├── Stratified split: 80% train / 10% val / 10% test (seed=42)
   ├── Resize to 256px, center crop to 224×224
   └── Normalize with ImageNet mean/std

2. Data Augmentation & Class Imbalance
   ├── Random horizontal flip, rotation (±15°)
   ├── Color jitter (brightness, contrast, saturation)
   └── WeightedRandomSampler to oversample minority classes (PP, PVC)

3. Model Setup (Transfer Learning — PyTorch)
   ├── Load EfficientNet-B0 (ImageNet pretrained via torchvision)
   ├── Freeze backbone
   ├── Custom classification head:
   │     Dropout(0.4) → Linear(1280→256) → ReLU → Dropout(0.3) → Linear(256→6)
   └── AdamW optimizer, CrossEntropyLoss

4. Two-Stage Training
   ├── Stage 1 — Feature extraction (10 epochs): frozen backbone, LR=1e-3
   ├── Stage 2 — Fine-tuning (up to 20 epochs): partial unfreeze, LR=1e-4
   ├── CosineAnnealingLR scheduler, early stopping (patience=7)
   ├── Mixed precision (AMP) for GPU efficiency
   └── Save best checkpoint by val_accuracy

5. Evaluation
   ├── Test on held-out 235-image test set
   ├── Confusion matrix, classification report (precision, recall, F1 per class)
   ├── Cohen's Kappa, Top-3 accuracy
   └── Grad-CAM visualizations

6. Export
   └── Save as .pth state_dict (~17 MB) for FastAPI deployment
```

### 4.5 Key Challenges

- **Class imbalance**: PET/HDPE images are abundant; PVC/PS/Other are scarce
- **Visual similarity**: Some plastics (especially transparent ones) look nearly identical
- **Environmental variability**: Real-world images have varied lighting, backgrounds, angles, deformation
- **Dataset quality**: Public datasets may contain mislabeled or low-quality images

---

## 5. Tech Stack

### Backend
| Component | Technology | Purpose |
|---|---|---|
| Language | **Python 3.10+** | Core programming language |
| ML Framework | **PyTorch + torchvision** | Model training and inference |
| Web Framework | **FastAPI + uvicorn** | Async API server |
| Image Processing | **Pillow (PIL)** | Resize, normalize, preprocess uploaded images |
| AI Suggestions | **Google Gemini 2.0 Flash** | Context-aware disposal tips (static fallback if unavailable) |
| Model Format | **.pth state_dict** | Serialized trained model |

### Frontend
| Component | Technology | Purpose |
|---|---|---|
| Structure | **HTML5** | Page structure |
| Styling | **CSS3** | Dark-theme glassmorphism UI |
| Interactivity | **JavaScript** | Image upload, webcam, API calls, result rendering |
| UX | Drag-and-drop, live camera, skeleton loader, accordion panels | Polished user experience |

### Optional / Advanced
| Component | Technology | Purpose |
|---|---|---|
| Containerization | **Docker** | Reproducible deployment (Dockerfile provided) |

---

## 6. Application Architecture

```
┌─────────────────────────────────────────────────┐
│                   FRONTEND                       │
│  ┌─────────────┐  ┌────────────┐  ┌───────────┐ │
│  │ Image Upload │  │  Camera    │  │  Result   │ │
│  │ (Drag/Drop) │  │  Capture   │  │  Display  │ │
│  └──────┬──────┘  └─────┬──────┘  └─────▲─────┘ │
│         │               │               │       │
│         └───────┬───────┘               │       │
│                 │ POST /predict          │       │
└─────────────────┼───────────────────────┼───────┘
                  │                       │
                  ▼                       │
┌─────────────────────────────────────────────────┐
│              FASTAPI BACKEND                     │
│                                                  │
│  1. Validate image (type, size, integrity)       │
│  2. Preprocess (resize 256, crop 224, normalize) │
│  3. Run EfficientNet-B0 inference (PyTorch)      │
│  4. Fetch static plastic info from knowledge base│
│  5. Call Gemini API for disposal suggestions     │
│  6. Return JSON:                                 │
│     { prediction, info, suggestions }            │
└─────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│       ML MODEL (PyTorch + EfficientNet-B0)       │
│                                                  │
│  Pretrained on ImageNet, fine-tuned on 1,834     │
│  plastic images (2-stage transfer learning)      │
│  Input:  224×224×3 image                         │
│  Output: 6-class probability vector              │
│  Classes: HDPE, LDPE, PET, PP, PS, PVC           │
└─────────────────────────────────────────────────┘
```

---

## 7. Feature List

### Core Features (MVP)
- [x] Image upload (file picker)
- [x] Plastic type identification (6 classes: HDPE, LDPE, PET, PP, PS, PVC)
- [x] Confidence score display
- [x] Detailed plastic information panel (properties, uses, health concerns)
- [x] Recycling/reuse guidance for detected plastic
- [x] Eco-friendly alternatives display

### Enhanced Features
- [x] Camera capture (mobile/webcam)
- [x] Drag-and-drop image upload
- [ ] Prediction history / recent scans
- [ ] Environmental impact statistics dashboard
- [ ] Share results (social media / PDF export)
- [ ] Multi-language support

### Stretch Goals
- [ ] Real-time video detection (YOLO-based)
- [ ] Gamification (track plastics identified, earn eco-badges)
- [ ] Location-based recycling center finder
- [ ] Community contributions (user-submitted images to improve dataset)

---

## 8. Project Structure

```
replastify/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app + startup
│   │   ├── config.py            # Settings (model path, thresholds, Gemini key)
│   │   ├── routes/predict.py    # POST /predict, GET /health, GET /plastic-types
│   │   ├── services/
│   │   │   ├── classifier.py    # Model loading + inference
│   │   │   ├── gemini.py        # Gemini API integration (async, fallback)
│   │   │   └── plastic_info.py  # Static knowledge base for all 6 types
│   │   └── utils/image_utils.py # Image validation + preprocessing
│   ├── models/
│   │   └── best_efficientnet_b0.pth  # Trained model weights (~17 MB, gitignored)
│   ├── .env                     # API keys (gitignored)
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/app.js
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_split_dataset.py
│   ├── 03_train_model.py        # 2-stage transfer learning pipeline
│   └── 04_evaluate_model.py     # Metrics, confusion matrix, visualizations
├── data/
│   ├── raw/                     # Original labeled images (gitignored)
│   └── processed/               # train / val / test splits (gitignored)
├── docs/
│   ├── results_summary.md           # Concise metrics summary
│   ├── phase2_results_analysis.md   # Detailed model evaluation report
│   ├── kaggle_setup_guide.md        # GPU retraining guide
│   └── raw_output.md                # Training/eval terminal logs
├── Dockerfile
└── README.md
```

---

## 9. Development Workflow

### Phase 1 — Research & Data (Week 1)
- Finalize dataset selection and download
- Explore and clean data
- Set up project structure and virtual environment

### Phase 2 — Model Development (Week 2)
- Implement data preprocessing and augmentation pipeline
- Train baseline model with transfer learning
- Evaluate and iterate on model performance
- Export final model

### Phase 3 — Backend Development (Week 3)
- Set up FastAPI application
- Integrate trained model for inference
- Build plastic knowledge base (dict with all 6 types' info)
- Create API endpoints

### Phase 4 — Frontend Development (Week 3–4)
- Design and build UI (upload, results, info panels)
- Connect frontend to FastAPI backend
- Add responsive design and polish

### Phase 5 — Testing & Deployment (Week 4)
- End-to-end testing with real-world images
- Performance optimization
- Documentation and README
- (Optional) Docker containerization and deployment

---

## 10. Key Dependencies

```
# Backend
fastapi>=0.115.0
uvicorn>=0.30.0
python-multipart>=0.0.12
Pillow>=10.0.0
pydantic-settings>=2.0.0
google-genai>=1.0.0

# ML
torch>=2.2.0
torchvision>=0.17.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
```

---

## 11. References & Resources

- **Datasets**: Kaggle (WaDaBa, Recyclable Waste, Garbage Classification, Plastic Recycling Codes)
- **Models**: PyTorch / torchvision (EfficientNet-B0, ResNet50)
- **Plastic Info**: ASTM Resin Identification Coding System, EPA Recycling Guidelines
- **Research Papers**: CNN-based plastic waste classification (arXiv), YOLO for real-time waste detection
- **Environmental Data**: UNEP Plastic Pollution Statistics, Breaking the Plastic Wave (2025)
