# 🌿 PlantLeafNet
### Advanced Plant Disease Detection using Transfer Learning & Optimization

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org)
[![Accuracy](https://img.shields.io/badge/Val%20Accuracy-99.79%25-brightgreen.svg)]()

---

## Results

| Model | Val Accuracy | Size | CPU Latency |
|---|---|---|---|
| **EfficientNetB0** | **99.79%** | 21 MB | ~45 ms |
| **MobileNetV2** | **99.35%** | 14 MB | ~30 ms |
| EfficientNetB0-INT8 | ~99.7% | **6 MB** | **~25 ms** |
| MobileNetV2-INT8 | ~99.2% | **4 MB** | **~15 ms** |

Both models exceed the ≥93% accuracy target by a wide margin.

---

## Dataset

**PlantVillage** — 54,306 colour images across 38 classes (14 crops)  
Download: [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

Key challenge: **36x class imbalance** (152 to 5,507 images per class)  
Handled with: stratified 70/15/15 split + `WeightedRandomSampler`

---

## Project Structure

```
plantleafnet/
├── src/
│   ├── eda.py          # Section 1: Exploratory data analysis
│   ├── dataset.py      # Section 1: Data pipeline (Albumentations + DataLoader)
│   ├── models.py       # Section 2: Backbone + custom head definitions
│   ├── train.py        # Section 2: Staged fine-tuning training loop
│   ├── evaluate.py     # Section 3: Metrics, confusion matrix, per-class F1
│   └── optimize.py     # Section 4: Dynamic quantization + benchmarking
├── app/
│   └── app.py          # Section 4: Gradio web demo
├── outputs/
│   ├── checkpoints/    # Saved model weights (.pth)
│   └── figures/        # All plots and charts
├── PlantLeafNet_Notebook.ipynb  # Complete submission notebook
└── requirements.txt
```

---

## Setup

```bash
# 1. Clone repository
git clone https://github.com/<your-username>/plantleafnet.git
cd plantleafnet

# 2. Install PyTorch (match your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Download dataset
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/
unzip data/plantvillage-dataset.zip -d data/raw/
```

---

## Usage

### Train (recommended: Colab/Kaggle with T4 GPU)

```bash
# EfficientNetB0
python src/train.py --backbone efficientnet_b0 --epochs_s1 5 --epochs_s2 15 \
                    --batch_size 64 --num_workers 4

# MobileNetV2
python src/train.py --backbone mobilenet_v2 --epochs_s1 5 --epochs_s2 15 \
                    --batch_size 64 --num_workers 4
```

### Local CPU smoke test (verify pipeline, ~5 min)

```bash
python src/train.py --backbone efficientnet_b0 --epochs_s1 1 --epochs_s2 2 \
                    --batch_size 8 --num_workers 0 --subset 500
```

### Evaluate

```bash
python src/evaluate.py --data_dir data/raw/PlantVillage/color
```

### Optimize (quantization)

```bash
python src/optimize.py --data_dir data/raw/PlantVillage/color
```

### Run web demo

```bash
# Local
python app/app.py

# With public URL (Colab)
python app/app.py --share
```

---

## Methodology

### Transfer Learning — Staged Fine-Tuning

Training uses a two-stage approach to prevent catastrophic forgetting:

**Stage 1 (epochs 1–5):** Backbone fully frozen. Only the custom classification
head trains with LR=1e-3. The head learns to interpret existing backbone features.

**Stage 2 (epochs 6–20):** Top 3 backbone blocks unfrozen. Differential learning
rates applied — backbone LR=1e-4 (10x smaller than head) to fine-tune high-level
features without destroying low-level pretrained representations.

### Custom Classification Head

```
Backbone output [B, 1280]
→ BatchNorm1d → Dropout(0.4) → Linear(512) → SiLU
→ BatchNorm1d → Dropout(0.2) → Linear(38)
```

### Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Loss | CrossEntropy + label smoothing (ε=0.1) | Prevents overconfidence, improves calibration |
| Optimizer | AdamW (wd=1e-4) | Decoupled weight decay, better than Adam for fine-tuning |
| Scheduler | CosineAnnealingLR | Smooth LR decay, avoids step-decay spikes |
| Imbalance | WeightedRandomSampler | 36x imbalance requires upsampling at batch level |
| Augmentation | Albumentations v2 | 10 transforms targeting field-photo variability |
| Quantization | Dynamic (int8) | Zero-cost optimization, works on saved checkpoint |

---

## Web Demo Features

- Upload any leaf image (jpg/png)
- Choose between EfficientNetB0 and MobileNetV2
- Adjustable confidence threshold (below threshold → "uncertain" instead of wrong prediction)
- Top-5 class probabilities
- Disease explanation card: description, severity badge, recommended action

---

## Requirements

```
torch>=2.1.0
torchvision>=0.16.0
albumentations>=2.0.0
torchinfo
scikit-learn
gradio
matplotlib
seaborn
pandas
numpy
tqdm
pillow
opencv-python
```

---

## Acknowledgements

- Dataset: [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
  by abdallahalidev on Kaggle
- Pretrained models: [torchvision.models](https://pytorch.org/vision/stable/models.html)
- Augmentation: [Albumentations](https://albumentations.ai/)

---

*Built as part of a Deep Learning mini-project | PlantLeafNet v1.0*
