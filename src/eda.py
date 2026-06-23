"""
PlantLeafNet - Section 1: Data Understanding & Preparation
Exploratory Data Analysis on the PlantVillage dataset.

Expected directory structure (after downloading from Kaggle):
    data/raw/PlantVillage/color/<class_name>/<image>.jpg   (38 class folders)

Outputs:
    outputs/class_counts.csv
    outputs/figures/class_distribution.png
    outputs/figures/sample_grid.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config - adjust DATA_DIR if your folder layout differs after extraction
# ---------------------------------------------------------------------------
# Project root (plantleafnet)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATA_DIR = PROJECT_ROOT / "data" / "plantvillage_dataset" / "color"

# Output path
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_FOR_DIMS = 50   # images per class to check dimensions/format/corruption
SAMPLE_FOR_STATS = 10  # images per class to estimate per-channel mean/std

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Class distribution
# ---------------------------------------------------------------------------
def get_class_counts(data_dir: Path) -> pd.DataFrame:
    counts = {}
    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir():
            n = len([f for f in class_dir.iterdir()
                     if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
            counts[class_dir.name] = n
    return pd.DataFrame(list(counts.items()), columns=["class", "count"]).sort_values("count")


df_counts = get_class_counts(DATA_DIR)

print(f"Total classes : {len(df_counts)}")
print(f"Total images  : {df_counts['count'].sum()}")
print(f"Min / Max per class : {df_counts['count'].min()} / {df_counts['count'].max()}")
print(f"Imbalance ratio (max/min) : {df_counts['count'].max() / df_counts['count'].min():.2f}")

plt.figure(figsize=(10, 12))
sns.barplot(data=df_counts, y="class", x="count", color="seagreen")
plt.title("Class Distribution - PlantVillage (color)")
plt.tight_layout()
plt.savefig(FIG_DIR / "class_distribution.png", dpi=150)
plt.close()

df_counts.to_csv(OUTPUT_DIR / "class_counts.csv", index=False)


# ---------------------------------------------------------------------------
# 2. Image dimensions, formats, and corruption check (sampled)
# ---------------------------------------------------------------------------
dims, formats, corrupt = [], [], []

for class_dir in tqdm(sorted(DATA_DIR.iterdir()), desc="Checking images"):
    if not class_dir.is_dir():
        continue
    for f in list(class_dir.iterdir())[:SAMPLE_FOR_DIMS]:
        try:
            with Image.open(f) as img:
                img.verify()
            with Image.open(f) as img:  # reopen after verify()
                dims.append(img.size)
                formats.append(img.format)
        except Exception as e:
            corrupt.append((str(f), str(e)))

dims_arr = np.array(dims)
print(f"\nSampled {len(dims)} images")
print(f"Unique widths (first 10)  : {np.unique(dims_arr[:, 0])[:10]}")
print(f"Unique heights (first 10) : {np.unique(dims_arr[:, 1])[:10]}")
print(f"Formats found : {set(formats)}")
print(f"Corrupt/unreadable images : {len(corrupt)}")
for path, err in corrupt[:10]:
    print(f"  {path}: {err}")


# ---------------------------------------------------------------------------
# 3. Per-channel pixel statistics (for normalization choice)
# ---------------------------------------------------------------------------
means, stds = [], []
for class_dir in tqdm(sorted(DATA_DIR.iterdir()), desc="Computing pixel stats"):
    if not class_dir.is_dir():
        continue
    for f in list(class_dir.iterdir())[:SAMPLE_FOR_STATS]:
        try:
            arr = np.array(Image.open(f).convert("RGB").resize((224, 224))) / 255.0
            means.append(arr.mean(axis=(0, 1)))
            stds.append(arr.std(axis=(0, 1)))
        except Exception:
            continue

mean_rgb = np.mean(means, axis=0)
std_rgb = np.mean(stds, axis=0)
print(f"\nApprox per-channel mean (RGB): {mean_rgb}")
print(f"Approx per-channel std  (RGB): {std_rgb}")
print("Compare to ImageNet defaults: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]")


# ---------------------------------------------------------------------------
# 4. Sample grid - one image per class (visual sanity check)
# ---------------------------------------------------------------------------
classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
n_cols = 6
n_rows = (len(classes) + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3 * n_rows))
for ax, cls in zip(axes.flatten(), classes):
    img_path = next((DATA_DIR / cls).iterdir())
    ax.imshow(Image.open(img_path))
    ax.set_title(cls, fontsize=8)
    ax.axis("off")
for ax in axes.flatten()[len(classes):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig(FIG_DIR / "sample_grid.png", dpi=150)
plt.close()

print("\nDone. See outputs/class_counts.csv and outputs/figures/*.png")
