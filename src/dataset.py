"""
PlantLeafNet - Section 1: Dataset & DataLoader Pipeline
Compatible with Albumentations >= 2.0

Handles:
  - Stratified train/val/test split
  - Albumentations augmentation (train) vs resize+normalize (val/test)
  - WeightedRandomSampler for class imbalance
  - Corruption-safe image loading
"""

from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Project root (plantleafnet)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATA_DIR = PROJECT_ROOT / "data" / "plantvillage_dataset" / "color"
# DATA_DIR = Path("/kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color")

IMAGE_SIZE = 224
SEED = 42

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Augmentation (Albumentations v2 API)
# ---------------------------------------------------------------------------
def get_train_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        # Geometric
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4),
        # Color / lighting
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.4),
        A.CLAHE(clip_limit=2.0, p=0.2),
        # Texture / noise
        # v2: std_range replaces var_limit; values are std deviations not variances
        A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        # v2: num_holes_range tuple; hole_height_range / hole_width_range as (min, max) px
        A.CoarseDropout(
            num_holes_range=(4, 8),
            hole_height_range=(8, 16),
            hole_width_range=(8, 16),
            fill=0,
            p=0.2,
        ),
        # v2: quality_range=(low, high) replaces quality_lower / quality_upper
        A.ImageCompression(quality_range=(80, 100), p=0.2),
        # Normalize and convert to tensor
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Validation and test: only resize + normalize. No augmentation."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class PlantVillageDataset(Dataset):
    def __init__(
        self,
        file_paths: List[Path],
        labels: List[int],
        class_names: List[str],
        transform: Optional[A.Compose] = None,
    ):
        self.file_paths = file_paths
        self.labels = labels
        self.class_names = class_names
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int]:
        img_path = self.file_paths[idx]
        label = self.labels[idx]

        try:
            image = np.array(Image.open(img_path).convert("RGB"))
        except Exception as e:
            print(f"Warning: failed to load {img_path}: {e}")
            image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        if self.transform:
            # Albumentations returns a dict; ToTensorV2 makes image a Tensor
            image = self.transform(image=image)["image"]

        # At this point image is guaranteed to be a Tensor (ToTensorV2 applied)
        return image, label  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------
def build_splits(
    data_dir: Path = DATA_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[Dict, List[str]]:
    """Stratified 70 / 15 / 15 split."""
    class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    all_paths: List[Path] = []
    all_labels: List[int] = []
    for class_name in class_names:
        for img_path in (data_dir / class_name).iterdir():
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                all_paths.append(img_path)
                all_labels.append(class_to_idx[class_name])

    paths_arr = np.array(all_paths)
    labels_arr = np.array(all_labels)

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths_arr, labels_arr,
        test_size=(1 - train_ratio),
        stratify=labels_arr,
        random_state=seed,
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=0.5,
        stratify=temp_labels,
        random_state=seed,
    )

    splits = {
        "train": {"paths": train_paths.tolist(), "labels": train_labels.tolist()},
        "val":   {"paths": val_paths.tolist(),   "labels": val_labels.tolist()},
        "test":  {"paths": test_paths.tolist(),  "labels": test_labels.tolist()},
    }

    print(f"Classes : {len(class_names)}")
    print(f"Train   : {len(train_paths):,} images")
    print(f"Val     : {len(val_paths):,} images")
    print(f"Test    : {len(test_paths):,} images")
    return splits, class_names


# ---------------------------------------------------------------------------
# Weighted sampler for class imbalance
# ---------------------------------------------------------------------------
def make_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    label_array = np.array(labels)
    class_counts = np.bincount(label_array, minlength=num_classes).astype(float)
    class_weights = 1.0 / np.where(class_counts > 0, class_counts, 1.0)
    sample_weights = class_weights[label_array]

    return WeightedRandomSampler(
        # .tolist() avoids the Tensor vs Sequence[float] type-stub mismatch
        weights=sample_weights.tolist(),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def get_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = IMAGE_SIZE,
    seed: int = SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    splits, class_names = build_splits(data_dir=data_dir, seed=seed)
    num_classes = len(class_names)

    train_transform = get_train_transforms(image_size)
    val_transform   = get_val_transforms(image_size)

    train_ds = PlantVillageDataset(
        splits["train"]["paths"], splits["train"]["labels"],
        class_names, transform=train_transform,
    )
    val_ds = PlantVillageDataset(
        splits["val"]["paths"], splits["val"]["labels"],
        class_names, transform=val_transform,
    )
    test_ds = PlantVillageDataset(
        splits["test"]["paths"], splits["test"]["labels"],
        class_names, transform=val_transform,
    )

    sampler = make_weighted_sampler(splits["train"]["labels"], num_classes)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader, test_loader, class_names


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running smoke test...")
    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        batch_size=16, num_workers=2
    )
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape  : {images.shape}")    # [16, 3, 224, 224]
    print(f"Label range  : {labels.min()} – {labels.max()}")
    print(f"Pixel range  : {images.min():.3f} – {images.max():.3f}")  # roughly -2 to 2
    print(f"Dtype        : {images.dtype}")      # torch.float32
    print(f"\nFirst 5 classes: {class_names[:5]}")
    print("\nSmoke test passed ✓")
