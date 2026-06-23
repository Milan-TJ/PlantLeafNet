"""
PlantLeafNet - Section 2: Training Loop
Implements staged fine-tuning for EfficientNetB0 / MobileNetV2.

Two-stage training strategy:
  Stage 1 — backbone frozen,  head LR=1e-3,  ~5 epochs
  Stage 2 — top 3 blocks unfrozen, differential LRs, ~15 epochs

Supports:
  - AdamW optimizer with weight decay
  - CosineAnnealingLR scheduler
  - Label smoothing loss
  - Early stopping
  - Best-model checkpointing
  - CPU and GPU

Run locally (CPU, tiny subset for logic verification):
    python src/train.py --backbone efficientnet_b0 --epochs_s1 1 --epochs_s2 2 \
                        --batch_size 8 --num_workers 0 --subset 500

Run on Kaggle (full dataset, T4 GPU):
    python src/train.py --backbone efficientnet_b0 --epochs_s1 5 --epochs_s2 15 \
                        --batch_size 64 --num_workers 4
"""

import argparse
import time
from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np
from tqdm import tqdm

from dataset import get_dataloaders, DATA_DIR
from models import build_model, unfreeze_top_layers, get_param_groups, count_trainable

# ---------------------------------------------------------------------------
# Config defaults (overridable via CLI args)
# ---------------------------------------------------------------------------
OUTPUTS_DIR = Path("outputs")
CKPT_DIR    = OUTPUTS_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Loss: CrossEntropy with Label Smoothing
# ---------------------------------------------------------------------------
def get_loss_fn(label_smoothing: float = 0.1) -> nn.Module:
    """
    WHY label smoothing?
        Standard CrossEntropy trains the model to output probability=1.0
        for the correct class and 0.0 for all others. This makes the model
        overconfident — it never expresses uncertainty.

        Label smoothing softens the target distribution:
          Instead of [0, 0, 1, 0, ...], the target becomes [ε/K, ε/K, 1-ε+(ε/K), ε/K, ...]
          where ε=0.1 and K=38.

        Benefits:
          1. Prevents overconfident predictions (better calibration)
          2. Acts as a mild regularizer (reduces overfitting)
          3. Shown to improve accuracy on fine-grained classification tasks

        We use ε=0.1 (10% of probability mass redistributed) — standard value.
    """
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


# ---------------------------------------------------------------------------
# One epoch of training
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    """Returns (avg_loss, accuracy) for the epoch."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()

        # Gradient clipping — prevents exploding gradients during early fine-tuning
        # WHY: when we unfreeze backbone layers in Stage 2, gradients can spike
        # briefly as the backbone adjusts. Clipping to norm=1.0 keeps this stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    split: str = "val",
) -> tuple[float, float]:
    """Returns (avg_loss, accuracy). No gradient computation."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc=f"  [{split}]", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = loss_fn(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """
    Stops training if val_loss doesn't improve for `patience` epochs.
    Also saves the best model checkpoint.

    WHY monitor val_loss and not val_accuracy?
        val_loss is smoother and more sensitive to small improvements.
        val_accuracy can plateau (e.g. 93.1% → 93.2% → 93.1%) while loss
        is still decreasing (93.1% → 93.15% → 93.3% in the next epoch).
        Monitoring loss catches these subtle improvements that accuracy misses.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, path: Path = CKPT_DIR):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int, backbone_name: str) -> bool:
        """
        Returns True if training should stop.
        Saves checkpoint if this is the best epoch so far.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            self._save(model, backbone_name, epoch)
            return False
        else:
            self.counter += 1
            print(f"  EarlyStopping: no improvement for {self.counter}/{self.patience} epochs")
            return self.counter >= self.patience

    def _save(self, model: nn.Module, backbone_name: str, epoch: int):
        path = self.path / f"{backbone_name}_best.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_loss": self.best_loss,
        }, path)
        print(f"  ✓ Checkpoint saved → {path}")


# ---------------------------------------------------------------------------
# Full staged training
# ---------------------------------------------------------------------------
def train(
    backbone_name: str,
    num_classes: int = 38,
    epochs_stage1: int = 5,
    epochs_stage2: int = 15,
    batch_size: int = 32,
    num_workers: int = 4,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.1,
    patience: int = 5,
    unfreeze_blocks: int = 3,
    subset: int = 0,           # if > 0, use only this many training samples (CPU testing)
    data_dir: Path = DATA_DIR,
) -> dict:
    """
    Full two-stage training pipeline.
    Returns history dict with train/val loss and accuracy per epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training: {backbone_name.upper()}")
    print(f"  Device  : {device}")
    print(f"  Classes : {num_classes}")
    print(f"{'='*60}\n")

    # --- Data ---
    train_loader, val_loader, _, class_names = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # Subset for CPU smoke testing (e.g. 500 images, 5 classes)
    if subset > 0:
        indices = list(range(min(subset, len(train_loader.dataset))))
        train_loader = DataLoader(
            Subset(train_loader.dataset, indices),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        print(f"  [Subset mode] Using {len(indices)} training samples for local testing\n")

    # --- Model ---
    model = build_model(backbone_name, num_classes=num_classes).to(device)
    loss_fn = get_loss_fn(label_smoothing)
    early_stop = EarlyStopping(patience=patience, path=CKPT_DIR)

    history = {
        "backbone": backbone_name,
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "stage_boundary": epochs_stage1,
    }

    # ─────────────────────────────────────────────
    # STAGE 1: Backbone frozen, train head only
    # ─────────────────────────────────────────────
    print(f"{'─'*50}")
    print(f"  STAGE 1 — Head training ({epochs_stage1} epochs)")
    print(f"  Backbone: FROZEN  |  Head LR: {lr_head}")
    print(f"  Trainable params: {count_trainable(model):,}")
    print(f"{'─'*50}\n")

    # Stage 1 optimizer: only head parameters, single LR
    optimizer_s1 = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=lr_head,
        weight_decay=weight_decay,
    )
    # CosineAnnealingLR: smoothly decays LR from lr → 0 over T_max epochs
    # WHY cosine decay over step decay?
    #   Step decay drops LR abruptly, which can cause loss spikes.
    #   Cosine decay is smooth — LR decreases slowly at first, faster in the
    #   middle, then slowly again near the end, which allows more exploration
    #   early and fine convergence late.
    scheduler_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_s1, T_max=epochs_stage1, eta_min=lr_head * 0.01
    )

    for epoch in range(1, epochs_stage1 + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer_s1, loss_fn, device, epoch)
        vl_loss, vl_acc = evaluate(model, val_loader, loss_fn, device)
        scheduler_s1.step()

        elapsed = time.time() - t0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        print(
            f"Epoch {epoch:02d}/{epochs_stage1} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
            f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f} | "
            f"LR: {scheduler_s1.get_last_lr()[0]:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        if early_stop.step(vl_loss, model, epoch, backbone_name):
            print("  Early stopping triggered in Stage 1.")
            break

    # ─────────────────────────────────────────────
    # STAGE 2: Unfreeze top blocks, fine-tune
    # ─────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  STAGE 2 — Fine-tuning ({epochs_stage2} epochs)")
    print(f"  Backbone top {unfreeze_blocks} blocks: UNFROZEN")
    print(f"  Backbone LR: {lr_backbone}  |  Head LR: {lr_head * 0.5}")
    print(f"{'─'*50}\n")

    unfreeze_top_layers(model, n_blocks=unfreeze_blocks)

    # Differential LR: backbone gets 10x smaller LR than head
    # Head LR also halved for Stage 2 since the head is already partly trained
    param_groups = get_param_groups(
        model,
        backbone_lr=lr_backbone,
        head_lr=lr_head * 0.5,
    )
    optimizer_s2 = torch.optim.AdamW(
        param_groups,
        weight_decay=weight_decay,
    )
    scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_s2, T_max=epochs_stage2, eta_min=lr_backbone * 0.01
    )

    # Reset early stopping for Stage 2 (fresh patience counter)
    early_stop_s2 = EarlyStopping(patience=patience + 2, path=CKPT_DIR)

    for epoch in range(epochs_stage1 + 1, epochs_stage1 + epochs_stage2 + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer_s2, loss_fn, device, epoch)
        vl_loss, vl_acc = evaluate(model, val_loader, loss_fn, device)
        scheduler_s2.step()

        elapsed = time.time() - t0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        lrs = scheduler_s2.get_last_lr()
        print(
            f"Epoch {epoch:02d}/{epochs_stage1 + epochs_stage2} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
            f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f} | "
            f"BB_LR: {lrs[0]:.2e}  Head_LR: {lrs[1]:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        if early_stop_s2.step(vl_loss, model, epoch, backbone_name):
            print("  Early stopping triggered in Stage 2.")
            break

    # Save history
    hist_path = OUTPUTS_DIR / f"{backbone_name}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved → {hist_path}")
    print(f"Best checkpoint     → outputs/checkpoints/{backbone_name}_best.pth")
    print(f"Best val loss       : {early_stop_s2.best_loss:.4f} (epoch {early_stop_s2.best_epoch})")

    return history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PlantLeafNet Training")
    parser.add_argument("--backbone",    type=str,   default="efficientnet_b0",
                        choices=["efficientnet_b0", "mobilenet_v2"])
    parser.add_argument("--epochs_s1",  type=int,   default=5,
                        help="Stage 1 epochs (head only)")
    parser.add_argument("--epochs_s2",  type=int,   default=15,
                        help="Stage 2 epochs (fine-tuning)")
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--num_workers",type=int,   default=4)
    parser.add_argument("--subset",     type=int,   default=0,
                        help="Use N training samples only (0=full). For CPU testing.")
    parser.add_argument("--data_dir",   type=str,   default="data/raw/PlantVillage/color")
    args = parser.parse_args()

    train(
        backbone_name=args.backbone,
        epochs_stage1=args.epochs_s1,
        epochs_stage2=args.epochs_s2,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        subset=args.subset,
        data_dir=Path(args.data_dir),
    )
