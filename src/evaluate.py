"""
PlantLeafNet - Section 3: Model Evaluation & Analysis

Generates:
  outputs/figures/learning_curves_efficientnet_b0.png
  outputs/figures/learning_curves_mobilenet_v2.png
  outputs/figures/learning_curves_comparison.png
  outputs/figures/confusion_matrix_<backbone>.png
  outputs/figures/per_class_f1_<backbone>.png
  outputs/figures/backbone_comparison.png
  outputs/evaluation_report.json

Run AFTER training. Requires:
  outputs/checkpoints/efficientnet_b0_best.pth
  outputs/checkpoints/mobilenet_v2_best.pth
  outputs/*_history.json
  data/raw/PlantVillage/color/  (for test set evaluation)
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)
from tqdm import tqdm

from dataset import get_dataloaders, DATA_DIR
from models import build_model

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("outputs")
FIG_DIR    = OUTPUT_DIR / "figures"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES  = ["efficientnet_b0", "mobilenet_v2"]
COLORS     = {"efficientnet_b0": "#4C72B0", "mobilenet_v2": "#DD8452"}
STAGE_COLOR = "#888888"

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


# ---------------------------------------------------------------------------
# 1. Learning Curves (per backbone + combined comparison)
# ---------------------------------------------------------------------------
def plot_learning_curves(history: dict, save_dir: Path = FIG_DIR):
    name     = history["backbone"]
    boundary = history["stage_boundary"]
    epochs   = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Learning Curves — {name.replace('_', ' ').title()}", fontsize=14)

    # --- Loss ---
    ax1.plot(epochs, history["train_loss"], label="Train loss", color=COLORS[name], linewidth=2)
    ax1.plot(epochs, history["val_loss"],   label="Val loss",   color=COLORS[name],
             linewidth=2, linestyle="--")
    ax1.axvline(boundary + 0.5, color=STAGE_COLOR, linestyle=":", linewidth=1.5,
                label="Stage 1→2 boundary")
    ax1.fill_betweenx([min(history["val_loss"]) * 0.95, max(history["train_loss"]) * 1.02],
                      0.5, boundary + 0.5, alpha=0.06, color=STAGE_COLOR)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss (label-smoothed CE)")
    ax1.set_title("Loss"); ax1.legend()

    # --- Accuracy ---
    train_acc_pct = [v * 100 for v in history["train_acc"]]
    val_acc_pct   = [v * 100 for v in history["val_acc"]]
    ax2.plot(epochs, train_acc_pct, label="Train acc", color=COLORS[name], linewidth=2)
    ax2.plot(epochs, val_acc_pct,   label="Val acc",   color=COLORS[name],
             linewidth=2, linestyle="--")
    ax2.axvline(boundary + 0.5, color=STAGE_COLOR, linestyle=":", linewidth=1.5,
                label="Stage 1→2 boundary")
    ax2.fill_betweenx([min(train_acc_pct) * 0.98, 101],
                      0.5, boundary + 0.5, alpha=0.06, color=STAGE_COLOR)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy"); ax2.legend()
    ax2.set_ylim([min(train_acc_pct) * 0.97, 101])

    plt.tight_layout()
    out = save_dir / f"learning_curves_{name}.png"
    plt.savefig(out); plt.close()
    print(f"Saved {out}")


def plot_comparison_curves(histories: list, save_dir: Path = FIG_DIR):
    """Overlay val accuracy of both backbones on one plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("EfficientNetB0 vs MobileNetV2 — Validation Metrics", fontsize=14)

    for h in histories:
        name   = h["backbone"]
        epochs = list(range(1, len(h["val_loss"]) + 1))
        label  = name.replace("_", " ").replace("efficientnet b0", "EfficientNetB0")\
                     .replace("mobilenet v2", "MobileNetV2")
        ax1.plot(epochs, h["val_loss"], label=label, color=COLORS[name], linewidth=2)
        ax2.plot(epochs, [v * 100 for v in h["val_acc"]],
                 label=label, color=COLORS[name], linewidth=2)

    for ax, ylabel, title in [
        (ax1, "Val loss", "Validation Loss"),
        (ax2, "Val accuracy (%)", "Validation Accuracy"),
    ]:
        ax.axvline(histories[0]["stage_boundary"] + 0.5,
                   color=STAGE_COLOR, linestyle=":", linewidth=1.5, label="Stage 1→2")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend()

    plt.tight_layout()
    out = save_dir / "learning_curves_comparison.png"
    plt.savefig(out); plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 2. Test Set Evaluation — metrics + confusion matrix
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_on_test(
    backbone_name: str,
    class_names: list,
    test_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Load best checkpoint, run on test set, return all predictions + labels."""
    ckpt_path = CKPT_DIR / f"{backbone_name}_best.pth"
    print(f"\nLoading checkpoint: {ckpt_path}")

    model = build_model(backbone_name, num_classes=len(class_names), pretrained=False)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    for images, labels in tqdm(test_loader, desc=f"  Testing {backbone_name}"):
        images = images.to(device)
        logits = model(images)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    return {
        "preds":  np.array(all_preds),
        "labels": np.array(all_labels),
        "probs":  np.array(all_probs),
    }


def compute_metrics(results: dict, class_names: list) -> dict:
    preds, labels = results["preds"], results["labels"]
    return {
        "accuracy":       accuracy_score(labels, preds),
        "macro_f1":       f1_score(labels, preds, average="macro",  zero_division=0),
        "micro_f1":       f1_score(labels, preds, average="micro",  zero_division=0),
        "macro_precision":precision_score(labels, preds, average="macro",  zero_division=0),
        "macro_recall":   recall_score(labels, preds, average="macro",  zero_division=0),
        "per_class":      classification_report(
                              labels, preds, target_names=class_names,
                              output_dict=True, zero_division=0
                          ),
    }


# ---------------------------------------------------------------------------
# 3. Confusion Matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(results: dict, class_names: list,
                          backbone_name: str, save_dir: Path = FIG_DIR):
    cm = confusion_matrix(results["labels"], results["preds"])
    # Normalize per true class (row)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Short class labels for readability
    short = [c.replace("___", "\n").replace("_(", "\n(")
               .replace("Corn_(maize)", "Corn").replace("Cherry_(including_sour)", "Cherry")
             for c in class_names]

    fig, ax = plt.subplots(figsize=(20, 17))
    sns.heatmap(
        cm_norm, annot=False, fmt=".0%",
        cmap="Blues", ax=ax,
        xticklabels=short, yticklabels=short,
        linewidths=0.3, linecolor="#e0e0e0",
        vmin=0, vmax=1,
    )
    # Annotate only cells with notable errors (off-diagonal > 2%)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_norm[i, j] > 0.02:
                ax.text(j + 0.5, i + 0.5, f"{cm_norm[i,j]:.0%}",
                        ha="center", va="center", fontsize=7,
                        color="red", fontweight="bold")

    ax.set_xlabel("Predicted class", fontsize=12)
    ax.set_ylabel("True class", fontsize=12)
    ax.set_title(f"Confusion Matrix (normalised) — "
                 f"{backbone_name.replace('_',' ').title()}", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()

    out = save_dir / f"confusion_matrix_{backbone_name}.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 4. Per-Class F1 Bar Chart
# ---------------------------------------------------------------------------
def plot_per_class_f1(metrics: dict, backbone_name: str, save_dir: Path = FIG_DIR):
    per_class = metrics["per_class"]
    classes   = [k for k in per_class if k not in
                 ("accuracy", "macro avg", "weighted avg", "micro avg")]
    f1_scores = [per_class[c]["f1-score"] for c in classes]

    # Sort by F1 ascending so worst classes are visible at top
    sorted_pairs = sorted(zip(f1_scores, classes))
    f1_sorted    = [p[0] for p in sorted_pairs]
    cls_sorted   = [p[1].replace("___", " — ") for p in sorted_pairs]

    colors = ["#d62728" if f < 0.90 else "#ff7f0e" if f < 0.95 else "#2ca02c"
              for f in f1_sorted]

    fig, ax = plt.subplots(figsize=(10, 14))
    bars = ax.barh(cls_sorted, f1_sorted, color=colors, edgecolor="white", height=0.7)

    ax.axvline(0.90, color="#d62728", linestyle="--", linewidth=1, alpha=0.7, label="90%")
    ax.axvline(0.95, color="#ff7f0e", linestyle="--", linewidth=1, alpha=0.7, label="95%")
    ax.axvline(1.00, color="#2ca02c", linestyle="--", linewidth=1, alpha=0.5, label="100%")

    for bar, val in zip(bars, f1_sorted):
        ax.text(min(val + 0.005, 0.995), bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

    legend_patches = [
        mpatches.Patch(color="#d62728", label="F1 < 0.90"),
        mpatches.Patch(color="#ff7f0e", label="0.90 ≤ F1 < 0.95"),
        mpatches.Patch(color="#2ca02c", label="F1 ≥ 0.95"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9)
    ax.set_xlim([min(f1_sorted) * 0.97, 1.02])
    ax.set_xlabel("F1 Score", fontsize=11)
    ax.set_title(f"Per-Class F1 Score — "
                 f"{backbone_name.replace('_',' ').title()}", fontsize=13)
    plt.tight_layout()

    out = save_dir / f"per_class_f1_{backbone_name}.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 5. Side-by-Side Backbone Comparison Bar Chart
# ---------------------------------------------------------------------------
def plot_backbone_comparison(all_metrics: dict, save_dir: Path = FIG_DIR):
    metrics_to_show = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    labels          = ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"]
    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (name, metrics) in enumerate(all_metrics.items()):
        vals = [metrics[m] * 100 for m in metrics_to_show]
        bars = ax.bar(x + i * width, vals, width,
                      label=name.replace("_", " ").title(),
                      color=list(COLORS.values())[i], alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim([min(v * 100 for m in all_metrics.values()
                     for v in [m["macro_recall"]]) * 0.98, 101.5])
    ax.set_title("EfficientNetB0 vs MobileNetV2 — Test Set Performance", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()

    out = save_dir / "backbone_comparison.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# 6. Error Analysis — Top confused class pairs
# ---------------------------------------------------------------------------
def print_error_analysis(results: dict, class_names: list, backbone_name: str, top_n: int = 10):
    cm     = confusion_matrix(results["labels"], results["preds"])
    errors = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                errors.append((cm[i, j], class_names[i], class_names[j]))
    errors.sort(reverse=True)

    print(f"\n{'='*60}")
    print(f"  Error Analysis — {backbone_name} (top {top_n} confusions)")
    print(f"{'='*60}")
    print(f"{'True class':<40} {'Predicted as':<40} {'Count':>5}")
    print("-" * 85)
    for count, true_cls, pred_cls in errors[:top_n]:
        print(f"{true_cls:<40} {pred_cls:<40} {count:>5}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(data_dir: Path = DATA_DIR, batch_size: int = 64, num_workers: int = 2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data (we only need test_loader here)
    _, _, test_loader, class_names = get_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )

    # --- Plot learning curves from history JSON ---
    histories, all_metrics = [], {}
    for name in BACKBONES:
        hist_path = OUTPUT_DIR / f"{name}_history.json"
        if not hist_path.exists():
            print(f"WARNING: {hist_path} not found — skipping learning curves for {name}")
            continue
        with open(hist_path) as f:
            history = json.load(f)
        histories.append(history)
        plot_learning_curves(history)

        # Print key stats
        best_val_acc = max(history["val_acc"]) * 100
        best_epoch   = history["val_acc"].index(max(history["val_acc"])) + 1
        print(f"\n{name}: best val acc = {best_val_acc:.2f}% at epoch {best_epoch}")

    if len(histories) == 2:
        plot_comparison_curves(histories)

    # --- Test set evaluation ---
    for name in BACKBONES:
        ckpt_path = CKPT_DIR / f"{name}_best.pth"
        if not ckpt_path.exists():
            print(f"WARNING: {ckpt_path} not found — skipping test eval for {name}")
            continue

        results = evaluate_on_test(name, class_names, test_loader, device)
        metrics = compute_metrics(results, class_names)
        all_metrics[name] = metrics

        print(f"\n{'='*50}")
        print(f"  {name} — Test Set Results")
        print(f"{'='*50}")
        print(f"  Accuracy        : {metrics['accuracy']*100:.2f}%")
        print(f"  Macro F1        : {metrics['macro_f1']*100:.2f}%")
        print(f"  Micro F1        : {metrics['micro_f1']*100:.2f}%")
        print(f"  Macro Precision : {metrics['macro_precision']*100:.2f}%")
        print(f"  Macro Recall    : {metrics['macro_recall']*100:.2f}%")

        plot_confusion_matrix(results, class_names, name)
        plot_per_class_f1(metrics, name)
        print_error_analysis(results, class_names, name)

    if len(all_metrics) == 2:
        plot_backbone_comparison(all_metrics)

    # Save evaluation report
    report = {k: {m: v for m, v in met.items() if m != "per_class"}
              for k, met in all_metrics.items()}
    report_path = OUTPUT_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation report saved → {report_path}")
    print("\nSection 3 complete ✓")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    type=str, default=str(DATA_DIR))
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()
    main(Path(args.data_dir), args.batch_size, args.num_workers)
