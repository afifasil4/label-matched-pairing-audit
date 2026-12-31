"""
Plots of one training run. Reads test_results.json in the results folder and writes PNG files to its folder figures/:
learning curves and a summary of the metrics; with per-image predictions also the ROC curve, the calibration diagram and
the uncertainty distributions.

Usage:
    # train_unimodal.py, train_baselines.py and train_fusion.py call generate_all_plots() after the test.
    # Standalone, without per-image predictions:
    python -m src.analysis.visualize_training --results_dir checkpoints/unimodal/busi
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve


def plot_learning_curves(history, save_path):
    """Plot training/validation loss and validation AUROC over epochs."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_auroc = [h["val_auroc"] for h in history]
    val_ece = [h["val_ece"] for h in history]
    lr = [h["lr"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Training Progress", fontsize=14, fontweight="bold")

    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, "b-", label="Train Loss", linewidth=1.5)
    ax.plot(epochs, val_loss, "r-", label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # AUROC
    ax = axes[0, 1]
    ax.plot(epochs, val_auroc, "g-", linewidth=2)
    best_epoch = epochs[np.argmax(val_auroc)]
    best_val = max(val_auroc)
    ax.axhline(y=best_val, color="g", linestyle="--", alpha=0.5)
    ax.axvline(x=best_epoch, color="g", linestyle="--", alpha=0.5)
    ax.annotate(f"Best: {best_val:.4f} (ep {best_epoch})",
                xy=(best_epoch, best_val), fontsize=9,
                xytext=(best_epoch + 1, best_val - 0.02),
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUROC")
    ax.set_title("Validation AUROC")
    ax.grid(True, alpha=0.3)

    # ECE
    ax = axes[1, 0]
    ax.plot(epochs, val_ece, "m-", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ECE")
    ax.set_title("Validation ECE (lower = better)")
    ax.grid(True, alpha=0.3)

    # Learning rate
    ax = axes[1, 1]
    ax.plot(epochs, lr, "k-", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_roc_curve(y_true, y_score, auroc_val, ci_lo, ci_hi, save_path):
    """Plot ROC curve with AUC and confidence interval."""
    fpr, tpr, _ = roc_curve(y_true, y_score)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2,
            label=f"AUROC = {auroc_val:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.1, color="blue")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("ROC Curve (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_calibration_diagram(y_true, y_score, n_bins=10, save_path=None):
    """Reliability diagram: predicted confidence vs actual accuracy."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    confidence = np.maximum(y_score, 1 - y_score)
    predicted = (y_score >= 0.5).astype(int)
    correct = (predicted == y_true).astype(float)

    bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(n_bins):
        mask = (confidence > bin_edges[i]) & (confidence <= bin_edges[i + 1])
        if mask.sum() > 0:
            bin_accs.append(correct[mask].mean())
            bin_confs.append(confidence[mask].mean())
            bin_counts.append(mask.sum())
        else:
            bin_accs.append(0)
            bin_confs.append((bin_edges[i] + bin_edges[i + 1]) / 2)
            bin_counts.append(0)

    bin_accs = np.array(bin_accs)
    bin_confs = np.array(bin_confs)
    bin_counts = np.array(bin_counts)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8),
                                    gridspec_kw={"height_ratios": [3, 1]})

    # Reliability diagram
    bar_width = 0.8 / n_bins
    ax1.bar(bin_confs, bin_accs, width=bar_width, alpha=0.7, color="steelblue",
            edgecolor="navy", label="Model")
    ax1.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.5, label="Perfect calibration")
    ax1.set_xlabel("Mean Predicted Confidence", fontsize=11)
    ax1.set_ylabel("Fraction of Positives (Accuracy)", fontsize=11)
    ax1.set_title("Calibration Diagram (Test Set)", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.set_xlim([0.48, 1.02])
    ax1.set_ylim([0.0, 1.05])
    ax1.grid(True, alpha=0.3)

    # Histogram of confidence
    ax2.bar(bin_confs, bin_counts, width=bar_width, alpha=0.7, color="gray",
            edgecolor="black")
    ax2.set_xlabel("Mean Predicted Confidence", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_xlim([0.48, 1.02])
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def plot_uncertainty_distribution(vacuity, y_true, y_pred_correct, save_path):
    """Plot vacuity distribution: correct vs incorrect, benign vs malignant."""
    vacuity = np.asarray(vacuity)
    y_true = np.asarray(y_true)
    y_pred_correct = np.asarray(y_pred_correct)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Correct vs Incorrect
    vac_correct = vacuity[y_pred_correct == 1]
    vac_incorrect = vacuity[y_pred_correct == 0]
    bins = np.linspace(0, min(vacuity.max() * 1.1, 1.0), 30)

    ax1.hist(vac_correct, bins=bins, alpha=0.6, color="green", label=f"Correct (n={len(vac_correct)})", density=True)
    ax1.hist(vac_incorrect, bins=bins, alpha=0.6, color="red", label=f"Incorrect (n={len(vac_incorrect)})", density=True)
    ax1.set_xlabel("Vacuity (epistemic uncertainty)", fontsize=11)
    ax1.set_ylabel("Density", fontsize=11)
    ax1.set_title("Uncertainty: Correct vs Incorrect", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Benign vs Malignant
    vac_benign = vacuity[y_true == 0]
    vac_malignant = vacuity[y_true == 1]

    ax2.hist(vac_benign, bins=bins, alpha=0.6, color="steelblue", label=f"Benign (n={len(vac_benign)})", density=True)
    ax2.hist(vac_malignant, bins=bins, alpha=0.6, color="coral", label=f"Malignant (n={len(vac_malignant)})", density=True)
    ax2.set_xlabel("Vacuity (epistemic uncertainty)", fontsize=11)
    ax2.set_ylabel("Density", fontsize=11)
    ax2.set_title("Uncertainty: Benign vs Malignant", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_metrics_summary(results, save_path):
    """Bar chart of test metrics."""
    auroc_val = results.get("auroc", results.get("auroc_fused", 0))
    metrics_vals = [auroc_val,
                    results.get("accuracy", 0),
                    results.get("sensitivity", 0),
                    results.get("specificity", 0),
                    results.get("precision", 0),
                    results.get("f1", 0)]
    labels = ["AUROC", "Accuracy", "Sensitivity", "Specificity", "Precision", "F1"]
    title_name = results.get("dataset", results.get("experiment", ""))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, metrics_vals, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#009688"],
                  edgecolor="black", alpha=0.85)

    for bar, val in zip(bars, metrics_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim([0, 1.1])
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Test Metrics - {title_name}", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def generate_all_plots(results_dir, y_true=None, y_score=None, vacuity=None):
    """Generate all plots from saved results JSON + optional raw predictions."""
    results_dir = Path(results_dir)
    results_path = results_dir / "test_results.json"

    if not results_path.exists():
        print(f"ERROR: {results_path} not found")
        return

    with open(results_path) as f:
        results = json.load(f)

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    print(f"\nGenerating plots for {results.get('dataset', results.get('experiment', 'unknown'))}...")

    if "history" in results and len(results["history"]) > 0:
        plot_learning_curves(results["history"], fig_dir / "learning_curves.png")

    plot_metrics_summary(results, fig_dir / "metrics_summary.png")

    if y_true is not None and y_score is not None:
        auc_val = results.get("auroc", results.get("auroc_fused", 0))
        auc_ci = results.get("auroc_ci", [0, 1])
        plot_roc_curve(y_true, y_score,
                       auc_val, auc_ci[0], auc_ci[1],
                       fig_dir / "roc_curve.png")

    if y_true is not None and y_score is not None:
        plot_calibration_diagram(y_true, y_score, save_path=fig_dir / "calibration.png")

    if vacuity is not None and y_true is not None and y_score is not None:
        y_pred = (np.asarray(y_score) >= results.get("threshold", 0.5)).astype(int)
        y_correct = (y_pred == np.asarray(y_true)).astype(int)
        plot_uncertainty_distribution(vacuity, y_true, y_correct,
                                     fig_dir / "uncertainty_distribution.png")

    print(f"All plots saved to: {fig_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True, help="Path to checkpoint dir with test_results.json")
    args = parser.parse_args()
    # Standalone mode: only learning curves + metrics summary (no raw predictions)
    generate_all_plots(args.results_dir)
