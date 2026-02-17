"""
evaluate.py — Model evaluation, visualizations, and comparison reporting.

Generates:
  - Confusion matrices
  - ROC curves (all models overlaid)
  - Feature importance chart
  - Training loss curves (neural network)
  - Summary comparison table (CSV + print)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

COLORS = {
    "Logistic Regression":       "#1A56A0",
    "Random Forest":             "#2E7D32",
    "Neural Network (PyTorch)":  "#C62828",
}


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name, save=True):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fname = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(RESULTS_DIR, f"confusion_{fname}.png")
        plt.savefig(path, dpi=150)
        print(f"[EVAL] Saved: {path}")
    plt.close()


# ── ROC Curves ───────────────────────────────────────────────────────────────

def plot_roc_curves(models_data, save=True):
    """
    Plot ROC curves for all models on one chart.

    models_data: list of dicts with keys: name, y_true, y_proba
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")

    for m in models_data:
        fpr, tpr, _ = roc_curve(m["y_true"], m["y_proba"])
        roc_auc = auc(fpr, tpr)
        color = COLORS.get(m["name"], "#333333")
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{m['name']} (AUC = {roc_auc:.3f})")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "roc_curves.png")
        plt.savefig(path, dpi=150)
        print(f"[EVAL] Saved: {path}")
    plt.close()


# ── Feature Importance ────────────────────────────────────────────────────────

def plot_feature_importance(importance_list, model_name, save=True):
    """
    importance_list: list of (feature_name, score) tuples
    """
    names  = [x[0] for x in importance_list[:10]]
    scores = [abs(x[1]) for x in importance_list[:10]]

    fig, ax = plt.subplots(figsize=(7, 5))
    color = COLORS.get(model_name, "#1A56A0")
    bars = ax.barh(names[::-1], scores[::-1], color=color, alpha=0.85)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top Features — {model_name}", fontsize=13, fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save:
        fname = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(RESULTS_DIR, f"feature_importance_{fname}.png")
        plt.savefig(path, dpi=150)
        print(f"[EVAL] Saved: {path}")
    plt.close()


# ── Training Loss Curve ───────────────────────────────────────────────────────

def plot_training_loss(train_losses, val_losses, save=True):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, color="#C62828", lw=2, label="Train Loss")
    ax.plot(epochs, val_losses,   color="#1A56A0", lw=2, label="Validation Loss", linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("BCE Loss", fontsize=12)
    ax.set_title("Neural Network — Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "nn_training_loss.png")
        plt.savefig(path, dpi=150)
        print(f"[EVAL] Saved: {path}")
    plt.close()


# ── Metrics Comparison Bar Chart ─────────────────────────────────────────────

def plot_metrics_comparison(results_dict, save=True):
    """
    results_dict: { model_name: { metric: value } }
    """
    metrics = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    models  = list(results_dict.keys())
    x       = np.arange(len(metrics))
    width   = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, model in enumerate(models):
        vals   = [results_dict[model].get(m, 0) for m in metrics]
        color  = COLORS.get(model, "#555555")
        offset = (i - 1) * width
        bars   = ax.bar(x + offset, vals, width, label=model, color=color, alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "metrics_comparison.png")
        plt.savefig(path, dpi=150)
        print(f"[EVAL] Saved: {path}")
    plt.close()


# ── Summary Table ─────────────────────────────────────────────────────────────

def print_summary_table(results_dict):
    """Print and save a formatted comparison table."""
    rows = []
    for model_name, metrics in results_dict.items():
        row = {"Model": model_name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    df.columns = [c.replace("_", " ").title() for c in df.columns]

    print("\n" + "="*65)
    print("  FINAL MODEL COMPARISON")
    print("="*65)
    print(df.to_string())
    print("="*65 + "\n")

    path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    df.to_csv(path)
    print(f"[EVAL] Results saved to {path}")
    return df
