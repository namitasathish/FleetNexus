"""
Fleet Nexus — Publication-Quality Visualisation
=================================================

All plotting functions for the experimentation pipeline.
Every figure is produced at 300 DPI with consistent formatting
suitable for direct inclusion in a research paper.

Plot categories:
- Confusion matrices (annotated heatmaps)
- ROC curves (multi-class one-vs-rest)
- Precision-recall curves
- Model comparison bar charts
- Feature importance bar charts
- Correlation heatmaps
- Training curves (MLP loss/accuracy)
- Window sensitivity line charts
- Imbalance comparison grouped bars
- VRI ablation comparison
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from src.config import (
    CLASS_COLOUR_PALETTE,
    CLASS_LABELS,
    CLASS_NAMES,
    COLOUR_PALETTE,
    MODEL_DISPLAY_NAMES,
    PLOT_DPI,
    PLOT_FIGSIZE_HEATMAP,
    PLOT_FIGSIZE_STANDARD,
    PLOT_FIGSIZE_WIDE,
    PLOT_FONT_SIZE,
    PLOT_TITLE_SIZE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global style setup
# ---------------------------------------------------------------------------

def _setup_style() -> None:
    """Apply consistent publication-quality plot styling."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    plt.rcParams.update({
        "font.size": PLOT_FONT_SIZE,
        "axes.titlesize": PLOT_TITLE_SIZE,
        "axes.labelsize": PLOT_FONT_SIZE,
        "xtick.labelsize": PLOT_FONT_SIZE - 1,
        "ytick.labelsize": PLOT_FONT_SIZE - 1,
        "legend.fontsize": PLOT_FONT_SIZE - 1,
        "figure.dpi": PLOT_DPI,
        "savefig.dpi": PLOT_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "font.family": "sans-serif",
    })


def _save_figure(fig: plt.Figure, path: Path, description: str = "") -> None:
    """Save a figure and log the output."""
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved %s → %s", description or "figure", path)


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
    title: Optional[str] = None,
) -> None:
    """Plot an annotated confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray of shape (3, 3)
    model_name : str
    output_path : Path
    title : str, optional
    """
    _setup_style()
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=PLOT_FONT_SIZE, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=PLOT_FONT_SIZE, fontweight="bold")
    ax.set_title(
        title or f"Confusion Matrix — {display_name}",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()
    _save_figure(fig, output_path, f"confusion matrix ({display_name})")


# ---------------------------------------------------------------------------
# ROC Curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    output_path: Path,
    title: Optional[str] = None,
) -> None:
    """Plot multi-class one-vs-rest ROC curves.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_proba : np.ndarray
        Predicted probabilities (n_samples × n_classes).
    model_name : str
    output_path : Path
    """
    _setup_style()
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    y_bin = label_binarize(y_true, classes=CLASS_LABELS)

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_STANDARD)

    for i, (label, name, colour) in enumerate(
        zip(CLASS_LABELS, CLASS_NAMES, CLASS_COLOUR_PALETTE)
    ):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr,
            color=colour,
            linewidth=2,
            label=f"{name} (AUC = {roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title(
        title or f"ROC Curves (One-vs-Rest) — {display_name}",
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, f"ROC curves ({display_name})")


def plot_all_models_roc(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot ROC curves for all models on a single figure.

    Parameters
    ----------
    results : dict
        Mapping of model_name -> (y_true, y_proba).
    output_path : Path
    """
    _setup_style()
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, (model_name, (y_true, y_proba)), colour in zip(
        axes, results.items(), COLOUR_PALETTE
    ):
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        y_bin = label_binarize(y_true, classes=CLASS_LABELS)

        for i, (label, name, cls_colour) in enumerate(
            zip(CLASS_LABELS, CLASS_NAMES, CLASS_COLOUR_PALETTE)
        ):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=cls_colour, linewidth=2,
                    label=f"{name} ({roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
        ax.set_title(display_name, fontweight="bold")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("ROC Curves — All Models (One-vs-Rest)",
                 fontsize=PLOT_TITLE_SIZE + 1, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_figure(fig, output_path, "ROC curves (all models)")


# ---------------------------------------------------------------------------
# Precision-Recall Curves
# ---------------------------------------------------------------------------

def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot multi-class precision-recall curves."""
    _setup_style()
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    y_bin = label_binarize(y_true, classes=CLASS_LABELS)

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_STANDARD)

    for i, (label, name, colour) in enumerate(
        zip(CLASS_LABELS, CLASS_NAMES, CLASS_COLOUR_PALETTE)
    ):
        precision_vals, recall_vals, _ = precision_recall_curve(
            y_bin[:, i], y_proba[:, i],
        )
        pr_auc = auc(recall_vals, precision_vals)
        ax.plot(
            recall_vals, precision_vals,
            color=colour,
            linewidth=2,
            label=f"{name} (AP = {pr_auc:.3f})",
        )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title(
        f"Precision-Recall Curves — {display_name}",
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, f"PR curves ({display_name})")


def plot_all_models_pr(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot precision-recall curves for all models on a single figure."""
    _setup_style()
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, (model_name, (y_true, y_proba)) in zip(axes, results.items()):
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        y_bin = label_binarize(y_true, classes=CLASS_LABELS)

        for i, (label, name, cls_colour) in enumerate(
            zip(CLASS_LABELS, CLASS_NAMES, CLASS_COLOUR_PALETTE)
        ):
            precision_vals, recall_vals, _ = precision_recall_curve(
                y_bin[:, i], y_proba[:, i],
            )
            pr_auc = auc(recall_vals, precision_vals)
            ax.plot(recall_vals, precision_vals, color=cls_colour, linewidth=2,
                    label=f"{name} ({pr_auc:.3f})")

        ax.set_title(display_name, fontweight="bold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Precision-Recall Curves — All Models",
                 fontsize=PLOT_TITLE_SIZE + 1, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_figure(fig, output_path, "PR curves (all models)")


# ---------------------------------------------------------------------------
# Model Comparison Bar Chart
# ---------------------------------------------------------------------------

def plot_model_comparison(
    results_df: pd.DataFrame,
    output_path: Path,
    metrics: Optional[List[str]] = None,
) -> None:
    """Plot a grouped bar chart comparing models across metrics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Rows = models, columns = metrics.
    output_path : Path
    metrics : list of str, optional
        Subset of columns to plot. Defaults to key metrics.
    """
    _setup_style()

    if metrics is None:
        metrics = ["accuracy", "f1_weighted", "f1_macro", "roc_auc_ovr"]

    available = [m for m in metrics if m in results_df.columns]
    plot_data = results_df[available]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)

    x = np.arange(len(available))
    width = 0.18
    n_models = len(plot_data)

    for i, (model_name, row) in enumerate(plot_data.iterrows()):
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, row.values, width,
            label=display_name,
            color=COLOUR_PALETTE[i % len(COLOUR_PALETTE)],
            edgecolor="white",
            linewidth=0.5,
        )
        # Add value labels on bars
        for bar, val in zip(bars, row.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [m.replace("_", " ").title() for m in available],
        fontweight="bold",
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(
        "Model Performance Comparison — Experiment 1",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, "model comparison")


# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    model_name: str,
    output_path: Path,
) -> None:
    """Plot a horizontal bar chart of feature importances.

    Parameters
    ----------
    importances : np.ndarray
        Feature importance values.
    feature_names : list of str
        Feature names corresponding to importances.
    model_name : str
    output_path : Path
    """
    _setup_style()
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    # Sort by importance
    indices = np.argsort(importances)
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_STANDARD)

    colours = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(sorted_importances)))

    ax.barh(
        range(len(sorted_importances)),
        sorted_importances,
        color=colours,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)

    # Add value labels
    for i, v in enumerate(sorted_importances):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=10)

    ax.set_xlabel("Importance", fontweight="bold")
    ax.set_title(
        f"Feature Importance — {display_name}",
        fontweight="bold",
        pad=15,
    )
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, f"feature importance ({display_name})")


# ---------------------------------------------------------------------------
# Correlation Heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot a feature correlation heatmap."""
    _setup_style()

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_HEATMAP)

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        annot_kws={"size": 9},
    )
    ax.set_title(
        "Feature Correlation Matrix",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    plt.tight_layout()
    _save_figure(fig, output_path, "correlation heatmap")


# ---------------------------------------------------------------------------
# MLP Training Curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: dict,
    output_path: Path,
) -> None:
    """Plot loss and accuracy curves over training epochs.

    Parameters
    ----------
    history : dict
        Keras training history with keys: loss, val_loss, accuracy, val_accuracy.
    output_path : Path
    """
    _setup_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=PLOT_FIGSIZE_WIDE)
    epochs = range(1, len(history["loss"]) + 1)

    # Loss curves
    ax1.plot(epochs, history["loss"], "b-", linewidth=2, label="Training Loss")
    ax1.plot(epochs, history["val_loss"], "r-", linewidth=2, label="Validation Loss")
    ax1.set_xlabel("Epoch", fontweight="bold")
    ax1.set_ylabel("Loss", fontweight="bold")
    ax1.set_title("Loss Curves — MLP", fontweight="bold")
    ax1.legend(framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, history["accuracy"], "b-", linewidth=2, label="Training Accuracy")
    ax2.plot(epochs, history["val_accuracy"], "r-", linewidth=2, label="Validation Accuracy")
    ax2.set_xlabel("Epoch", fontweight="bold")
    ax2.set_ylabel("Accuracy", fontweight="bold")
    ax2.set_title("Accuracy Curves — MLP", fontweight="bold")
    ax2.legend(framealpha=0.9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "MLP Neural Network Training Curves",
        fontsize=PLOT_TITLE_SIZE + 1,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    _save_figure(fig, output_path, "MLP training curves")


# ---------------------------------------------------------------------------
# Experiment 2: VRI Ablation
# ---------------------------------------------------------------------------

def plot_vri_ablation(
    results: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Plot side-by-side comparison of with-VRI vs without-VRI.

    Parameters
    ----------
    results : dict
        {'with_vri': metrics_dict, 'without_vri': metrics_dict}
    output_path : Path
    """
    _setup_style()

    metrics = ["accuracy", "f1_weighted", "f1_macro", "roc_auc_ovr"]
    labels = ["Accuracy", "Weighted F1", "Macro F1", "ROC-AUC"]

    with_vri = [results["with_vri"].get(m, 0) for m in metrics]
    without_vri = [results["without_vri"].get(m, 0) for m in metrics]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_STANDARD)

    x = np.arange(len(labels))
    width = 0.30

    bars1 = ax.bar(x - width / 2, with_vri, width, label="With VRI (12 features)",
                   color="#2196F3", edgecolor="white")
    bars2 = ax.bar(x + width / 2, without_vri, width, label="Without VRI (11 features)",
                   color="#FF9800", edgecolor="white")

    # Value labels
    for bar, val in zip(bars1, with_vri):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for bar, val in zip(bars2, without_vri):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(
        "VRI Ablation Study — XGBoost Performance",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, "VRI ablation comparison")


# ---------------------------------------------------------------------------
# Experiment 3: Window Sensitivity
# ---------------------------------------------------------------------------

def plot_window_comparison(
    results: Dict[int, Dict[str, float]],
    output_path: Path,
) -> None:
    """Plot performance across prediction windows (7d, 15d, 30d).

    Parameters
    ----------
    results : dict
        {7: metrics_dict, 15: metrics_dict, 30: metrics_dict}
    output_path : Path
    """
    _setup_style()

    windows = sorted(results.keys())
    metrics = ["accuracy", "f1_weighted", "f1_macro", "roc_auc_ovr"]
    labels = ["Accuracy", "Weighted F1", "Macro F1", "ROC-AUC"]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_STANDARD)

    for metric, label, colour in zip(
        metrics, labels, ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    ):
        values = [results[w].get(metric, 0) for w in windows]
        ax.plot(
            windows, values, "o-",
            color=colour, linewidth=2, markersize=8,
            label=label,
        )
        # Value annotations
        for w, v in zip(windows, values):
            ax.annotate(
                f"{v:.4f}", (w, v),
                textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=9, fontweight="bold",
            )

    ax.set_xlabel("Prediction Window (days)", fontweight="bold")
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(
        "Prediction Window Sensitivity — XGBoost",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(windows)
    ax.set_xticklabels([f"{w}-day" for w in windows])
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, "window sensitivity")


# ---------------------------------------------------------------------------
# Experiment 5: Imbalance Handling
# ---------------------------------------------------------------------------

def plot_imbalance_comparison(
    results: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Plot grouped bar chart comparing imbalance handling strategies.

    Parameters
    ----------
    results : dict
        {'no_handling': metrics, 'smote': metrics, 'class_weight': metrics}
    output_path : Path
    """
    _setup_style()

    conditions = list(results.keys())
    condition_labels = {
        "no_handling": "No Handling",
        "smote": "SMOTE",
        "class_weight": "Class Weights",
    }

    # Focus on per-class recall and F1 for At-Risk class
    metrics = [
        "recall_class_0", "recall_class_1", "recall_class_2",
        "f1_weighted", "f1_macro",
    ]
    metric_labels = [
        "Recall (Class 0)", "Recall (Class 1)", "Recall (Class 2)",
        "Weighted F1", "Macro F1",
    ]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)

    x = np.arange(len(metric_labels))
    width = 0.25
    colours = ["#2196F3", "#4CAF50", "#FF9800"]

    for i, cond in enumerate(conditions):
        values = [results[cond].get(m, 0) for m in metrics]
        offset = (i - len(conditions) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, values, width,
            label=condition_labels.get(cond, cond),
            color=colours[i],
            edgecolor="white",
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold", rotation=15)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(
        "Class Imbalance Handling Comparison — XGBoost",
        fontsize=PLOT_TITLE_SIZE,
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_figure(fig, output_path, "imbalance comparison")
