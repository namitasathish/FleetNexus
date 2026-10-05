"""
Fleet Nexus — Evaluation Metrics
===================================

Computes all evaluation metrics specified in Section 14 of the research
document:

- Accuracy (14.1)
- Precision per class (14.2)
- Recall per class (14.3)
- F1-Score per class, macro, and weighted (14.4)
- ROC-AUC one-vs-rest (14.5)
- Confusion Matrix (14.6)
- Cross-Validation scores mean ± std (14.7)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import CLASS_LABELS, CLASS_NAMES, CV_FOLDS, RANDOM_SEED

logger = logging.getLogger(__name__)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute the full suite of evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels.
    y_pred : np.ndarray
        Predicted class labels.
    y_proba : np.ndarray, optional
        Predicted class probabilities (n_samples × n_classes).
        Required for ROC-AUC computation.

    Returns
    -------
    dict
        Dictionary with all metric names and their values.
    """
    metrics = {}

    # Accuracy (Section 14.1)
    metrics["accuracy"] = accuracy_score(y_true, y_pred)

    # Per-class precision (Section 14.2)
    precision_per_class = precision_score(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0,
    )
    for i, label in enumerate(CLASS_LABELS):
        metrics[f"precision_class_{label}"] = precision_per_class[i]

    # Per-class recall (Section 14.3)
    recall_per_class = recall_score(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0,
    )
    for i, label in enumerate(CLASS_LABELS):
        metrics[f"recall_class_{label}"] = recall_per_class[i]

    # Per-class F1 (Section 14.4)
    f1_per_class = f1_score(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0,
    )
    for i, label in enumerate(CLASS_LABELS):
        metrics[f"f1_class_{label}"] = f1_per_class[i]

    # Macro and weighted F1 (Section 14.4)
    metrics["f1_macro"] = f1_score(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0,
    )
    metrics["f1_weighted"] = f1_score(
        y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0,
    )

    # Macro and weighted precision/recall
    metrics["precision_macro"] = precision_score(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0,
    )
    metrics["precision_weighted"] = precision_score(
        y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0,
    )
    metrics["recall_macro"] = recall_score(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0,
    )
    metrics["recall_weighted"] = recall_score(
        y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0,
    )

    # ROC-AUC (Section 14.5)
    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_true, y_proba,
                multi_class="ovr",
                average="weighted",
                labels=CLASS_LABELS,
            )
            metrics["roc_auc_macro"] = roc_auc_score(
                y_true, y_proba,
                multi_class="ovr",
                average="macro",
                labels=CLASS_LABELS,
            )
        except ValueError as e:
            logger.warning("ROC-AUC computation failed: %s", e)
            metrics["roc_auc_ovr"] = float("nan")
            metrics["roc_auc_macro"] = float("nan")
    else:
        metrics["roc_auc_ovr"] = float("nan")
        metrics["roc_auc_macro"] = float("nan")

    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Compute the 3×3 confusion matrix (Section 14.6).

    Returns
    -------
    np.ndarray of shape (3, 3)
    """
    return confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)


def compute_cv_scores(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = CV_FOLDS,
    scoring: str = "f1_weighted",
) -> Tuple[float, float]:
    """Compute stratified cross-validation scores (Section 14.7).

    Parameters
    ----------
    model : estimator
        A scikit-learn compatible estimator (or clone-compatible).
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Label vector.
    n_folds : int
        Number of CV folds.
    scoring : str
        Scoring metric.

    Returns
    -------
    mean : float
        Mean score across folds.
    std : float
        Standard deviation across folds.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    scores = cross_val_score(
        model, X, y, cv=cv, scoring=scoring, n_jobs=-1,
    )

    mean, std = scores.mean(), scores.std()
    logger.info(
        "  %d-fold CV %s: %.4f ± %.4f", n_folds, scoring, mean, std,
    )

    return mean, std


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> str:
    """Generate a formatted classification report string.

    Returns
    -------
    str
        The sklearn classification_report output.
    """
    return classification_report(
        y_true, y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )


def metrics_to_dataframe(
    results: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Convert a dict of {model_name: metrics_dict} to a comparison DataFrame.

    Parameters
    ----------
    results : dict
        Mapping of model name to its metrics dictionary.

    Returns
    -------
    pd.DataFrame
        Rows = models, columns = metric names.
    """
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    return df.round(4)


def save_metrics(metrics: Dict[str, float], filepath: str) -> None:
    """Save a dictionary of metrics to a CSV file.

    Parameters
    ----------
    metrics : dict
        Dictionary of metric names to values.
    filepath : str
        Path to save the CSV file.
    """
    df = pd.DataFrame([metrics])
    df.to_csv(filepath, index=False)
    logger.info("  Saved metrics to %s", filepath)

