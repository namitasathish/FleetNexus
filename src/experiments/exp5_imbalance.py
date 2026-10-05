"""
Fleet Nexus — Experiment 5: Class Imbalance Handling
======================================================

Section 13, Experiment 5 of the research document.

**Objective:** Determine whether class imbalance handling improves model
performance, and which strategy works best.

**What changes:** Imbalance handling strategy.
**What stays constant:** XGBoost model, all 12 features, test set.

**Conditions:**
- A: No handling (raw class distribution 40/35/25)
- B: SMOTE oversampling on training set
- C: Class weight adjustment (class_weight='balanced')

**Key metric:** Recall for At-Risk class (label 2) — it is operationally
more important to correctly identify at-risk vendors than to avoid
false positives.

**Outputs:**
- Imbalance handling results (CSV)
- Per-class metrics (CSV)
- Comparison chart (PNG)
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    EXP5_DIR,
    FEATURE_COLUMNS,
    ensure_directories,
)
from src.data.loader import load_class_weights, load_splits
from src.data.preprocessing import (
    apply_smote,
    compute_balanced_class_weights,
    preprocess_splits,
)
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_confusion_matrix,
    generate_classification_report,
    metrics_to_dataframe,
)
from src.models import xgboost_model
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_imbalance_comparison,
)

logger = logging.getLogger(__name__)


def run() -> pd.DataFrame:
    """Execute Experiment 5: Class Imbalance Handling.

    Returns
    -------
    pd.DataFrame
        Results table with metrics for all three conditions.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 5 — Class Imbalance Handling")
    logger.info("=" * 70)

    ensure_directories()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()

    X_train_pp, X_val_pp, X_test_pp, _ = preprocess_splits(
        X_train, X_val, X_test, scale=False, clip=True,
    )
    y_train_np = y_train.values
    y_val_np = y_val.values
    y_test_np = y_test.values

    results: Dict[str, Dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Condition A: No handling (raw distribution)
    # ------------------------------------------------------------------
    logger.info("\n--- Condition A: No Imbalance Handling ---")
    logger.info("  Class distribution: %s", dict(y_train.value_counts()))

    model_a = xgboost_model.train_with_grid_search(X_train_pp, y_train_np)
    pred_a = xgboost_model.predict(model_a, X_test_pp)
    proba_a = xgboost_model.predict_proba(model_a, X_test_pp)

    metrics_a = compute_all_metrics(y_test_np, pred_a, proba_a)
    results["no_handling"] = metrics_a

    cm_a = compute_confusion_matrix(y_test_np, pred_a)
    plot_confusion_matrix(
        cm_a, "xgboost",
        EXP5_DIR / "confusion_matrix_no_handling.png",
        title="Confusion Matrix — No Imbalance Handling",
    )

    logger.info("  No handling report:\n%s",
                generate_classification_report(y_test_np, pred_a))

    # ------------------------------------------------------------------
    # Condition B: SMOTE oversampling on training set
    # ------------------------------------------------------------------
    logger.info("\n--- Condition B: SMOTE Oversampling ---")

    X_train_smote, y_train_smote = apply_smote(
        pd.DataFrame(X_train_pp, columns=X_train.columns),
        pd.Series(y_train_np),
    )

    model_b = xgboost_model.train_with_grid_search(
        X_train_smote.values, y_train_smote.values,
    )
    pred_b = xgboost_model.predict(model_b, X_test_pp)
    proba_b = xgboost_model.predict_proba(model_b, X_test_pp)

    metrics_b = compute_all_metrics(y_test_np, pred_b, proba_b)
    results["smote"] = metrics_b

    cm_b = compute_confusion_matrix(y_test_np, pred_b)
    plot_confusion_matrix(
        cm_b, "xgboost",
        EXP5_DIR / "confusion_matrix_smote.png",
        title="Confusion Matrix — SMOTE Oversampling",
    )

    logger.info("  SMOTE report:\n%s",
                generate_classification_report(y_test_np, pred_b))

    # ------------------------------------------------------------------
    # Condition C: Class weight adjustment
    # ------------------------------------------------------------------
    logger.info("\n--- Condition C: Class Weight Adjustment ---")

    class_weights = compute_balanced_class_weights(pd.Series(y_train_np))
    logger.info("  Computed class weights: %s", class_weights)

    model_c = xgboost_model.train_with_grid_search(
        X_train_pp, y_train_np,
        class_weight=class_weights,
    )
    pred_c = xgboost_model.predict(model_c, X_test_pp)
    proba_c = xgboost_model.predict_proba(model_c, X_test_pp)

    metrics_c = compute_all_metrics(y_test_np, pred_c, proba_c)
    results["class_weight"] = metrics_c

    cm_c = compute_confusion_matrix(y_test_np, pred_c)
    plot_confusion_matrix(
        cm_c, "xgboost",
        EXP5_DIR / "confusion_matrix_class_weight.png",
        title="Confusion Matrix — Class Weight Adjustment",
    )

    logger.info("  Class weight report:\n%s",
                generate_classification_report(y_test_np, pred_c))

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------
    logger.info("\n--- Imbalance Handling Comparison ---")

    # Focus on At-Risk class (label 2) recall — the key metric
    for cond_name, cond_metrics in results.items():
        logger.info(
            "  %-15s  Recall(class 2)=%.4f  F1_weighted=%.4f  F1_macro=%.4f",
            cond_name,
            cond_metrics["recall_class_2"],
            cond_metrics["f1_weighted"],
            cond_metrics["f1_macro"],
        )

    # Save results
    comparison_df = metrics_to_dataframe(results)
    comparison_df.to_csv(EXP5_DIR / "imbalance_handling_results.csv")

    # Per-class metrics table
    per_class_data = {}
    for cond_name, cond_metrics in results.items():
        for cls in [0, 1, 2]:
            per_class_data[f"{cond_name}_class_{cls}"] = {
                "condition": cond_name,
                "class": cls,
                "precision": cond_metrics[f"precision_class_{cls}"],
                "recall": cond_metrics[f"recall_class_{cls}"],
                "f1": cond_metrics[f"f1_class_{cls}"],
            }
    per_class_df = pd.DataFrame(per_class_data).T
    per_class_df.to_csv(EXP5_DIR / "per_class_metrics.csv")
    logger.info("\nPer-class metrics:\n%s", per_class_df.to_string())

    plot_imbalance_comparison(results, EXP5_DIR / "imbalance_comparison_chart.png")

    logger.info("\nExperiment 5 complete. Results saved to %s", EXP5_DIR)

    return comparison_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
