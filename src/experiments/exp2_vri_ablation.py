"""
Fleet Nexus — Experiment 2: With VRI vs Without VRI
=====================================================

Section 13, Experiment 2 of the research document.

**Objective:** Quantify the predictive contribution of the Vendor Reliability
Index (VRI) as an engineered feature.  This is the core experiment of the
paper.

**What changes:** Whether ``vri_score`` is included in the feature set.
**What stays constant:** XGBoost model, all other features, train/test data,
no class imbalance handling.

**Conditions:**
- A: All 12 features including ``vri_score``
- B: 11 features excluding ``vri_score``

**Outputs:**
- VRI ablation results (CSV)
- Side-by-side comparison chart (PNG)
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    EXP2_DIR,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_NO_VRI,
    ensure_directories,
)
from src.data.loader import load_splits, load_splits_no_vri
from src.data.preprocessing import preprocess_splits
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_confusion_matrix,
    generate_classification_report,
    metrics_to_dataframe,
)
from src.models import xgboost_model
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_vri_ablation,
)

logger = logging.getLogger(__name__)


def run() -> pd.DataFrame:
    """Execute Experiment 2: VRI Ablation Study.

    Returns
    -------
    pd.DataFrame
        Results table with metrics for both conditions.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 2 — With VRI vs Without VRI")
    logger.info("=" * 70)

    ensure_directories()

    results: Dict[str, Dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Condition A: All 12 features (with VRI)
    # ------------------------------------------------------------------
    logger.info("\n--- Condition A: With VRI (12 features) ---")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()

    X_train_a, X_val_a, X_test_a, _ = preprocess_splits(
        X_train, X_val, X_test, scale=False, clip=True,
    )
    y_train_np = y_train.values
    y_test_np = y_test.values

    model_a = xgboost_model.train_with_grid_search(X_train_a, y_train_np)
    pred_a = xgboost_model.predict(model_a, X_test_a)
    proba_a = xgboost_model.predict_proba(model_a, X_test_a)

    metrics_a = compute_all_metrics(y_test_np, pred_a, proba_a)
    results["with_vri"] = metrics_a

    cm_a = compute_confusion_matrix(y_test_np, pred_a)
    plot_confusion_matrix(cm_a, "xgboost",
                          EXP2_DIR / "confusion_matrix_with_vri.png",
                          title="Confusion Matrix — XGBoost (With VRI)")
    plot_roc_curves(y_test_np, proba_a, "xgboost",
                    EXP2_DIR / "roc_curves_with_vri.png",
                    title="ROC Curves — XGBoost (With VRI)")

    logger.info("  With VRI report:\n%s",
                generate_classification_report(y_test_np, pred_a))

    # ------------------------------------------------------------------
    # Condition B: 11 features (without VRI)
    # ------------------------------------------------------------------
    logger.info("\n--- Condition B: Without VRI (11 features) ---")

    (X_train_nv, y_train_nv), (X_val_nv, y_val_nv), (X_test_nv, y_test_nv) = \
        load_splits_no_vri()

    X_train_b, X_val_b, X_test_b, _ = preprocess_splits(
        X_train_nv, X_val_nv, X_test_nv, scale=False, clip=True,
    )
    y_train_nv_np = y_train_nv.values
    y_test_nv_np = y_test_nv.values

    model_b = xgboost_model.train_with_grid_search(X_train_b, y_train_nv_np)
    pred_b = xgboost_model.predict(model_b, X_test_b)
    proba_b = xgboost_model.predict_proba(model_b, X_test_b)

    metrics_b = compute_all_metrics(y_test_nv_np, pred_b, proba_b)
    results["without_vri"] = metrics_b

    cm_b = compute_confusion_matrix(y_test_nv_np, pred_b)
    plot_confusion_matrix(cm_b, "xgboost",
                          EXP2_DIR / "confusion_matrix_without_vri.png",
                          title="Confusion Matrix — XGBoost (Without VRI)")
    plot_roc_curves(y_test_nv_np, proba_b, "xgboost",
                    EXP2_DIR / "roc_curves_without_vri.png",
                    title="ROC Curves — XGBoost (Without VRI)")

    logger.info("  Without VRI report:\n%s",
                generate_classification_report(y_test_nv_np, pred_b))

    # ------------------------------------------------------------------
    # Comparison and delta analysis
    # ------------------------------------------------------------------
    logger.info("\n--- VRI Ablation Results ---")

    delta_f1 = metrics_a["f1_weighted"] - metrics_b["f1_weighted"]
    delta_auc = metrics_a["roc_auc_ovr"] - metrics_b["roc_auc_ovr"]

    logger.info(
        "  F1 improvement from VRI: +%.4f  (%.2f%% → %.2f%%)",
        delta_f1,
        metrics_b["f1_weighted"] * 100,
        metrics_a["f1_weighted"] * 100,
    )
    logger.info(
        "  AUC improvement from VRI: +%.4f  (%.2f%% → %.2f%%)",
        delta_auc,
        metrics_b["roc_auc_ovr"] * 100,
        metrics_a["roc_auc_ovr"] * 100,
    )

    # Save results
    comparison_df = metrics_to_dataframe(results)
    comparison_df.loc["improvement"] = comparison_df.loc["with_vri"] - comparison_df.loc["without_vri"]
    comparison_df.to_csv(EXP2_DIR / "vri_ablation_results.csv")

    plot_vri_ablation(results, EXP2_DIR / "vri_ablation_comparison.png")

    logger.info("\nExperiment 2 complete. Results saved to %s", EXP2_DIR)

    return comparison_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
