"""
Fleet Nexus — Experiment 3: Prediction Window Sensitivity
===========================================================

Section 13, Experiment 3 of the research document.

**Objective:** Understand how far in advance the model can reliably predict
compliance failure.

**What changes:** The prediction window used to label training data — 7, 15, 30 days.
**What stays constant:** XGBoost model, all 12 features, train/test set sizes.

**Outputs:**
- Window sensitivity results (CSV)
- Performance across windows line chart (PNG)
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    EXP3_DIR,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    ensure_directories,
)
from src.data.loader import load_window_splits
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
    plot_window_comparison,
)

logger = logging.getLogger(__name__)


def run() -> pd.DataFrame:
    """Execute Experiment 3: Prediction Window Sensitivity.

    Returns
    -------
    pd.DataFrame
        Results table with metrics for each window.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 3 — Prediction Window Sensitivity")
    logger.info("=" * 70)

    ensure_directories()

    windows = [7, 15, 30]
    results: Dict[int, Dict[str, float]] = {}
    all_results_named: Dict[str, Dict[str, float]] = {}

    for window in windows:
        logger.info("\n--- %d-day prediction window ---", window)

        # Load window-specific dataset with fresh splits
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = \
            load_window_splits(window)

        X_train_pp, X_val_pp, X_test_pp, _ = preprocess_splits(
            X_train, X_val, X_test, scale=False, clip=True,
        )
        y_train_np = y_train.values
        y_val_np = y_val.values
        y_test_np = y_test.values

        # Train XGBoost with grid search
        model = xgboost_model.train_with_grid_search(X_train_pp, y_train_np)

        # Evaluate
        pred = xgboost_model.predict(model, X_test_pp)
        proba = xgboost_model.predict_proba(model, X_test_pp)

        metrics = compute_all_metrics(y_test_np, pred, proba)
        results[window] = metrics
        all_results_named[f"{window}_day_window"] = metrics

        # Confusion matrix
        cm = compute_confusion_matrix(y_test_np, pred)
        plot_confusion_matrix(
            cm, "xgboost",
            EXP3_DIR / f"confusion_matrix_{window}d.png",
            title=f"Confusion Matrix — XGBoost ({window}-day window)",
        )

        # ROC curves
        plot_roc_curves(
            y_test_np, proba, "xgboost",
            EXP3_DIR / f"roc_curves_{window}d.png",
            title=f"ROC Curves — XGBoost ({window}-day window)",
        )

        logger.info(
            "  %d-day window: Accuracy=%.4f, F1_weighted=%.4f, ROC-AUC=%.4f",
            window, metrics["accuracy"], metrics["f1_weighted"], metrics["roc_auc_ovr"],
        )
        logger.info("  Classification report:\n%s",
                     generate_classification_report(y_test_np, pred))

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    comparison_df = metrics_to_dataframe(all_results_named)
    comparison_df.to_csv(EXP3_DIR / "window_sensitivity_results.csv")

    plot_window_comparison(results, EXP3_DIR / "window_sensitivity_chart.png")

    logger.info("\nWindow sensitivity summary:")
    for w in windows:
        logger.info(
            "  %2d-day: F1=%.4f, AUC=%.4f",
            w, results[w]["f1_weighted"], results[w]["roc_auc_ovr"],
        )

    logger.info("\nExperiment 3 complete. Results saved to %s", EXP3_DIR)

    return comparison_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
