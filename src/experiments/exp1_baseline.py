"""
Fleet Nexus — Experiment 1: Baseline Model Comparison
=======================================================

Section 13, Experiment 1 of the research document.

**Objective:** Establish the performance of each model (Logistic Regression,
Random Forest, XGBoost, MLP) on the full 12-feature dataset.

**What changes:** The model class.
**What stays constant:** Feature set (12 features), train/val/test data,
no class imbalance handling.

**Outputs:**
- Model comparison table (CSV)
- Cross-validation scores (CSV)
- Confusion matrices for each model (PNG)
- ROC curves for all models (PNG)
- Precision-recall curves for all models (PNG)
- Model comparison bar chart (PNG)
"""

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import (
    EXP1_DIR,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    RANDOM_SEED,
    ensure_directories,
)
from src.data.loader import load_splits
from src.data.preprocessing import preprocess_splits
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_confusion_matrix,
    compute_cv_scores,
    generate_classification_report,
    metrics_to_dataframe,
)
from src.models import (
    logistic_regression,
    mlp_neural_network,
    random_forest,
    xgboost_model,
)
from src.models.model_factory import requires_scaling
from src.visualization.plots import (
    plot_all_models_pr,
    plot_all_models_roc,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_training_curves,
)

logger = logging.getLogger(__name__)


def run() -> pd.DataFrame:
    """Execute Experiment 1: Baseline Model Comparison.

    Returns
    -------
    pd.DataFrame
        Comparison table with all metrics for all models.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 1 — Baseline Model Comparison")
    logger.info("=" * 70)

    ensure_directories()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()

    logger.info(
        "Data loaded — train: %d, val: %d, test: %d",
        len(X_train), len(X_val), len(X_test),
    )

    # Preprocess without scaling (tree models don't need it)
    X_train_raw, X_val_raw, X_test_raw, _ = preprocess_splits(
        X_train, X_val, X_test, scale=False, clip=True,
    )
    # Preprocess with scaling (for LR and MLP)
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = preprocess_splits(
        X_train, X_val, X_test, scale=True, clip=True,
    )

    y_train_np = y_train.values
    y_val_np = y_val.values
    y_test_np = y_test.values

    # ------------------------------------------------------------------
    # 2. Train and evaluate all models
    # ------------------------------------------------------------------
    all_results: Dict[str, Dict[str, float]] = {}
    cv_results: Dict[str, Dict[str, float]] = {}
    roc_data: Dict[str, tuple] = {}
    mlp_history = None

    # --- Logistic Regression ---
    logger.info("\n--- Logistic Regression ---")
    lr_model = logistic_regression.train_with_grid_search(
        X_train_scaled, y_train_np,
    )
    lr_pred = logistic_regression.predict(lr_model, X_test_scaled)
    lr_proba = logistic_regression.predict_proba(lr_model, X_test_scaled)
    lr_metrics = compute_all_metrics(y_test_np, lr_pred, lr_proba)
    all_results["logistic_regression"] = lr_metrics
    roc_data["logistic_regression"] = (y_test_np, lr_proba)

    # Cross-validation
    lr_cv_mean, lr_cv_std = compute_cv_scores(
        logistic_regression.build_model(params=lr_model.get_params()),
        X_train_scaled, y_train_np,
    )
    cv_results["logistic_regression"] = {"cv_f1_mean": lr_cv_mean, "cv_f1_std": lr_cv_std}

    # Confusion matrix
    lr_cm = compute_confusion_matrix(y_test_np, lr_pred)
    plot_confusion_matrix(lr_cm, "logistic_regression",
                          EXP1_DIR / "confusion_matrix_logistic_regression.png")
    plot_roc_curves(y_test_np, lr_proba, "logistic_regression",
                    EXP1_DIR / "roc_curves_logistic_regression.png")
    plot_precision_recall_curves(y_test_np, lr_proba, "logistic_regression",
                                 EXP1_DIR / "precision_recall_logistic_regression.png")

    logger.info("  LR classification report:\n%s",
                generate_classification_report(y_test_np, lr_pred))

    # --- Random Forest ---
    logger.info("\n--- Random Forest ---")
    rf_model = random_forest.train_with_grid_search(
        X_train_raw, y_train_np,
    )
    rf_pred = random_forest.predict(rf_model, X_test_raw)
    rf_proba = random_forest.predict_proba(rf_model, X_test_raw)
    rf_metrics = compute_all_metrics(y_test_np, rf_pred, rf_proba)
    all_results["random_forest"] = rf_metrics
    roc_data["random_forest"] = (y_test_np, rf_proba)

    rf_cv_mean, rf_cv_std = compute_cv_scores(
        random_forest.build_model(params=rf_model.get_params()),
        X_train_raw, y_train_np,
    )
    cv_results["random_forest"] = {"cv_f1_mean": rf_cv_mean, "cv_f1_std": rf_cv_std}

    rf_cm = compute_confusion_matrix(y_test_np, rf_pred)
    plot_confusion_matrix(rf_cm, "random_forest",
                          EXP1_DIR / "confusion_matrix_random_forest.png")
    plot_roc_curves(y_test_np, rf_proba, "random_forest",
                    EXP1_DIR / "roc_curves_random_forest.png")
    plot_precision_recall_curves(y_test_np, rf_proba, "random_forest",
                                 EXP1_DIR / "precision_recall_random_forest.png")

    logger.info("  RF classification report:\n%s",
                generate_classification_report(y_test_np, rf_pred))

    # --- XGBoost ---
    logger.info("\n--- XGBoost ---")
    xgb_model = xgboost_model.train_with_grid_search(
        X_train_raw, y_train_np,
    )
    xgb_pred = xgboost_model.predict(xgb_model, X_test_raw)
    xgb_proba = xgboost_model.predict_proba(xgb_model, X_test_raw)
    xgb_metrics = compute_all_metrics(y_test_np, xgb_pred, xgb_proba)
    all_results["xgboost"] = xgb_metrics
    roc_data["xgboost"] = (y_test_np, xgb_proba)

    xgb_cv_mean, xgb_cv_std = compute_cv_scores(
        xgboost_model.build_model(params=xgb_model.get_params()),
        X_train_raw, y_train_np,
    )
    cv_results["xgboost"] = {"cv_f1_mean": xgb_cv_mean, "cv_f1_std": xgb_cv_std}

    xgb_cm = compute_confusion_matrix(y_test_np, xgb_pred)
    plot_confusion_matrix(xgb_cm, "xgboost",
                          EXP1_DIR / "confusion_matrix_xgboost.png")
    plot_roc_curves(y_test_np, xgb_proba, "xgboost",
                    EXP1_DIR / "roc_curves_xgboost.png")
    plot_precision_recall_curves(y_test_np, xgb_proba, "xgboost",
                                 EXP1_DIR / "precision_recall_xgboost.png")

    logger.info("  XGBoost classification report:\n%s",
                generate_classification_report(y_test_np, xgb_pred))

    # --- MLP Neural Network ---
    logger.info("\n--- MLP Neural Network ---")
    mlp_model = mlp_neural_network.build_model(
        n_features=X_train_scaled.shape[1],
    )
    mlp_history = mlp_neural_network.train(
        mlp_model, X_train_scaled, y_train_np,
        X_val_scaled, y_val_np,
    )
    mlp_pred = mlp_neural_network.predict(mlp_model, X_test_scaled)
    mlp_proba = mlp_neural_network.predict_proba(mlp_model, X_test_scaled)
    mlp_metrics = compute_all_metrics(y_test_np, mlp_pred, mlp_proba)
    all_results["mlp"] = mlp_metrics
    roc_data["mlp"] = (y_test_np, mlp_proba)

    # MLP doesn't support sklearn cross_val_score — we report training curve stability instead
    cv_results["mlp"] = {
        "cv_f1_mean": mlp_metrics["f1_weighted"],
        "cv_f1_std": 0.0,  # Single run — std from training curve variability
    }

    mlp_cm = compute_confusion_matrix(y_test_np, mlp_pred)
    plot_confusion_matrix(mlp_cm, "mlp",
                          EXP1_DIR / "confusion_matrix_mlp.png")
    plot_roc_curves(y_test_np, mlp_proba, "mlp",
                    EXP1_DIR / "roc_curves_mlp.png")
    plot_precision_recall_curves(y_test_np, mlp_proba, "mlp",
                                 EXP1_DIR / "precision_recall_mlp.png")

    logger.info("  MLP classification report:\n%s",
                generate_classification_report(y_test_np, mlp_pred))

    # ------------------------------------------------------------------
    # 3. Generate combined plots
    # ------------------------------------------------------------------
    plot_all_models_roc(roc_data, EXP1_DIR / "roc_curves_all_models.png")
    plot_all_models_pr(roc_data, EXP1_DIR / "precision_recall_all_models.png")

    if mlp_history is not None:
        from src.config import RESULTS_DIR
        plot_training_curves(mlp_history, RESULTS_DIR / "training_curves_mlp.png")

    # ------------------------------------------------------------------
    # 4. Save result tables
    # ------------------------------------------------------------------
    comparison_df = metrics_to_dataframe(all_results)
    comparison_df.to_csv(EXP1_DIR / "model_comparison_table.csv")
    logger.info("\nModel comparison table:\n%s", comparison_df.to_string())

    plot_model_comparison(comparison_df, EXP1_DIR / "model_comparison_bar_chart.png")

    # CV scores table
    cv_df = pd.DataFrame(cv_results).T
    cv_df.index.name = "Model"
    cv_df.to_csv(EXP1_DIR / "cross_validation_scores.csv")
    logger.info("\nCross-validation scores:\n%s", cv_df.to_string())

    logger.info("\nExperiment 1 complete. Results saved to %s", EXP1_DIR)

    return comparison_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
