"""
Fleet Nexus — Experiment 4: Feature Importance Analysis
=========================================================

Section 13, Experiment 4 of the research document.

**Objective:** Identify which features drive the model's predictions most
strongly and validate the design of the VRI sub-scores.

**Models used:** Random Forest (Gini importance) and XGBoost (gain-based).

**Outputs:**
- Feature importance bar charts from both models (PNG)
- Feature correlation heatmap (PNG)
- Feature importance rankings (CSV)
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (
    EXP4_DIR,
    FEATURE_COLUMNS,
    ensure_directories,
)
from src.data.loader import load_feature_correlation, load_splits
from src.data.preprocessing import preprocess_splits
from src.models import random_forest, xgboost_model
from src.visualization.plots import (
    plot_correlation_heatmap,
    plot_feature_importance,
)

logger = logging.getLogger(__name__)


def run() -> pd.DataFrame:
    """Execute Experiment 4: Feature Importance Analysis.

    Returns
    -------
    pd.DataFrame
        Feature importance rankings from both models.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 4 — Feature Importance Analysis")
    logger.info("=" * 70)

    ensure_directories()

    # ------------------------------------------------------------------
    # 1. Load data and train models
    # ------------------------------------------------------------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()

    X_train_pp, X_val_pp, X_test_pp, _ = preprocess_splits(
        X_train, X_val, X_test, scale=False, clip=True,
    )
    y_train_np = y_train.values
    feature_names = list(X_train.columns)

    # Train both models
    logger.info("\n--- Training Random Forest ---")
    rf_model = random_forest.train_with_grid_search(X_train_pp, y_train_np)

    logger.info("\n--- Training XGBoost ---")
    xgb_model = xgboost_model.train_with_grid_search(X_train_pp, y_train_np)

    # ------------------------------------------------------------------
    # 2. Extract feature importances
    # ------------------------------------------------------------------
    logger.info("\n--- Extracting Feature Importances ---")

    # Random Forest: Gini importance
    rf_importance = random_forest.get_feature_importance(rf_model)
    logger.info("  Random Forest importances:")
    rf_ranking = sorted(
        zip(feature_names, rf_importance), key=lambda x: x[1], reverse=True,
    )
    for rank, (name, imp) in enumerate(rf_ranking, 1):
        logger.info("    %2d. %-35s %.4f", rank, name, imp)

    # XGBoost: gain-based importance
    xgb_importance = xgboost_model.get_feature_importance(xgb_model)
    logger.info("  XGBoost importances:")
    xgb_ranking = sorted(
        zip(feature_names, xgb_importance), key=lambda x: x[1], reverse=True,
    )
    for rank, (name, imp) in enumerate(xgb_ranking, 1):
        logger.info("    %2d. %-35s %.4f", rank, name, imp)

    # ------------------------------------------------------------------
    # 3. Generate plots
    # ------------------------------------------------------------------
    plot_feature_importance(
        rf_importance, feature_names, "random_forest",
        EXP4_DIR / "feature_importance_random_forest.png",
    )

    plot_feature_importance(
        xgb_importance, feature_names, "xgboost",
        EXP4_DIR / "feature_importance_xgboost.png",
    )

    # ------------------------------------------------------------------
    # 4. Correlation heatmap
    # ------------------------------------------------------------------
    logger.info("\n--- Feature Correlation Analysis ---")
    corr_matrix = load_feature_correlation()
    plot_correlation_heatmap(corr_matrix, EXP4_DIR / "feature_correlation_heatmap.png")

    # Check VRI correlation with sub-features
    if "vri_score" in corr_matrix.index:
        vri_corr = corr_matrix.loc["vri_score"].drop("vri_score", errors="ignore")
        high_corr = vri_corr[vri_corr.abs() > 0.8]
        if len(high_corr) > 0:
            logger.info("  VRI highly correlated (|r| > 0.8) with:")
            for feat, r in high_corr.items():
                logger.info("    %-35s r=%.3f", feat, r)
            logger.info(
                "  Note: This is expected — VRI is computed from these features. "
                "Discussed as a limitation in Section 4, Experiment 4."
            )

    # ------------------------------------------------------------------
    # 5. Save rankings table
    # ------------------------------------------------------------------
    rankings_df = pd.DataFrame({
        "feature": feature_names,
        "rf_importance": rf_importance,
        "xgb_importance": xgb_importance,
    })
    rankings_df["rf_rank"] = rankings_df["rf_importance"].rank(ascending=False).astype(int)
    rankings_df["xgb_rank"] = rankings_df["xgb_importance"].rank(ascending=False).astype(int)
    rankings_df = rankings_df.sort_values("rf_importance", ascending=False)
    rankings_df.to_csv(EXP4_DIR / "feature_importance_rankings.csv", index=False)

    logger.info("\nFeature importance rankings:")
    logger.info("\n%s", rankings_df.to_string(index=False))

    # Check if VRI and avg_days_late appear in top 3 (Section 13, Exp 4)
    top3_rf = [name for name, _ in rf_ranking[:3]]
    top3_xgb = [name for name, _ in xgb_ranking[:3]]
    logger.info("\n  Top 3 RF:  %s", top3_rf)
    logger.info("  Top 3 XGB: %s", top3_xgb)

    vri_in_top3 = "vri_score" in top3_rf or "vri_score" in top3_xgb
    late_in_top3 = "avg_days_late_on_renewal" in top3_rf or "avg_days_late_on_renewal" in top3_xgb
    logger.info("  VRI in top 3: %s", "YES ✓" if vri_in_top3 else "NO ✗")
    logger.info("  avg_days_late in top 3: %s", "YES ✓" if late_in_top3 else "NO ✗")

    logger.info("\nExperiment 4 complete. Results saved to %s", EXP4_DIR)

    return rankings_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
