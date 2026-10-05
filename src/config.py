"""
Fleet Nexus — Global Configuration
====================================

Centralises all configuration constants: random seeds, file paths,
feature definitions, hyperparameter grids, and visualisation settings.

Every module in the pipeline imports from here so that a single source
of truth governs reproducibility and experiment behaviour.
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root is two levels up from this file (src/config.py -> project/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "datasets"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# Dataset file paths
MASTER_DATASET: Path = DATASET_DIR / "vendors_master.csv"
NO_VRI_DATASET: Path = DATASET_DIR / "vendors_master_no_vri.csv"
SMOTE_DATASET: Path = DATASET_DIR / "vendors_smote_balanced.csv"
IMBALANCED_DATASET: Path = DATASET_DIR / "vendors_imbalanced.csv"
CLASS_WEIGHTS_FILE: Path = DATASET_DIR / "class_weights.csv"
FEATURE_CORRELATION_FILE: Path = DATASET_DIR / "feature_correlation.csv"

TRAIN_SPLIT: Path = DATASET_DIR / "train_split.csv"
VAL_SPLIT: Path = DATASET_DIR / "val_split.csv"
TEST_SPLIT: Path = DATASET_DIR / "test_split.csv"

WINDOW_DATASETS: Dict[int, Path] = {
    7: DATASET_DIR / "vendors_master_7d.csv",
    15: DATASET_DIR / "vendors_master_15d.csv",
    30: DATASET_DIR / "vendors_master_30d.csv",
}

# Per-experiment result directories
EXP1_DIR: Path = RESULTS_DIR / "experiment_1"
EXP2_DIR: Path = RESULTS_DIR / "experiment_2"
EXP3_DIR: Path = RESULTS_DIR / "experiment_3"
EXP4_DIR: Path = RESULTS_DIR / "experiment_4"
EXP5_DIR: Path = RESULTS_DIR / "experiment_5"

# ---------------------------------------------------------------------------
# Feature Definitions (Section 8.1 of research document)
# ---------------------------------------------------------------------------

# The 12 ML input features in canonical order
FEATURE_COLUMNS: List[str] = [
    "vri_score",
    "days_to_nearest_expiry",
    "docs_expiring_in_30_days",
    "historically_expired_count",
    "avg_days_late_on_renewal",
    "unavailable_truck_ratio",
    "driver_license_compliance_rate",
    "trips_completed_last_30d",
    "empty_return_rate",
    "activity_log_entries_7d",
    "vendor_age_days",
    "active_driver_count",
]

# 11-feature variant for Experiment 2 Condition B
FEATURE_COLUMNS_NO_VRI: List[str] = [
    col for col in FEATURE_COLUMNS if col != "vri_score"
]

# Target variable
TARGET_COLUMN: str = "compliance_failure_label"

# Bookkeeping columns to exclude from ML features
BOOKKEEPING_COLUMNS: List[str] = [
    "vendor_id",
    "archetype",
    "registration_date",
    "prediction_window_days",
]

# Class label semantics
CLASS_NAMES: List[str] = [
    "No Failure (0)",
    "Moderate Risk (1)",
    "High Risk (2)",
]
CLASS_LABELS: List[int] = [0, 1, 2]
N_CLASSES: int = 3

# ---------------------------------------------------------------------------
# Outlier Clipping Configuration (Section 9.2)
# ---------------------------------------------------------------------------

OUTLIER_CLIP_CONFIG: Dict[str, float] = {
    "avg_days_late_on_renewal": 0.95,   # 95th percentile
    "trips_completed_last_30d": 0.99,   # 99th percentile
    "activity_log_entries_7d": 0.95,    # 95th percentile
}

# ---------------------------------------------------------------------------
# Hyperparameter Grids (Sections 11.1 – 11.4)
# ---------------------------------------------------------------------------

LOGISTIC_REGRESSION_PARAMS: Dict[str, Any] = {
    "solver": "lbfgs",
    "multi_class": "multinomial",
    "max_iter": 1000,
    "random_state": RANDOM_SEED,
}

LOGISTIC_REGRESSION_GRID: Dict[str, List[Any]] = {
    "C": [0.01, 0.1, 1, 10],
}

RANDOM_FOREST_PARAMS: Dict[str, Any] = {
    "min_samples_split": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

RANDOM_FOREST_GRID: Dict[str, List[Any]] = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 10, 20],
}

XGBOOST_PARAMS: Dict[str, Any] = {
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "num_class": N_CLASSES,
    "random_state": RANDOM_SEED,
    "use_label_encoder": False,
    "verbosity": 0,
}

XGBOOST_GRID: Dict[str, List[Any]] = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
}

MLP_CONFIG: Dict[str, Any] = {
    "layer_sizes": [64, 32],
    "dropouts": [0.3, 0.2],
    "activation": "relu",
    "output_activation": "softmax",
    "optimizer": "adam",
    "learning_rate": 0.001,
    "loss": "categorical_crossentropy",
    "batch_size": 32,
    "epochs": 100,
    "early_stop_patience": 10,
    "early_stop_monitor": "val_loss",
}

# Cross-validation configuration (Section 10.2)
CV_FOLDS: int = 5

# ---------------------------------------------------------------------------
# Visualisation Settings
# ---------------------------------------------------------------------------

PLOT_DPI: int = 300
PLOT_STYLE: str = "seaborn-v0_8-whitegrid"
PLOT_FONT_SIZE: int = 12
PLOT_TITLE_SIZE: int = 14
PLOT_FIGSIZE_STANDARD: tuple = (10, 7)
PLOT_FIGSIZE_WIDE: tuple = (14, 7)
PLOT_FIGSIZE_HEATMAP: tuple = (12, 10)

# Publication-quality colour palette
COLOUR_PALETTE: List[str] = [
    "#2196F3",  # Blue — Logistic Regression
    "#4CAF50",  # Green — Random Forest
    "#FF9800",  # Orange — XGBoost
    "#9C27B0",  # Purple — MLP
]

CLASS_COLOUR_PALETTE: List[str] = [
    "#4CAF50",  # Green — No Failure
    "#FF9800",  # Orange — Moderate Risk
    "#F44336",  # Red — High Risk
]

# Model display names
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP Neural Network",
}

# ---------------------------------------------------------------------------
# Utility: ensure output directories exist
# ---------------------------------------------------------------------------

def ensure_directories() -> None:
    """Create all result output directories if they do not exist."""
    for d in [RESULTS_DIR, EXP1_DIR, EXP2_DIR, EXP3_DIR, EXP4_DIR, EXP5_DIR]:
        d.mkdir(parents=True, exist_ok=True)
