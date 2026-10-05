"""
Fleet Nexus — Dataset Loader
==============================

Loads all pre-generated CSV datasets and returns them as (X, y) tuples
with only the ML feature columns, ready for model consumption.

All loading functions respect the canonical feature column ordering
defined in ``config.FEATURE_COLUMNS``.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLASS_WEIGHTS_FILE,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_NO_VRI,
    FEATURE_CORRELATION_FILE,
    IMBALANCED_DATASET,
    MASTER_DATASET,
    NO_VRI_DATASET,
    SMOTE_DATASET,
    TARGET_COLUMN,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    WINDOW_DATASETS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_csv(path, description: str = "") -> pd.DataFrame:
    """Load a CSV file with basic validation and logging."""
    logger.info("Loading %s from %s", description or "dataset", path)
    df = pd.read_csv(path)
    logger.info(
        "  Loaded %d rows × %d columns", len(df), len(df.columns)
    )
    return df


def _extract_features_and_target(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix X and target vector y from a DataFrame."""
    # Only keep columns that actually exist in the DataFrame
    available = [c for c in feature_cols if c in df.columns]
    if len(available) < len(feature_cols):
        missing = set(feature_cols) - set(available)
        logger.warning("Missing feature columns: %s", missing)

    X = df[available].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_master_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """Load the full 1000-record master dataset (12 features + target).

    Returns
    -------
    X : pd.DataFrame of shape (1000, 12)
    y : pd.Series of shape (1000,) with values in {0, 1, 2}
    """
    df = _load_csv(MASTER_DATASET, "master dataset")
    return _extract_features_and_target(df, FEATURE_COLUMNS)


def load_master_dataframe() -> pd.DataFrame:
    """Load the full master dataset as a raw DataFrame (including bookkeeping)."""
    return _load_csv(MASTER_DATASET, "master dataset (raw)")


def load_splits(
    feature_cols: Optional[List[str]] = None,
) -> Tuple[
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
]:
    """Load the pre-computed stratified train / validation / test splits.

    Parameters
    ----------
    feature_cols : list of str, optional
        Feature columns to extract.  Defaults to the full 12 features.

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS

    train_df = _load_csv(TRAIN_SPLIT, "training split")
    val_df = _load_csv(VAL_SPLIT, "validation split")
    test_df = _load_csv(TEST_SPLIT, "test split")

    X_train, y_train = _extract_features_and_target(train_df, feature_cols)
    X_val, y_val = _extract_features_and_target(val_df, feature_cols)
    X_test, y_test = _extract_features_and_target(test_df, feature_cols)

    logger.info(
        "  Split sizes — train: %d, val: %d, test: %d",
        len(X_train), len(X_val), len(X_test),
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_splits_no_vri() -> Tuple[
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
]:
    """Load train/val/test splits with VRI column excluded (Experiment 2B)."""
    return load_splits(feature_cols=FEATURE_COLUMNS_NO_VRI)


def load_window_dataset(
    window_days: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a prediction-window-specific dataset (Experiment 3).

    Parameters
    ----------
    window_days : int
        One of 7, 15, or 30.

    Returns
    -------
    X : pd.DataFrame, y : pd.Series
    """
    if window_days not in WINDOW_DATASETS:
        raise ValueError(
            f"Invalid window: {window_days}. Choose from {list(WINDOW_DATASETS.keys())}"
        )
    df = _load_csv(WINDOW_DATASETS[window_days], f"{window_days}-day window dataset")
    return _extract_features_and_target(df, FEATURE_COLUMNS)


def load_window_splits(
    window_days: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
    Tuple[pd.DataFrame, pd.Series],
]:
    """Load a window dataset and create stratified train/val/test splits.

    The window datasets have re-labelled targets, so we need fresh splits
    rather than reusing the pre-computed splits (which use the 30-day labels).
    """
    from sklearn.model_selection import train_test_split

    df = _load_csv(WINDOW_DATASETS[window_days], f"{window_days}-day window dataset")

    test_frac = 1.0 - train_frac - val_frac
    train_val, test = train_test_split(
        df, test_size=test_frac, stratify=df[TARGET_COLUMN], random_state=seed,
    )
    val_rel = val_frac / (train_frac + val_frac)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val[TARGET_COLUMN],
        random_state=seed,
    )

    X_train, y_train = _extract_features_and_target(train, FEATURE_COLUMNS)
    X_val, y_val = _extract_features_and_target(val, FEATURE_COLUMNS)
    X_test, y_test = _extract_features_and_target(test, FEATURE_COLUMNS)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_smote_training_set(
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the SMOTE-oversampled training set (Experiment 5 Condition B).

    Returns only training data — test/val sets remain the original splits.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS

    df = _load_csv(SMOTE_DATASET, "SMOTE-balanced training set")
    return _extract_features_and_target(df, feature_cols)


def load_class_weights() -> Dict[int, float]:
    """Load pre-computed class weights (Experiment 5 Condition C).

    Returns
    -------
    dict mapping class label (int) -> weight (float)
    """
    df = _load_csv(CLASS_WEIGHTS_FILE, "class weights")
    return dict(zip(df["label"].astype(int), df["weight_reciprocal"]))


def load_feature_correlation() -> pd.DataFrame:
    """Load the pre-computed feature correlation matrix (Experiment 4)."""
    return pd.read_csv(FEATURE_CORRELATION_FILE, index_col=0)
