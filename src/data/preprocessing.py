"""
Fleet Nexus — Data Preprocessing
==================================

Implements all preprocessing steps described in Section 9 of the research
document:

- Outlier clipping (IQR-based, Section 9.2)
- Feature scaling (StandardScaler, Section 9.3)
- SMOTE oversampling (Section 9.4)
- Class weight computation (Section 9.4)

All transformations follow the strict rule of fitting on the training set
only and applying to validation/test sets to prevent data leakage.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import OUTLIER_CLIP_CONFIG, RANDOM_SEED

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Outlier Clipping (Section 9.2)
# ---------------------------------------------------------------------------

def clip_outliers(
    df: pd.DataFrame,
    clip_config: Optional[Dict[str, float]] = None,
    fit_reference: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Clip outliers in specified columns using percentile thresholds.

    Parameters
    ----------
    df : pd.DataFrame
        The data to clip.
    clip_config : dict, optional
        Mapping of column name -> percentile (0–1) at which to clip.
        Defaults to the configuration from Section 9.2.
    fit_reference : pd.DataFrame, optional
        If provided, percentile thresholds are computed from this DataFrame
        (e.g. the training set) rather than from ``df`` itself.

    Returns
    -------
    pd.DataFrame
        A copy with outliers clipped.
    """
    if clip_config is None:
        clip_config = OUTLIER_CLIP_CONFIG

    result = df.copy()
    ref = fit_reference if fit_reference is not None else df

    for col, percentile in clip_config.items():
        if col not in result.columns:
            logger.warning("Column '%s' not in DataFrame — skipping clip", col)
            continue

        upper_bound = ref[col].quantile(percentile)
        lower_bound = ref[col].quantile(1.0 - percentile)

        n_clipped = (
            (result[col] > upper_bound).sum() +
            (result[col] < lower_bound).sum()
        )
        result[col] = result[col].clip(lower=lower_bound, upper=upper_bound)
        logger.info(
            "  Clipped '%s' at [%.2f, %.2f] — %d values affected",
            col, lower_bound, upper_bound, n_clipped,
        )

    return result


# ---------------------------------------------------------------------------
# Feature Scaling (Section 9.3)
# ---------------------------------------------------------------------------

def apply_standard_scaling(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Apply StandardScaler — fit on training data only.

    Parameters
    ----------
    X_train, X_val, X_test : pd.DataFrame
        Feature matrices for the three splits.

    Returns
    -------
    X_train_scaled, X_val_scaled, X_test_scaled : np.ndarray
        Scaled feature matrices.
    scaler : StandardScaler
        The fitted scaler (useful for inverse transforms or later inference).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    logger.info(
        "  StandardScaler fitted on training set (%d features, %d samples)",
        X_train.shape[1], X_train.shape[0],
    )

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# SMOTE Oversampling (Section 9.4)
# ---------------------------------------------------------------------------

def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE to the training set to balance class distribution.

    Uses imbalanced-learn's SMOTE implementation.  Applied only to the
    training set — validation and test sets must remain untouched.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_resampled : pd.DataFrame
        Oversampled training features.
    y_resampled : pd.Series
        Oversampled training labels.
    """
    from imblearn.over_sampling import SMOTE

    logger.info(
        "  Applying SMOTE — original class distribution: %s",
        dict(y_train.value_counts()),
    )

    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    # Convert back to DataFrame/Series for consistency
    X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_resampled = pd.Series(y_resampled, name=y_train.name)

    logger.info(
        "  SMOTE result — new class distribution: %s",
        dict(y_resampled.value_counts()),
    )

    return X_resampled, y_resampled


# ---------------------------------------------------------------------------
# Class Weight Computation (Section 9.4)
# ---------------------------------------------------------------------------

def compute_balanced_class_weights(
    y_train: pd.Series,
) -> Dict[int, float]:
    """Compute balanced class weights from training label distribution.

    Implements the formula: weight_k = n_samples / (n_classes * n_samples_k)

    Parameters
    ----------
    y_train : pd.Series
        Training labels.

    Returns
    -------
    dict mapping class label (int) -> weight (float)
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weight_dict = dict(zip(classes.astype(int), weights))

    logger.info("  Computed balanced class weights: %s", weight_dict)

    return weight_dict


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess_splits(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    scale: bool = False,
    clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[StandardScaler]]:
    """Apply the full preprocessing pipeline to train/val/test splits.

    Parameters
    ----------
    X_train, X_val, X_test : pd.DataFrame
        Raw feature matrices.
    scale : bool
        Whether to apply StandardScaler (needed for LR and MLP).
    clip : bool
        Whether to apply outlier clipping.

    Returns
    -------
    X_train_out, X_val_out, X_test_out : np.ndarray
        Preprocessed feature matrices.
    scaler : StandardScaler or None
        The fitted scaler if scaling was applied.
    """
    if clip:
        X_train = clip_outliers(X_train)
        X_val = clip_outliers(X_val, fit_reference=X_train)
        X_test = clip_outliers(X_test, fit_reference=X_train)

    scaler = None
    if scale:
        X_train_out, X_val_out, X_test_out, scaler = apply_standard_scaling(
            X_train, X_val, X_test,
        )
    else:
        X_train_out = X_train.values
        X_val_out = X_val.values
        X_test_out = X_test.values

    return X_train_out, X_val_out, X_test_out, scaler
