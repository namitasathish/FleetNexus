"""
Fleet Nexus — XGBoost Model
==============================

Primary model and expected best performer (Section 11.3).
Gradient boosting with L1/L2 regularisation, tuned via GridSearchCV
over n_estimators, max_depth, and learning_rate.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    RANDOM_SEED,
    XGBOOST_GRID,
    XGBOOST_PARAMS,
)

logger = logging.getLogger(__name__)


def build_model(
    params: Optional[Dict[str, Any]] = None,
    sample_weights: Optional[Dict[int, float]] = None,
) -> XGBClassifier:
    """Instantiate an XGBClassifier.

    Parameters
    ----------
    params : dict, optional
        Override default parameters.
    sample_weights : dict, optional
        Class weight mapping for scale_pos_weight-style handling.
        For multi-class, we use sample_weight in fit() instead.

    Returns
    -------
    XGBClassifier
    """
    cfg = {**XGBOOST_PARAMS}
    if params:
        cfg.update(params)
    return XGBClassifier(**cfg)


def train_with_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: Optional[Dict[int, float]] = None,
) -> XGBClassifier:
    """Train with GridSearchCV over n_estimators, max_depth, learning_rate.

    Parameters
    ----------
    X_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training labels.
    class_weight : dict, optional
        Class weight mapping — applied as sample_weight during fitting.

    Returns
    -------
    XGBClassifier
        The best estimator found by grid search.
    """
    base = build_model()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # Compute sample weights from class weights if provided
    fit_params = {}
    if class_weight is not None:
        sample_w = np.array([class_weight[int(label)] for label in y_train])
        fit_params["sample_weight"] = sample_w

    grid = GridSearchCV(
        estimator=base,
        param_grid=XGBOOST_GRID,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    grid.fit(X_train, y_train, **fit_params)

    logger.info(
        "  XGBoost best params: %s  (CV F1=%.4f)",
        grid.best_params_, grid.best_score_,
    )
    return grid.best_estimator_


def get_feature_importance(
    model: XGBClassifier,
    importance_type: str = "gain",
) -> np.ndarray:
    """Return gain-based or weight-based feature importances.

    Parameters
    ----------
    model : XGBClassifier
        A fitted model.
    importance_type : str
        One of 'gain', 'weight', 'cover'.

    Returns
    -------
    np.ndarray
        Feature importances array.
    """
    booster = model.get_booster()
    scores = booster.get_score(importance_type=importance_type)
    # Map from 'f0', 'f1', ... to a dense array
    n_features = model.n_features_in_
    importances = np.zeros(n_features)
    for key, value in scores.items():
        idx = int(key.replace("f", ""))
        importances[idx] = value
    # Normalise to sum to 1
    total = importances.sum()
    if total > 0:
        importances /= total
    return importances


def predict(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Return class predictions."""
    return model.predict(X)


def predict_proba(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Return class probability estimates (n_samples × n_classes)."""
    return model.predict_proba(X)
