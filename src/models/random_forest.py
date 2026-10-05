"""
Fleet Nexus — Random Forest Model
====================================

Ensemble classifier with feature importance output (Section 11.2).
Hyperparameters n_estimators and max_depth are tuned via GridSearchCV.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    CV_FOLDS,
    RANDOM_FOREST_GRID,
    RANDOM_FOREST_PARAMS,
    RANDOM_SEED,
)

logger = logging.getLogger(__name__)


def build_model(
    params: Optional[Dict[str, Any]] = None,
    class_weight: Optional[Any] = None,
) -> RandomForestClassifier:
    """Instantiate a RandomForestClassifier.

    Parameters
    ----------
    params : dict, optional
        Override default parameters.
    class_weight : str or dict, optional
        Class weight specification.

    Returns
    -------
    RandomForestClassifier
    """
    cfg = {**RANDOM_FOREST_PARAMS}
    if params:
        cfg.update(params)
    if class_weight is not None:
        cfg["class_weight"] = class_weight
    return RandomForestClassifier(**cfg)


def train_with_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: Optional[Any] = None,
) -> RandomForestClassifier:
    """Train with GridSearchCV over n_estimators and max_depth.

    Parameters
    ----------
    X_train : np.ndarray
        Training features (scaling not required for tree models).
    y_train : np.ndarray
        Training labels.
    class_weight : optional
        Class weight specification.

    Returns
    -------
    RandomForestClassifier
        The best estimator found by grid search.
    """
    base = build_model(class_weight=class_weight)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    grid = GridSearchCV(
        estimator=base,
        param_grid=RANDOM_FOREST_GRID,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    logger.info(
        "  Random Forest best params: %s  (CV F1=%.4f)",
        grid.best_params_, grid.best_score_,
    )
    return grid.best_estimator_


def get_feature_importance(
    model: RandomForestClassifier,
) -> np.ndarray:
    """Return Gini-based feature importances."""
    return model.feature_importances_


def predict(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Return class predictions."""
    return model.predict(X)


def predict_proba(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Return class probability estimates (n_samples × n_classes)."""
    return model.predict_proba(X)
