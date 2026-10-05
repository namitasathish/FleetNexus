"""
Fleet Nexus — Logistic Regression Model
=========================================

Baseline classifier (Section 11.1).  Uses scikit-learn's LogisticRegression
with multinomial softmax, L2 regularisation, and lbfgs solver.
Hyperparameter C is tuned via GridSearchCV.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    CV_FOLDS,
    LOGISTIC_REGRESSION_GRID,
    LOGISTIC_REGRESSION_PARAMS,
    RANDOM_SEED,
)

logger = logging.getLogger(__name__)


def build_model(
    params: Optional[Dict[str, Any]] = None,
    class_weight: Optional[Any] = None,
) -> LogisticRegression:
    """Instantiate a LogisticRegression model.

    Parameters
    ----------
    params : dict, optional
        Override default parameters.
    class_weight : str or dict, optional
        Class weight specification (e.g. 'balanced' or {0: 1.0, 1: 1.2, 2: 1.5}).

    Returns
    -------
    LogisticRegression
    """
    cfg = {**LOGISTIC_REGRESSION_PARAMS}
    if params:
        cfg.update(params)
    if class_weight is not None:
        cfg["class_weight"] = class_weight
    return LogisticRegression(**cfg)


def train_with_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: Optional[Any] = None,
) -> LogisticRegression:
    """Train with GridSearchCV over the C parameter.

    Parameters
    ----------
    X_train : np.ndarray
        Scaled training features.
    y_train : np.ndarray
        Training labels.
    class_weight : optional
        Class weight specification.

    Returns
    -------
    LogisticRegression
        The best estimator found by grid search.
    """
    base = build_model(class_weight=class_weight)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    grid = GridSearchCV(
        estimator=base,
        param_grid=LOGISTIC_REGRESSION_GRID,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    logger.info(
        "  Logistic Regression best params: %s  (CV F1=%.4f)",
        grid.best_params_, grid.best_score_,
    )
    return grid.best_estimator_


def predict(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Return class predictions."""
    return model.predict(X)


def predict_proba(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Return class probability estimates (n_samples × n_classes)."""
    return model.predict_proba(X)
