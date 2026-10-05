"""
Fleet Nexus — Model Factory
==============================

Unified interface for building, training, and evaluating all four models.
Provides a single ``get_model_module()`` function that returns the
appropriate model module based on a string name.
"""

import logging
from types import ModuleType
from typing import Dict

from src.models import (
    logistic_regression,
    mlp_neural_network,
    random_forest,
    xgboost_model,
)

logger = logging.getLogger(__name__)

# Registry mapping model names to their modules
_MODEL_REGISTRY: Dict[str, ModuleType] = {
    "logistic_regression": logistic_regression,
    "random_forest": random_forest,
    "xgboost": xgboost_model,
    "mlp": mlp_neural_network,
}

# Models that require feature scaling (Section 9.3)
MODELS_REQUIRING_SCALING = {"logistic_regression", "mlp"}

# Models that support feature importance extraction
MODELS_WITH_IMPORTANCE = {"random_forest", "xgboost"}


def get_model_module(name: str) -> ModuleType:
    """Return the model module for the given name.

    Parameters
    ----------
    name : str
        One of 'logistic_regression', 'random_forest', 'xgboost', 'mlp'.

    Returns
    -------
    ModuleType
        The model module (has build_model, predict, predict_proba functions).

    Raises
    ------
    ValueError
        If the name is not recognised.
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )
    return _MODEL_REGISTRY[name]


def requires_scaling(name: str) -> bool:
    """Check whether a model requires StandardScaler preprocessing."""
    return name in MODELS_REQUIRING_SCALING


def has_feature_importance(name: str) -> bool:
    """Check whether a model supports feature importance extraction."""
    return name in MODELS_WITH_IMPORTANCE


def list_models():
    """Return a list of all registered model names."""
    return list(_MODEL_REGISTRY.keys())
