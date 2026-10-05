"""
Fleet Nexus — MLP Neural Network Model
=========================================

Deep learning comparison model (Section 11.4).  A Multi-Layer Perceptron
with two hidden layers, dropout regularisation, and early stopping.

Architecture:
    Input(12) → Dense(64, ReLU) → Dropout(0.3) → Dense(32, ReLU) → Dropout(0.2) → Dense(3, Softmax)

Uses TensorFlow/Keras with Adam optimiser and categorical crossentropy loss.
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.config import MLP_CONFIG, RANDOM_SEED

logger = logging.getLogger(__name__)

# Suppress TensorFlow info/warning logs during import
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def _set_seeds() -> None:
    """Set random seeds for NumPy, TensorFlow, and Python for reproducibility."""
    import random
    import tensorflow as tf

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


def build_model(
    n_features: int = 12,
    n_classes: int = 3,
    config: Optional[Dict[str, Any]] = None,
):
    """Build the MLP architecture described in Section 11.4.

    Parameters
    ----------
    n_features : int
        Number of input features.
    n_classes : int
        Number of output classes.
    config : dict, optional
        Override default MLP configuration.

    Returns
    -------
    tf.keras.Model
        The compiled (but untrained) Keras model.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    _set_seeds()

    cfg = {**MLP_CONFIG}
    if config:
        cfg.update(config)

    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(cfg["layer_sizes"][0], activation=cfg["activation"]),
        layers.Dropout(cfg["dropouts"][0]),
        layers.Dense(cfg["layer_sizes"][1], activation=cfg["activation"]),
        layers.Dropout(cfg["dropouts"][1]),
        layers.Dense(n_classes, activation=cfg["output_activation"]),
    ])

    optimizer = keras.optimizers.Adam(learning_rate=cfg["learning_rate"])

    model.compile(
        optimizer=optimizer,
        loss=cfg["loss"],
        metrics=["accuracy"],
    )

    logger.info("  MLP architecture built: %d → %s → %d",
                n_features, cfg["layer_sizes"], n_classes)

    return model


def train(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
    class_weight: Optional[Dict[int, float]] = None,
) -> dict:
    """Train the MLP with early stopping.

    Parameters
    ----------
    model : tf.keras.Model
        The compiled model.
    X_train : np.ndarray
        Scaled training features.
    y_train : np.ndarray
        Training labels (integer-encoded).
    X_val : np.ndarray
        Scaled validation features.
    y_val : np.ndarray
        Validation labels (integer-encoded).
    config : dict, optional
        Override default training configuration.
    class_weight : dict, optional
        Class weight mapping for training.

    Returns
    -------
    dict
        The training history (loss, accuracy curves per epoch).
    """
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical

    _set_seeds()

    cfg = {**MLP_CONFIG}
    if config:
        cfg.update(config)

    # Convert labels to one-hot for categorical crossentropy
    y_train_cat = to_categorical(y_train, num_classes=3)
    y_val_cat = to_categorical(y_val, num_classes=3)

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor=cfg["early_stop_monitor"],
        patience=cfg["early_stop_patience"],
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=[early_stop],
        class_weight=class_weight,
        verbose=0,
    )

    best_epoch = early_stop.stopped_epoch - cfg["early_stop_patience"] + 1
    if early_stop.stopped_epoch == 0:
        best_epoch = cfg["epochs"]

    logger.info(
        "  MLP training complete — %d epochs, best val_loss at epoch ~%d",
        len(history.history["loss"]), best_epoch,
    )

    return history.history


def predict(model, X: np.ndarray) -> np.ndarray:
    """Return class predictions (argmax of softmax output)."""
    proba = model.predict(X, verbose=0)
    return np.argmax(proba, axis=1)


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Return class probability estimates (n_samples × n_classes)."""
    return model.predict(X, verbose=0)
