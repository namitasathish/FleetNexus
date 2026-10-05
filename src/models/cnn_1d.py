# src/models/cnn_1d.py
"""
1D Convolutional Neural Network for vendor compliance risk classification.

Architecture:
  Input: (12, 1)
  Conv1D(64, kernel_size=3, activation='relu', padding='same')
  BatchNormalization()
  MaxPooling1D(pool_size=2)
  Conv1D(128, kernel_size=3, activation='relu', padding='same')
  BatchNormalization()
  GlobalAveragePooling1D()
  Dense(64, activation='relu')
  Dropout(0.4)
  Dense(3, activation='softmax')

Design rationale:
- kernel_size=3 captures local feature triplet interactions
- Two conv blocks with increasing filters (64 → 128) build hierarchical patterns
- GlobalAveragePooling replaces Flatten to reduce overfitting on small datasets
- BatchNormalization stabilises training and acts as light regularisation
- Dropout(0.4) is higher than the MLP (0.3) because the CNN has more parameters
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.config import RANDOM_SEED, N_CLASSES

tf.random.set_seed(RANDOM_SEED)


def build_cnn_1d(
    n_features: int = 12,
    n_classes: int = N_CLASSES,
    learning_rate: float = 0.001,
) -> keras.Model:
    """
    Build and compile the 1D-CNN model.

    Args:
        n_features: Number of input features (default 12)
        n_classes:  Number of output classes (default 3)
        learning_rate: Adam optimiser learning rate

    Returns:
        Compiled Keras Model
    """
    inputs = keras.Input(shape=(n_features, 1), name="feature_input")

    x = layers.Conv1D(64, kernel_size=3, activation="relu",
                      padding="same", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool1")(x)

    x = layers.Conv1D(128, kernel_size=3, activation="relu",
                      padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)

    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.4, name="dropout")(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_1D")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_cnn_callbacks(patience: int = 15) -> list:
    """
    Return standard training callbacks.
    patience is slightly higher than MLP (10) because CNN convergence
    is less smooth on small tabular datasets.
    """
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=0,
        ),
    ]


CNN_TRAIN_PARAMS = {
    "epochs": 120,
    "batch_size": 32,
    "validation_split": 0.0,   # val set passed explicitly
    "verbose": 0,
}
