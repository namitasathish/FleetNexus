# src/models/cnn_mlp_hybrid.py
"""
CNN + MLP Hybrid model for vendor compliance risk classification.

Architecture:
  The model has two parallel input paths that are merged before the output:

  Path A — CNN branch (learns local feature patterns):
    Input: (12, 1)
    Conv1D(64, kernel_size=3, relu, padding=same)
    BatchNormalization()
    MaxPooling1D(2)
    GlobalAveragePooling1D()
    → CNN embedding: (64,)

  Path B — MLP branch (learns global feature relationships):
    Input: (12,)
    Dense(64, relu)
    Dropout(0.3)
    Dense(32, relu)
    → MLP embedding: (32,)

  Merge: Concatenate([CNN_embedding, MLP_embedding]) → (96,)
    Dense(64, relu)
    Dropout(0.3)
    Dense(3, softmax)

Design rationale:
- CNN captures local feature interactions (e.g. document block triplets)
- MLP captures global cross-feature relationships (e.g. VRI + trip rate interaction)
- Concatenation lets the final classifier use both types of learned representations
- This hybrid is the most architecturally novel model in the paper
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.config import RANDOM_SEED, N_CLASSES

tf.random.set_seed(RANDOM_SEED)


def build_cnn_mlp_hybrid(
    n_features: int = 12,
    n_classes: int = N_CLASSES,
    learning_rate: float = 0.001,
) -> keras.Model:
    """
    Build and compile the CNN + MLP hybrid model.
    """
    # CNN branch — takes (12, 1) input
    cnn_input = keras.Input(shape=(n_features, 1), name="cnn_input")
    cx = layers.Conv1D(64, kernel_size=3, activation="relu",
                       padding="same", name="cnn_conv")(cnn_input)
    cx = layers.BatchNormalization(name="cnn_bn")(cx)
    cx = layers.MaxPooling1D(pool_size=2, name="cnn_pool")(cx)
    cx = layers.GlobalAveragePooling1D(name="cnn_gap")(cx)

    # MLP branch — takes (12,) flat input
    mlp_input = keras.Input(shape=(n_features,), name="mlp_input")
    mx = layers.Dense(64, activation="relu", name="mlp_dense1")(mlp_input)
    mx = layers.Dropout(0.3, name="mlp_drop1")(mx)
    mx = layers.Dense(32, activation="relu", name="mlp_dense2")(mx)

    # Merge branches
    merged = layers.Concatenate(name="merge")([cx, mx])
    out = layers.Dense(64, activation="relu", name="fusion_dense")(merged)
    out = layers.Dropout(0.3, name="fusion_drop")(out)
    outputs = layers.Dense(n_classes, activation="softmax", name="output")(out)

    model = keras.Model(
        inputs=[cnn_input, mlp_input],
        outputs=outputs,
        name="CNN_MLP_Hybrid"
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
