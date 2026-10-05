# src/models/cnn_rf_hybrid.py
"""
CNN + Random Forest Hybrid.

Architecture:
1. Train the 1D-CNN on the full training set.
2. Remove the final softmax output layer.
3. Use the CNN as a feature extractor — pass all training samples through
   it to get a (n_samples, 64) embedding from the GlobalAveragePooling layer.
4. Train a Random Forest classifier on these 64-dimensional CNN embeddings.
5. At inference time: X → CNN extractor → 64-dim embedding → RF → class label.

Why this combination?
- The CNN learns non-linear, locally-correlated feature representations.
- The RF then classifies based on these learned representations, which are
  potentially richer than the raw 12 features.
- The RF also provides feature importance over the CNN's 64 latent dimensions,
  which can be analysed to understand which CNN-learned patterns matter most.
- This is architecturally distinct from both the CNN alone and the Voting Ensemble.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier
from src.models.cnn_1d import build_cnn_1d, get_cnn_callbacks, CNN_TRAIN_PARAMS
from src.data.reshape import reshape_for_cnn
from src.config import RANDOM_SEED

tf.random.set_seed(RANDOM_SEED)


class CNNRandomForestHybrid:
    """
    Two-stage CNN + RF hybrid classifier.
    Implements fit() and predict_proba() to match sklearn interface.
    """

    def __init__(
        self,
        n_features: int = 12,
        rf_n_estimators: int = 200,
        rf_max_depth: int = 10,
    ):
        self.n_features = n_features
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self._cnn: keras.Model | None = None
        self._extractor: keras.Model | None = None
        self._rf: RandomForestClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "CNNRandomForestHybrid":
        """
        Stage 1: Train CNN.
        Stage 2: Extract embeddings and train RF.
        """
        # Stage 1 — train CNN
        self._cnn = build_cnn_1d(n_features=self.n_features)
        X_train_3d = reshape_for_cnn(X_train)
        X_val_3d = reshape_for_cnn(X_val)

        self._cnn.fit(
            X_train_3d, y_train,
            validation_data=(X_val_3d, y_val),
            callbacks=get_cnn_callbacks(),
            **CNN_TRAIN_PARAMS,
        )

        # Stage 2 — build feature extractor (output of GAP layer)
        self._extractor = keras.Model(
            inputs=self._cnn.input,
            outputs=self._cnn.get_layer("gap").output,
            name="CNN_extractor",
        )

        # Extract embeddings
        train_embeddings = self._extractor.predict(X_train_3d, verbose=0)
        val_embeddings = self._extractor.predict(X_val_3d, verbose=0)

        # Combine train + val for RF training (RF doesn't need a separate val set)
        all_embeddings = np.vstack([train_embeddings, val_embeddings])
        all_labels = np.concatenate([y_train, y_val])

        # Stage 2 — train RF on CNN embeddings
        self._rf = RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        self._rf.fit(all_embeddings, all_labels)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Extract CNN embeddings then return RF class probabilities."""
        X_3d = reshape_for_cnn(X)
        embeddings = self._extractor.predict(X_3d, verbose=0)
        return self._rf.predict_proba(embeddings)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return np.argmax(self.predict_proba(X), axis=1)
