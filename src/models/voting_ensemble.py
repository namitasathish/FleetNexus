# src/models/voting_ensemble.py
"""
Soft Voting Ensemble: Random Forest + XGBoost + MLP.

Soft voting averages the class probability outputs of all three models
and assigns the class with the highest average probability.

Why soft voting over hard voting?
- Hard voting counts class votes (1 per model). With 3 models, any tie is
  broken arbitrarily. Soft voting uses full probability distributions and
  is statistically more robust.

Why RF + XGBoost + MLP?
- Three diverse model families: bagging ensemble, boosting ensemble, neural network.
- Each makes errors in different regions of the feature space.
- The average of three diverse, calibrated probability estimates is more
  reliable than any single estimate.

Note: VotingClassifier in scikit-learn does not directly support Keras models.
We use scikeras.wrappers.KerasClassifier to wrap the MLP in a sklearn interface.
"""

from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from xgboost import XGBClassifier
from scikeras.wrappers import KerasClassifier
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf
from src.config import RANDOM_SEED, N_CLASSES

tf.random.set_seed(RANDOM_SEED)


def _build_mlp_for_voting() -> keras.Model:
    """Rebuild the Phase 1 MLP architecture for use inside VotingClassifier."""
    model = keras.Sequential([
        layers.Dense(64, activation="relu", input_shape=(12,)),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(N_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_voting_ensemble() -> VotingClassifier:
    """
    Build the soft voting ensemble.
    """
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )

    mlp = KerasClassifier(
        model=_build_mlp_for_voting,
        epochs=100,
        batch_size=32,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10,
                restore_best_weights=True, verbose=0
            )
        ],
    )

    voter = VotingClassifier(
        estimators=[
            ("random_forest", rf),
            ("xgboost", xgb),
            ("mlp", mlp),
        ],
        voting="soft",
        n_jobs=1,   # must be 1 when Keras model is involved
        verbose=False,
    )
    return voter
