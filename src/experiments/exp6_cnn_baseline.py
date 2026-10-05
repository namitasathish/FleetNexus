# src/experiments/exp6_cnn_baseline.py

from src.data.loader import load_splits
from src.data.preprocessing import apply_standard_scaling
from src.data.reshape import reshape_for_cnn
from src.models.cnn_1d import build_cnn_1d, get_cnn_callbacks, CNN_TRAIN_PARAMS
from src.evaluation.metrics import compute_all_metrics, save_metrics, compute_confusion_matrix
from src.visualization.plots import (
    plot_confusion_matrix, plot_roc_curves,
    plot_training_curves
)
import os

RESULTS_DIR = "results/experiment_6"


def run_experiment_6():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load and scale (same scaler as Phase 1 — fit on train only)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    X_train_sc, X_val_sc, X_test_sc, scaler = apply_standard_scaling(
        X_train, X_val, X_test
    )

    # Reshape to (n, 12, 1) for CNN
    X_train_3d = reshape_for_cnn(X_train_sc)
    X_val_3d   = reshape_for_cnn(X_val_sc)
    X_test_3d  = reshape_for_cnn(X_test_sc)

    # Build and train
    model = build_cnn_1d(n_features=12)
    history = model.fit(
        X_train_3d, y_train,
        validation_data=(X_val_3d, y_val),
        callbacks=get_cnn_callbacks(),
        **CNN_TRAIN_PARAMS,
    )

    # Evaluate
    y_pred = model.predict(X_test_3d).argmax(axis=1)
    y_proba = model.predict(X_test_3d)
    metrics = compute_all_metrics(y_test, y_pred, y_proba)
    save_metrics(metrics, f"{RESULTS_DIR}/cnn_metrics.csv")

    # Plots
    cm = compute_confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, "CNN_1D", os.path.join(RESULTS_DIR, "confusion_matrix_cnn_1d.png"))
    plot_roc_curves(y_test, y_proba, "CNN_1D", os.path.join(RESULTS_DIR, "roc_curves_cnn_1d.png"))
    plot_training_curves(history.history, os.path.join(RESULTS_DIR, "training_curves_cnn_1d.png"))

    print(f"[Exp 6] CNN Weighted F1: {metrics['f1_weighted']:.4f} | "
          f"ROC-AUC: {metrics['roc_auc_ovr']:.4f}")
    return metrics
