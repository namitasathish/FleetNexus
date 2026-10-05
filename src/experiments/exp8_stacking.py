# src/experiments/exp8_stacking.py

from src.data.loader import load_splits
from src.data.preprocessing import apply_standard_scaling
from src.models.stacking_ensemble import build_stacking_ensemble
from src.evaluation.metrics import compute_all_metrics, save_metrics, compute_confusion_matrix
from src.visualization.plots import plot_confusion_matrix, plot_roc_curves
import os

RESULTS_DIR = "results/experiment_8"


def run_experiment_8():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    # Combine train + val for stacking (CV handles the internal split)
    import numpy as np
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    X_trainval_sc, _, X_test_sc, _ = apply_standard_scaling(
        X_trainval, X_test, X_test  # scaler fit on trainval
    )

    stacker = build_stacking_ensemble()
    stacker.fit(X_trainval_sc, y_trainval)

    y_pred  = stacker.predict(X_test_sc)
    y_proba = stacker.predict_proba(X_test_sc)
    metrics = compute_all_metrics(y_test, y_pred, y_proba)
    save_metrics(metrics, f"{RESULTS_DIR}/stacking_metrics.csv")

    cm = compute_confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, "RF_XGB_Stacking", os.path.join(RESULTS_DIR, "confusion_matrix_stacking.png"))
    plot_roc_curves(y_test, y_proba, "RF_XGB_Stacking", os.path.join(RESULTS_DIR, "roc_curves_stacking.png"))

    print(f"[Exp 8] Stacking Weighted F1: {metrics['f1_weighted']:.4f} | "
          f"ROC-AUC: {metrics['roc_auc_ovr']:.4f}")
    return metrics
