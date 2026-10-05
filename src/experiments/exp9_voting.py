# src/experiments/exp9_voting.py

from src.data.loader import load_splits
from src.data.preprocessing import apply_standard_scaling
from src.models.voting_ensemble import build_voting_ensemble
from src.evaluation.metrics import compute_all_metrics, save_metrics, compute_confusion_matrix
from src.visualization.plots import plot_confusion_matrix, plot_roc_curves
import os

RESULTS_DIR = "results/experiment_9"


def run_experiment_9():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    
    # Scale features
    X_train_sc, X_val_sc, X_test_sc, scaler = apply_standard_scaling(X_train, X_val, X_test)

    # Build and train the voting ensemble
    # Note: the KerasClassifier internally splits the validation set if validation_split was set,
    # but here we pass X_train and let it train. For true validation tracking during MLP training
    # inside VotingClassifier, we would need to pass fit_params, but scikeras handles basic fitting.
    # To keep things clean, we will just fit on X_train.
    print("[Exp 9] Training Voting Ensemble (RF + XGBoost + MLP)...")
    voter = build_voting_ensemble()
    voter.fit(X_train_sc, y_train)

    y_pred = voter.predict(X_test_sc)
    y_proba = voter.predict_proba(X_test_sc)
    metrics = compute_all_metrics(y_test, y_pred, y_proba)
    save_metrics(metrics, f"{RESULTS_DIR}/voting_metrics.csv")

    cm = compute_confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, "Voting_Ensemble", os.path.join(RESULTS_DIR, "confusion_matrix_voting.png"))
    plot_roc_curves(y_test, y_proba, "Voting_Ensemble", os.path.join(RESULTS_DIR, "roc_curves_voting.png"))

    print(f"[Exp 9] Voting Ensemble Weighted F1: {metrics['f1_weighted']:.4f} | "
          f"ROC-AUC: {metrics['roc_auc_ovr']:.4f}")
    return metrics
