# src/experiments/exp10_tournament.py

def run_experiment_10(phase1_results: dict, phase2_results: dict):
    """
    Consolidate all model results into a final tournament table.

    Args:
        phase1_results: dict mapping model name → metrics dict (from Phase 1)
        phase2_results: dict mapping model name → metrics dict (from Phase 2)
    """
    import pandas as pd
    import os

    RESULTS_DIR = "results/experiment_10"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {**phase1_results, **phase2_results}
    rows = []
    for model_name, metrics in all_results.items():
        rows.append({
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Macro F1": metrics.get("f1_macro", metrics.get("macro_f1", 0.0)),
            "Weighted F1": metrics.get("f1_weighted", metrics.get("weighted_f1", 0.0)),
            "ROC-AUC": metrics.get("roc_auc_ovr", metrics.get("roc_auc", 0.0)),
            "At-Risk Recall (Class 2)": metrics.get("recall_class_2", metrics.get("class_recall", {}).get(2, 0.0)),
            "At-Risk Precision (Class 2)": metrics.get("precision_class_2", metrics.get("class_precision", {}).get(2, 0.0)),
            "At-Risk F1 (Class 2)": metrics.get("f1_class_2", metrics.get("class_f1", {}).get(2, 0.0)),
        })

    df = pd.DataFrame(rows).sort_values("Weighted F1", ascending=False)
    df["Rank"] = range(1, len(df) + 1)
    df.to_csv(f"{RESULTS_DIR}/final_tournament_table.csv", index=False)

    winner = df.iloc[0]["Model"]
    print(f"\n{'='*60}")
    print(f"  TOURNAMENT WINNER: {winner}")
    print(f"  Weighted F1: {df.iloc[0]['Weighted F1']:.4f}")
    print(f"  ROC-AUC:     {df.iloc[0]['ROC-AUC']:.4f}")
    print(f"  At-Risk Recall: {df.iloc[0]['At-Risk Recall (Class 2)']:.4f}")
    print(f"{'='*60}\n")

    # --- Train the Tournament Winner (MLP) for PR Curve and SHAP ---
    if winner.startswith("MLP") or winner == "mlp":
        print("\n[Exp 10] Training Tournament Winner (MLP) for advanced analytics...")
        from src.data.loader import load_splits
        from src.data.preprocessing import apply_standard_scaling, compute_balanced_class_weights
        from src.models.mlp_neural_network import build_model as build_mlp
        import tensorflow as tf
        from tensorflow.keras.utils import to_categorical
        from sklearn.metrics import precision_recall_curve, auc
        from sklearn.preprocessing import label_binarize
        import matplotlib.pyplot as plt
        import shap
        import warnings
        
        # Suppress SHAP/TF warnings for clean output
        warnings.filterwarnings("ignore")
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
        X_train_sc, X_val_sc, X_test_sc, scaler = apply_standard_scaling(X_train, X_val, X_test)
        
        y_train_cat = to_categorical(y_train, num_classes=3)
        y_val_cat = to_categorical(y_val, num_classes=3)
        
        class_weights_series = compute_balanced_class_weights(y_train)
        keras_class_weights = {k: v for k, v in class_weights_series.items()}
        
        mlp_model = build_mlp(n_features=12, n_classes=3)
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=0
        )
        mlp_model.fit(
            X_train_sc, y_train_cat,
            validation_data=(X_val_sc, y_val_cat),
            epochs=100, batch_size=32,
            callbacks=[early_stop],
            class_weight=keras_class_weights,
            verbose=0
        )
        
        y_proba = mlp_model.predict(X_test_sc, verbose=0)
        
        # 1. PR Curve
        print("[Exp 10] Generating Precision-Recall Curve...")
        y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
        fig, ax = plt.subplots(figsize=(8, 5))

        for i, class_name in enumerate(['Reliable', 'Borderline', 'At-Risk']):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
            pr_auc = auc(recall, precision)
            ax.plot(recall, precision, label=f'{class_name} (AUC={pr_auc:.3f})')

        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('MLP — Precision-Recall Curves (Fleet Nexus, n=150)')
        ax.legend()
        plt.savefig(f'{RESULTS_DIR}/mlp_pr_curve.png', dpi=300)
        plt.close(fig)
        
        # 2. SHAP Summary Plot
        print("[Exp 10] Generating SHAP Summary Plot (this may take a moment)...")
        # Ensure we wrap the predict method to suppress output and return standard array
        def model_predict(x):
            return mlp_model.predict(x, verbose=0)
            
        explainer = shap.KernelExplainer(model_predict, shap.sample(X_train_sc, 100))
        shap_values = explainer.shap_values(X_test_sc)
        
        from src.config import FEATURE_COLUMNS
        feature_names = FEATURE_COLUMNS
        
        plt.figure(figsize=(10, 6))
        # KernelExplainer returns a list of arrays for multi-class (one per class).
        # We want Class 2 (At-Risk) SHAP values.
        if isinstance(shap_values, list):
            sv_at_risk = shap_values[2]
        elif hasattr(shap_values, 'shape') and len(shap_values.shape) == 3:
            sv_at_risk = shap_values[:, :, 2]
        else:
            sv_at_risk = shap_values
        
        shap.summary_plot(sv_at_risk,
                          X_test_sc,
                          feature_names=feature_names,
                          show=False)
        plt.title('SHAP Feature Importance — At-Risk Class (MLP)')
        plt.savefig(f'{RESULTS_DIR}/mlp_shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("[Exp 10] PR Curve and SHAP visualisations successfully saved.")

    return df, winner
