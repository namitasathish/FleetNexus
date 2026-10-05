# src/experiments/exp7_cnn_vs_mlp.py

import os
import pandas as pd
from src.data.loader import load_splits
from src.data.preprocessing import apply_standard_scaling, compute_balanced_class_weights
from src.data.reshape import reshape_for_cnn

from src.models.mlp_neural_network import build_model as build_mlp
from src.models.cnn_1d import build_cnn_1d, get_cnn_callbacks, CNN_TRAIN_PARAMS
from src.models.cnn_mlp_hybrid import build_cnn_mlp_hybrid
from src.models.cnn_rf_hybrid import CNNRandomForestHybrid

from src.evaluation.metrics import compute_all_metrics, save_metrics, compute_confusion_matrix
from src.visualization.plots import plot_model_comparison, plot_confusion_matrix

import tensorflow as tf
from tensorflow.keras.utils import to_categorical

RESULTS_DIR = "results/experiment_7"

def run_experiment_7():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load and scale data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    X_train_sc, X_val_sc, X_test_sc, scaler = apply_standard_scaling(X_train, X_val, X_test)

    # 2. Reshape for CNN
    X_train_3d = reshape_for_cnn(X_train_sc)
    X_val_3d   = reshape_for_cnn(X_val_sc)
    X_test_3d  = reshape_for_cnn(X_test_sc)

    # Convert labels for Keras crossentropy (if needed)
    y_train_cat = to_categorical(y_train, num_classes=3)
    y_val_cat = to_categorical(y_val, num_classes=3)

    # Compute class weights (using dict for Keras)
    class_weights_series = compute_balanced_class_weights(y_train)
    keras_class_weights = {k: v for k, v in class_weights_series.items()}

    results = {}

    # --- 1. Phase 1 MLP ---
    print("\n[Exp 7] Training Phase 1 MLP...")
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
    mlp_pred = mlp_model.predict(X_test_sc, verbose=0).argmax(axis=1)
    mlp_proba = mlp_model.predict(X_test_sc, verbose=0)
    results["MLP (Phase 1)"] = compute_all_metrics(y_test, mlp_pred, mlp_proba)
    plot_confusion_matrix(
        compute_confusion_matrix(y_test, mlp_pred),
        "MLP (Phase 1)",
        os.path.join(RESULTS_DIR, "confusion_matrix_mlp_phase1.png")
    )

    # --- 2. CNN 1D ---
    print("[Exp 7] Training CNN 1D...")
    cnn_model = build_cnn_1d(n_features=12)
    cnn_model.fit(
        X_train_3d, y_train,
        validation_data=(X_val_3d, y_val),
        callbacks=get_cnn_callbacks(),
        class_weight=keras_class_weights,
        **CNN_TRAIN_PARAMS
    )
    cnn_pred = cnn_model.predict(X_test_3d, verbose=0).argmax(axis=1)
    cnn_proba = cnn_model.predict(X_test_3d, verbose=0)
    results["CNN 1D"] = compute_all_metrics(y_test, cnn_pred, cnn_proba)
    plot_confusion_matrix(
        compute_confusion_matrix(y_test, cnn_pred),
        "CNN 1D",
        os.path.join(RESULTS_DIR, "confusion_matrix_cnn_1d.png")
    )

    # --- 3. CNN + MLP Hybrid ---
    print("[Exp 7] Training CNN+MLP Hybrid...")
    hybrid_mlp = build_cnn_mlp_hybrid(n_features=12)
    hybrid_mlp.fit(
        [X_train_3d, X_train_sc], y_train,
        validation_data=([X_val_3d, X_val_sc], y_val),
        callbacks=get_cnn_callbacks(),
        class_weight=keras_class_weights,
        **CNN_TRAIN_PARAMS
    )
    hybrid_mlp_pred = hybrid_mlp.predict([X_test_3d, X_test_sc], verbose=0).argmax(axis=1)
    hybrid_mlp_proba = hybrid_mlp.predict([X_test_3d, X_test_sc], verbose=0)
    results["CNN + MLP Hybrid"] = compute_all_metrics(y_test, hybrid_mlp_pred, hybrid_mlp_proba)
    plot_confusion_matrix(
        compute_confusion_matrix(y_test, hybrid_mlp_pred),
        "CNN + MLP Hybrid",
        os.path.join(RESULTS_DIR, "confusion_matrix_cnn_mlp.png")
    )

    # --- 4. CNN + RF Hybrid ---
    print("[Exp 7] Training CNN+RF Hybrid...")
    hybrid_rf = CNNRandomForestHybrid(n_features=12)
    # RF hybrid handles its own CNN training inside fit()
    hybrid_rf.fit(X_train_sc, y_train, X_val_sc, y_val)
    hybrid_rf_pred = hybrid_rf.predict(X_test_sc)
    hybrid_rf_proba = hybrid_rf.predict_proba(X_test_sc)
    results["CNN + RF Hybrid"] = compute_all_metrics(y_test, hybrid_rf_pred, hybrid_rf_proba)
    plot_confusion_matrix(
        compute_confusion_matrix(y_test, hybrid_rf_pred),
        "CNN + RF Hybrid",
        os.path.join(RESULTS_DIR, "confusion_matrix_cnn_rf.png")
    )

    # --- Save and Plot Results ---
    df_rows = []
    for name, metrics in results.items():
        metrics_dict = {"model": name}
        metrics_dict.update(metrics)
        # Metrics are already flattened, no need to pop
        df_rows.append(metrics_dict)
    
    df = pd.DataFrame(df_rows)
    df.to_csv(f"{RESULTS_DIR}/model_comparison.csv", index=False)

    # Re-package metrics for the plotting function
    plot_model_comparison(df.set_index("model"), os.path.join(RESULTS_DIR, "cnn_vs_mlp_comparison.png"))

    print("\n[Exp 7] Results Summary (Weighted F1):")
    for name, metrics in results.items():
        print(f"  {name:20s}: {metrics['f1_weighted']:.4f}")

    return results
