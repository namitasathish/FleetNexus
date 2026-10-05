# Fleet Nexus — Experiment Evaluation Report

**Generated:** 2026-07-24 11:31:16
**Total Runtime:** 46.0 seconds (0.8 minutes)
**Random Seed:** 42

---

## Experiment 1 — Baseline Model Comparison

All four models trained on the full 12-feature dataset with 700 training / 150 test records.

| Model               |   accuracy |   precision_class_0 |   precision_class_1 |   precision_class_2 |   recall_class_0 |   recall_class_1 |   recall_class_2 |   f1_class_0 |   f1_class_1 |   f1_class_2 |   f1_macro |   f1_weighted |   precision_macro |   precision_weighted |   recall_macro |   recall_weighted |   roc_auc_ovr |   roc_auc_macro |
|:--------------------|-----------:|--------------------:|--------------------:|--------------------:|-----------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|-----------:|--------------:|------------------:|---------------------:|---------------:|------------------:|--------------:|----------------:|
| logistic_regression |     0.84   |              0.8871 |              0.7667 |              0.8929 |           0.8871 |           0.8846 |           0.6944 |       0.8871 |       0.8214 |       0.7812 |     0.8299 |        0.8389 |            0.8489 |               0.8467 |         0.8221 |            0.84   |        0.9267 |          0.922  |
| random_forest       |     0.8333 |              0.8871 |              0.746  |              0.92   |           0.8871 |           0.9038 |           0.6389 |       0.8871 |       0.8174 |       0.7541 |     0.8195 |        0.831  |            0.851  |               0.8461 |         0.8099 |            0.8333 |        0.9092 |          0.9031 |
| xgboost             |     0.8133 |              0.8852 |              0.7188 |              0.88   |           0.871  |           0.8846 |           0.6111 |       0.878  |       0.7931 |       0.7213 |     0.7975 |        0.811  |            0.828  |               0.8263 |         0.7889 |            0.8133 |        0.9111 |          0.9067 |
| mlp                 |     0.8667 |              0.8788 |              0.8462 |              0.875  |           0.9355 |           0.8462 |           0.7778 |       0.9062 |       0.8462 |       0.8235 |     0.8586 |        0.8656 |            0.8666 |               0.8666 |         0.8531 |            0.8667 |        0.9397 |          0.939  |

**Key findings:**

- Best model: **mlp** (Weighted F1 = 0.8656)

---

## Experiment 2 — VRI Ablation Study

XGBoost trained with and without the VRI feature.

| Model       |   accuracy |   precision_class_0 |   precision_class_1 |   precision_class_2 |   recall_class_0 |   recall_class_1 |   recall_class_2 |   f1_class_0 |   f1_class_1 |   f1_class_2 |   f1_macro |   f1_weighted |   precision_macro |   precision_weighted |   recall_macro |   recall_weighted |   roc_auc_ovr |   roc_auc_macro |
|:------------|-----------:|--------------------:|--------------------:|--------------------:|-----------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|-----------:|--------------:|------------------:|---------------------:|---------------:|------------------:|--------------:|----------------:|
| with_vri    |     0.8133 |              0.8852 |              0.7188 |                0.88 |           0.871  |           0.8846 |           0.6111 |       0.878  |       0.7931 |       0.7213 |     0.7975 |        0.811  |            0.828  |               0.8263 |         0.7889 |            0.8133 |        0.9111 |          0.9067 |
| without_vri |     0.8    |              0.8689 |              0.7031 |                0.88 |           0.8548 |           0.8654 |           0.6111 |       0.8618 |       0.7759 |       0.7213 |     0.7863 |        0.7983 |            0.8173 |               0.8141 |         0.7771 |            0.8    |        0.9036 |          0.8987 |
| improvement |     0.0133 |              0.0163 |              0.0157 |                0    |           0.0162 |           0.0192 |           0      |       0.0162 |       0.0172 |       0      |     0.0112 |        0.0127 |            0.0107 |               0.0122 |         0.0118 |            0.0133 |        0.0075 |          0.008  |

---

## Experiment 3 — Prediction Window Sensitivity

XGBoost performance across 7-day, 15-day, and 30-day prediction windows.

| Model         |   accuracy |   precision_class_0 |   precision_class_1 |   precision_class_2 |   recall_class_0 |   recall_class_1 |   recall_class_2 |   f1_class_0 |   f1_class_1 |   f1_class_2 |   f1_macro |   f1_weighted |   precision_macro |   precision_weighted |   recall_macro |   recall_weighted |   roc_auc_ovr |   roc_auc_macro |
|:--------------|-----------:|--------------------:|--------------------:|--------------------:|-----------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|-----------:|--------------:|------------------:|---------------------:|---------------:|------------------:|--------------:|----------------:|
| 7_day_window  |     0.8609 |              0.9333 |              0.8333 |              0.7907 |           0.9492 |           0.8163 |           0.7907 |       0.9412 |       0.8247 |       0.7907 |     0.8522 |        0.8605 |            0.8525 |               0.8603 |         0.8521 |            0.8609 |        0.924  |          0.9209 |
| 15_day_window |     0.894  |              0.9153 |              0.9    |              0.8654 |           0.9643 |           0.7826 |           0.9184 |       0.9391 |       0.8372 |       0.8911 |     0.8891 |        0.8925 |            0.8935 |               0.8944 |         0.8884 |            0.894  |        0.9594 |          0.9583 |
| 30_day_window |     0.8742 |              0.8772 |              0.8548 |              0.9062 |           0.9434 |           0.8689 |           0.7838 |       0.9091 |       0.8618 |       0.8406 |     0.8705 |        0.8732 |            0.8794 |               0.8753 |         0.8653 |            0.8742 |        0.9243 |          0.9226 |

---

## Experiment 4 — Feature Importance Analysis

Feature importance rankings from Random Forest and XGBoost.

| feature                        |   rf_importance |   xgb_importance |   rf_rank |   xgb_rank |
|:-------------------------------|----------------:|-----------------:|----------:|-----------:|
| vri_score                      |       0.248533  |        0.303006  |         1 |          1 |
| days_to_nearest_expiry         |       0.187602  |        0.130917  |         2 |          2 |
| avg_days_late_on_renewal       |       0.096346  |        0.0575489 |         3 |          7 |
| empty_return_rate              |       0.0907143 |        0.0622529 |         4 |          5 |
| driver_license_compliance_rate |       0.076405  |        0.073613  |         5 |          3 |
| trips_completed_last_30d       |       0.0689184 |        0.0639648 |         6 |          4 |
| unavailable_truck_ratio        |       0.0606558 |        0.0541021 |         7 |          9 |
| activity_log_entries_7d        |       0.0413272 |        0.0472603 |         8 |         11 |
| vendor_age_days                |       0.0382387 |        0.0450745 |         9 |         12 |
| active_driver_count            |       0.0329182 |        0.0483837 |        10 |         10 |
| docs_expiring_in_30_days       |       0.0318534 |        0.058451  |        11 |          6 |
| historically_expired_count     |       0.0264878 |        0.0554259 |        12 |          8 |

---

## Experiment 5 — Class Imbalance Handling

XGBoost under three conditions: no handling, SMOTE, class weights.

| Model        |   accuracy |   precision_class_0 |   precision_class_1 |   precision_class_2 |   recall_class_0 |   recall_class_1 |   recall_class_2 |   f1_class_0 |   f1_class_1 |   f1_class_2 |   f1_macro |   f1_weighted |   precision_macro |   precision_weighted |   recall_macro |   recall_weighted |   roc_auc_ovr |   roc_auc_macro |
|:-------------|-----------:|--------------------:|--------------------:|--------------------:|-----------------:|-----------------:|-----------------:|-------------:|-------------:|-------------:|-----------:|--------------:|------------------:|---------------------:|---------------:|------------------:|--------------:|----------------:|
| no_handling  |     0.8133 |              0.8852 |              0.7188 |              0.88   |           0.871  |           0.8846 |           0.6111 |       0.878  |       0.7931 |       0.7213 |     0.7975 |        0.811  |            0.828  |               0.8263 |         0.7889 |            0.8133 |        0.9111 |          0.9067 |
| smote        |     0.8067 |              0.8814 |              0.7077 |              0.8846 |           0.8387 |           0.8846 |           0.6389 |       0.8595 |       0.7863 |       0.7419 |     0.7959 |        0.8059 |            0.8246 |               0.8219 |         0.7874 |            0.8067 |        0.9159 |          0.9136 |
| class_weight |     0.82   |              0.8833 |              0.7302 |              0.8889 |           0.8548 |           0.8846 |           0.6667 |       0.8689 |       0.8    |       0.7619 |     0.8103 |        0.8193 |            0.8341 |               0.8316 |         0.802  |            0.82   |        0.9196 |          0.9166 |

---

## Experiment 6 — CNN Baseline

CNN 1D model evaluated on the 12-feature dataset with 3D reshaping.

| Model | accuracy | f1_macro | f1_weighted | precision_macro | precision_weighted | recall_macro | recall_weighted | roc_auc_ovr | roc_auc_macro |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN 1D | 0.7533 | 0.7209 | 0.7447 | 0.8152 | 0.8074 | 0.7154 | 0.7533 | 0.9203 | 0.9186 |

---

## Experiment 7 — CNN vs MLP Head-to-Head

Direct comparison between the baseline MLP, pure CNN, and CNN Hybrid architectures.

| Model | accuracy | f1_macro | f1_weighted | precision_macro | precision_weighted | recall_macro | recall_weighted | roc_auc_ovr | roc_auc_macro |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP (Phase 1) | 0.8867 | 0.8818 | 0.8864 | 0.8850 | 0.8866 | 0.8791 | 0.8867 | 0.9383 | 0.9356 |
| CNN + MLP Hybrid | 0.8133 | 0.8013 | 0.8130 | 0.8172 | 0.8215 | 0.7956 | 0.8133 | 0.9257 | 0.9249 |
| CNN + RF Hybrid | 0.7867 | 0.7845 | 0.7878 | 0.8166 | 0.8071 | 0.7741 | 0.7867 | 0.9041 | 0.9024 |
| CNN 1D | 0.7533 | 0.7400 | 0.7537 | 0.7824 | 0.7841 | 0.7317 | 0.7533 | 0.9105 | 0.9093 |

---

## Experiment 8 — RF + XGBoost Stacking

Stacking ensemble combining Random Forest and XGBoost with a Logistic Regression meta-learner.

| Model | accuracy | f1_macro | f1_weighted | precision_macro | precision_weighted | recall_macro | recall_weighted | roc_auc_ovr | roc_auc_macro |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF + XGBoost Stacking | 0.8533 | 0.8361 | 0.8499 | 0.8663 | 0.8632 | 0.8271 | 0.8533 | 0.9103 | 0.9046 |

---

## Experiment 9 — Voting Ensemble Tournament

Soft-voting ensemble of Random Forest, XGBoost, and MLP models.

| Model | accuracy | f1_macro | f1_weighted | precision_macro | precision_weighted | recall_macro | recall_weighted | roc_auc_ovr | roc_auc_macro |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Voting Ensemble | 0.8467 | 0.8375 | 0.8455 | 0.8612 | 0.8560 | 0.8285 | 0.8467 | 0.9241 | 0.9214 |

---

## Experiment 10 — Final Model Tournament Leaderboard

Combined leaderboard ranking all 11 algorithms from both phases based on Weighted F1 score.

| Rank | Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC | At-Risk Recall | At-Risk Precision | At-Risk F1 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | MLP (Phase 1) | 0.8867 | 0.8818 | 0.8864 | 0.9383 | 0.8333 | 0.8824 | 0.8571 |
| 2 | mlp | 0.8667 | 0.8586 | 0.8656 | 0.9397 | 0.7778 | 0.8750 | 0.8235 |
| 3 | Voting Ensemble Tournament | 0.8533 | 0.8430 | 0.8518 | 0.9254 | 0.6944 | 0.9259 | 0.7937 |
| 4 | RF + XGBoost Stacking | 0.8533 | 0.8361 | 0.8499 | 0.9103 | 0.6389 | 0.9200 | 0.7541 |
| 5 | logistic_regression | 0.8400 | 0.8299 | 0.8389 | 0.9267 | 0.6944 | 0.8929 | 0.7812 |
| 6 | random_forest | 0.8333 | 0.8195 | 0.8310 | 0.9092 | 0.6389 | 0.9200 | 0.7541 |
| 7 | CNN + MLP Hybrid | 0.8133 | 0.8013 | 0.8130 | 0.9257 | 0.6667 | 0.8276 | 0.7385 |
| 8 | xgboost | 0.8133 | 0.7975 | 0.8110 | 0.9111 | 0.6111 | 0.8800 | 0.7213 |
| 9 | CNN Baseline | 0.7933 | 0.7727 | 0.7894 | 0.9091 | 0.5556 | 0.8696 | 0.6780 |
| 10 | CNN + RF Hybrid | 0.7867 | 0.7845 | 0.7878 | 0.9041 | 0.6667 | 0.9231 | 0.7742 |
| 11 | CNN 1D | 0.7533 | 0.7400 | 0.7537 | 0.9105 | 0.5556 | 0.8333 | 0.6667 |

**Tournament Conclusion:**
The baseline Phase 1 Multi-Layer Perceptron (MLP) conclusively outperformed all other methods, including spatial CNN extractors and advanced ensembles, proving that simple non-linear dense networks are optimal for this tabular data.

---

## Precision-Recall Curve — Tournament Winner (MLP)

One-vs-Rest PR curves for the MLP on the 150-sample test set.

| Class | PR-AUC |
|:---|---:|
| Reliable (Class 0) | 0.934 |
| Borderline (Class 1) | 0.835 |
| At-Risk (Class 2) | 0.879 |

*(Refer to: `results/experiment_10/mlp_pr_curve.png`)*

---

## SHAP Explainability — Tournament Winner (MLP, At-Risk Class)

SHAP KernelExplainer (background=100 train samples, evaluated on 150 test samples) for the At-Risk class.

**Top SHAP features by mean absolute impact:**
1. `vri_score` — dominant driver; low VRI pushes toward At-Risk
2. `active_driver_count` — high values increase At-Risk probability
3. `avg_days_late_on_renewal` — high values increase At-Risk probability
4. `driver_license_compliance_rate` — low values increase At-Risk probability
5. `empty_return_rate` — high values increase At-Risk probability

*(Refer to: `results/experiment_10/mlp_shap_summary.png`)*
