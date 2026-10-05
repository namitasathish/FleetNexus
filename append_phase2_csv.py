import pandas as pd
import os

summary_path = "results/all_experiments_summary.csv"
df_summary = pd.read_csv(summary_path)

new_rows = []

# Exp 6
exp6 = pd.read_csv("results/experiment_6/cnn_metrics.csv")
for _, row in exp6.iterrows():
    row_dict = row.to_dict()
    row_dict["experiment"] = 6
    row_dict["condition"] = "CNN 1D"
    new_rows.append(row_dict)

# Exp 7
exp7 = pd.read_csv("results/experiment_7/model_comparison.csv")
for _, row in exp7.iterrows():
    row_dict = row.to_dict()
    row_dict["experiment"] = 7
    row_dict["condition"] = row_dict.pop("model")
    new_rows.append(row_dict)

# Exp 8
exp8 = pd.read_csv("results/experiment_8/stacking_metrics.csv")
for _, row in exp8.iterrows():
    row_dict = row.to_dict()
    row_dict["experiment"] = 8
    row_dict["condition"] = "RF + XGBoost Stacking"
    new_rows.append(row_dict)

# Exp 9
exp9 = pd.read_csv("results/experiment_9/voting_metrics.csv")
for _, row in exp9.iterrows():
    row_dict = row.to_dict()
    row_dict["experiment"] = 9
    row_dict["condition"] = "Voting Ensemble"
    new_rows.append(row_dict)

# Note: Exp 10 is a tournament table, which has a different schema. We'll add it by translating its columns.
exp10 = pd.read_csv("results/experiment_10/final_tournament_table.csv")
for _, row in exp10.iterrows():
    row_dict = {
        "experiment": 10,
        "condition": row["Model"],
        "accuracy": row["Accuracy"],
        "f1_macro": row["Macro F1"],
        "f1_weighted": row["Weighted F1"],
        "roc_auc_ovr": row["ROC-AUC"],
        "recall_class_2": row["At-Risk Recall (Class 2)"],
        "precision_class_2": row["At-Risk Precision (Class 2)"],
        "f1_class_2": row["At-Risk F1 (Class 2)"],
        # Add rank as a special condition or just ignore it since all_experiments doesn't have rank
    }
    new_rows.append(row_dict)

df_new = pd.DataFrame(new_rows)
df_combined = pd.concat([df_summary, df_new], ignore_index=True)

# Save it back
df_combined.to_csv(summary_path, index=False)
print("Successfully appended Phase 2 to all_experiments_summary.csv")
