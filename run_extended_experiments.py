# run_extended_experiments.py
"""
Master runner for Fleet Nexus Phase 2 Extended Experiments (6–10).
Run after completing all Phase 1 experiments (run_all_experiments.py).
"""

import argparse
import time
from src.experiments.exp6_cnn_baseline import run_experiment_6
from src.experiments.exp7_cnn_vs_mlp import run_experiment_7
from src.experiments.exp8_stacking import run_experiment_8
from src.experiments.exp9_voting import run_experiment_9
from src.experiments.exp10_tournament import run_experiment_10

EXPERIMENT_MAP = {
    6: ("CNN Baseline", run_experiment_6),
    7: ("CNN vs MLP Head-to-Head", run_experiment_7),
    8: ("RF + XGBoost Stacking", run_experiment_8),
    9: ("Voting Ensemble Tournament", run_experiment_9),
    10: ("Final Model Tournament", None),  # handled separately
}


def main():
    parser = argparse.ArgumentParser(
        description="Fleet Nexus Phase 2 Experiment Runner"
    )
    parser.add_argument(
        "--exp", nargs="+", type=int,
        default=[6, 7, 8, 9, 10],
        help="Experiment numbers to run (6–10). Default: all."
    )
    args = parser.parse_args()

    phase2_results = {}
    total_start = time.time()

    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info/warnings

    for exp_num in args.exp:
        if exp_num not in EXPERIMENT_MAP:
            print(f"[WARN] Unknown experiment number: {exp_num}. Skipping.")
            continue

        name, runner = EXPERIMENT_MAP[exp_num]
        print(f"\n{'='*60}")
        print(f"  Running Experiment {exp_num}: {name}")
        print(f"{'='*60}")

        start = time.time()
        if exp_num < 10 and runner is not None:
            # Reformat metrics dictionary if needed to match what Exp10 expects
            metrics = runner()
            phase2_results[name] = metrics
        elif exp_num == 10:
            # Load Phase 1 results from CSV and combine with Phase 2
            import pandas as pd
            try:
                p1 = pd.read_csv("results/all_experiments_summary.csv")
                # Ensure the CSV format matches the dict format
                phase1_results = {}
                for _, row in p1[p1["experiment"] == 1].iterrows():
                    m_name = row["condition"]
                    metrics_dict = row.to_dict()
                    # Reconstruct class specific metrics from the flat CSV structure
                    metrics_dict["class_recall"] = {2: row.get("recall_class_2", row.get("At-Risk Recall (Class 2)", 0))}
                    metrics_dict["class_precision"] = {2: row.get("precision_class_2", row.get("At-Risk Precision (Class 2)", 0))}
                    metrics_dict["class_f1"] = {2: row.get("f1_class_2", row.get("At-Risk F1 (Class 2)", 0))}
                    phase1_results[m_name] = metrics_dict
            except FileNotFoundError:
                print("[ERROR] Phase 1 results not found at results/all_experiments_summary.csv")
                print("Run Phase 1 first using: python3 run_all_experiments.py")
                phase1_results = {}

            # Also ensure phase2_results are properly structured
            formatted_phase2 = {}
            for m_name, m_dict in phase2_results.items():
                if isinstance(m_dict, dict):
                    # For Exp 7 which returns multiple models in one run
                    if "f1_weighted" not in m_dict and isinstance(list(m_dict.values())[0], dict):
                        for sub_name, sub_dict in m_dict.items():
                            formatted_phase2[sub_name] = sub_dict
                    else:
                        formatted_phase2[m_name] = m_dict

            run_experiment_10(phase1_results, formatted_phase2)

        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.1f}s")

    total = time.time() - total_start
    print(f"\nAll Phase 2 experiments completed in {total:.1f}s")


if __name__ == "__main__":
    main()
