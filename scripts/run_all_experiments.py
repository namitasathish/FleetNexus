#!/usr/bin/env python3
"""
Fleet Nexus — Master Experiment Runner
========================================

Executes all five experiments sequentially and generates a final
consolidated summary report.

Usage:
    python run_all_experiments.py              # Run all experiments
    python run_all_experiments.py --exp 1      # Run only Experiment 1
    python run_all_experiments.py --exp 1 2 4  # Run experiments 1, 2, and 4

All results are saved to: project/results/
"""

import argparse
import logging
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, RESULTS_DIR, ensure_directories


def setup_logging() -> logging.Logger:
    """Configure logging to both console and file."""
    ensure_directories()

    log_file = RESULTS_DIR / "experiment_log.txt"

    # Create formatters
    console_fmt = logging.Formatter("%(levelname)-7s | %(message)s")
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_fmt)

    # File handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_fmt)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return root_logger


def set_global_seeds() -> None:
    """Set random seeds across all libraries for reproducibility."""
    import random
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    try:
        import tensorflow as tf
        tf.random.set_seed(RANDOM_SEED)
    except ImportError:
        pass

    logging.info("Global random seed set to %d", RANDOM_SEED)


def run_experiment(exp_num: int) -> pd.DataFrame:
    """Run a single experiment by number.

    Parameters
    ----------
    exp_num : int
        Experiment number (1-5).

    Returns
    -------
    pd.DataFrame
        The experiment's result table.
    """
    if exp_num == 1:
        from src.experiments.exp1_baseline import run
    elif exp_num == 2:
        from src.experiments.exp2_vri_ablation import run
    elif exp_num == 3:
        from src.experiments.exp3_window import run
    elif exp_num == 4:
        from src.experiments.exp4_feature_importance import run
    elif exp_num == 5:
        from src.experiments.exp5_imbalance import run
    else:
        raise ValueError(f"Invalid experiment number: {exp_num}")

    return run()


def generate_summary_report(
    experiment_results: dict,
    total_time: float,
) -> None:
    """Generate a consolidated Markdown evaluation report.

    Parameters
    ----------
    experiment_results : dict
        Mapping of experiment number to its result DataFrame.
    total_time : float
        Total execution time in seconds.
    """
    report_path = RESULTS_DIR / "evaluation_report.md"

    lines = [
        "# Fleet Nexus — Experiment Evaluation Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Total Runtime:** {total_time:.1f} seconds ({total_time/60:.1f} minutes)",
        f"**Random Seed:** {RANDOM_SEED}",
        "",
        "---",
        "",
    ]

    # Experiment 1 summary
    if 1 in experiment_results and experiment_results[1] is not None:
        lines.extend([
            "## Experiment 1 — Baseline Model Comparison",
            "",
            "All four models trained on the full 12-feature dataset with 700 training / 150 test records.",
            "",
            experiment_results[1].to_markdown(),
            "",
            "**Key findings:**",
            "",
        ])
        df = experiment_results[1]
        if "f1_weighted" in df.columns:
            best_model = df["f1_weighted"].idxmax()
            best_f1 = df["f1_weighted"].max()
            lines.append(f"- Best model: **{best_model}** (Weighted F1 = {best_f1:.4f})")
        lines.extend(["", "---", ""])

    # Experiment 2 summary
    if 2 in experiment_results and experiment_results[2] is not None:
        lines.extend([
            "## Experiment 2 — VRI Ablation Study",
            "",
            "XGBoost trained with and without the VRI feature.",
            "",
            experiment_results[2].to_markdown(),
            "",
            "---",
            "",
        ])

    # Experiment 3 summary
    if 3 in experiment_results and experiment_results[3] is not None:
        lines.extend([
            "## Experiment 3 — Prediction Window Sensitivity",
            "",
            "XGBoost performance across 7-day, 15-day, and 30-day prediction windows.",
            "",
            experiment_results[3].to_markdown(),
            "",
            "---",
            "",
        ])

    # Experiment 4 summary
    if 4 in experiment_results and experiment_results[4] is not None:
        lines.extend([
            "## Experiment 4 — Feature Importance Analysis",
            "",
            "Feature importance rankings from Random Forest and XGBoost.",
            "",
            experiment_results[4].to_markdown(index=False),
            "",
            "---",
            "",
        ])

    # Experiment 5 summary
    if 5 in experiment_results and experiment_results[5] is not None:
        lines.extend([
            "## Experiment 5 — Class Imbalance Handling",
            "",
            "XGBoost under three conditions: no handling, SMOTE, class weights.",
            "",
            experiment_results[5].to_markdown(),
            "",
            "---",
            "",
        ])

    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    logging.info("Evaluation report saved to %s", report_path)


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fleet Nexus — Run ML Experiments",
    )
    parser.add_argument(
        "--exp",
        type=int,
        nargs="*",
        default=None,
        help="Experiment numbers to run (1-5). Default: all.",
    )
    args = parser.parse_args()

    experiments = args.exp if args.exp else [1, 2, 3, 4, 5]

    # Setup
    logger = setup_logging()
    set_global_seeds()

    logger.info("=" * 70)
    logger.info("FLEET NEXUS — Intelligent Compliance Risk Prediction")
    logger.info("Experimentation Pipeline")
    logger.info("=" * 70)
    logger.info("Experiments to run: %s", experiments)
    logger.info("Results directory: %s", RESULTS_DIR)
    logger.info("")

    # Run experiments
    overall_start = time.time()
    experiment_results = {}

    for exp_num in experiments:
        exp_start = time.time()
        logger.info("")
        try:
            result = run_experiment(exp_num)
            experiment_results[exp_num] = result
            elapsed = time.time() - exp_start
            logger.info(
                "✓ Experiment %d completed in %.1f seconds", exp_num, elapsed,
            )
        except Exception as e:
            elapsed = time.time() - exp_start
            logger.error(
                "✗ Experiment %d failed after %.1f seconds: %s",
                exp_num, elapsed, e,
                exc_info=True,
            )
            experiment_results[exp_num] = None

    total_time = time.time() - overall_start

    # Generate consolidated summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("Total time: %.1f seconds (%.1f minutes)", total_time, total_time / 60)
    logger.info("=" * 70)

    # Aggregate all CSV results into one summary
    summary_rows = []
    for exp_num, result in experiment_results.items():
        if result is not None:
            for idx, row in result.iterrows():
                row_dict = row.to_dict()
                row_dict["experiment"] = exp_num
                row_dict["condition"] = idx
                summary_rows.append(row_dict)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        cols = ["experiment", "condition"] + [
            c for c in summary_df.columns if c not in ["experiment", "condition"]
        ]
        summary_df = summary_df[cols]
        summary_df.to_csv(RESULTS_DIR / "all_experiments_summary.csv", index=False)
        logger.info("Summary saved to %s", RESULTS_DIR / "all_experiments_summary.csv")

    generate_summary_report(experiment_results, total_time)

    logger.info("\nDone. All results in: %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
