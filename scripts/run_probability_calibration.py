"""Probability Calibration & Reliability Analysis Runner.

Evaluates empirical calibration fidelity for P(UP), P(FLAT), and P(DOWN) across models,
generates reliability diagrams, and produces the formal probability audit report.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.baseline import LogisticRegressionBaseline
from src.models.calibration import ProbabilityCalibrationAnalyzer
from src.models.catboost_model import CatBoostMicrostructureModel
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_calibration_pipeline():
    set_seed(42)
    logger = get_logger("calibration_audit", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="calibration_audit.log")
    logger.info("Starting Phase 8 Probability Calibration & Reliability Analysis Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    processed_dir = PROJECT_ROOT / "data/processed"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    scaled_feature_cols = [f"scaled_{f}" for f in cfg.features.feature_names]
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"

    target_gen = TargetGenerator()
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)
    X_val, y_val = target_gen.separate_features_and_targets(val_df, scaled_feature_cols, target_col)
    X_test, y_test = target_gen.separate_features_and_targets(test_df, scaled_feature_cols, target_col)

    # 1. Train models on X_train only
    cb_cfg = cfg.models.primary
    catboost_model = CatBoostMicrostructureModel(
        iterations=cb_cfg.iterations,
        learning_rate=cb_cfg.learning_rate,
        depth=cb_cfg.depth,
        random_seed=cb_cfg.random_seed,
        early_stopping_rounds=cb_cfg.early_stopping_rounds,
        verbose=False,
    )
    catboost_model.fit(X_train, y_train, eval_set=(X_val, y_val))

    log_model = LogisticRegressionBaseline(random_state=42)
    log_model.fit(X_train, y_train)

    # 2. Extract probability predictions
    cb_val_probs = catboost_model.predict_proba(X_val)
    cb_test_probs = catboost_model.predict_proba(X_test)

    log_val_probs = log_model.predict_proba(X_val)
    log_test_probs = log_model.predict_proba(X_test)

    # 3. Analyze calibration on Validation and Test
    analyzer = ProbabilityCalibrationAnalyzer(n_bins=5, strategy="uniform")

    cb_val_report = analyzer.analyze_multiclass_probabilities(y_val, cb_val_probs, model_name="CatBoost", partition_name="VALIDATION")
    cb_test_report = analyzer.analyze_multiclass_probabilities(y_test, cb_test_probs, model_name="CatBoost", partition_name="TEST")

    log_val_report = analyzer.analyze_multiclass_probabilities(y_val, log_val_probs, model_name="LogisticRegression", partition_name="VALIDATION")
    log_test_report = analyzer.analyze_multiclass_probabilities(y_test, log_test_probs, model_name="LogisticRegression", partition_name="TEST")

    # 4. Generate visual reliability diagrams
    figures_dir = PROJECT_ROOT / "results/figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = figures_dir / "calibration_curves.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    class_names = ["DOWN", "FLAT", "UP"]

    for idx, c_name in enumerate(class_names):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

        # CatBoost Validation curve
        cb_bins = cb_val_report.class_summaries[c_name].bins
        pred_p = [b.mean_predicted_prob for b in cb_bins if b.sample_count > 0]
        obs_f = [b.observed_frequency for b in cb_bins if b.sample_count > 0]
        ax.plot(pred_p, obs_f, "s-", color="#1f77b4", label=f"CatBoost (ECE={cb_val_report.class_summaries[c_name].expected_calibration_error:.3f})")

        # Logistic Regression Validation curve
        log_bins = log_val_report.class_summaries[c_name].bins
        l_pred_p = [b.mean_predicted_prob for b in log_bins if b.sample_count > 0]
        l_obs_f = [b.observed_frequency for b in log_bins if b.sample_count > 0]
        ax.plot(l_pred_p, l_obs_f, "o--", color="#ff7f0e", label=f"Logistic (ECE={log_val_report.class_summaries[c_name].expected_calibration_error:.3f})")

        ax.set_title(f"Reliability Diagram: P({c_name})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Empirical Frequency")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    logger.info(f"Saved reliability diagrams to: {fig_path}")

    # 5. Format and print calibration summary table
    summary_rows = []
    for rep in [cb_val_report, cb_test_report, log_val_report, log_test_report]:
        for c_name in class_names:
            cs = rep.class_summaries[c_name]
            summary_rows.append({
                "Model": rep.model_name,
                "Partition": rep.partition_name,
                "Class": c_name,
                "Brier Score": f"{cs.brier_score:.4f}",
                "ECE": f"{cs.expected_calibration_error:.4f}",
                "MCE": f"{cs.maximum_calibration_error:.4f}",
                "Quality": cs.calibration_quality,
            })

    calib_df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 95)
    print(" PHASE 8: PROBABILITY CALIBRATION & RELIABILITY AUDIT REPORT")
    print("=" * 95)
    print(calib_df.to_string(index=False))
    print("-" * 95)
    print(f" CatBoost Diagnostic:  {cb_val_report.diagnostic_summary}")
    print(f" Logistic Diagnostic:  {log_val_report.diagnostic_summary}")
    print("-" * 95)
    print(" DETAILED BIN TABLE FOR CATBOOST VALIDATION P(UP):")
    up_bins_df = pd.DataFrame([asdict(b) for b in cb_val_report.class_summaries["UP"].bins])
    print(up_bins_df.to_string(index=False))
    print("-" * 95)
    print(f" Reliability Plots:    {fig_path}")
    print("=" * 95 + "\n")

    # Save JSON report
    report_output_path = PROJECT_ROOT / "results/tables/probability_calibration_report.json"
    full_calib_dict = {
        "catboost_validation": cb_val_report.to_dict(),
        "catboost_test": cb_test_report.to_dict(),
        "logistic_validation": log_val_report.to_dict(),
        "logistic_test": log_test_report.to_dict(),
    }
    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(full_calib_dict, f, indent=2)
    logger.info(f"Saved calibration report to: {report_output_path}")

    return full_calib_dict


if __name__ == "__main__":
    run_calibration_pipeline()
