"""Logistic Regression Baseline Model Training & Evaluation Runner.

Trains Multiclass Logistic Regression exclusively on the Training set,
evaluates on Validation and untouched Test partitions, and records full experiment metadata.
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.baseline import LogisticRegressionBaseline
from src.utils.logger import get_logger
from src.utils.registry import ExperimentRecord, ExperimentRegistry
from src.utils.seed import set_seed


def run_baseline_pipeline():
    set_seed(42)
    logger = get_logger("logistic_baseline", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="logistic_baseline.log")
    logger.info("Starting Phase 6 Logistic Regression Baseline Training Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    processed_dir = PROJECT_ROOT / "data/processed"

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    for p in [train_path, val_path, test_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing partition file: {p}. Run Phase 5 splitting first.")

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    logger.info(f"Loaded partitions: Train={len(train_df)} rows, Val={len(val_df)} rows, Test={len(test_df)} rows.")

    # Select scaled features
    scaled_feature_cols = [f"scaled_{f}" for f in cfg.features.feature_names]
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"  # default 10s

    logger.info(f"Target horizon: {cfg.targets.default_horizon_sec}s ('{target_col}'). Features: {len(scaled_feature_cols)} scaled predictors.")

    # Prepare Train dataset (drop any NaN target samples)
    target_gen = TargetGenerator()
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)
    X_val, y_val = target_gen.separate_features_and_targets(val_df, scaled_feature_cols, target_col)
    X_test, y_test = target_gen.separate_features_and_targets(test_df, scaled_feature_cols, target_col)

    logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}, Test samples: {len(X_test)}")

    # Initialize and fit Logistic Regression baseline
    model_cfg = cfg.models.baseline
    model = LogisticRegressionBaseline(
        C=model_cfg.C,
        solver=model_cfg.solver,
        max_iter=model_cfg.max_iter,
        class_weight=model_cfg.class_weight,
        random_state=model_cfg.random_state,
    )

    logger.info(f"Fitting LogisticRegression baseline with C={model_cfg.C}, solver={model_cfg.solver}, class_weight={model_cfg.class_weight}.")
    model.fit(X_train, y_train)
    logger.info("Model fitting complete.")

    # Evaluate on Train, Validation, and untouched Test
    train_res = model.evaluate(X_train, y_train, partition_name="TRAIN")
    val_res = model.evaluate(X_val, y_val, partition_name="VALIDATION")
    test_res = model.evaluate(X_test, y_test, partition_name="TEST")

    # Display Metrics Table
    metrics_summary_df = pd.DataFrame([
        {
            "Partition": "TRAIN",
            "Samples": train_res.sample_count,
            "Accuracy": f"{train_res.accuracy*100:.2f}%",
            "Bal. Accuracy": f"{train_res.balanced_accuracy*100:.2f}%",
            "Precision (Macro)": f"{train_res.precision_macro:.4f}",
            "Recall (Macro)": f"{train_res.recall_macro:.4f}",
            "F1 (Macro)": f"{train_res.f1_macro:.4f}",
            "F1 (Weighted)": f"{train_res.f1_weighted:.4f}",
            "LogLoss": f"{train_res.log_loss_val:.4f}",
        },
        {
            "Partition": "VALIDATION",
            "Samples": val_res.sample_count,
            "Accuracy": f"{val_res.accuracy*100:.2f}%",
            "Bal. Accuracy": f"{val_res.balanced_accuracy*100:.2f}%",
            "Precision (Macro)": f"{val_res.precision_macro:.4f}",
            "Recall (Macro)": f"{val_res.recall_macro:.4f}",
            "F1 (Macro)": f"{val_res.f1_macro:.4f}",
            "F1 (Weighted)": f"{val_res.f1_weighted:.4f}",
            "LogLoss": f"{val_res.log_loss_val:.4f}",
        },
        {
            "Partition": "TEST (Untouched)",
            "Samples": test_res.sample_count,
            "Accuracy": f"{test_res.accuracy*100:.2f}%",
            "Bal. Accuracy": f"{test_res.balanced_accuracy*100:.2f}%",
            "Precision (Macro)": f"{test_res.precision_macro:.4f}",
            "Recall (Macro)": f"{test_res.recall_macro:.4f}",
            "F1 (Macro)": f"{test_res.f1_macro:.4f}",
            "F1 (Weighted)": f"{test_res.f1_weighted:.4f}",
            "LogLoss": f"{test_res.log_loss_val:.4f}",
        },
    ])

    print("\n" + "=" * 95)
    print(" PHASE 6: LOGISTIC REGRESSION BASELINE EVALUATION REPORT")
    print("=" * 95)
    print(metrics_summary_df.to_string(index=False))
    print("-" * 95)
    print(" VALIDATION CONFUSION MATRIX [Row: True, Col: Pred] (Classes: DOWN, FLAT, UP):")
    for row in val_res.confusion_matrix:
        print(f"   {row}")
    print(f" Mean Class Probabilities (Val): {val_res.mean_probabilities}")
    print("-" * 95)
    print(" TEST CONFUSION MATRIX [Row: True, Col: Pred] (Classes: DOWN, FLAT, UP):")
    for row in test_res.confusion_matrix:
        print(f"   {row}")
    print(f" Mean Class Probabilities (Test): {test_res.mean_probabilities}")
    print("=" * 95 + "\n")

    # Save validation report
    output_report_path = PROJECT_ROOT / "results/tables/logistic_baseline_report.json"
    full_report_dict = {
        "model": "LogisticRegression",
        "target_horizon_sec": cfg.targets.default_horizon_sec,
        "threshold_theta": cfg.targets.threshold_theta,
        "train_metrics": train_res.to_dict(),
        "validation_metrics": val_res.to_dict(),
        "test_metrics": test_res.to_dict(),
    }
    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(full_report_dict, f, indent=2)
    logger.info(f"Saved baseline evaluation report to: {output_report_path}")

    # Register into immutable experiment registry
    registry = ExperimentRegistry(registry_dir=str(PROJECT_ROOT / "experiments"))
    record = ExperimentRecord(
        experiment_id="EXP-BASE-LOGISTIC-001",
        model_name="LogisticRegression",
        hyperparameters={"C": model_cfg.C, "solver": model_cfg.solver, "class_weight": model_cfg.class_weight},
        target_horizon_sec=cfg.targets.default_horizon_sec,
        threshold_theta=cfg.targets.threshold_theta,
        cost_assumptions_bps=cfg.backtest.taker_fee_bps,
        slippage_assumptions_bps=cfg.backtest.fixed_slippage_bps,
        features_used=scaled_feature_cols,
        metrics={
            "val_accuracy": val_res.accuracy,
            "val_f1_macro": val_res.f1_macro,
            "val_log_loss": val_res.log_loss_val,
            "test_accuracy": test_res.accuracy,
            "test_f1_macro": test_res.f1_macro,
            "test_log_loss": test_res.log_loss_val,
        },
        notes="Phase 6 Logistic Regression statistical baseline trial.",
    )
    saved_exp_path = registry.register(record)
    logger.info(f"Registered experiment trial in manifest: {saved_exp_path}")

    return full_report_dict


if __name__ == "__main__":
    run_baseline_pipeline()
