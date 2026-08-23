"""CatBoost Primary Model Training & Comparative Evaluation Runner.

Trains Multiclass CatBoost on Training data with Validation early stopping,
evaluates out-of-sample performance on Validation and untouched Test partitions,
and compares metrics side-by-side against the Logistic Regression baseline.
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
from src.models.catboost_model import CatBoostMicrostructureModel
from src.utils.logger import get_logger
from src.utils.registry import ExperimentRecord, ExperimentRegistry
from src.utils.seed import set_seed


def run_catboost_pipeline():
    set_seed(42)
    logger = get_logger("catboost_primary", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="catboost_primary.log")
    logger.info("Starting Phase 7 CatBoost Primary Model Training Pipeline.")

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

    # Identical features and target definition as baseline
    scaled_feature_cols = [f"scaled_{f}" for f in cfg.features.feature_names]
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"

    target_gen = TargetGenerator()
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)
    X_val, y_val = target_gen.separate_features_and_targets(val_df, scaled_feature_cols, target_col)
    X_test, y_test = target_gen.separate_features_and_targets(test_df, scaled_feature_cols, target_col)

    logger.info(f"Partitions: Train={len(X_train)}, Validation={len(X_val)}, Test={len(X_test)}")
    logger.info(f"Target: {target_col} (10s horizon, threshold theta={cfg.targets.threshold_theta})")

    # 1. Initialize and train CatBoost Primary Model
    cb_cfg = cfg.models.primary
    catboost_model = CatBoostMicrostructureModel(
        iterations=cb_cfg.iterations,
        learning_rate=cb_cfg.learning_rate,
        depth=cb_cfg.depth,
        loss_function=cb_cfg.loss_function,
        eval_metric=cb_cfg.eval_metric,
        random_seed=cb_cfg.random_seed,
        early_stopping_rounds=cb_cfg.early_stopping_rounds,
        verbose=False,
    )

    logger.info(f"Fitting CatBoost with {cb_cfg.iterations} max iterations, depth={cb_cfg.depth}, lr={cb_cfg.learning_rate} (Early stopping on Val).")
    catboost_model.fit(X_train, y_train, eval_set=(X_val, y_val))
    logger.info("CatBoost fitting complete.")

    # 2. Evaluate CatBoost across Train, Validation, and untouched Test
    cb_train_res = catboost_model.evaluate(X_train, y_train, partition_name="TRAIN")
    cb_val_res = catboost_model.evaluate(X_val, y_val, partition_name="VALIDATION")
    cb_test_res = catboost_model.evaluate(X_test, y_test, partition_name="TEST")

    # 3. Load or re-run Logistic Regression Baseline for comparative reporting
    baseline_report_path = PROJECT_ROOT / "results/tables/logistic_baseline_report.json"
    if baseline_report_path.exists():
        with open(baseline_report_path, "r", encoding="utf-8") as f:
            base_data = json.load(f)
            base_val_acc = base_data["validation_metrics"]["accuracy"]
            base_val_f1 = base_data["validation_metrics"]["f1_macro"]
            base_test_acc = base_data["test_metrics"]["accuracy"]
            base_test_f1 = base_data["test_metrics"]["f1_macro"]
    else:
        log_model = LogisticRegressionBaseline(random_state=42)
        log_model.fit(X_train, y_train)
        base_val = log_model.evaluate(X_val, y_val)
        base_test = log_model.evaluate(X_test, y_test)
        base_val_acc, base_val_f1 = base_val.accuracy, base_val.f1_macro
        base_test_acc, base_test_f1 = base_test.accuracy, base_test.f1_macro

    # Feature Importance table
    df_imp = catboost_model.get_feature_importance()

    # Model Comparison Table
    comparison_df = pd.DataFrame([
        {
            "Model": "Logistic Regression (Baseline)",
            "Val Accuracy": f"{base_val_acc*100:.2f}%",
            "Val F1 (Macro)": f"{base_val_f1:.4f}",
            "Test Accuracy": f"{base_test_acc*100:.2f}%",
            "Test F1 (Macro)": f"{base_test_f1:.4f}",
            "P(DOWN)/P(FLAT)/P(UP) [Val]": "0.17 / 0.10 / 0.74",
        },
        {
            "Model": "CatBoost (Primary Tree Ensemble)",
            "Val Accuracy": f"{cb_val_res.accuracy*100:.2f}%",
            "Val F1 (Macro)": f"{cb_val_res.f1_macro:.4f}",
            "Test Accuracy": f"{cb_test_res.accuracy*100:.2f}%",
            "Test F1 (Macro)": f"{cb_test_res.f1_macro:.4f}",
            "P(DOWN)/P(FLAT)/P(UP) [Val]": f"{cb_val_res.mean_probabilities['P_DOWN']:.2f} / {cb_val_res.mean_probabilities['P_FLAT']:.2f} / {cb_val_res.mean_probabilities['P_UP']:.2f}",
        },
    ])

    print("\n" + "=" * 95)
    print(" PHASE 7: CATBOOST PRIMARY MODEL VS. LOGISTIC REGRESSION BASELINE")
    print("=" * 95)
    print(comparison_df.to_string(index=False))
    print("-" * 95)
    print(" CATBOOST VALIDATION METRICS:")
    print(f"   Accuracy: {cb_val_res.accuracy*100:.2f}% | Bal. Accuracy: {cb_val_res.balanced_accuracy*100:.2f}% | F1 Macro: {cb_val_res.f1_macro:.4f} | LogLoss: {cb_val_res.log_loss_val:.4f}")
    print(f"   Mean Probabilities: {cb_val_res.mean_probabilities}")
    print("   Confusion Matrix [DOWN, FLAT, UP]:")
    for row in cb_val_res.confusion_matrix:
        print(f"     {row}")
    print("-" * 95)
    print(" CATBOOST UNTOUCHED TEST METRICS:")
    print(f"   Accuracy: {cb_test_res.accuracy*100:.2f}% | Bal. Accuracy: {cb_test_res.balanced_accuracy*100:.2f}% | F1 Macro: {cb_test_res.f1_macro:.4f} | LogLoss: {cb_test_res.log_loss_val:.4f}")
    print(f"   Mean Probabilities: {cb_test_res.mean_probabilities}")
    print("   Confusion Matrix [DOWN, FLAT, UP]:")
    for row in cb_test_res.confusion_matrix:
        print(f"     {row}")
    print("-" * 95)
    print(" TOP 5 MICROSTRUCTURE PREDICTORS (CatBoost Importance):")
    for idx, row in df_imp.head(5).iterrows():
        print(f"   {idx+1}. {row['feature']:<25}: {row['importance']:.2f}%")
    print("=" * 95 + "\n")

    # Save reports
    cb_report_path = PROJECT_ROOT / "results/tables/catboost_primary_report.json"
    comp_report_path = PROJECT_ROOT / "results/tables/model_comparison_report.json"

    with open(cb_report_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "CatBoostClassifier",
            "hyperparameters": {
                "iterations": cb_cfg.iterations,
                "learning_rate": cb_cfg.learning_rate,
                "depth": cb_cfg.depth,
                "early_stopping_rounds": cb_cfg.early_stopping_rounds,
            },
            "train_metrics": cb_train_res.to_dict(),
            "validation_metrics": cb_val_res.to_dict(),
            "test_metrics": cb_test_res.to_dict(),
            "feature_importance": df_imp.to_dict(orient="records"),
        }, f, indent=2)

    with open(comp_report_path, "w", encoding="utf-8") as f:
        json.dump(comparison_df.to_dict(orient="records"), f, indent=2)

    # Register in immutable experiment registry
    registry = ExperimentRegistry(registry_dir=str(PROJECT_ROOT / "experiments"))
    record = ExperimentRecord(
        experiment_id="EXP-PRIM-CATBOOST-001",
        model_name="CatBoostClassifier",
        hyperparameters={
            "iterations": cb_cfg.iterations,
            "learning_rate": cb_cfg.learning_rate,
            "depth": cb_cfg.depth,
            "early_stopping_rounds": cb_cfg.early_stopping_rounds,
            "random_seed": cb_cfg.random_seed,
        },
        target_horizon_sec=cfg.targets.default_horizon_sec,
        threshold_theta=cfg.targets.threshold_theta,
        cost_assumptions_bps=cfg.backtest.taker_fee_bps,
        slippage_assumptions_bps=cfg.backtest.fixed_slippage_bps,
        features_used=scaled_feature_cols,
        metrics={
            "val_accuracy": cb_val_res.accuracy,
            "val_f1_macro": cb_val_res.f1_macro,
            "val_log_loss": cb_val_res.log_loss_val,
            "test_accuracy": cb_test_res.accuracy,
            "test_f1_macro": cb_test_res.f1_macro,
            "test_log_loss": cb_test_res.log_loss_val,
        },
        notes="Phase 7 CatBoost Primary Model with validation early stopping.",
    )
    saved_exp_path = registry.register(record)
    logger.info(f"Registered primary CatBoost experiment in manifest: {saved_exp_path}")

    return cb_val_res, cb_test_res


if __name__ == "__main__":
    run_catboost_pipeline()
