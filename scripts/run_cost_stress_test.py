"""Transaction-Cost Stress Test & Break-Even Analysis Runner.

Evaluates trading performance degradation across the 0-30 bps cost grid,
generates the Cost vs. Net Return curve, and identifies the empirical break-even fee threshold.
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.stress_test import TransactionCostStressTester
from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.catboost_model import CatBoostMicrostructureModel
from src.risk.expected_value import DecisionThresholds
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_stress_test_pipeline():
    set_seed(42)
    logger = get_logger("cost_stress_test", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="cost_stress_test.log")
    logger.info("Starting Phase 11 Transaction-Cost Stress Test Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    processed_dir = PROJECT_ROOT / "data/processed"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    scaled_feature_cols = [f"scaled_{f}" for f in cfg.features.feature_names]
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"

    target_gen = TargetGenerator()
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)
    X_val, y_val = target_gen.separate_features_and_targets(val_df, scaled_feature_cols, target_col)

    # 1. Train CatBoost model without modifying parameters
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

    # 2. Extract out-of-sample probability predictions
    val_probs = catboost_model.predict_proba(X_val)

    # 3. Initialize Transaction Cost Stress Tester with exact trading rules
    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.33,
        default_target_return=cfg.targets.threshold_theta,
    )
    tester = TransactionCostStressTester(
        cost_grid=cfg.backtest.cost_sensitivity_grid_bps,
        initial_capital=cfg.backtest.initial_capital_inr,
        fixed_slippage_bps=cfg.backtest.fixed_slippage_bps,
        holding_period_bars=10,
        thresholds=thresholds,
    )

    # 4. Execute Stress Test
    report = tester.run_stress_test(val_df, val_probs)

    # 5. Generate Cost vs Net Return Plot
    fig_path = PROJECT_ROOT / "results/figures/cost_vs_net_return.png"
    tester.plot_cost_vs_return(report, fig_path)
    logger.info(f"Saved Cost vs. Return plot to: {fig_path}")

    # 6. Display Structured Table
    df_table = report.to_dataframe()

    print("\n" + "=" * 105)
    print(" PHASE 11: TRANSACTION-COST STRESS TEST & BREAK-EVEN REPORT")
    print("=" * 105)
    print(df_table.to_string(index=False))
    print("-" * 105)
    print(f" Break-Even Transaction Cost: {report.breakeven_cost_bps if report.breakeven_cost_bps is not None else 'N/A'} bps")
    print(f" Analysis Diagnostic:         {report.analysis_notes}")
    print(f" Sensitivity Plot:            {fig_path}")
    print("=" * 105 + "\n")

    # 7. Save JSON Report
    report_json_path = PROJECT_ROOT / "results/tables/cost_stress_test_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)
    logger.info(f"Saved stress test JSON report to: {report_json_path}")

    return report


if __name__ == "__main__":
    run_stress_test_pipeline()
