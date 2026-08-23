"""Expected-Value (NetEV) Analysis Runner.

Evaluates model predicted probabilities against the cost sensitivity grid (0 to 30 bps)
to determine trade approval selectivity and where economic edge disappears under transaction costs.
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
from src.models.catboost_model import CatBoostMicrostructureModel
from src.risk.expected_value import DecisionThresholds, ExpectedValueEngine
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_ev_pipeline():
    set_seed(42)
    logger = get_logger("expected_value_analysis", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="expected_value.log")
    logger.info("Starting Phase 9 Expected-Value & Cost Sensitivity Analysis Pipeline.")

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

    # Train CatBoost model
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

    # Predict probabilities on Validation and Test
    val_probs = catboost_model.predict_proba(X_val)
    test_probs = catboost_model.predict_proba(X_test)

    val_spread_pct = val_df["spread_pct"].values if "spread_pct" in val_df.columns else None
    val_vols = val_df["rolling_volatility"].values if "rolling_volatility" in val_df.columns else None

    # Evaluate across Cost Sensitivity Grid: [0, 5, 10, 15, 20, 30] bps
    cost_grid = cfg.backtest.cost_sensitivity_grid_bps
    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.35,
        default_target_return=cfg.targets.threshold_theta,
    )

    ev_summary_rows = []
    full_report_records = {}

    for fee_bps in cost_grid:
        engine = ExpectedValueEngine(
            thresholds=thresholds,
            taker_fee_bps=fee_bps,
            fixed_slippage_bps=cfg.backtest.fixed_slippage_bps,
        )

        df_ev_val = engine.evaluate_batch(val_probs, spread_pcts=val_spread_pct, volatilities=val_vols)
        approved_count = int(df_ev_val["trade_approved"].sum())
        total_count = len(df_ev_val)
        approval_rate = (approved_count / total_count) * 100.0

        mean_gross_ev_bps = float(df_ev_val["gross_ev"].mean() * 10000.0)
        mean_net_ev_bps = float(df_ev_val["net_ev"].mean() * 10000.0)
        mean_cost_bps = float(df_ev_val["total_cost"].mean() * 10000.0)

        ev_summary_rows.append({
            "Taker Fee (bps)": f"{fee_bps:.1f}",
            "Round-Trip Cost (bps)": f"{mean_cost_bps:.1f}",
            "Candidate Bars": total_count,
            "Approved Trades": approved_count,
            "Approval Rate (%)": f"{approval_rate:.1f}%",
            "Mean Gross EV (bps)": f"{mean_gross_ev_bps:+.2f}",
            "Mean Net EV (bps)": f"{mean_net_ev_bps:+.2f}",
            "Viability": "VIABLE" if approved_count > 0 else "COST-PROHIBITIVE",
        })

        full_report_records[f"fee_{fee_bps}bps"] = {
            "fee_bps": fee_bps,
            "mean_roundtrip_cost_bps": mean_cost_bps,
            "approved_trades": approved_count,
            "approval_rate_pct": approval_rate,
            "mean_gross_ev_bps": mean_gross_ev_bps,
            "mean_net_ev_bps": mean_net_ev_bps,
            "rejections": df_ev_val["rejection_reason"].value_counts().to_dict(),
        }

    summary_df = pd.DataFrame(ev_summary_rows)

    print("\n" + "=" * 100)
    print(" PHASE 9: EXPECTED-VALUE (NetEV) & TRANSACTION COST SENSITIVITY REPORT")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("-" * 100)
    print(f" Decision Rule: NetEV >= {thresholds.min_net_ev*10000:.2f} bps AND P(win) >= {thresholds.min_win_prob*100:.1f}%")
    print("=" * 100 + "\n")

    # Save JSON report
    report_path = PROJECT_ROOT / "results/tables/expected_value_analysis_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "thresholds": asdict(thresholds),
            "cost_sensitivity_grid": full_report_records,
        }, f, indent=2)
    logger.info(f"Saved Expected-Value report to: {report_path}")

    return full_report_records


if __name__ == "__main__":
    from dataclasses import asdict
    run_ev_pipeline()
