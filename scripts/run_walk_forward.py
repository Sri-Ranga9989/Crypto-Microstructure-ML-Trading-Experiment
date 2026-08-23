"""Chronological Walk-Forward Validation Runner.

Executes multi-window rolling out-of-sample simulation across historical market time series,
reporting individual window diagnostics and consolidated aggregate performance.
"""

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.models.walk_forward import WalkForwardValidator
from src.risk.expected_value import DecisionThresholds
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_walk_forward_pipeline():
    set_seed(42)
    logger = get_logger("walk_forward", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="walk_forward.log")
    logger.info("Starting Phase 12 Chronological Walk-Forward Validation Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    dataset_path = PROJECT_ROOT / "data/features/labeled_dataset.parquet"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing labeled dataset: {dataset_path}")

    full_df = pd.read_parquet(dataset_path)
    logger.info(f"Loaded full dataset with {len(full_df)} total chronological bars.")

    feature_cols = cfg.features.feature_names
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"

    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.33,
        default_target_return=cfg.targets.threshold_theta,
    )

    validator = WalkForwardValidator(
        train_bars=180,
        val_bars=40,
        test_bars=40,
        step_bars=40,
        purge_bars=20,
        initial_capital=cfg.backtest.initial_capital_inr,
        taker_fee_bps=cfg.backtest.taker_fee_bps,
        fixed_slippage_bps=cfg.backtest.fixed_slippage_bps,
        thresholds=thresholds,
    )

    cb_params = {
        "iterations": 200,
        "learning_rate": 0.03,
        "depth": 5,
        "random_seed": 42,
        "early_stopping_rounds": 30,
        "verbose": False,
    }

    logger.info("Executing rolling walk-forward windows...")
    agg_result, combined_equity_df = validator.execute_walk_forward(
        df=full_df,
        feature_cols=feature_cols,
        target_col=target_col,
        catboost_params=cb_params,
    )

    # 1. Print Individual Windows Table
    df_windows = agg_result.to_dataframe()
    print("\n" + "=" * 115)
    print(" PHASE 12: CHRONOLOGICAL WALK-FORWARD VALIDATION (Individual Windows)")
    print("=" * 115)
    print(df_windows.to_string(index=False))
    print("-" * 115)

    # 2. Print Aggregate Performance Table
    agg_dict = agg_result.to_dict()
    agg_summary_df = pd.DataFrame([
        {
            "Total Windows": agg_dict["total_windows"],
            "Profitable Windows": f"{agg_dict['profitable_windows']}/{agg_dict['total_windows']} ({agg_dict['window_win_rate_pct']}%)",
            "Mean Window Return": f"{agg_dict['mean_window_return_pct']:+.2f}%",
            "Std Window Return": f"{agg_dict['std_window_return_pct']:.2f}%",
            "Median Window Return": f"{agg_dict['median_window_return_pct']:+.2f}%",
            "Cumulative Return": f"{agg_dict['cumulative_return_pct']:+.2f}%",
            "Cumulative Net P&L": f"INR {agg_dict['cumulative_net_pnl']:+.4f}",
            "Total Trades": agg_dict["total_trades_all_windows"],
            "Total Fees Paid": f"INR {agg_dict['total_fees_paid_all_windows']:.4f}",
            "Aggregate Max DD": f"{agg_dict['aggregate_max_drawdown_pct']:.2f}%",
            "Aggregate Sharpe": f"{agg_dict['aggregate_sharpe_ratio']:.2f}",
        }
    ])
    print(" AGGREGATE WALK-FORWARD PERFORMANCE:")
    print(agg_summary_df.to_string(index=False))
    print("=" * 115 + "\n")

    # 3. Plot Concatenated Out-of-Sample Equity Curve
    fig_dir = PROJECT_ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    equity_fig_path = fig_dir / "walk_forward_equity_curve.png"

    if not combined_equity_df.empty:
        plt.figure(figsize=(12, 5))
        plt.plot(combined_equity_df["equity"].values, color="#1f77b4", linewidth=2, label="Walk-Forward Out-of-Sample Equity (INR)")
        plt.axhline(cfg.backtest.initial_capital_inr, color="red", linestyle="--", alpha=0.7, label="Initial Capital (INR 100)")
        plt.title("Walk-Forward Out-of-Sample Cumulative Equity Curve", fontsize=12, fontweight="bold")
        plt.xlabel("Out-of-Sample Steps (Concatenated Across Windows)", fontsize=11)
        plt.ylabel("Portfolio Equity (INR)", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(equity_fig_path, dpi=150)
        plt.close()
        logger.info(f"Saved Walk-Forward Equity Curve to: {equity_fig_path}")

    # 4. Save JSON Report
    report_output_path = PROJECT_ROOT / "results/tables/walk_forward_results.json"
    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(agg_result.to_dict(), f, indent=2)
    logger.info(f"Saved Walk-Forward JSON results to: {report_output_path}")

    return agg_result


if __name__ == "__main__":
    run_walk_forward_pipeline()
