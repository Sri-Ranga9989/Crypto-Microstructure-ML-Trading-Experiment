"""Cost-Aware Historical Taker Backtester Runner.

Replays market data chronologically, executing BUY at Ask and SELL at Bid with book walking,
evaluating trading performance across transaction cost tiers (0 to 30 bps).
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import CostAwareTakerBacktester
from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.catboost_model import CatBoostMicrostructureModel
from src.risk.expected_value import DecisionThresholds
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_backtest_pipeline():
    set_seed(42)
    logger = get_logger("backtest_runner", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="backtest.log")
    logger.info("Starting Phase 10 Cost-Aware Historical Taker Backtest.")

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

    # 1. Train CatBoost Primary Model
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

    # 2. Generate probability matrix
    val_probs = catboost_model.predict_proba(X_val)

    # 3. Execute backtest across cost grid [0, 5, 10, 15, 20, 30] bps
    cost_grid = cfg.backtest.cost_sensitivity_grid_bps
    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.33,
        default_target_return=cfg.targets.threshold_theta,
    )

    grid_results = {}
    summary_rows = []

    for fee_bps in cost_grid:
        backtester = CostAwareTakerBacktester(
            initial_capital=cfg.backtest.initial_capital_inr,
            taker_fee_bps=fee_bps,
            fixed_slippage_bps=cfg.backtest.fixed_slippage_bps,
            holding_period_bars=10,
            thresholds=thresholds,
            depth_walk_enabled=True,
        )

        res = backtester.run_backtest(val_df, val_probs)
        m = res.metrics
        grid_results[f"fee_{fee_bps}bps"] = m.to_dict()

        summary_rows.append({
            "Taker Fee (bps)": f"{fee_bps:.1f}",
            "Initial (INR)": f"INR {m.initial_capital:.2f}",
            "Final (INR)": f"INR {m.final_capital:.2f}",
            "Net P&L (INR)": f"INR {m.net_pnl:+.4f}",
            "Return (%)": f"{m.return_pct:+.2f}%",
            "Trades": m.total_trades,
            "Win Rate": f"{m.win_rate_pct:.1f}%",
            "Fees Paid (INR)": f"INR {m.total_fees_paid:.4f}",
            "Slippage (INR)": f"INR {m.total_slippage_paid:.4f}",
            "Max DD (%)": f"{m.max_drawdown_pct:.2f}%",
            "Sharpe": f"{m.sharpe_ratio:.2f}",
        })

        if fee_bps == cfg.backtest.taker_fee_bps:
            # Save default trade log
            trade_log_path = PROJECT_ROOT / "results/tables/trade_log.csv"
            res.trade_log.to_csv(trade_log_path, index=False)
            logger.info(f"Saved default trade log to: {trade_log_path}")

    sum_df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 105)
    print(" PHASE 10: COST-AWARE HISTORICAL TAKER BACKTEST RESULTS (INR 100 Scale)")
    print("=" * 105)
    print(sum_df.to_string(index=False))
    print("-" * 105)
    print(" EXECUTION PROTOCOL:")
    print("   1. Taker BUY:  Executes strictly at Ask depth with VWAP order book walking.")
    print("   2. Taker SELL: Executes strictly at Bid depth with VWAP order book walking.")
    print("   3. Midpoint:   Execution at midpoint is STRICTLY FORBIDDEN.")
    print("   4. Accounting: Scale = INR 100, No Leverage, Spot Long Only.")
    print("=" * 105 + "\n")

    # Save complete backtest report
    backtest_report_path = PROJECT_ROOT / "results/tables/backtest_results.json"
    with open(backtest_report_path, "w", encoding="utf-8") as f:
        json.dump({
            "initial_capital_inr": cfg.backtest.initial_capital_inr,
            "cost_sensitivity_grid_results": grid_results,
        }, f, indent=2)
    logger.info(f"Saved backtest report to: {backtest_report_path}")

    return grid_results


if __name__ == "__main__":
    run_backtest_pipeline()
