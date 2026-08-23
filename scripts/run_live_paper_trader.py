"""Live Paper-Trading Execution & Health Monitoring Runner.

Executes a live paper trading session using real-time streaming market data,
applying frozen model inference and decoupled Expected-Value logic with continuous telemetry.
"""

import json
import sys
import time
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.live.health_monitor import HealthMonitor
from src.live.paper_trader import LivePaperTrader
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_live_paper_session(n_steps: int = 50):
    set_seed(42)
    logger = get_logger("live_paper_session", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="live_paper.log")
    logger.info("Starting Phase 14 Isolated Live Paper Trading Session.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    processed_dir = PROJECT_ROOT / "data/processed"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    feature_cols = cfg.features.feature_names
    target_col = f"target_label_{cfg.targets.default_horizon_sec}s"

    # 1. Initialize preprocessor and fit on training data
    preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
    preprocessor.fit(train_df[feature_cols])

    scaled_feature_cols = [f"scaled_{c}" for c in feature_cols]
    
    target_gen = TargetGenerator()
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)

    cb_cfg = cfg.models.primary
    model = CatBoostMicrostructureModel(
        iterations=cb_cfg.iterations,
        learning_rate=cb_cfg.learning_rate,
        depth=cb_cfg.depth,
        random_seed=cb_cfg.random_seed,
        verbose=False,
    )
    logger.info("Fitting primary model on training data (Model will remain strictly FROZEN during live paper trading)...")
    model.fit(X_train, y_train)
    logger.info("Model frozen and ready for live paper inference.")

    # 2. Initialize Health Monitor and Paper Trader
    health_monitor = HealthMonitor(
        max_staleness_ms=2000.0,
        max_latency_ms=100.0,
        max_drawdown_pct=5.0,
        max_consecutive_losses=5,
    )
    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.33,
        default_target_return=cfg.targets.threshold_theta,
    )

    trader = LivePaperTrader(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_cols,
        initial_capital=cfg.backtest.initial_capital_inr,
        taker_fee_bps=cfg.backtest.taker_fee_bps,
        fixed_slippage_bps=cfg.backtest.fixed_slippage_bps,
        holding_period_bars=10,
        thresholds=thresholds,
        health_monitor=health_monitor,
        logger=logger,
    )

    # 3. Stream live / historical real-time ticks
    stream_length = min(n_steps, len(test_df))
    logger.info(f"Ingesting live market stream: {stream_length} consecutive real-time ticks...")

    latest_health = None
    for i in range(stream_length):
        market_row = test_df.iloc[i]
        raw_feats_row = test_df.iloc[[i]][feature_cols]

        health_status, decision = trader.process_live_tick(market_row, raw_feats_row)
        latest_health = health_status

        # Safety pause simulation
        time.sleep(0.01)

    # 4. Save Decision Logs
    df_logs = pd.DataFrame([d.to_dict() for d in trader.decision_logs])
    log_csv_path = PROJECT_ROOT / "results/tables/paper_decision_log.csv"
    df_logs.to_csv(log_csv_path, index=False)
    logger.info(f"Saved live decision logs to: {log_csv_path}")

    # 5. Export Report
    session_report = trader.export_report()
    session_report["final_health_status"] = latest_health.to_dict() if latest_health else {}

    report_json_path = PROJECT_ROOT / "results/tables/live_paper_trading_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(session_report, f, indent=2)
    logger.info(f"Saved Live Paper Trading report to: {report_json_path}")

    # 6. Display Summary
    print("\n" + "=" * 105)
    print(" PHASE 14: ISOLATED LIVE PAPER-TRADING SESSION REPORT")
    print("=" * 105)
    print(f" Session Steps Processed:  {session_report['session_steps']}")
    print(f" Initial Paper Capital:    INR {session_report['initial_capital_inr']:.2f}")
    print(f" Final Paper Equity:       INR {session_report['final_equity_inr']:.2f}")
    print(f" Realized Net P&L:         INR {session_report['net_pnl_inr']:+.4f} ({session_report['return_pct']:+.2f}%)")
    print(f" Simulated Trades Count:   {session_report['trades_count']}")
    print(f" Mean Decision Latency:    {session_report['mean_latency_ms']:.2f} ms")
    print("-" * 105)
    print(" OPERATIONAL HEALTH MONITOR SNAPSHOT:")
    if latest_health:
        print(f"   System Status:          {latest_health.status_message}")
        print(f"   Data Freshness:         {latest_health.data_freshness_ms:.1f} ms")
        print(f"   Model Availability:     {'ONLINE' if latest_health.model_available else 'OFFLINE'}")
        print(f"   Feature Integrity:      {'VALID' if latest_health.features_valid else 'CORRUPTED'}")
        print(f"   Inference Latency:      {latest_health.prediction_latency_ms:.2f} ms")
        print(f"   Circuit Breaker Active: {latest_health.circuit_breaker_triggered}")
        print(f"   Emergency Shutdown:     {latest_health.emergency_shutdown_active}")
    print("-" * 105)
    print(f" Decision Audit CSV:       {log_csv_path}")
    print(f" Comprehensive JSON:       {report_json_path}")
    print("=" * 105 + "\n")

    return session_report


if __name__ == "__main__":
    run_live_paper_session(n_steps=50)
