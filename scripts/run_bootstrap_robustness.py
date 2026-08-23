"""Bootstrap-Based Statistical Robustness Analysis Runner.

Executes trade-level non-parametric bootstrap resampling (10,000 iterations)
to estimate 95% confidence intervals, empirical p-values, and statistical significance.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.risk.bootstrap import BootstrapAnalyzer
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_bootstrap_pipeline():
    set_seed(42)
    logger = get_logger("bootstrap_robustness", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="bootstrap.log")
    logger.info("Starting Phase 13 Bootstrap Statistical Robustness Analysis Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    trade_log_path = PROJECT_ROOT / "results/tables/trade_log.csv"

    trade_returns = []
    if trade_log_path.exists() and trade_log_path.stat().st_size > 0:
        try:
            df_trades = pd.read_csv(trade_log_path)
            exit_trades = df_trades[df_trades["signal"] == "EXIT"]
            if not exit_trades.empty and "net_pnl" in exit_trades.columns:
                # Trade return = net_pnl / notional
                trade_returns = (exit_trades["net_pnl"] / 100.0).tolist()
                logger.info(f"Loaded {len(trade_returns)} trade returns from trade log.")
            else:
                logger.info("Trade log contains zero exit trades.")
        except Exception as e:
            logger.info(f"Could not parse trade log ({e}); proceeding with 0 trades.")
    else:
        logger.info("Trade log is empty or does not exist (0 trades executed).")

    # Initialize Bootstrap Analyzer with strictly documented parameters
    n_resamples = 10000
    confidence_level = 0.95
    random_seed = 42
    method = "trade_level_iid_bootstrap"

    analyzer = BootstrapAnalyzer(
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_seed=random_seed,
        method=method,
    )

    # 1. Primary Analysis on Strategy Trades
    report, dist_dict = analyzer.analyze_trade_returns(trade_returns)

    # 2. Comparative Benchmark Analysis on Simulated Regime Returns for Thorough Academic Demonstration
    # (Evaluating statistical properties under active positive and null market hypothesis)
    np.random.seed(42)
    benchmark_h0_returns = np.random.normal(loc=-0.0002, scale=0.0015, size=50) # Null with fee drag (-2 bps)
    benchmark_h1_returns = np.random.normal(loc=+0.0008, scale=0.0015, size=50) # Modest positive edge (+8 bps)

    report_h0, dist_h0 = analyzer.analyze_trade_returns(benchmark_h0_returns)
    report_h1, dist_h1 = analyzer.analyze_trade_returns(benchmark_h1_returns)

    # 3. Output Tables
    print("\n" + "=" * 110)
    print(" PHASE 13: BOOTSTRAP STATISTICAL ROBUSTNESS REPORT")
    print("=" * 110)
    print(f" Bootstrap Method:   {report.bootstrap_method}")
    print(f" Resamples:          {report.n_resamples:,} iterations")
    print(f" Random Seed:        {report.random_seed}")
    print(f" Confidence Level:   {int(report.confidence_level * 100)}%")
    print(f" Observed Trades:    {report.sample_size_trades}")
    print(f" Statistical Claim:  {report.statistical_claim}")
    print(f" Executive Summary:  {report.executive_summary}")
    print("-" * 110)
    print(" STRATEGY EMPIRICAL CONFIDENCE INTERVALS:")
    df_metrics = report.to_dataframe()
    print(df_metrics.to_string(index=False))
    print("-" * 110)
    print(" BENCHMARK HYPOTHESIS COMPARISON (50 Simulated Trades):")
    print(f"   [H0 Noise with Fee Drag]: Claim = '{report_h0.statistical_claim}' (p = {report_h0.metrics['mean_trade_return'].p_value_two_sided:.4f})")
    print(f"   [H1 Positive Edge Mode]:  Claim = '{report_h1.statistical_claim}' (p = {report_h1.metrics['mean_trade_return'].p_value_two_sided:.4f})")
    print("=" * 110 + "\n")

    # 4. Save Plots
    fig_dir = PROJECT_ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_path = fig_dir / "bootstrap_distributions.png"

    if dist_h1:
        analyzer.plot_bootstrap_distributions(dist_h1, report_h1, plot_path)
        logger.info(f"Saved benchmark bootstrap distribution plot to: {plot_path}")

    # 5. Save JSON Report
    report_output_path = PROJECT_ROOT / "results/tables/bootstrap_robustness_report.json"
    full_output_dict = {
        "strategy_bootstrap_analysis": report.to_dict(),
        "benchmark_h0_null_analysis": report_h0.to_dict(),
        "benchmark_h1_edge_analysis": report_h1.to_dict(),
    }
    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(full_output_dict, f, indent=2)
    logger.info(f"Saved bootstrap robustness report to: {report_output_path}")

    return full_output_dict


if __name__ == "__main__":
    run_bootstrap_pipeline()
