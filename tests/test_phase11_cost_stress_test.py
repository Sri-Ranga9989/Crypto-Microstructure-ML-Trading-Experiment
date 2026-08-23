"""Unit Tests for Phase 11 Transaction-Cost Stress Testing."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from src.backtest.stress_test import TransactionCostStressTester, CostStressTestReport
from src.risk.expected_value import DecisionThresholds


@pytest.fixture
def synthetic_trading_data():
    """Create synthetic market dataframe and model probabilities with active profitable trades."""
    n = 30
    timestamps = [1700000000000 + i * 1000 for i in range(n)]
    
    rows = []
    base_mid = 36000.0
    for i in range(n):
        # Rising price market
        mid = base_mid + (i * 10.0)
        spread = 2.0
        best_bid = mid - (spread / 2.0)
        best_ask = mid + (spread / 2.0)

        row = {
            "timestamp": timestamps[i],
            "mid_price": mid,
            "best_bid_price": best_bid,
            "best_ask_price": best_ask,
            "spread_pct": spread / mid,
            "rolling_volatility": 0.0050,
        }
        for lvl in range(1, 11):
            row[f"bid_p_{lvl}"] = best_bid - (lvl - 1) * 0.5
            row[f"bid_q_{lvl}"] = 1.0
            row[f"ask_p_{lvl}"] = best_ask + (lvl - 1) * 0.5
            row[f"ask_q_{lvl}"] = 1.0

        rows.append(row)

    df = pd.DataFrame(rows)
    probs = np.zeros((n, 3))
    # Signal BUY at bar 0
    probs[0, 2] = 0.90
    probs[0, 0] = 0.05
    probs[0, 1] = 0.05

    return df, probs


def test_stress_test_runs_all_cost_tiers(synthetic_trading_data):
    """Test 1: Stress tester evaluates exact 6 cost tiers [0, 5, 10, 15, 20, 30] bps."""
    df, probs = synthetic_trading_data
    thresholds = DecisionThresholds(min_net_ev=-1.0, min_win_prob=0.0) # Enable trades
    tester = TransactionCostStressTester(thresholds=thresholds)

    report = tester.run_stress_test(df, probs)
    assert isinstance(report, CostStressTestReport)
    assert len(report.cost_tiers) == 6
    assert [t.cost_bps for t in report.cost_tiers] == [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]


def test_stress_test_monotonic_degradation(synthetic_trading_data):
    """Test 2: Higher fees strictly reduce or keep equal net return across cost tiers."""
    df, probs = synthetic_trading_data
    thresholds = DecisionThresholds(min_net_ev=-1.0, min_win_prob=0.0)
    tester = TransactionCostStressTester(thresholds=thresholds)

    report = tester.run_stress_test(df, probs)
    returns = [t.return_pct for t in report.cost_tiers]
    
    # Verify non-increasing returns
    for i in range(len(returns) - 1):
        assert returns[i] >= returns[i + 1]


def test_cost_vs_return_plot_generation(synthetic_trading_data, tmp_path):
    """Test 3: Stress tester successfully generates and saves the cost vs return plot."""
    df, probs = synthetic_trading_data
    thresholds = DecisionThresholds(min_net_ev=-1.0, min_win_prob=0.0)
    tester = TransactionCostStressTester(thresholds=thresholds)

    report = tester.run_stress_test(df, probs)
    plot_file = tmp_path / "cost_vs_net_return.png"
    saved_path = tester.plot_cost_vs_return(report, plot_file)

    assert saved_path.exists()
    assert saved_path.stat().st_size > 0
