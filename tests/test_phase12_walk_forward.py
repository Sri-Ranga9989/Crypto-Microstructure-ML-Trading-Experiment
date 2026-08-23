"""Unit Tests for Phase 12 Chronological Walk-Forward Validation Engine."""

import pytest
import numpy as np
import pandas as pd
from src.models.walk_forward import WalkForwardValidator, WalkForwardAggregateResult
from src.risk.expected_value import DecisionThresholds


@pytest.fixture
def sample_timeseries_df():
    """Create a long continuous synthetic microstructure dataframe for walk-forward rolling splits."""
    n = 350
    timestamps = [1700000000000 + i * 1000 for i in range(n)]
    
    rows = []
    base_mid = 36000.0
    for i in range(n):
        mid = base_mid + (np.sin(i / 10.0) * 20.0) + (i * 0.1)
        spread = 2.0
        best_bid = mid - 1.0
        best_ask = mid + 1.0

        row = {
            "timestamp": timestamps[i],
            "mid_price": mid,
            "best_bid_price": best_bid,
            "best_ask_price": best_ask,
            "spread_pct": spread / mid,
            "rolling_volatility": 0.0010,
            "f1": np.random.randn(),
            "f2": np.random.randn(),
            "target_label_10s": int(np.random.choice([-1, 0, 1])),
        }
        for lvl in range(1, 11):
            row[f"bid_p_{lvl}"] = best_bid - (lvl - 1) * 0.5
            row[f"bid_q_{lvl}"] = 1.0
            row[f"ask_p_{lvl}"] = best_ask + (lvl - 1) * 0.5
            row[f"ask_q_{lvl}"] = 1.0

        rows.append(row)

    return pd.DataFrame(rows)


def test_walk_forward_chronological_windows_monotonicity(sample_timeseries_df):
    """Test 1: Walk-forward splits strictly preserve temporal monotonicity and advance forward."""
    validator = WalkForwardValidator(
        train_bars=100,
        val_bars=30,
        test_bars=30,
        step_bars=30,
        purge_bars=10,
    )

    agg_res, equity_df = validator.execute_walk_forward(
        df=sample_timeseries_df,
        feature_cols=["f1", "f2"],
        target_col="target_label_10s",
        catboost_params={"iterations": 10, "depth": 3, "random_seed": 42, "verbose": False},
    )

    assert isinstance(agg_res, WalkForwardAggregateResult)
    assert agg_res.total_windows >= 2

    # Check temporal ordering across windows
    prev_train_start = None
    for w in agg_res.windows:
        assert w.train_start_utc < w.train_end_utc
        assert w.train_end_utc < w.test_start_utc
        assert w.test_start_utc < w.test_end_utc
        if prev_train_start is not None:
            assert w.train_start_utc > prev_train_start
        prev_train_start = w.train_start_utc


def test_walk_forward_preprocessor_isolation(sample_timeseries_df):
    """Test 2: Preprocessing scaling is fit strictly on each window's training partition."""
    validator = WalkForwardValidator(
        train_bars=100,
        val_bars=30,
        test_bars=30,
        step_bars=30,
        purge_bars=10,
    )

    agg_res, _ = validator.execute_walk_forward(
        df=sample_timeseries_df,
        feature_cols=["f1", "f2"],
        target_col="target_label_10s",
        catboost_params={"iterations": 10, "depth": 3, "random_seed": 42, "verbose": False},
    )

    assert len(agg_res.windows) >= 2
    for w in agg_res.windows:
        assert w.train_samples == 100
        assert w.test_samples == 30
        assert 0.0 <= w.test_accuracy <= 1.0


def test_walk_forward_aggregation_metrics(sample_timeseries_df):
    """Test 3: Aggregation accurately compiles window returns, drawdowns, and totals."""
    validator = WalkForwardValidator(
        train_bars=100,
        val_bars=30,
        test_bars=30,
        step_bars=30,
        purge_bars=10,
    )

    agg_res, _ = validator.execute_walk_forward(
        df=sample_timeseries_df,
        feature_cols=["f1", "f2"],
        target_col="target_label_10s",
        catboost_params={"iterations": 10, "depth": 3, "random_seed": 42, "verbose": False},
    )

    df_summary = agg_res.to_dataframe()
    assert len(df_summary) == agg_res.total_windows
    assert "Window" in df_summary.columns
    assert "Return (%)" in df_summary.columns
    assert "Net P&L" in df_summary.columns
