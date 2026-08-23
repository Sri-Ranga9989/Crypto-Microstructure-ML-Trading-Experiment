"""Unit Tests & Leakage Prevention Tests for Phase 4 Target Generation."""

import pytest
import numpy as np
import pandas as pd
from src.labels.target_generator import TargetGenerator


@pytest.fixture
def target_generator():
    return TargetGenerator()


@pytest.fixture
def deterministic_price_series():
    """Create a deterministic price series of 100 bars."""
    mids = np.array([50000.0 + i * 2.0 for i in range(100)], dtype=np.float64)
    df = pd.DataFrame({
        "timestamp": [1700000000000 + i * 1000 for i in range(100)],
        "mid_price": mids,
        "feature_1": np.random.rand(100),
        "feature_2": np.random.rand(100),
    })
    return df


def test_future_return_mathematical_formula(target_generator, deterministic_price_series):
    """Test that future_return[t] equals (mid[t+h] - mid[t]) / mid[t]."""
    df = deterministic_price_series
    mids = df["mid_price"].values

    for h in [5, 10, 30]:
        f_ret = target_generator.compute_future_return(mids, horizon_bars=h)
        assert len(f_ret) == len(mids)

        # For index 0 <= t < len - h, verify exact formula
        for t in [0, 10, 40, len(mids) - h - 1]:
            expected_ret = (mids[t + h] - mids[t]) / mids[t]
            assert np.isclose(f_ret[t], expected_ret, atol=1e-7)


def test_future_return_end_of_series_nans(target_generator, deterministic_price_series):
    """Test that exactly the last h elements are NaN."""
    df = deterministic_price_series
    mids = df["mid_price"].values

    for h in [5, 10, 30]:
        f_ret = target_generator.compute_future_return(mids, horizon_bars=h)
        # The last h elements must be NaN
        assert np.all(np.isnan(f_ret[-h:])), f"Last {h} elements must be NaN"
        # Elements before that must not be NaN
        assert not np.any(np.isnan(f_ret[:-h])), f"Elements before last {h} must be valid"


def test_ternary_labeling_logic(target_generator):
    """Test ternary threshold classification logic: UP (+1), FLAT (0), DOWN (-1)."""
    theta = 0.0010  # 10 bps
    returns = np.array([
        0.0025,   # > +theta -> UP (+1)
        0.0005,   # within [-theta, +theta] -> FLAT (0)
        -0.0015,  # < -theta -> DOWN (-1)
        0.0000,   # FLAT (0)
        np.nan,   # NaN -> NaN
    ])

    labels = target_generator.label_ternary_returns(returns, threshold_theta=theta)
    assert labels[0] == TargetGenerator.LABEL_UP
    assert labels[1] == TargetGenerator.LABEL_FLAT
    assert labels[2] == TargetGenerator.LABEL_DOWN
    assert labels[3] == TargetGenerator.LABEL_FLAT
    assert np.isnan(labels[4])


def test_configurable_threshold(target_generator, deterministic_price_series):
    """Test that adjusting threshold theta dynamically adjusts class balances."""
    df = deterministic_price_series
    # Strict low threshold: more UP/DOWN
    df_low = target_generator.add_targets(df, horizons_sec=[5], threshold_theta=0.00001)
    rep_low = target_generator.compute_distribution_report(df_low, horizons_sec=[5], threshold_theta=0.00001)

    # Wide high threshold: mostly FLAT
    df_high = target_generator.add_targets(df, horizons_sec=[5], threshold_theta=0.01000)
    rep_high = target_generator.compute_distribution_report(df_high, horizons_sec=[5], threshold_theta=0.01000)

    # With monotonically rising prices, low threshold should have more UP than high threshold
    assert rep_low.horizons_report["5s"].up_count > rep_high.horizons_report["5s"].up_count
    assert rep_high.horizons_report["5s"].flat_count > rep_low.horizons_report["5s"].flat_count


def test_separate_features_and_targets_leakage_defense(target_generator, deterministic_price_series):
    """Rigorous leakage check: feature matrix X must contain ZERO future or target columns."""
    df = target_generator.add_targets(deterministic_price_series, horizons_sec=[5, 10], threshold_theta=0.0002)

    feature_cols = ["feature_1", "feature_2"]
    X, y = target_generator.separate_features_and_targets(df, feature_cols=feature_cols, target_col="target_label_5s")

    assert list(X.columns) == ["feature_1", "feature_2"]
    assert "target_label_5s" not in X.columns
    assert "target_return_5s" not in X.columns
    assert "mid_price" not in X.columns
    assert len(X) == len(y)
    assert not y.isna().any()

    # Attempting to sneak a target into feature_cols must raise ValueError
    with pytest.raises(ValueError, match="LEAKAGE VIOLATION"):
        target_generator.separate_features_and_targets(
            df,
            feature_cols=["feature_1", "target_return_5s"],
            target_col="target_label_5s",
        )


def test_severe_imbalance_detection(target_generator, deterministic_price_series):
    """Test that extreme thresholds trigger severe imbalance diagnostic warning."""
    df = target_generator.add_targets(deterministic_price_series, horizons_sec=[5], threshold_theta=1.0)
    report = target_generator.compute_distribution_report(df, horizons_sec=[5], threshold_theta=1.0)
    assert report.horizons_report["5s"].severe_imbalance_detected is True
    assert "FLAT dominates dataset" in report.horizons_report["5s"].imbalance_warning
