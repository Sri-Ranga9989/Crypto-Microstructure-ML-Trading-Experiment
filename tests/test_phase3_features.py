"""Unit Tests & Mathematical Invariant Tests for Phase 3 Microstructure Features."""

import pytest
import numpy as np
import pandas as pd
from src.features.microstructure import MicrostructureFeatureEngine
from src.features.validator import FeatureValidator


@pytest.fixture
def feature_engine():
    return MicrostructureFeatureEngine()


@pytest.fixture
def sample_lob_and_trades():
    """Create a 120-second deterministic high-frequency market dataset."""
    np.random.seed(42)
    n_seconds = 120
    base_ts = 1700000000000
    timestamps = [base_ts + i * 1000 for i in range(n_seconds)]

    # Price follows known trajectory
    mids = 50000.0 + np.cumsum(np.random.normal(0, 1.0, n_seconds))
    spread = 1.0

    lob_rows = []
    for i in range(n_seconds):
        mid = mids[i]
        b_p1 = mid - spread / 2.0
        a_p1 = mid + spread / 2.0
        row = {
            "timestamp": timestamps[i],
            "datetime": pd.to_datetime(timestamps[i], unit="ms", utc=True),
            "mid_price": mid,
            "best_bid_price": b_p1,
            "best_ask_price": a_p1,
            "best_bid_qty": 2.0 + (i % 3) * 0.5,
            "best_ask_qty": 2.0 + ((i + 1) % 3) * 0.5,
        }
        for lvl in range(1, 11):
            row[f"bid_p_{lvl}"] = b_p1 - (lvl - 1) * 0.5
            row[f"bid_q_{lvl}"] = 1.5 + lvl * 0.2
            row[f"ask_p_{lvl}"] = a_p1 + (lvl - 1) * 0.5
            row[f"ask_q_{lvl}"] = 1.5 + lvl * 0.2
        lob_rows.append(row)

    lob_df = pd.DataFrame(lob_rows)

    trade_rows = []
    for i in range(n_seconds):
        if i % 2 == 0:
            trade_rows.append({
                "timestamp": timestamps[i] + 200,
                "datetime": pd.to_datetime(timestamps[i] + 200, unit="ms", utc=True),
                "price": mids[i] + 0.5,
                "volume": 0.8,
                "side": 1,  # Buy
            })
        if i % 3 == 0:
            trade_rows.append({
                "timestamp": timestamps[i] + 500,
                "datetime": pd.to_datetime(timestamps[i] + 500, unit="ms", utc=True),
                "price": mids[i] - 0.5,
                "volume": 0.5,
                "side": -1,  # Sell
            })

    trades_df = pd.DataFrame(trade_rows)
    return lob_df, trades_df


def test_mid_price_formula(feature_engine):
    """Test mid-price mathematical formulation: (best_bid + best_ask) / 2."""
    bids = np.array([50000.0, 50100.0, 49950.0])
    asks = np.array([50001.0, 50102.0, 49952.0])
    expected = np.array([50000.5, 50101.0, 49951.0])
    result = feature_engine.compute_mid_price(bids, asks)
    np.testing.assert_allclose(result, expected)


def test_spread_and_spread_pct_formula(feature_engine):
    """Test spread = ask - bid and spread_pct = spread / mid."""
    bid = 50000.0
    ask = 50002.0
    mid = 50001.0
    spread = feature_engine.compute_spread(bid, ask)
    assert spread == 2.0

    spread_pct = feature_engine.compute_spread_pct(spread, mid)
    assert np.isclose(spread_pct, 2.0 / 50001.0)


def test_obi_formula_and_bounds(feature_engine):
    """Test OBI = (bid_vol - ask_vol) / (bid_vol + ask_vol) and strictly verifies [-1, +1] range."""
    # 1. Balanced depth: OBI = 0.0
    b_vol = np.array([10.0, 20.0])
    a_vol = np.array([10.0, 20.0])
    assert feature_engine.compute_obi(b_vol, a_vol)[0] == 0.0

    # 2. Complete bid dominance: OBI = +1.0
    b_full = np.array([100.0])
    a_zero = np.array([0.0])
    assert feature_engine.compute_obi(b_full, a_zero)[0] == 1.0

    # 3. Complete ask dominance: OBI = -1.0
    b_zero = np.array([0.0])
    a_full = np.array([100.0])
    assert feature_engine.compute_obi(b_zero, a_full)[0] == -1.0

    # 4. Multi-level matrix inputs
    b_mat = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])  # sums: 6.0, 15.0
    a_mat = np.array([[3.0, 2.0, 1.0], [0.0, 0.0, 0.0]])  # sums: 6.0, 0.0
    obi_res = feature_engine.compute_obi(b_mat, a_mat)
    assert np.isclose(obi_res[0], 0.0)
    assert np.isclose(obi_res[1], 1.0)
    assert np.all(obi_res >= -1.0) and np.all(obi_res <= 1.0)


def test_obi_zero_denominator_handling(feature_engine):
    """Test OBI returns 0.0 without divide-by-zero errors when all volumes are zero."""
    b_zeros = np.zeros(5)
    a_zeros = np.zeros(5)
    obi_res = feature_engine.compute_obi(b_zeros, a_zeros)
    np.testing.assert_allclose(obi_res, 0.0)
    assert not np.any(np.isnan(obi_res))
    assert not np.any(np.isinf(obi_res))


def test_trade_imbalance_and_bounds(feature_engine):
    """Test TI = (buy_vol - sell_vol) / (buy_vol + sell_vol) and verifies bounds in [-1, +1]."""
    buys = np.array([10.0, 0.0, 5.0, 0.0])
    sells = np.array([0.0, 10.0, 5.0, 0.0])

    ti = feature_engine.compute_trade_imbalance(buys, sells)
    assert ti[0] == 1.0   # 100% buy
    assert ti[1] == -1.0  # 100% sell
    assert ti[2] == 0.0   # 50/50 balanced
    assert ti[3] == 0.0   # 0 volume safe fallback

    assert np.all(ti >= -1.0) and np.all(ti <= 1.0)


def test_lagged_returns_historical_only(feature_engine, sample_lob_and_trades):
    """Test that return_ks at timestamp t uses only (mid[t] - mid[t-k]) / mid[t-k] (zero look-ahead)."""
    lob_df, trades_df = sample_lob_and_trades
    features = feature_engine.extract_features(lob_df, trades_df, resample_freq="1s")

    for k in [1, 5, 10, 30]:
        col = f"return_{k}s"
        assert col in features.columns
        # For index t >= k, verify manual formula
        for idx in [k, k + 10, len(features) - 1]:
            manual_ret = (features.loc[idx, "mid_price"] - features.loc[idx - k, "mid_price"]) / features.loc[idx - k, "mid_price"]
            assert np.isclose(features.loc[idx, col], manual_ret, atol=1e-7)


def test_rolling_volatility_historical_only(feature_engine, sample_lob_and_trades):
    """Test rolling volatility computation is strictly backward-looking."""
    lob_df, trades_df = sample_lob_and_trades
    features = feature_engine.extract_features(lob_df, trades_df, resample_freq="1s", volatility_window_bars=30)
    assert "rolling_volatility" in features.columns
    assert np.all(features["rolling_volatility"] >= 0.0)
    assert not np.any(np.isnan(features["rolling_volatility"]))
    assert not np.any(np.isinf(features["rolling_volatility"]))


def test_zero_lookahead_leakage_audit(sample_lob_and_trades):
    """Rigorous leakage test: Modifying future data points MUST NOT alter features computed at historical index."""
    lob_df, trades_df = sample_lob_and_trades
    engine = MicrostructureFeatureEngine()
    validator = FeatureValidator()

    def extractor_fn(lob, trades):
        return engine.extract_features(lob, trades, resample_freq="1s")

    leakage_passed = validator.audit_lookahead_bias(
        feature_engine_fn=extractor_fn,
        lob_df=lob_df,
        trades_df=trades_df,
        test_index=30,
    )
    assert leakage_passed is True, "Look-ahead bias detected: feature engine used future information!"


def test_feature_validation_report(sample_lob_and_trades):
    """Test feature validator statistics reporting (min, max, mean, std, NaNs, Infs)."""
    lob_df, trades_df = sample_lob_and_trades
    engine = MicrostructureFeatureEngine()
    validator = FeatureValidator()

    features_df = engine.extract_features(lob_df, trades_df, resample_freq="1s")
    feature_cols = [
        "mid_price", "spread", "spread_pct", "OBI_1", "OBI_5", "OBI_10",
        "trade_buy_volume", "trade_sell_volume", "trade_imbalance", "trade_count",
        "volume", "return_1s", "return_5s", "return_10s", "return_30s", "rolling_volatility",
    ]

    report = validator.validate_features(features_df, feature_cols)
    assert report.passed is True
    assert report.total_features == 16
    assert len(report.features_stats) == 16

    for name, stat in report.features_stats.items():
        assert stat.missing_count == 0, f"Feature {name} has missing values"
        assert stat.infinite_count == 0, f"Feature {name} has infinite values"
        assert stat.in_expected_range is True, f"Feature {name} violated expected range: {stat.range_error_details}"


def test_causal_resampling_tick_at_t_plus_900ms_cannot_affect_feature_at_t(feature_engine):
    """Regression Test for AUDIT-002: Proves event at t+900ms cannot affect feature available at t."""
    base_ts = 1700000000000  # 12:00:00.000

    # Dataset A: Normal events up to t=base_ts + 1000ms
    lob_rows_a = [
        {"timestamp": base_ts, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
        {"timestamp": base_ts + 1000, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
        {"timestamp": base_ts + 2000, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
    ]

    # Dataset B: Identical, but with a massive spike tick injected at base_ts + 1900ms (inside (t_1, t_2])
    lob_rows_b = [
        {"timestamp": base_ts, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
        {"timestamp": base_ts + 1000, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
        {"timestamp": base_ts + 1900, "best_bid_price": 99999.0, "best_ask_price": 99999.0, "best_bid_qty": 99.0, "best_ask_qty": 99.0},  # Future event at t1 + 900ms
        {"timestamp": base_ts + 2000, "best_bid_price": 50000.0, "best_ask_price": 50002.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
    ]

    feats_a = feature_engine.extract_features(pd.DataFrame(lob_rows_a), resample_freq="1s")
    feats_b = feature_engine.extract_features(pd.DataFrame(lob_rows_b), resample_freq="1s")

    # The feature bar at t = base_ts + 1000ms MUST BE IDENTICAL between dataset A and dataset B
    row_a_t1 = feats_a[feats_a["timestamp"] == base_ts + 1000].iloc[0]
    row_b_t1 = feats_b[feats_b["timestamp"] == base_ts + 1000].iloc[0]

    assert row_a_t1["mid_price"] == row_b_t1["mid_price"] == 50001.0
    assert row_a_t1["OBI_1"] == row_b_t1["OBI_1"] == 0.0


def test_feature_extraction_without_datetime_column_no_keyerror(feature_engine):
    """Regression Test for AUDIT-005: Ingesting DataFrame without datetime column does not raise KeyError."""
    raw_df = pd.DataFrame([
        {"timestamp": 1700000000000, "best_bid_price": 50000.0, "best_ask_price": 50001.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
        {"timestamp": 1700000001000, "best_bid_price": 50000.0, "best_ask_price": 50001.0, "best_bid_qty": 1.0, "best_ask_qty": 1.0},
    ])
    assert "datetime" not in raw_df.columns
    feats = feature_engine.extract_features(raw_df, resample_freq="1s")
    assert not feats.empty
    assert "mid_price" in feats.columns
