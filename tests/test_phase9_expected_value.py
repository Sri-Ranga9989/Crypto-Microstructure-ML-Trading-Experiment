"""Unit Tests for Phase 9 Expected-Value (NetEV) Decision Engine."""

import pytest
import numpy as np
import pandas as pd
from src.risk.expected_value import (
    DecisionThresholds,
    ExpectedValueEngine,
    ExpectedValueMetrics,
)


def test_positive_ev_trade_approved():
    """Test 1: Strong positive EV where NetEV exceeds minimum hurdle produces approved BUY signal."""
    thresholds = DecisionThresholds(min_net_ev=0.0005, min_win_prob=0.50, default_target_return=0.0050)
    # 0 bps fee assumption for clean test
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=0.0, fixed_slippage_bps=0.0)

    # P(UP)=0.80, P(DOWN)=0.10, P(FLAT)=0.10
    res = engine.evaluate_candidate_trade(p_down=0.10, p_flat=0.10, p_up=0.80, spread_pct=0.0001)

    assert res.trade_approved is True
    assert res.direction == "BUY"
    assert res.gross_ev > 0
    assert res.net_ev > thresholds.min_net_ev
    assert res.rejection_reason is None


def test_negative_ev_trade_rejected():
    """Test 2: Negative Gross EV is strictly rejected."""
    thresholds = DecisionThresholds(min_net_ev=0.0001, min_win_prob=0.35, default_target_return=0.0020)
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=5.0, fixed_slippage_bps=1.0)

    # P(UP)=0.20, P(DOWN)=0.60, P(FLAT)=0.20 -> Loss prob = 0.60
    res = engine.evaluate_candidate_trade(p_down=0.60, p_flat=0.20, p_up=0.20)

    assert res.trade_approved is False
    assert res.direction == "HOLD"
    assert res.gross_ev < 0
    assert res.net_ev < 0
    assert "below minimum threshold" in res.rejection_reason or "Negative" in res.rejection_reason


def test_zero_ev_trade_rejected():
    """Test 3: Zero Gross EV (fair coin with zero fee edge) fails net hurdle and is rejected."""
    thresholds = DecisionThresholds(min_net_ev=0.0001, min_win_prob=0.35, default_target_return=0.0020)
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=5.0, fixed_slippage_bps=1.0)

    # Equal 50/50 win/loss with 0 flat
    res = engine.evaluate_candidate_trade(p_down=0.50, p_flat=0.0, p_up=0.50)

    assert res.trade_approved is False
    assert res.direction == "HOLD"
    assert np.isclose(res.gross_ev, 0.0)
    assert res.net_ev < 0  # Dragged negative by costs


def test_flat_state_mathematics_not_full_loss():
    """Test 4 (Regression for AUDIT-004): FLAT probability does NOT penalize as a full loss."""
    thresholds = DecisionThresholds(min_net_ev=0.0001, min_win_prob=0.35, default_target_return=0.0010)
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=0.0, fixed_slippage_bps=0.0)

    # P(UP)=0.40, P(FLAT)=0.50, P(DOWN)=0.10, theta=10 bps (0.0010)
    # GrossEV = (0.40 * 0.0010) - (0.10 * 0.0010) + (0.50 * 0.0) = 0.00040 - 0.00010 = +0.00030 (+3.0 bps)
    res = engine.evaluate_candidate_trade(p_down=0.10, p_flat=0.50, p_up=0.40, spread_pct=0.0)

    assert np.isclose(res.gross_ev, 0.00030)
    assert res.gross_ev > 0
    assert res.prob_flat == 0.50
    assert res.prob_win == 0.40
    assert res.prob_loss == 0.10


def test_up_flat_down_combinations():
    """Test 5 (AUDIT-004): Verify various UP/FLAT/DOWN combinations behave consistently with expectation."""
    engine = ExpectedValueEngine(taker_fee_bps=0.0, fixed_slippage_bps=0.0)

    # 1. 100% FLAT -> GrossEV = 0.0
    res_flat = engine.evaluate_candidate_trade(p_down=0.0, p_flat=1.0, p_up=0.0, spread_pct=0.0)
    assert np.isclose(res_flat.gross_ev, 0.0)

    # 2. 100% UP -> GrossEV = +ExpectedGain
    res_up = engine.evaluate_candidate_trade(p_down=0.0, p_flat=0.0, p_up=1.0, spread_pct=0.0)
    assert np.isclose(res_up.gross_ev, res_up.expected_gain)

    # 3. 100% DOWN -> GrossEV = -ExpectedLoss
    res_down = engine.evaluate_candidate_trade(p_down=1.0, p_flat=0.0, p_up=0.0, spread_pct=0.0)
    assert np.isclose(res_down.gross_ev, -res_down.expected_loss)


def test_high_probability_poor_payoff():
    """Test 6: High win rate (90%) but asymmetric poor payoff (Gain=1 bps, Loss=20 bps) produces negative EV."""
    thresholds = DecisionThresholds(
        min_net_ev=0.0001, min_win_prob=0.50, default_target_return=0.0001, gain_multiplier=1.0, loss_multiplier=20.0
    )
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=0.0, fixed_slippage_bps=0.0)

    # P(UP) = 0.90, P(DOWN) = 0.10
    # GrossEV = 0.90*(0.0001) - 0.10*(0.0020) = 0.00009 - 0.00020 = -0.00011 (-1.1 bps)
    res = engine.evaluate_candidate_trade(p_down=0.10, p_flat=0.0, p_up=0.90, spread_pct=0.0)

    assert res.prob_win == 0.90
    assert res.gross_ev < 0
    assert res.trade_approved is False
    assert res.direction == "HOLD"
    assert "Negative or zero Gross EV" in res.rejection_reason


def test_low_probability_high_payoff():
    """Test 7: Low win rate (35%) but asymmetric high payoff (Gain=50 bps, Loss=5 bps) yields positive NetEV."""
    thresholds = DecisionThresholds(
        min_net_ev=0.0005, min_win_prob=0.30, default_target_return=0.0010, gain_multiplier=5.0, loss_multiplier=0.5
    )
    # Taker fee 5 bps, fixed slippage 1 bps -> Total round trip cost = 12 bps (0.0012)
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=5.0, fixed_slippage_bps=1.0)

    # P(UP) = 0.35, P(DOWN) = 0.65
    # Expected Gain = 0.0050, Expected Loss = 0.0005
    # GrossEV = 0.35*(0.0050) - 0.65*(0.0005) = 0.00175 - 0.000325 = +0.001425 (+14.25 bps)
    # Total Cost = 2*(5 bps) + 2*(1 bps) = 12 bps = 0.00120
    # NetEV = 14.25 bps - 12.00 bps = +2.25 bps = +0.000225
    res = engine.evaluate_candidate_trade(p_down=0.65, p_flat=0.0, p_up=0.35, spread_pct=0.0)

    assert res.prob_win == 0.35
    assert res.gross_ev > 0
    assert res.net_ev > 0


def test_cost_exceeding_gross_ev():
    """Test 8: Positive Gross EV (+2 bps) is rejected when transaction costs (24 bps) exceed economic edge."""
    thresholds = DecisionThresholds(min_net_ev=0.0001, min_win_prob=0.40, default_target_return=0.0010)
    # High fee: 10 bps fee + 2 bps slip -> Round trip = 24 bps
    engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=10.0, fixed_slippage_bps=2.0)

    # P(UP) = 0.60, Loss = 0.40 -> GrossEV = 0.60*(10 bps) - 0.40*(10 bps) = +2 bps = +0.0002
    res = engine.evaluate_candidate_trade(p_down=0.40, p_flat=0.0, p_up=0.60, spread_pct=0.0001)

    assert res.gross_ev > 0  # Has gross alpha (+2 bps)
    assert res.net_ev < 0    # But net loss after 25 bps cost!
    assert res.trade_approved is False
    assert "Transaction costs" in res.rejection_reason


def test_batch_evaluation():
    """Test 9: Batch evaluation returns complete structured DataFrame."""
    engine = ExpectedValueEngine(taker_fee_bps=10.0)
    probs = np.array([
        [0.1, 0.1, 0.8],
        [0.7, 0.2, 0.1],
        [0.33, 0.33, 0.34],
    ])
    df_res = engine.evaluate_batch(probs)

    assert len(df_res) == 3
    assert "gross_ev" in df_res.columns
    assert "net_ev" in df_res.columns
    assert "total_cost" in df_res.columns
    assert "trade_approved" in df_res.columns
    assert "direction" in df_res.columns
