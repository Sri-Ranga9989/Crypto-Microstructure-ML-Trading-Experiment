"""Unit Tests for Phase 10 Cost-Aware Historical Taker Backtester."""

import pytest
import numpy as np
import pandas as pd
from src.backtest.engine import CostAwareTakerBacktester, BacktestResult
from src.backtest.portfolio import Portfolio
from src.risk.expected_value import DecisionThresholds


@pytest.fixture
def sample_market_df():
    """Create a high-fidelity synthetic market dataframe with L2 order book depth."""
    n = 20
    timestamps = [1700000000000 + i * 1000 for i in range(n)]
    
    rows = []
    base_mid = 36000.0
    for i in range(n):
        mid = base_mid + (i * 2.0)
        spread = 2.0
        best_bid = mid - (spread / 2.0)
        best_ask = mid + (spread / 2.0)

        row = {
            "timestamp": timestamps[i],
            "mid_price": mid,
            "best_bid_price": best_bid,
            "best_ask_price": best_ask,
            "spread_pct": spread / mid,
            "rolling_volatility": 0.0010,
        }
        # Add 10 depth levels
        for lvl in range(1, 11):
            row[f"bid_p_{lvl}"] = best_bid - (lvl - 1) * 0.5
            row[f"bid_q_{lvl}"] = 0.5 * lvl
            row[f"ask_p_{lvl}"] = best_ask + (lvl - 1) * 0.5
            row[f"ask_q_{lvl}"] = 0.5 * lvl

        rows.append(row)

    return pd.DataFrame(rows)


def test_taker_buy_executes_at_ask_not_midpoint(sample_market_df):
    """Test 1: Taker BUY executes strictly at/above Best Ask and NEVER at the midpoint."""
    backtester = CostAwareTakerBacktester(taker_fee_bps=10.0, fixed_slippage_bps=2.0)
    row = sample_market_df.iloc[0]

    exec_p, best_ask, qty, fee, slip = backtester.simulate_taker_buy(row, notional_target=100.0)

    assert exec_p >= best_ask
    assert exec_p > row["mid_price"]  # Never at mid
    assert fee > 0
    assert slip > 0


def test_taker_sell_executes_at_bid_not_midpoint(sample_market_df):
    """Test 2: Taker SELL executes strictly at/below Best Bid and NEVER at the midpoint."""
    backtester = CostAwareTakerBacktester(taker_fee_bps=10.0, fixed_slippage_bps=2.0)
    row = sample_market_df.iloc[0]

    exec_p, best_bid, fee, slip = backtester.simulate_taker_sell(row, quantity_to_sell=0.01)

    assert exec_p <= best_bid
    assert exec_p < row["mid_price"]  # Never at mid
    assert fee > 0
    assert slip > 0


def test_order_book_walking_for_large_orders(sample_market_df):
    """Test 3: Large order exceeding top-level liquidity walks deeper book levels and increases VWAP."""
    backtester = CostAwareTakerBacktester(taker_fee_bps=0.0, fixed_slippage_bps=0.0, depth_walk_enabled=True)
    row = sample_market_df.iloc[0]

    # Small order (fits within top level 0.5 BTC)
    exec_small, _, _, _, _ = backtester.simulate_taker_buy(row, notional_target=100.0)

    # Large order (exceeds top level 0.5 BTC = ~18,000 USDT)
    exec_large, _, _, _, _ = backtester.simulate_taker_buy(row, notional_target=50000.0)

    assert exec_large > exec_small


def test_zero_future_data_access_in_backtester(sample_market_df):
    """Test 4: Modifying future market rows at t > k must NOT change backtest history or equity at t <= k."""
    thresholds = DecisionThresholds(min_net_ev=-1.0, min_win_prob=0.0) # Always trade
    backtester = CostAwareTakerBacktester(thresholds=thresholds)

    # Synthetic probabilities (always signal BUY)
    probs = np.zeros((len(sample_market_df), 3))
    probs[:, 2] = 0.90  # P(UP) = 0.90

    res_clean = backtester.run_backtest(sample_market_df, probs)

    # Adversarially perturb future rows (e.g. from index 10 onwards by adding price jump)
    df_perturbed = sample_market_df.copy()
    for col in df_perturbed.columns:
        if "p" in col and col != "timestamp":
            df_perturbed.loc[10:, col] = df_perturbed.loc[10:, col] + 5000.0

    res_perturbed = backtester.run_backtest(df_perturbed, probs)

    # First 10 equity points must be perfectly identical
    pd.testing.assert_series_equal(
        res_clean.equity_curve["equity"].iloc[:10],
        res_perturbed.equity_curve["equity"].iloc[:10],
    )


def test_portfolio_accounting_and_fee_deduction():
    """Test 5: Portfolio accurately records Net PnL = Gross PnL - Fees - Slippage and exact cash reconciliation."""
    port = Portfolio(initial_capital=100.0)

    # Buy at expected 35998.0, executed 36000.0 (slippage $0.004) with $0.05 fee
    # Quantity: 0.002 BTC. Cash spent: (0.002 * 36000) + 0.05 = 72.05. Remaining cash: 27.95
    port.execute_buy(timestamp=1000, executed_price=36000.0, expected_price=35998.0, quantity=0.002, fee=0.05, slippage=0.004)
    assert port.is_in_position
    assert np.isclose(port.cash, 27.95)

    # Sell at expected 36102.0, executed 36100.0 (slippage $0.004) with $0.05 fee
    # Gross price PnL = (36102 - 35998) * 0.002 = +0.208
    # Total fees = 0.05 + 0.05 = 0.10
    # Total slippage = 0.004 + 0.004 = 0.008
    # Expected Net PnL = 0.208 - 0.10 - 0.008 = +0.100
    # Proceeds = (0.002 * 36100) - 0.05 = 72.20 - 0.05 = 72.15
    # Final cash = 27.95 + 72.15 = 100.10
    record = port.execute_sell(timestamp=2000, executed_price=36100.0, expected_price=36102.0, fee=0.05, slippage=0.004)

    assert not port.is_in_position
    assert np.isclose(record.gross_pnl, 0.208)
    assert np.isclose(record.net_pnl, 0.100)
    assert np.isclose(port.realized_net_pnl, 0.100)
    assert np.isclose(port.cash, 100.10)

    # Strict assertion: sum of closed trade net P&L == portfolio realized net P&L == delta cash
    closed_trades = [t for t in port.trades_history if t.side == "SELL"]
    sum_trade_net_pnl = sum(t.net_pnl for t in closed_trades)
    assert np.isclose(sum_trade_net_pnl, port.realized_net_pnl, atol=1e-5)
    assert np.isclose(port.cash - port.initial_capital, port.realized_net_pnl, atol=1e-5)


def test_spot_no_shorting_constraint():
    """Test 6: Spot portfolio raises RuntimeError if sell is attempted without long inventory."""
    port = Portfolio(initial_capital=100.0)
    with pytest.raises(RuntimeError, match="no crypto inventory"):
        port.execute_sell(timestamp=1000, executed_price=36000.0, expected_price=36000.0, fee=0.1, slippage=0.01)
