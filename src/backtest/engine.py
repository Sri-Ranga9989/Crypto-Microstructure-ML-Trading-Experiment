"""Cost-Aware Chronological Taker Backtesting Engine.

Replays market microstructure data strictly forward in time with:
1. True taker execution (BUY at Ask, SELL at Bid).
2. Limit order book depth walking for market impact.
3. Configurable exchange taker fees (0 to 30 bps).
4. Configurable execution slippage.
5. Spot portfolio accounting with zero leverage and zero future data access.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.backtest.portfolio import Portfolio, TradeRecord
from src.risk.expected_value import DecisionThresholds, ExpectedValueEngine


@dataclass
class BacktestMetrics:
    """Consolidated performance metrics for a backtest simulation."""
    initial_capital: float
    final_capital: float
    net_pnl: float
    return_pct: float
    total_trades: int
    long_trades: int
    short_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    gross_profit: float
    gross_loss: float
    profit_factor: float
    total_fees_paid: float
    total_slippage_paid: float
    max_drawdown_pct: float
    sharpe_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BacktestResult:
    """Full backtest artifacts container."""
    metrics: BacktestMetrics
    equity_curve: pd.DataFrame
    trade_log: pd.DataFrame

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics.to_dict(),
            "trade_log_count": len(self.trade_log),
            "equity_points": len(self.equity_curve),
        }


class CostAwareTakerBacktester:
    """
    Chronological event-driven backtesting engine for cryptocurrency microstructure strategies.
    """

    def __init__(
        self,
        initial_capital: float = 100.0,
        taker_fee_bps: float = 10.0,
        fixed_slippage_bps: float = 2.0,
        holding_period_bars: int = 10,
        thresholds: DecisionThresholds = DecisionThresholds(),
        depth_walk_enabled: bool = True,
    ):
        self.initial_capital = initial_capital
        self.taker_fee_bps = taker_fee_bps
        self.fixed_slippage_bps = fixed_slippage_bps
        self.holding_period_bars = holding_period_bars
        self.thresholds = thresholds
        self.depth_walk_enabled = depth_walk_enabled

        self.ev_engine = ExpectedValueEngine(
            thresholds=self.thresholds,
            taker_fee_bps=self.taker_fee_bps,
            fixed_slippage_bps=self.fixed_slippage_bps,
        )

    def simulate_taker_buy(
        self,
        row: pd.Series,
        notional_target: float,
    ) -> Tuple[float, float, float, float, float]:
        """
        Simulate a taker BUY execution at the ask side with book walking.
        
        Returns:
            (executed_vwap_price, expected_best_ask, filled_quantity, fee_paid, slippage_paid)
        """
        best_ask = float(row.get("best_ask_price", row.get("ask_p_1", row.get("mid_price") + 0.5)))
        target_qty = notional_target / best_ask

        # 1. Walk order book ask depth
        filled_qty = 0.0
        total_cost_spent = 0.0
        remaining_qty = target_qty

        if self.depth_walk_enabled:
            for lvl in range(1, 11):
                p_col = f"ask_p_{lvl}"
                q_col = f"ask_q_{lvl}"
                if p_col in row and q_col in row:
                    p = float(row[p_col])
                    q = float(row[q_col])
                elif lvl == 1:
                    p = best_ask
                    q = float(row.get("best_ask_qty", row.get("ask_q_1", 10.0)))
                else:
                    break

                take_q = min(remaining_qty, q)
                total_cost_spent += take_q * p
                filled_qty += take_q
                remaining_qty -= take_q

                if remaining_qty <= 1e-8:
                    break

            if filled_qty > 0:
                vwap_price = total_cost_spent / filled_qty
            else:
                vwap_price = best_ask
                filled_qty = target_qty
        else:
            vwap_price = best_ask
            filled_qty = target_qty

        # 2. Add fixed execution slippage
        fixed_slip_per_unit = vwap_price * (self.fixed_slippage_bps / 10000.0)
        final_exec_price = vwap_price + fixed_slip_per_unit

        # Strict assertion: Taker BUY price must NEVER execute at or below mid price
        mid = float(row.get("mid_price", (best_ask + float(row.get("best_bid_price", best_ask - 1.0))) / 2.0))
        assert final_exec_price > mid, f"VIOLATION: Taker BUY executed at {final_exec_price} <= mid {mid}"

        # 3. Calculate Fee and Total Slippage
        fee_paid = filled_qty * final_exec_price * (self.taker_fee_bps / 10000.0)
        slippage_paid = (final_exec_price - best_ask) * filled_qty

        return final_exec_price, best_ask, filled_qty, fee_paid, slippage_paid

    def simulate_taker_sell(
        self,
        row: pd.Series,
        quantity_to_sell: float,
    ) -> Tuple[float, float, float, float]:
        """
        Simulate a taker SELL execution at the bid side with book walking.
        
        Returns:
            (executed_vwap_price, expected_best_bid, fee_paid, slippage_paid)
        """
        best_bid = float(row.get("best_bid_price", row.get("bid_p_1", row.get("mid_price") - 0.5)))

        # 1. Walk order book bid depth
        filled_qty = 0.0
        total_proceeds = 0.0
        remaining_qty = quantity_to_sell

        if self.depth_walk_enabled:
            for lvl in range(1, 11):
                p_col = f"bid_p_{lvl}"
                q_col = f"bid_q_{lvl}"
                if p_col in row and q_col in row:
                    p = float(row[p_col])
                    q = float(row[q_col])
                elif lvl == 1:
                    p = best_bid
                    q = float(row.get("best_bid_qty", row.get("bid_q_1", 10.0)))
                else:
                    break

                take_q = min(remaining_qty, q)
                total_proceeds += take_q * p
                filled_qty += take_q
                remaining_qty -= take_q

                if remaining_qty <= 1e-8:
                    break

            if filled_qty > 0:
                vwap_price = total_proceeds / filled_qty
            else:
                vwap_price = best_bid
        else:
            vwap_price = best_bid

        # 2. Add fixed execution slippage
        fixed_slip_per_unit = vwap_price * (self.fixed_slippage_bps / 10000.0)
        final_exec_price = vwap_price - fixed_slip_per_unit

        # Strict assertion: Taker SELL price must NEVER execute at or above mid price
        mid = float(row.get("mid_price", (best_bid + float(row.get("best_ask_price", best_bid + 1.0))) / 2.0))
        assert final_exec_price < mid, f"VIOLATION: Taker SELL executed at {final_exec_price} >= mid {mid}"

        # 3. Calculate Fee and Total Slippage
        fee_paid = quantity_to_sell * final_exec_price * (self.taker_fee_bps / 10000.0)
        slippage_paid = (best_bid - final_exec_price) * quantity_to_sell

        return final_exec_price, best_bid, fee_paid, slippage_paid

    def run_backtest(
        self,
        df: pd.DataFrame,
        probabilities: np.ndarray,
    ) -> BacktestResult:
        """
        Execute chronological backtest simulation.
        
        Args:
            df: Historical time-series DataFrame containing order book depth and price features.
            probabilities: Probability matrix of shape (N, 3) aligned to [P(DOWN), P(FLAT), P(UP)].
            
        Returns:
            BacktestResult with metrics, trade log, and equity curve.
        """
        portfolio = Portfolio(initial_capital=self.initial_capital)
        n_steps = len(df)
        
        equity_records = []
        entry_bar_idx = -1

        for t in range(n_steps):
            row = df.iloc[t]
            ts = int(row.get("timestamp", t * 1000))
            best_bid = float(row.get("best_bid_price", row.get("bid_p_1", row.get("mid_price") - 0.5)))
            best_ask = float(row.get("best_ask_price", row.get("ask_p_1", row.get("mid_price") + 0.5)))
            sp_pct = float(row.get("spread_pct", (best_ask - best_bid) / best_ask))
            vol = float(row.get("rolling_volatility", 0.0))

            if t < len(probabilities):
                p_down, p_flat, p_up = float(probabilities[t, 0]), float(probabilities[t, 1]), float(probabilities[t, 2])
            else:
                p_down, p_flat, p_up = 0.0, 1.0, 0.0  # Default to neutral HOLD past decision horizon

            # 1. Evaluate candidate trade through Expected-Value decision layer
            ev_metrics = self.ev_engine.evaluate_candidate_trade(
                p_down=p_down,
                p_flat=p_flat,
                p_up=p_up,
                spread_pct=sp_pct,
                rolling_volatility=vol,
            )

            # 2. Check position exit conditions
            if portfolio.is_in_position:
                bars_held = t - entry_bar_idx
                # Exit if max holding duration reached or target achieved
                if bars_held >= self.holding_period_bars or (t == n_steps - 1):
                    exec_p, exp_p, fee, slip = self.simulate_taker_sell(row, portfolio.position_qty)
                    portfolio.execute_sell(ts, exec_p, exp_p, fee, slip)
                    entry_bar_idx = -1

            # 3. Check position entry conditions (Spot Long only)
            elif not portfolio.is_in_position and ev_metrics.trade_approved:
                # Target notional: 95% of available cash
                target_notional = portfolio.cash * 0.95
                if target_notional > 1.0:
                    exec_p, exp_p, qty, fee, slip = self.simulate_taker_buy(row, target_notional)
                    portfolio.execute_buy(ts, exec_p, exp_p, qty, fee, slip)
                    entry_bar_idx = t

            # 4. Mark equity to market
            current_equity = portfolio.get_equity(best_bid)
            equity_records.append({
                "timestamp": ts,
                "cash": portfolio.cash,
                "position_qty": portfolio.position_qty,
                "equity": current_equity,
                "realized_net_pnl": portfolio.realized_net_pnl,
            })

        # Final metrics compilation
        equity_df = pd.DataFrame(equity_records)
        trade_log_df = pd.DataFrame([t.to_dict() for t in portfolio.trades_history])

        final_equity = equity_df["equity"].iloc[-1] if not equity_df.empty else self.initial_capital
        net_pnl = final_equity - self.initial_capital
        return_pct = (net_pnl / self.initial_capital) * 100.0

        # Trade metrics
        exit_trades = trade_log_df[trade_log_df["signal"] == "EXIT"] if not trade_log_df.empty else pd.DataFrame()
        total_roundtrips = len(exit_trades)

        if total_roundtrips > 0:
            win_trades = int((exit_trades["net_pnl"] > 0).sum())
            loss_trades = int((exit_trades["net_pnl"] <= 0).sum())
            win_rate = (win_trades / total_roundtrips) * 100.0
            gross_profits = exit_trades[exit_trades["gross_pnl"] > 0]["gross_pnl"].sum()
            gross_losses = abs(exit_trades[exit_trades["gross_pnl"] < 0]["gross_pnl"].sum())
            profit_factor = float(gross_profits / gross_losses) if gross_losses > 0 else 0.0
        else:
            win_trades, loss_trades, win_rate, gross_profits, gross_losses, profit_factor = 0, 0, 0.0, 0.0, 0.0, 0.0

        # Drawdown calculation
        if not equity_df.empty:
            peak = equity_df["equity"].cummax()
            dd = (equity_df["equity"] - peak) / peak
            max_dd_pct = float(abs(dd.min()) * 100.0)
            
            # Simple Sharpe ratio estimate on percentage returns
            rets = equity_df["equity"].pct_change().dropna()
            sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8) * np.sqrt(365 * 24 * 3600)) if len(rets) > 1 else 0.0
        else:
            max_dd_pct, sharpe = 0.0, 0.0

        metrics = BacktestMetrics(
            initial_capital=round(self.initial_capital, 2),
            final_capital=round(final_equity, 2),
            net_pnl=round(net_pnl, 4),
            return_pct=round(return_pct, 4),
            total_trades=total_roundtrips,
            long_trades=total_roundtrips,
            short_trades=0,  # Spot only
            winning_trades=win_trades,
            losing_trades=loss_trades,
            win_rate_pct=round(win_rate, 2),
            gross_profit=round(float(gross_profits), 4),
            gross_loss=round(float(gross_losses), 4),
            profit_factor=round(profit_factor, 4),
            total_fees_paid=round(portfolio.total_fees_paid, 4),
            total_slippage_paid=round(portfolio.total_slippage_paid, 4),
            max_drawdown_pct=round(max_dd_pct, 4),
            sharpe_ratio=round(sharpe, 4),
        )

        return BacktestResult(
            metrics=metrics,
            equity_curve=equity_df,
            trade_log=trade_log_df,
        )
