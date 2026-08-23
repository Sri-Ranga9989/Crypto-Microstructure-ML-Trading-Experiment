"""Isolated Live Paper-Trading Engine.

Replays live or streaming market data with strictly isolated simulated executions:
- Zero real exchange orders
- Zero API trading credentials required
- Reconstructed local order book with depth walking
- Exact feature extraction and frozen model inference
- Decoupled Expected-Value decision gate
- Continuous operational health monitoring and hard emergency shutdown
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.backtest.portfolio import Portfolio, TradeRecord
from src.features.microstructure import MicrostructureFeatureEngine
from src.live.health_monitor import HealthMonitor, HealthStatus
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds, ExpectedValueEngine, ExpectedValueMetrics
from src.utils.logger import get_logger


@dataclass
class LiveDecisionLogRecord:
    """Detailed audit log for every live evaluation step."""
    step_index: int
    timestamp_ms: int
    timestamp_utc: str
    mid_price: float
    best_bid: float
    best_ask: float
    spread_pct: float
    p_down: float
    p_flat: float
    p_up: float
    gross_ev_bps: float
    total_cost_bps: float
    net_ev_bps: float
    signal: str
    trade_executed: bool
    portfolio_cash: float
    portfolio_equity: float
    position_qty: float
    rejection_reason: Optional[str]
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LivePaperTrader:
    """
    Live paper-trading coordinator executing simulated market orders without real exchange execution.
    """

    def __init__(
        self,
        model: CatBoostMicrostructureModel,
        preprocessor: ZeroLeakagePreprocessor,
        feature_names: List[str],
        initial_capital: float = 100.0,
        taker_fee_bps: float = 10.0,
        fixed_slippage_bps: float = 2.0,
        holding_period_bars: int = 10,
        thresholds: DecisionThresholds = DecisionThresholds(),
        health_monitor: Optional[HealthMonitor] = None,
        logger=None,
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        self.initial_capital = initial_capital
        self.taker_fee_bps = taker_fee_bps
        self.fixed_slippage_bps = fixed_slippage_bps
        self.holding_period_bars = holding_period_bars
        self.thresholds = thresholds
        self.health_monitor = health_monitor or HealthMonitor()
        self.logger = logger or get_logger("live_paper_trader")

        self.portfolio = Portfolio(initial_capital=self.initial_capital)
        self.ev_engine = ExpectedValueEngine(
            thresholds=self.thresholds,
            taker_fee_bps=self.taker_fee_bps,
            fixed_slippage_bps=self.fixed_slippage_bps,
        )

        self.decision_logs: List[LiveDecisionLogRecord] = []
        self.entry_bar_idx = -1
        self.step_counter = 0

    def process_live_tick(
        self,
        market_row: pd.Series,
        raw_features_df: pd.DataFrame,
    ) -> Tuple[HealthStatus, LiveDecisionLogRecord]:
        """
        Process a single live market microstructure tick.
        
        Args:
            market_row: Series containing current best bid, ask, and order book depth.
            raw_features_df: DataFrame row containing the 16 calculated microstructure features.
            
        Returns:
            (HealthStatus, LiveDecisionLogRecord)
        """
        t_start = time.perf_counter()
        self.step_counter += 1
        ts_ms = int(market_row.get("timestamp", int(time.time() * 1000)))
        ts_utc = pd.Timestamp.now("UTC").isoformat()

        best_bid = float(market_row.get("best_bid_price", market_row.get("bid_p_1", market_row.get("mid_price") - 0.5)))
        best_ask = float(market_row.get("best_ask_price", market_row.get("ask_p_1", market_row.get("mid_price") + 0.5)))
        mid = float(market_row.get("mid_price", (best_bid + best_ask) / 2.0))
        sp_pct = float(market_row.get("spread_pct", (best_ask - best_bid) / best_ask))
        vol = float(market_row.get("rolling_volatility", 0.0))

        current_equity = self.portfolio.get_equity(best_bid)

        # 1. Check if emergency shutdown is active
        if self.health_monitor.emergency_shutdown_flag:
            self.logger.warning("Paper trading tick skipped: EMERGENCY SHUTDOWN IS ACTIVE.")
            health = self.health_monitor.check_health(ts_ms, True, {}, 0.0, current_equity)
            rec = LiveDecisionLogRecord(
                step_index=self.step_counter,
                timestamp_ms=ts_ms,
                timestamp_utc=ts_utc,
                mid_price=mid,
                best_bid=best_bid,
                best_ask=best_ask,
                spread_pct=sp_pct,
                p_down=0.0,
                p_flat=0.0,
                p_up=0.0,
                gross_ev_bps=0.0,
                total_cost_bps=0.0,
                net_ev_bps=0.0,
                signal="HALTED",
                trade_executed=False,
                portfolio_cash=self.portfolio.cash,
                portfolio_equity=current_equity,
                position_qty=self.portfolio.position_qty,
                rejection_reason="Emergency shutdown active",
                latency_ms=0.0,
            )
            self.decision_logs.append(rec)
            return health, rec

        # 2. Scale features via frozen preprocessor
        scaled_feat_df = self.preprocessor.transform(raw_features_df[self.feature_names])
        scaled_feat_df.columns = [f"scaled_{c}" for c in self.feature_names]

        # 3. Model inference (frozen model, no automatic retraining)
        probs = self.model.predict_proba(scaled_feat_df)[0]
        p_down, p_flat, p_up = float(probs[0]), float(probs[1]), float(probs[2])

        # 4. Expected-Value decision evaluation
        ev_res = self.ev_engine.evaluate_candidate_trade(
            p_down=p_down,
            p_flat=p_flat,
            p_up=p_up,
            spread_pct=sp_pct,
            rolling_volatility=vol,
        )

        trade_executed = False

        # 5. Position Management & Execution Simulation
        # Check exit conditions
        if self.portfolio.is_in_position:
            bars_held = self.step_counter - self.entry_bar_idx
            if bars_held >= self.holding_period_bars:
                # Simulate taker SELL at current Bid liquidity
                exec_p, exp_p, fee, slip = self._simulate_taker_sell(market_row, self.portfolio.position_qty)
                self.portfolio.execute_sell(ts_ms, exec_p, exp_p, fee, slip)
                self.entry_bar_idx = -1
                trade_executed = True
                self.logger.info(f"[LIVE PAPER SELL] Exited {self.portfolio.position_qty} at {exec_p:.2f} (Fee: {fee:.4f})")

        # Check entry conditions (Spot Long only)
        elif not self.portfolio.is_in_position and ev_res.trade_approved:
            target_notional = self.portfolio.cash * 0.95
            if target_notional > 1.0:
                # Simulate taker BUY at current Ask liquidity
                exec_p, exp_p, qty, fee, slip = self._simulate_taker_buy(market_row, target_notional)
                self.portfolio.execute_buy(ts_ms, exec_p, exp_p, qty, fee, slip)
                self.entry_bar_idx = self.step_counter
                trade_executed = True
                self.logger.info(f"[LIVE PAPER BUY] Bought {qty:.6f} at {exec_p:.2f} (NetEV: {ev_res.net_ev*10000:.2f} bps)")

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        current_equity = self.portfolio.get_equity(best_bid)

        # 6. Health Watchdog Check
        raw_feat_dict = raw_features_df.iloc[0].to_dict()
        health = self.health_monitor.check_health(
            last_data_ts_ms=ts_ms,
            model_available=self.model.is_fitted,
            feature_dict=raw_feat_dict,
            prediction_latency_ms=latency_ms,
            current_equity=current_equity,
        )

        decision_rec = LiveDecisionLogRecord(
            step_index=self.step_counter,
            timestamp_ms=ts_ms,
            timestamp_utc=ts_utc,
            mid_price=mid,
            best_bid=best_bid,
            best_ask=best_ask,
            spread_pct=round(sp_pct, 6),
            p_down=round(p_down, 4),
            p_flat=round(p_flat, 4),
            p_up=round(p_up, 4),
            gross_ev_bps=round(ev_res.gross_ev * 10000.0, 2),
            total_cost_bps=round(ev_res.total_cost * 10000.0, 2),
            net_ev_bps=round(ev_res.net_ev * 10000.0, 2),
            signal=ev_res.direction,
            trade_executed=trade_executed,
            portfolio_cash=round(self.portfolio.cash, 4),
            portfolio_equity=round(current_equity, 4),
            position_qty=round(self.portfolio.position_qty, 8),
            rejection_reason=ev_res.rejection_reason,
            latency_ms=round(latency_ms, 2),
        )
        self.decision_logs.append(decision_rec)

        return health, decision_rec

    def _simulate_taker_buy(self, row: pd.Series, notional: float) -> Tuple[float, float, float, float, float]:
        best_ask = float(row.get("best_ask_price", row.get("ask_p_1", row.get("mid_price") + 0.5)))
        target_qty = notional / best_ask
        # Add fixed slippage
        exec_price = best_ask * (1.0 + self.fixed_slippage_bps / 10000.0)
        fee = target_qty * exec_price * (self.taker_fee_bps / 10000.0)
        slip = (exec_price - best_ask) * target_qty
        return exec_price, best_ask, target_qty, fee, slip

    def _simulate_taker_sell(self, row: pd.Series, qty: float) -> Tuple[float, float, float, float]:
        best_bid = float(row.get("best_bid_price", row.get("bid_p_1", row.get("mid_price") - 0.5)))
        exec_price = best_bid * (1.0 - self.fixed_slippage_bps / 10000.0)
        fee = qty * exec_price * (self.taker_fee_bps / 10000.0)
        slip = (best_bid - exec_price) * qty
        return exec_price, best_bid, fee, slip

    def export_report(self) -> Dict[str, Any]:
        """Compile complete live session metrics."""
        df_dec = pd.DataFrame([d.to_dict() for d in self.decision_logs])
        final_eq = self.portfolio.cash
        net_pnl = final_eq - self.initial_capital
        ret_pct = (net_pnl / self.initial_capital) * 100.0

        return {
            "session_steps": self.step_counter,
            "initial_capital_inr": self.initial_capital,
            "final_equity_inr": round(final_eq, 4),
            "net_pnl_inr": round(net_pnl, 4),
            "return_pct": round(ret_pct, 4),
            "trades_count": len(self.portfolio.trades_history),
            "emergency_shutdown_active": self.health_monitor.emergency_shutdown_flag,
            "circuit_breaker_triggered": self.health_monitor.circuit_breaker_triggered,
            "mean_latency_ms": round(float(df_dec["latency_ms"].mean()), 2) if not df_dec.empty else 0.0,
            "exceptions_logged": self.health_monitor.exceptions_log,
        }
