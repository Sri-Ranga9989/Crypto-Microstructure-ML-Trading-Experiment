"""Chronological Walk-Forward Validation Engine.

Implements multi-window rolling out-of-sample validation to evaluate model and strategy
robustness across temporal market regimes without look-ahead bias or data snooping.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.engine import CostAwareTakerBacktester
from src.labels.target_generator import TargetGenerator
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds


@dataclass
class WalkForwardWindowResult:
    """Out-of-sample performance metrics for a single chronological window."""
    window_id: int
    train_start_utc: str
    train_end_utc: str
    test_start_utc: str
    test_end_utc: str
    train_samples: int
    test_samples: int
    test_accuracy: float
    test_f1_macro: float
    test_log_loss: float
    trades: int
    return_pct: float
    net_pnl: float
    sharpe_ratio: float
    max_drawdown_pct: float
    profit_factor: float
    total_fees_paid: float
    win_rate_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WalkForwardAggregateResult:
    """Consolidated aggregate metrics across all walk-forward validation windows."""
    total_windows: int
    profitable_windows: int
    window_win_rate_pct: float
    mean_window_return_pct: float
    std_window_return_pct: float
    median_window_return_pct: float
    cumulative_return_pct: float
    cumulative_net_pnl: float
    total_trades_all_windows: int
    aggregate_sharpe_ratio: float
    aggregate_max_drawdown_pct: float
    aggregate_profit_factor: float
    total_fees_paid_all_windows: float
    overall_win_rate_pct: float
    windows: List[WalkForwardWindowResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_windows": self.total_windows,
            "profitable_windows": self.profitable_windows,
            "window_win_rate_pct": round(self.window_win_rate_pct, 2),
            "mean_window_return_pct": round(self.mean_window_return_pct, 4),
            "std_window_return_pct": round(self.std_window_return_pct, 4),
            "median_window_return_pct": round(self.median_window_return_pct, 4),
            "cumulative_return_pct": round(self.cumulative_return_pct, 4),
            "cumulative_net_pnl": round(self.cumulative_net_pnl, 4),
            "total_trades_all_windows": self.total_trades_all_windows,
            "aggregate_sharpe_ratio": round(self.aggregate_sharpe_ratio, 4),
            "aggregate_max_drawdown_pct": round(self.aggregate_max_drawdown_pct, 4),
            "aggregate_profit_factor": round(self.aggregate_profit_factor, 4),
            "total_fees_paid_all_windows": round(self.total_fees_paid_all_windows, 4),
            "overall_win_rate_pct": round(self.overall_win_rate_pct, 2),
            "windows": [w.to_dict() for w in self.windows],
        }

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for w in self.windows:
            rows.append({
                "Window": f"W-{w.window_id}",
                "Train Period": f"{w.train_start_utc[11:19]}..{w.train_end_utc[11:19]}",
                "Test Period": f"{w.test_start_utc[11:19]}..{w.test_end_utc[11:19]}",
                "Test Acc": f"{w.test_accuracy*100:.1f}%",
                "Test F1": f"{w.test_f1_macro:.3f}",
                "Trades": w.trades,
                "Return (%)": f"{w.return_pct:+.2f}%",
                "Net P&L": f"INR {w.net_pnl:+.4f}",
                "Sharpe": f"{w.sharpe_ratio:.2f}",
                "Max DD (%)": f"{w.max_drawdown_pct:.2f}%",
                "Fees": f"INR {w.total_fees_paid:.4f}",
            })
        return pd.DataFrame(rows)


class WalkForwardValidator:
    """
    Chronological rolling walk-forward validator enforcing strict zero-leakage partitions.
    """

    def __init__(
        self,
        train_bars: int = 180,
        val_bars: int = 40,
        test_bars: int = 40,
        step_bars: int = 40,
        purge_bars: int = 30,
        initial_capital: float = 100.0,
        taker_fee_bps: float = 10.0,
        fixed_slippage_bps: float = 2.0,
        thresholds: DecisionThresholds = DecisionThresholds(),
    ):
        self.train_bars = train_bars
        self.val_bars = val_bars
        self.test_bars = test_bars
        self.step_bars = step_bars
        self.purge_bars = purge_bars
        self.initial_capital = initial_capital
        self.taker_fee_bps = taker_fee_bps
        self.fixed_slippage_bps = fixed_slippage_bps
        self.thresholds = thresholds

    def execute_walk_forward(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        catboost_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[WalkForwardAggregateResult, pd.DataFrame]:
        """
        Execute chronological rolling walk-forward simulation across historical dataset.
        
        Returns:
            Tuple of (WalkForwardAggregateResult, concatenated_out_of_sample_equity_curve_df)
        """
        df_sorted = df.sort_values("timestamp").reset_index(drop=True)
        total_rows = len(df_sorted)
        window_required_size = self.train_bars + self.purge_bars + self.val_bars + self.purge_bars + self.test_bars

        if total_rows < window_required_size:
            raise ValueError(
                f"Dataset length ({total_rows}) insufficient for walk-forward window size ({window_required_size})."
            )

        cb_params = catboost_params or {
            "iterations": 200,
            "learning_rate": 0.03,
            "depth": 5,
            "random_seed": 42,
            "early_stopping_rounds": 30,
            "verbose": False,
        }

        window_results: List[WalkForwardWindowResult] = []
        equity_series_list = []
        current_capital = self.initial_capital
        window_idx = 1
        start_idx = 0

        target_gen = TargetGenerator()

        while start_idx + window_required_size <= total_rows:
            train_start = start_idx
            train_end = train_start + self.train_bars

            val_start = train_end + self.purge_bars
            val_end = val_start + self.val_bars

            test_start = val_end + self.purge_bars
            test_end = test_start + self.test_bars

            train_df = df_sorted.iloc[train_start:train_end].copy()
            val_df = df_sorted.iloc[val_start:val_end].copy()
            test_df = df_sorted.iloc[test_start:test_end].copy()

            # Format UTC timestamps
            train_ts_start = pd.to_datetime(train_df["timestamp"].iloc[0], unit="ms", utc=True).isoformat()
            train_ts_end = pd.to_datetime(train_df["timestamp"].iloc[-1], unit="ms", utc=True).isoformat()
            test_ts_start = pd.to_datetime(test_df["timestamp"].iloc[0], unit="ms", utc=True).isoformat()
            test_ts_end = pd.to_datetime(test_df["timestamp"].iloc[-1], unit="ms", utc=True).isoformat()

            # Zero-leakage preprocessing (StandardScaler fit ONLY on train_df)
            preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
            preprocessor.fit(train_df[feature_cols])

            train_scaled = preprocessor.transform(train_df[feature_cols])
            val_scaled = preprocessor.transform(val_df[feature_cols])
            test_scaled = preprocessor.transform(test_df[feature_cols])

            # Prefix scaled columns to avoid duplicate column names
            scaled_cols = [f"scaled_{c}" for c in feature_cols]
            train_scaled.columns = scaled_cols
            val_scaled.columns = scaled_cols
            test_scaled.columns = scaled_cols

            train_df = pd.concat([train_df.reset_index(drop=True), train_scaled.reset_index(drop=True)], axis=1)
            val_df = pd.concat([val_df.reset_index(drop=True), val_scaled.reset_index(drop=True)], axis=1)
            test_df = pd.concat([test_df.reset_index(drop=True), test_scaled.reset_index(drop=True)], axis=1)

            X_tr, y_tr = target_gen.separate_features_and_targets(train_df, scaled_cols, target_col)
            X_va, y_va = target_gen.separate_features_and_targets(val_df, scaled_cols, target_col)
            X_te, y_te = target_gen.separate_features_and_targets(test_df, scaled_cols, target_col)

            # Train CatBoost model for this specific chronological window
            model = CatBoostMicrostructureModel(**cb_params)
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va) if len(X_va) > 0 else None)

            # Model evaluation on out-of-sample Test partition
            test_eval = model.evaluate(X_te, y_te, partition_name=f"WF_TEST_{window_idx}")
            test_probs = model.predict_proba(X_te)

            # Execute backtest on complete Test partition (preserves full execution holding period)
            backtester = CostAwareTakerBacktester(
                initial_capital=current_capital,
                taker_fee_bps=self.taker_fee_bps,
                fixed_slippage_bps=self.fixed_slippage_bps,
                thresholds=self.thresholds,
            )
            bt_res = backtester.run_backtest(test_df, test_probs)
            bm = bt_res.metrics

            window_results.append(
                WalkForwardWindowResult(
                    window_id=window_idx,
                    train_start_utc=train_ts_start,
                    train_end_utc=train_ts_end,
                    test_start_utc=test_ts_start,
                    test_end_utc=test_ts_end,
                    train_samples=len(X_tr),
                    test_samples=len(X_te),
                    test_accuracy=test_eval.accuracy,
                    test_f1_macro=test_eval.f1_macro,
                    test_log_loss=test_eval.log_loss_val,
                    trades=bm.total_trades,
                    return_pct=bm.return_pct,
                    net_pnl=bm.net_pnl,
                    sharpe_ratio=bm.sharpe_ratio,
                    max_drawdown_pct=bm.max_drawdown_pct,
                    profit_factor=bm.profit_factor,
                    total_fees_paid=bm.total_fees_paid,
                    win_rate_pct=bm.win_rate_pct,
                )
            )

            # Track rolling equity points
            if not bt_res.equity_curve.empty:
                equity_series_list.append(bt_res.equity_curve)
                current_capital = bt_res.equity_curve["equity"].iloc[-1]

            start_idx += self.step_bars
            window_idx += 1

        # Concatenate out-of-sample equity curves
        if equity_series_list:
            combined_equity_df = pd.concat(equity_series_list, ignore_index=True)
        else:
            combined_equity_df = pd.DataFrame()

        # Compute aggregate metrics
        n_win = len(window_results)
        pos_windows = sum(1 for w in window_results if w.net_pnl > 0)
        win_returns = [w.return_pct for w in window_results]
        win_pnls = [w.net_pnl for w in window_results]
        total_trades = sum(w.trades for w in window_results)
        total_fees = sum(w.total_fees_paid for w in window_results)

        cum_return = ((current_capital - self.initial_capital) / self.initial_capital) * 100.0
        cum_net_pnl = current_capital - self.initial_capital

        if not combined_equity_df.empty and len(combined_equity_df) > 1:
            peak = combined_equity_df["equity"].cummax()
            dd = (combined_equity_df["equity"] - peak) / peak
            agg_max_dd = float(abs(dd.min()) * 100.0)
            rets = combined_equity_df["equity"].pct_change().dropna()
            agg_sharpe = float(np.mean(rets) / (np.std(rets) + 1e-8) * np.sqrt(365 * 24 * 3600))
        else:
            agg_max_dd, agg_sharpe = 0.0, 0.0

        agg_result = WalkForwardAggregateResult(
            total_windows=n_win,
            profitable_windows=pos_windows,
            window_win_rate_pct=(pos_windows / max(1, n_win)) * 100.0,
            mean_window_return_pct=float(np.mean(win_returns)) if win_returns else 0.0,
            std_window_return_pct=float(np.std(win_returns)) if win_returns else 0.0,
            median_window_return_pct=float(np.median(win_returns)) if win_returns else 0.0,
            cumulative_return_pct=float(cum_return),
            cumulative_net_pnl=float(cum_net_pnl),
            total_trades_all_windows=total_trades,
            aggregate_sharpe_ratio=agg_sharpe,
            aggregate_max_drawdown_pct=agg_max_dd,
            aggregate_profit_factor=0.0,
            total_fees_paid_all_windows=total_fees,
            overall_win_rate_pct=0.0,
            windows=window_results,
        )

        return agg_result, combined_equity_df
