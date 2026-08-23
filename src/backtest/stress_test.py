"""Transaction-Cost Stress Testing and Break-Even Sensitivity Engine.

Evaluates trading strategy performance degradation across discrete cost tiers:
[0 bps, 5 bps, 10 bps, 15 bps, 20 bps, 30 bps]
Identifies the empirical break-even fee threshold where net alpha is fully absorbed.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.engine import CostAwareTakerBacktester
from src.risk.expected_value import DecisionThresholds


@dataclass
class CostStressTierResult:
    """Performance metrics for a specific transaction cost level."""
    cost_bps: float
    trades: int
    return_pct: float
    net_pnl: float
    sharpe_ratio: float
    max_drawdown_pct: float
    profit_factor: float
    win_rate_pct: float
    total_fees_paid: float
    total_slippage_paid: float


@dataclass
class CostStressTestReport:
    """Consolidated stress test report and break-even analysis."""
    cost_tiers: List[CostStressTierResult]
    breakeven_cost_bps: Optional[float]
    analysis_notes: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cost_tiers": [asdict(t) for t in self.cost_tiers],
            "breakeven_cost_bps": self.breakeven_cost_bps,
            "analysis_notes": self.analysis_notes,
        }

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for t in self.cost_tiers:
            rows.append({
                "Cost (bps)": f"{t.cost_bps:.1f}",
                "Trades": t.trades,
                "Return (%)": f"{t.return_pct:+.2f}%",
                "Net P&L (INR)": f"INR {t.net_pnl:+.4f}",
                "Sharpe": f"{t.sharpe_ratio:.2f}",
                "Max DD (%)": f"{t.max_drawdown_pct:.2f}%",
                "Profit Factor": f"{t.profit_factor:.2f}",
                "Win Rate (%)": f"{t.win_rate_pct:.1f}%",
            })
        return pd.DataFrame(rows)


class TransactionCostStressTester:
    """
    Executes transaction cost stress testing across fee tiers and plots cost-vs-return curves.
    """

    DEFAULT_COST_GRID = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]

    def __init__(
        self,
        cost_grid: Optional[List[float]] = None,
        initial_capital: float = 100.0,
        fixed_slippage_bps: float = 2.0,
        holding_period_bars: int = 10,
        thresholds: DecisionThresholds = DecisionThresholds(),
    ):
        self.cost_grid = cost_grid or self.DEFAULT_COST_GRID
        self.initial_capital = initial_capital
        self.fixed_slippage_bps = fixed_slippage_bps
        self.holding_period_bars = holding_period_bars
        self.thresholds = thresholds

    def run_stress_test(
        self,
        market_df: pd.DataFrame,
        probabilities: np.ndarray,
    ) -> CostStressTestReport:
        """
        Run backtests across all cost tiers and identify break-even threshold.
        """
        tier_results = []

        for cost_bps in sorted(self.cost_grid):
            backtester = CostAwareTakerBacktester(
                initial_capital=self.initial_capital,
                taker_fee_bps=cost_bps,
                fixed_slippage_bps=self.fixed_slippage_bps,
                holding_period_bars=self.holding_period_bars,
                thresholds=self.thresholds,
                depth_walk_enabled=True,
            )
            res = backtester.run_backtest(market_df, probabilities)
            m = res.metrics

            tier_results.append(
                CostStressTierResult(
                    cost_bps=cost_bps,
                    trades=m.total_trades,
                    return_pct=m.return_pct,
                    net_pnl=m.net_pnl,
                    sharpe_ratio=m.sharpe_ratio,
                    max_drawdown_pct=m.max_drawdown_pct,
                    profit_factor=m.profit_factor,
                    win_rate_pct=m.win_rate_pct,
                    total_fees_paid=m.total_fees_paid,
                    total_slippage_paid=m.total_slippage_paid,
                )
            )

        # Estimate break-even cost using linear interpolation if crossings exist
        costs = [t.cost_bps for t in tier_results]
        rets = [t.return_pct for t in tier_results]

        breakeven_cost = None
        if all(r == 0.0 for r in rets):
            # All trades filtered by decision layer
            breakeven_cost = 0.0
            notes = "Zero trades approved across all cost tiers due to negative gross expected value."
        elif all(r < 0.0 for r in rets):
            breakeven_cost = 0.0
            notes = "Strategy is unprofitable even at 0 bps fee; break-even is 0.0 bps."
        elif all(r > 0.0 for r in rets):
            breakeven_cost = float(costs[-1])
            notes = f"Strategy remains profitable through highest tested fee tier ({costs[-1]} bps)."
        else:
            # Interpolate zero crossing
            for i in range(len(rets) - 1):
                if rets[i] >= 0.0 and rets[i + 1] < 0.0:
                    # Linear interpolation: r(c) = r_i + (c - c_i) * (r_{i+1} - r_i) / (c_{i+1} - c_i) = 0
                    slope = (rets[i + 1] - rets[i]) / (costs[i + 1] - costs[i])
                    if abs(slope) > 1e-9:
                        breakeven_cost = costs[i] - (rets[i] / slope)
                        breakeven_cost = round(float(breakeven_cost), 2)
                    break
            notes = f"Break-even transaction cost identified at approx {breakeven_cost} bps."

        return CostStressTestReport(
            cost_tiers=tier_results,
            breakeven_cost_bps=breakeven_cost,
            analysis_notes=notes,
        )

    def plot_cost_vs_return(
        self,
        report: CostStressTestReport,
        output_path: Union[str, Path],
    ) -> Path:
        """
        Produce high-quality plot of Transaction Cost vs Net Return.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        costs = [t.cost_bps for t in report.cost_tiers]
        rets = [t.return_pct for t in report.cost_tiers]
        pnls = [t.net_pnl for t in report.cost_tiers]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Transaction Cost vs Net Return (%)
        ax1.plot(costs, rets, "o-", color="#1f77b4", linewidth=2, markersize=7, label="Net Return (%)")
        ax1.axhline(0, color="red", linestyle="--", alpha=0.7, label="Break-Even (0% Return)")
        if report.breakeven_cost_bps is not None and report.breakeven_cost_bps > 0:
            ax1.axvline(report.breakeven_cost_bps, color="green", linestyle=":", label=f"Break-Even: {report.breakeven_cost_bps} bps")
        ax1.set_title("Transaction Cost vs. Net Return (%)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Taker Fee (bps)", fontsize=11)
        ax1.set_ylabel("Net Return (%)", fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right")

        # 2. Transaction Cost vs Net PnL (INR)
        ax2.plot(costs, pnls, "s-", color="#2ca02c", linewidth=2, markersize=7, label="Net PnL (INR)")
        ax2.axhline(0, color="red", linestyle="--", alpha=0.7, label="Break-Even (INR 0.00)")
        ax2.set_title("Transaction Cost vs. Net P&L (INR 100 Scale)", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Taker Fee (bps)", fontsize=11)
        ax2.set_ylabel("Net P&L (INR)", fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        return output_path
