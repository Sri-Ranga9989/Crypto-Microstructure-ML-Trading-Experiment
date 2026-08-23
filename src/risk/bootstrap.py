"""Bootstrap-Based Statistical Robustness and Confidence Interval Engine.

Performs trade-level bootstrap resampling to compute non-parametric confidence intervals for:
- Mean Trade Return
- Aggregate Cumulative Return
- Trade Sharpe Ratio / Profit Factor
- Empirical p-values and hypothesis testing against H0: Net Edge <= 0
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class MetricBootstrapCI:
    """Confidence interval and distribution statistics for a single metric."""
    metric_name: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    standard_error: float
    p_value_two_sided: float
    is_statistically_significant: bool
    interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BootstrapRobustnessReport:
    """Comprehensive statistical robustness audit report."""
    bootstrap_method: str
    n_resamples: int
    random_seed: int
    confidence_level: float
    sample_size_trades: int
    metrics: Dict[str, MetricBootstrapCI] = field(default_factory=dict)
    statistical_claim: str = ""
    executive_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bootstrap_method": self.bootstrap_method,
            "n_resamples": self.n_resamples,
            "random_seed": self.random_seed,
            "confidence_level": self.confidence_level,
            "sample_size_trades": self.sample_size_trades,
            "statistical_claim": self.statistical_claim,
            "executive_summary": self.executive_summary,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for name, m in self.metrics.items():
            rows.append({
                "Metric": name,
                "Point Estimate": f"{m.point_estimate:+.4f}",
                f"{int(m.confidence_level*100)}% CI Lower": f"{m.ci_lower:+.4f}",
                f"{int(m.confidence_level*100)}% CI Upper": f"{m.ci_upper:+.4f}",
                "Std Error": f"{m.standard_error:.4f}",
                "p-value": f"{m.p_value_two_sided:.4f}",
                "Statistically Significant": "YES" if m.is_statistically_significant else "NO",
            })
        return pd.DataFrame(rows)


class BootstrapAnalyzer:
    """
    Executes non-parametric trade-level bootstrap resampling.
    """

    def __init__(
        self,
        n_resamples: int = 10000,
        confidence_level: float = 0.95,
        random_seed: int = 42,
        method: str = "trade_level_iid",
    ):
        self.n_resamples = n_resamples
        self.confidence_level = confidence_level
        self.random_seed = random_seed
        self.method = method

    def compute_ci(
        self,
        values: np.ndarray,
        metric_name: str,
        point_est: float,
    ) -> MetricBootstrapCI:
        """
        Extract percentile confidence interval and empirical p-value from bootstrap distribution.
        """
        alpha = 1.0 - self.confidence_level
        lower_pct = (alpha / 2.0) * 100.0
        upper_pct = (1.0 - alpha / 2.0) * 100.0

        ci_lower = float(np.percentile(values, lower_pct))
        ci_upper = float(np.percentile(values, upper_pct))
        se = float(np.std(values))

        # Empirical two-sided p-value against H0: metric == 0
        p_below = np.mean(values <= 0.0)
        p_above = np.mean(values >= 0.0)
        p_val = float(min(1.0, 2.0 * min(p_below, p_above)))

        # Significance requires lower bound strictly > 0 and p_value < alpha
        is_sig = bool((ci_lower > 0.0) and (p_val < alpha))

        if is_sig:
            interp = f"Statistically significant positive {metric_name} at {self.confidence_level*100:.0f}% confidence (p={p_val:.4f})."
        elif ci_upper < 0.0 and p_val < alpha:
            interp = f"Statistically significant negative {metric_name} at {self.confidence_level*100:.0f}% confidence (p={p_val:.4f})."
        else:
            interp = f"Not statistically significant; 0 lies within {self.confidence_level*100:.0f}% CI [{ci_lower:.4f}, {ci_upper:.4f}] (p={p_val:.4f})."

        return MetricBootstrapCI(
            metric_name=metric_name,
            point_estimate=round(float(point_est), 6),
            ci_lower=round(ci_lower, 6),
            ci_upper=round(ci_upper, 6),
            confidence_level=self.confidence_level,
            standard_error=round(se, 6),
            p_value_two_sided=round(p_val, 4),
            is_statistically_significant=is_sig,
            interpretation=interp,
        )

    def analyze_trade_returns(
        self,
        trade_returns: Union[List[float], np.ndarray, pd.Series],
    ) -> Tuple[BootstrapRobustnessReport, Dict[str, np.ndarray]]:
        """
        Run complete trade-level bootstrap analysis on a series of percentage trade returns.
        
        Args:
            trade_returns: 1D array of trade percentage returns (e.g. +0.0020 for +20 bps).
            
        Returns:
            Tuple of (BootstrapRobustnessReport, bootstrap_distributions_dict)
        """
        rng = np.random.default_rng(self.random_seed)
        r_arr = np.asarray(trade_returns, dtype=float).ravel()
        n_trades = len(r_arr)

        if n_trades == 0:
            # Handle zero trades case with absolute statistical honesty
            dummy_ci = MetricBootstrapCI(
                metric_name="mean_trade_return",
                point_estimate=0.0,
                ci_lower=0.0,
                ci_upper=0.0,
                confidence_level=self.confidence_level,
                standard_error=0.0,
                p_value_two_sided=1.0,
                is_statistically_significant=False,
                interpretation="Zero trades executed; cannot compute statistical significance.",
            )
            report = BootstrapRobustnessReport(
                bootstrap_method=self.method,
                n_resamples=self.n_resamples,
                random_seed=self.random_seed,
                confidence_level=self.confidence_level,
                sample_size_trades=0,
                metrics={"mean_trade_return": dummy_ci},
                statistical_claim="NO STATISTICAL SIGNIFICANCE (Zero Trades)",
                executive_summary=(
                    "No trade signals were approved by the Expected-Value gate. "
                    "In accordance with rigorous academic integrity, zero statistical edge is claimed."
                ),
            )
            return report, {}

        if n_trades < 5:
            # Small sample caveat
            resamples = rng.choice(r_arr, size=(self.n_resamples, n_trades), replace=True)
            boot_mean = np.mean(resamples, axis=1)
            boot_cum = np.prod(1.0 + resamples, axis=1) - 1.0

            ci_mean = self.compute_ci(boot_mean, "mean_trade_return", float(np.mean(r_arr)))
            ci_cum = self.compute_ci(boot_cum, "aggregate_return", float(np.prod(1.0 + r_arr) - 1.0))

            report = BootstrapRobustnessReport(
                bootstrap_method=self.method,
                n_resamples=self.n_resamples,
                random_seed=self.random_seed,
                confidence_level=self.confidence_level,
                sample_size_trades=n_trades,
                metrics={"mean_trade_return": ci_mean, "aggregate_return": ci_cum},
                statistical_claim="INSUFFICIENT SAMPLE SIZE FOR CONCLUSIVE INFERENCE",
                executive_summary=f"Only {n_trades} trades observed. Sample size is too small for asymptotic statistical validity.",
            )
            return report, {"mean_trade_return": boot_mean, "aggregate_return": boot_cum}

        # Full bootstrap resampling for N >= 5
        resamples = rng.choice(r_arr, size=(self.n_resamples, n_trades), replace=True)
        
        # 1. Mean trade return distribution
        boot_mean = np.mean(resamples, axis=1)
        point_mean = float(np.mean(r_arr))
        ci_mean = self.compute_ci(boot_mean, "mean_trade_return", point_mean)

        # 2. Aggregate cumulative return distribution
        boot_cum = np.prod(1.0 + resamples, axis=1) - 1.0
        point_cum = float(np.prod(1.0 + r_arr) - 1.0)
        ci_cum = self.compute_ci(boot_cum, "aggregate_return", point_cum)

        # 3. Trade Sharpe ratio distribution
        boot_std = np.std(resamples, axis=1, ddof=1)
        boot_std[boot_std == 0] = 1e-8
        boot_sharpe = boot_mean / boot_std
        point_std = float(np.std(r_arr, ddof=1)) if np.std(r_arr, ddof=1) > 0 else 1e-8
        point_sharpe = float(point_mean / point_std)
        ci_sharpe = self.compute_ci(boot_sharpe, "trade_sharpe_ratio", point_sharpe)

        metrics_dict = {
            "mean_trade_return": ci_mean,
            "aggregate_return": ci_cum,
            "trade_sharpe_ratio": ci_sharpe,
        }

        # Global significance claim
        if ci_mean.is_statistically_significant:
            claim = "STATISTICALLY SIGNIFICANT POSITIVE EDGE DETECTED"
            summary = (
                f"The trading strategy demonstrates a statistically detectable positive edge at the "
                f"{self.confidence_level*100:.0f}% confidence level with p = {ci_mean.p_value_two_sided:.4f}."
            )
        else:
            claim = "NO STATISTICALLY SIGNIFICANT EDGE (Fail to Reject H0)"
            summary = (
                f"Empirical bootstrap resampling fails to reject the null hypothesis H0 (mu <= 0). "
                f"Zero lies within the {self.confidence_level*100:.0f}% confidence interval [{ci_mean.ci_lower*10000:.2f} bps, {ci_mean.ci_upper*10000:.2f} bps] "
                f"with p = {ci_mean.p_value_two_sided:.4f}."
            )

        report = BootstrapRobustnessReport(
            bootstrap_method=self.method,
            n_resamples=self.n_resamples,
            random_seed=self.random_seed,
            confidence_level=self.confidence_level,
            sample_size_trades=n_trades,
            metrics=metrics_dict,
            statistical_claim=claim,
            executive_summary=summary,
        )

        dist_dict = {
            "mean_trade_return": boot_mean,
            "aggregate_return": boot_cum,
            "trade_sharpe_ratio": boot_sharpe,
        }

        return report, dist_dict

    def plot_bootstrap_distributions(
        self,
        dist_dict: Dict[str, np.ndarray],
        report: BootstrapRobustnessReport,
        output_path: Union[str, Path],
    ) -> Optional[Path]:
        """Plot bootstrap sampling distributions with confidence bounds."""
        if not dist_dict:
            return None

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        n_metrics = len(dist_dict)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        for ax, (metric_name, dist) in zip(axes, dist_dict.items()):
            m_ci = report.metrics[metric_name]
            ax.hist(dist, bins=50, color="#1f77b4", alpha=0.7, density=True, edgecolor="black", linewidth=0.5)
            ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Null (0.0)")
            ax.axvline(m_ci.point_estimate, color="black", linestyle="-", linewidth=2, label=f"Point Est: {m_ci.point_estimate:+.4f}")
            ax.axvline(m_ci.ci_lower, color="green", linestyle=":", linewidth=1.5, label=f"2.5%: {m_ci.ci_lower:+.4f}")
            ax.axvline(m_ci.ci_upper, color="green", linestyle=":", linewidth=1.5, label=f"97.5%: {m_ci.ci_upper:+.4f}")

            ax.set_title(f"Bootstrap Distribution: {metric_name}\n({report.n_resamples:,} resamples)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Value", fontsize=10)
            ax.set_ylabel("Density", fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=9)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        return output_path
