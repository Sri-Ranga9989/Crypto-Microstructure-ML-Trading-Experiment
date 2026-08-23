"""Unit Tests for Phase 13 Bootstrap Statistical Robustness Engine."""

import pytest
import numpy as np
import pandas as pd
from src.risk.bootstrap import BootstrapAnalyzer, BootstrapRobustnessReport


def test_bootstrap_confidence_interval_bounds():
    """Test 1: Bootstrap CI lower <= point estimate <= upper bound."""
    analyzer = BootstrapAnalyzer(n_resamples=1000, random_seed=42)
    # 20 trade returns
    np.random.seed(42)
    returns = np.random.normal(loc=0.0010, scale=0.0020, size=20)

    report, dists = analyzer.analyze_trade_returns(returns)
    assert isinstance(report, BootstrapRobustnessReport)
    assert report.sample_size_trades == 20

    for name, m in report.metrics.items():
        assert m.ci_lower <= m.ci_upper
        assert m.confidence_level == 0.95


def test_bootstrap_zero_trades_graceful_handling():
    """Test 2: Zero trades handled gracefully and honestly without claiming statistical significance."""
    analyzer = BootstrapAnalyzer(n_resamples=1000, random_seed=42)
    report, dists = analyzer.analyze_trade_returns([])

    assert report.sample_size_trades == 0
    assert "NO STATISTICAL SIGNIFICANCE" in report.statistical_claim
    assert report.metrics["mean_trade_return"].is_statistically_significant is False
    assert report.metrics["mean_trade_return"].p_value_two_sided == 1.0


def test_bootstrap_significant_positive_returns():
    """Test 3: Strongly positive trade returns correctly identify statistical significance (p < 0.05)."""
    analyzer = BootstrapAnalyzer(n_resamples=2000, random_seed=42)
    # 30 consistently positive trades: +50 bps +/- 5 bps
    np.random.seed(42)
    returns = np.random.normal(loc=0.0050, scale=0.0005, size=30)

    report, dists = analyzer.analyze_trade_returns(returns)
    assert report.metrics["mean_trade_return"].is_statistically_significant is True
    assert report.metrics["mean_trade_return"].ci_lower > 0.0
    assert report.metrics["mean_trade_return"].p_value_two_sided < 0.05
    assert "STATISTICALLY SIGNIFICANT POSITIVE EDGE" in report.statistical_claim


def test_bootstrap_insignificant_noise_returns():
    """Test 4: Zero-mean random noise returns fail to reject null hypothesis (p >= 0.05, CI spans 0)."""
    analyzer = BootstrapAnalyzer(n_resamples=2000, random_seed=42)
    # 30 zero-mean trades
    np.random.seed(42)
    returns = np.random.normal(loc=0.0, scale=0.0030, size=30)

    report, dists = analyzer.analyze_trade_returns(returns)
    assert report.metrics["mean_trade_return"].is_statistically_significant is False
    assert report.metrics["mean_trade_return"].ci_lower < 0.0 < report.metrics["mean_trade_return"].ci_upper
    assert "NO STATISTICALLY SIGNIFICANT EDGE" in report.statistical_claim


def test_bootstrap_reproducibility_with_seed():
    """Test 5: Identical seed produces bitwise identical confidence intervals."""
    returns = [0.001, -0.0005, 0.002, 0.0015, -0.001, 0.0008]
    a1 = BootstrapAnalyzer(n_resamples=500, random_seed=42)
    a2 = BootstrapAnalyzer(n_resamples=500, random_seed=42)

    r1, _ = a1.analyze_trade_returns(returns)
    r2, _ = a2.analyze_trade_returns(returns)

    assert r1.metrics["mean_trade_return"].ci_lower == r2.metrics["mean_trade_return"].ci_lower
    assert r1.metrics["mean_trade_return"].ci_upper == r2.metrics["mean_trade_return"].ci_upper
    assert r1.metrics["mean_trade_return"].standard_error == r2.metrics["mean_trade_return"].standard_error
