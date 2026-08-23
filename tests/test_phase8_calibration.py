"""Unit Tests for Phase 8 Probability Calibration Analysis."""

import pytest
import numpy as np
import pandas as pd
from src.models.calibration import (
    CalibrationAuditReport,
    ProbabilityCalibrationAnalyzer,
)


@pytest.fixture
def sample_calibration_data():
    """Create synthetic ground truth labels and test probabilities."""
    np.random.seed(42)
    n = 100
    # True labels: -1 (DOWN), 0 (FLAT), 1 (UP)
    y_true = np.random.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3])

    # Well-calibrated-ish synthetic probabilities
    probs = np.zeros((n, 3))
    for i in range(n):
        true_idx = y_true[i] + 1  # map -1->0, 0->1, 1->2
        base = np.random.uniform(0.1, 0.3, size=3)
        base[true_idx] += np.random.uniform(0.4, 0.7)
        probs[i] = base / base.sum()

    return y_true, probs


def test_brier_score_computation():
    """Test binary Brier score calculation: (1/N) * sum((prob - y)^2)."""
    y_true = np.array([1.0, 0.0, 1.0, 0.0])
    y_prob = np.array([0.8, 0.2, 0.9, 0.1])
    expected_brier = np.mean((y_prob - y_true) ** 2)
    computed_brier = ProbabilityCalibrationAnalyzer.compute_brier_score(y_true, y_prob)
    assert np.isclose(computed_brier, expected_brier)


def test_class_calibration_bins_and_ece():
    """Test bin partitioning, sample counts, and ECE metric."""
    analyzer = ProbabilityCalibrationAnalyzer(n_bins=5, strategy="uniform")
    y_true_binary = np.array([1, 0, 1, 0, 1, 0, 0, 1, 1, 0])
    probs = np.array([0.85, 0.15, 0.75, 0.25, 0.95, 0.05, 0.35, 0.65, 0.55, 0.45])

    summary = analyzer.compute_class_calibration(y_true_binary, probs, class_name="UP", class_label=1)
    assert summary.class_name == "UP"
    assert summary.class_label == 1
    assert len(summary.bins) == 5
    assert sum(b.sample_count for b in summary.bins) == 10
    assert 0.0 <= summary.expected_calibration_error <= 1.0
    assert 0.0 <= summary.maximum_calibration_error <= 1.0


def test_multiclass_calibration_analysis(sample_calibration_data):
    """Test full multiclass calibration analysis across DOWN, FLAT, and UP."""
    y_true, probs = sample_calibration_data
    analyzer = ProbabilityCalibrationAnalyzer(n_bins=5)
    report = analyzer.analyze_multiclass_probabilities(
        y_true, probs, model_name="TestCatBoost", partition_name="VALIDATION"
    )

    assert isinstance(report, CalibrationAuditReport)
    assert report.model_name == "TestCatBoost"
    assert report.partition_name == "VALIDATION"
    assert report.sample_count == len(y_true)
    assert set(report.class_summaries.keys()) == {"DOWN", "FLAT", "UP"}

    for name, class_sum in report.class_summaries.items():
        assert len(class_sum.bins) == 5
        assert class_sum.calibration_quality in ["EXCELLENT", "MODERATE", "POOR / UNRELIABLE"]


def test_poor_calibration_diagnostic_flag():
    """Test that severely uncalibrated probabilities correctly trigger POOR / UNRELIABLE warning."""
    analyzer = ProbabilityCalibrationAnalyzer(n_bins=5)
    # Ground truth is always class 0 (FLAT), but model predicts class 1 (UP) with 99% probability
    n = 50
    y_true = np.zeros(n, dtype=int)
    bad_probs = np.zeros((n, 3))
    bad_probs[:, 2] = 0.99  # Highly confident wrong predictions for UP
    bad_probs[:, 0] = 0.005
    bad_probs[:, 1] = 0.005

    report = analyzer.analyze_multiclass_probabilities(y_true, bad_probs, model_name="BadModel")
    assert report.class_summaries["UP"].calibration_quality == "POOR / UNRELIABLE"
    assert "POOR CALIBRATION DETECTED" in report.diagnostic_summary
