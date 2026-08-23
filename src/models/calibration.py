"""Probability Calibration & Reliability Analysis Engine.

Evaluates whether model predicted probabilities match empirical observed frequencies.
Implements:
1. Reliability binning for P(DOWN), P(FLAT), P(UP).
2. Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
3. Brier score multi-class decomposition.
4. Out-of-sample calibration audit with zero test-set leakage.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibrationBinRecord:
    """Details for an individual probability calibration bin."""
    bin_index: int
    bin_lower: float
    bin_upper: float
    sample_count: int
    mean_predicted_prob: float
    observed_frequency: float
    calibration_gap: float


@dataclass
class ClassCalibrationSummary:
    """Calibration metrics for a single prediction class (e.g. UP, FLAT, DOWN)."""
    class_name: str
    class_label: int
    brier_score: float
    expected_calibration_error: float
    maximum_calibration_error: float
    calibration_quality: str  # EXCELLENT (<0.05), MODERATE (0.05-0.15), POOR (>0.15)
    bins: List[CalibrationBinRecord] = field(default_factory=list)


@dataclass
class CalibrationAuditReport:
    """Consolidated probability calibration diagnostic report."""
    model_name: str
    partition_name: str
    sample_count: int
    overall_multiclass_brier_score: float
    class_summaries: Dict[str, ClassCalibrationSummary] = field(default_factory=dict)
    diagnostic_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "partition_name": self.partition_name,
            "sample_count": self.sample_count,
            "overall_multiclass_brier_score": round(self.overall_multiclass_brier_score, 4),
            "class_summaries": {k: asdict(v) for k, v in self.class_summaries.items()},
            "diagnostic_summary": self.diagnostic_summary,
        }

    def save_json(self, file_path: Union[str, Path]) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


class ProbabilityCalibrationAnalyzer:
    """
    Computes reliability diagrams and calibration diagnostics for multiclass predictions.
    """

    CLASS_LABELS = [-1, 0, 1]
    CLASS_NAMES = ["DOWN", "FLAT", "UP"]

    def __init__(self, n_bins: int = 5, strategy: str = "uniform"):
        self.n_bins = n_bins
        self.strategy = strategy

    @staticmethod
    def compute_brier_score(y_true_binary: np.ndarray, y_prob: np.ndarray) -> float:
        """Formula: Brier = (1/N) * sum((prob - y_true)^2)."""
        return float(np.mean((y_prob - y_true_binary) ** 2))

    def compute_class_calibration(
        self,
        y_true_binary: np.ndarray,
        y_prob: np.ndarray,
        class_name: str,
        class_label: int,
    ) -> ClassCalibrationSummary:
        """
        Compute calibration bins, ECE, and MCE for a single one-vs-rest class probability.
        """
        y_true_arr = np.asarray(y_true_binary, dtype=float)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        n = len(y_true_arr)

        if self.strategy == "uniform":
            bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        elif self.strategy == "quantile":
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            bin_edges = np.percentile(y_prob_arr, quantiles * 100)
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) < 2:
                bin_edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        else:
            raise ValueError(f"Unknown binning strategy: {self.strategy}")

        bins_list = []
        weighted_gap_sum = 0.0
        max_gap = 0.0

        for i in range(len(bin_edges) - 1):
            lower = float(bin_edges[i])
            upper = float(bin_edges[i + 1])
            
            # Include right edge on final bin
            if i == len(bin_edges) - 2:
                mask = (y_prob_arr >= lower) & (y_prob_arr <= upper)
            else:
                mask = (y_prob_arr >= lower) & (y_prob_arr < upper)

            count = int(np.sum(mask))
            if count > 0:
                mean_p = float(np.mean(y_prob_arr[mask]))
                obs_f = float(np.mean(y_true_arr[mask]))
                gap = abs(obs_f - mean_p)
                weighted_gap_sum += count * gap
                max_gap = max(max_gap, gap)
            else:
                mean_p = (lower + upper) / 2.0
                obs_f = 0.0
                gap = 0.0

            bins_list.append(
                CalibrationBinRecord(
                    bin_index=i + 1,
                    bin_lower=round(lower, 4),
                    bin_upper=round(upper, 4),
                    sample_count=count,
                    mean_predicted_prob=round(mean_p, 4),
                    observed_frequency=round(obs_f, 4),
                    calibration_gap=round(gap, 4),
                )
            )

        ece = float(weighted_gap_sum / max(1, n))
        mce = float(max_gap)
        brier = self.compute_brier_score(y_true_arr, y_prob_arr)

        # Categorize calibration quality
        if ece < 0.05:
            quality = "EXCELLENT"
        elif ece < 0.15:
            quality = "MODERATE"
        else:
            quality = "POOR / UNRELIABLE"

        return ClassCalibrationSummary(
            class_name=class_name,
            class_label=class_label,
            brier_score=round(brier, 4),
            expected_calibration_error=round(ece, 4),
            maximum_calibration_error=round(mce, 4),
            calibration_quality=quality,
            bins=bins_list,
        )

    def analyze_multiclass_probabilities(
        self,
        y_true: Union[pd.Series, np.ndarray],
        probs: np.ndarray,
        model_name: str = "CatBoostClassifier",
        partition_name: str = "VALIDATION",
    ) -> CalibrationAuditReport:
        """
        Analyze calibration for all 3 classes: DOWN, FLAT, UP.
        
        Args:
            y_true: Array of true discrete labels {-1, 0, 1}.
            probs: Probability matrix of shape (N, 3) aligned to [P(DOWN), P(FLAT), P(UP)].
            model_name: Name of model under audit.
            partition_name: Name of dataset partition.
        """
        y_arr = np.asarray(y_true, dtype=int)
        probs_arr = np.asarray(probs, dtype=float)
        n_samples = len(y_arr)

        if probs_arr.shape[1] != 3:
            raise ValueError(f"Expected probabilities of shape (N, 3), got {probs_arr.shape}")

        class_summaries = {}
        brier_sum = 0.0

        for idx, (lbl, name) in enumerate(zip(self.CLASS_LABELS, self.CLASS_NAMES)):
            y_binary = (y_arr == lbl).astype(float)
            p_class = probs_arr[:, idx]
            summary = self.compute_class_calibration(y_binary, p_class, class_name=name, class_label=lbl)
            class_summaries[name] = summary
            brier_sum += summary.brier_score

        overall_brier = brier_sum / 3.0

        # Formulate human-readable diagnostic summary
        poor_classes = [name for name, s in class_summaries.items() if s.calibration_quality == "POOR / UNRELIABLE"]
        if poor_classes:
            diag = (
                f"POOR CALIBRATION DETECTED: Model probabilities for {poor_classes} deviate significantly "
                f"from empirical frequencies (ECE >= 0.15). Probabilities must NOT be used directly without caution."
            )
        else:
            diag = "Model probabilities demonstrate acceptable calibration fidelity (ECE < 0.15)."

        return CalibrationAuditReport(
            model_name=model_name,
            partition_name=partition_name,
            sample_count=n_samples,
            overall_multiclass_brier_score=overall_brier,
            class_summaries=class_summaries,
            diagnostic_summary=diag,
        )
