"""Financial Target Generation & Labeling Engine.

Computes forward future mid-price returns across multiple prediction horizons (5s, 10s, 30s)
and generates ternary UP / FLAT / DOWN target labels parameterized by configurable threshold theta.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class HorizonClassDistribution:
    """Class distribution statistics for a specific forward horizon."""
    horizon_sec: int
    threshold_theta: float
    total_valid_samples: int
    up_count: int
    flat_count: int
    down_count: int
    up_pct: float
    flat_pct: float
    down_pct: float
    severe_imbalance_detected: bool
    imbalance_warning: Optional[str] = None


@dataclass
class TargetDistributionReport:
    """Consolidated distribution report across all target horizons."""
    timestamp_utc: str
    threshold_theta: float
    horizons_report: Dict[str, HorizonClassDistribution] = field(default_factory=dict)
    summary_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "threshold_theta": self.threshold_theta,
            "horizons_report": {k: asdict(v) for k, v in self.horizons_report.items()},
            "summary_notes": self.summary_notes,
        }

    def save_json(self, file_path: Union[str, Path]) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


class TargetGenerator:
    """
    Generates forward-looking targets exclusively for supervised training labels.
    """

    LABEL_DOWN = -1
    LABEL_FLAT = 0
    LABEL_UP = 1

    LABEL_NAMES = {-1: "DOWN", 0: "FLAT", 1: "UP"}

    @staticmethod
    def compute_future_return(
        mid_prices: Union[pd.Series, np.ndarray],
        horizon_bars: int,
    ) -> np.ndarray:
        """
        Formula: future_return[t] = (mid[t + h] - mid[t]) / mid[t]
        
        Args:
            mid_prices: Array or Series of mid-prices.
            horizon_bars: Number of future bars h.
            
        Returns:
            np.ndarray of forward returns with NaN for the last h samples.
        """
        mids = np.asarray(mid_prices, dtype=np.float64)
        n = len(mids)
        future_ret = np.full(n, np.nan, dtype=np.float64)
        if n > horizon_bars:
            future_mids = mids[horizon_bars:]
            current_mids = mids[:-horizon_bars]
            valid_mids = np.where(current_mids > 0, current_mids, np.nan)
            future_ret[:-horizon_bars] = (future_mids - valid_mids) / valid_mids
        return future_ret

    @staticmethod
    def label_ternary_returns(
        future_returns: np.ndarray,
        threshold_theta: float = 0.0002,
    ) -> np.ndarray:
        """
        Convert continuous future returns into ternary labels:
        - UP   (+1) : future_return > +theta
        - DOWN (-1) : future_return < -theta
        - FLAT  (0) : -theta <= future_return <= +theta
        - NaN       : where future_return is NaN
        """
        ret = np.asarray(future_returns, dtype=np.float64)
        labels = np.full(len(ret), np.nan, dtype=np.float64)

        valid_mask = ~np.isnan(ret)
        up_mask = valid_mask & (ret > threshold_theta)
        down_mask = valid_mask & (ret < -threshold_theta)
        flat_mask = valid_mask & (~up_mask) & (~down_mask)

        labels[up_mask] = TargetGenerator.LABEL_UP
        labels[down_mask] = TargetGenerator.LABEL_DOWN
        labels[flat_mask] = TargetGenerator.LABEL_FLAT

        return labels

    def add_targets(
        self,
        df: pd.DataFrame,
        horizons_sec: List[int] = [5, 10, 30],
        threshold_theta: float = 0.0002,
        price_col: str = "mid_price",
        bar_duration_sec: int = 1,
    ) -> pd.DataFrame:
        """
        Add forward return columns and ternary target labels for each horizon.
        
        New columns added:
        - target_return_{h}s: Continuous forward return
        - target_label_{h}s: Discrete {-1, 0, 1}
        - target_name_{h}s: Categorical {'DOWN', 'FLAT', 'UP'}
        """
        res = df.copy()
        if price_col not in res.columns:
            raise ValueError(f"Price column '{price_col}' not found in dataframe")

        for h in horizons_sec:
            horizon_bars = int(h / bar_duration_sec)
            f_ret = self.compute_future_return(res[price_col].values, horizon_bars)
            f_label = self.label_ternary_returns(f_ret, threshold_theta)

            res[f"target_return_{h}s"] = f_ret
            res[f"target_label_{h}s"] = f_label
            res[f"target_name_{h}s"] = [
                self.LABEL_NAMES.get(int(x), "UNASSIGNED") if not np.isnan(x) else "UNASSIGNED"
                for x in f_label
            ]

        return res

    def compute_distribution_report(
        self,
        df: pd.DataFrame,
        horizons_sec: List[int] = [5, 10, 30],
        threshold_theta: float = 0.0002,
        min_class_threshold_pct: float = 5.0,
        max_class_threshold_pct: float = 90.0,
    ) -> TargetDistributionReport:
        """
        Generate diagnostic class balance report across all horizons.
        """
        from datetime import datetime, timezone

        report = TargetDistributionReport(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            threshold_theta=threshold_theta,
        )

        for h in horizons_sec:
            col = f"target_label_{h}s"
            if col not in df.columns:
                continue

            valid_labels = df[col].dropna()
            total_n = len(valid_labels)
            if total_n == 0:
                continue

            up_c = int((valid_labels == self.LABEL_UP).sum())
            flat_c = int((valid_labels == self.LABEL_FLAT).sum())
            down_c = int((valid_labels == self.LABEL_DOWN).sum())

            up_p = float(round((up_c / total_n) * 100, 2))
            flat_p = float(round((flat_c / total_n) * 100, 2))
            down_p = float(round((down_c / total_n) * 100, 2))

            severe_imbalance = False
            warnings = []
            for name, pct in [("UP", up_p), ("FLAT", flat_p), ("DOWN", down_p)]:
                if pct < min_class_threshold_pct:
                    severe_imbalance = True
                    warnings.append(f"{name} representation is critically low ({pct}% < {min_class_threshold_pct}%)")
                elif pct > max_class_threshold_pct:
                    severe_imbalance = True
                    warnings.append(f"{name} dominates dataset ({pct}% > {max_class_threshold_pct}%)")

            warning_str = "; ".join(warnings) if warnings else None

            report.horizons_report[f"{h}s"] = HorizonClassDistribution(
                horizon_sec=h,
                threshold_theta=threshold_theta,
                total_valid_samples=total_n,
                up_count=up_c,
                flat_count=flat_c,
                down_count=down_c,
                up_pct=up_p,
                flat_pct=flat_p,
                down_pct=down_p,
                severe_imbalance_detected=severe_imbalance,
                imbalance_warning=warning_str,
            )

        return report

    @staticmethod
    def separate_features_and_targets(
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Strict data split separating feature matrix X from label vector y.
        
        Guarantees:
        1. X contains ONLY requested feature_cols (zero future returns or target columns).
        2. Drops rows where target is NaN (e.g. end of horizon).
        """
        # Safety audit: Ensure target or future columns are NOT in feature_cols
        forbidden_keywords = ["target", "future", "forward"]
        for fc in feature_cols:
            for kw in forbidden_keywords:
                if kw in fc.lower():
                    raise ValueError(f"LEAKAGE VIOLATION: Feature column '{fc}' contains forbidden keyword '{kw}'")

        valid_df = df.dropna(subset=[target_col]).copy()
        X = valid_df[feature_cols].copy()
        y = valid_df[target_col].astype(int).copy()
        return X, y
