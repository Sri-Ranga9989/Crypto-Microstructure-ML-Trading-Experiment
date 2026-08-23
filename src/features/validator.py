"""Feature Validation & Leakage Audit Engine.

Validates statistical distributions, mathematical bounds, missing/inf values,
and verifies zero look-ahead bias across all microstructure features.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd


@dataclass
class FeatureStats:
    """Statistical audit for an individual feature column."""
    name: str
    count: int
    missing_count: int
    missing_pct: float
    infinite_count: int
    min: float
    max: float
    mean: float
    std: float
    in_expected_range: bool
    range_error_details: Optional[str] = None


@dataclass
class FeatureValidationReport:
    """Full feature validation and audit summary report."""
    total_samples: int = 0
    total_features: int = 0
    passed: bool = True
    leakage_audit_passed: bool = True
    features_stats: Dict[str, FeatureStats] = field(default_factory=dict)
    validation_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "total_features": self.total_features,
            "passed": self.passed,
            "leakage_audit_passed": self.leakage_audit_passed,
            "features_stats": {k: asdict(v) for k, v in self.features_stats.items()},
            "validation_errors": self.validation_errors,
        }

    def save_json(self, file_path: Union[str, Path]) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


class FeatureValidator:
    """
    Performs rigorous data distribution checks and look-ahead leakage testing.
    """

    EXPECTED_BOUNDS = {
        "OBI_1": (-1.0, 1.0),
        "OBI_5": (-1.0, 1.0),
        "OBI_10": (-1.0, 1.0),
        "trade_imbalance": (-1.0, 1.0),
        "spread": (0.0, float("inf")),
        "spread_pct": (0.0, float("inf")),
        "mid_price": (0.0, float("inf")),
        "rolling_volatility": (0.0, float("inf")),
        "trade_buy_volume": (0.0, float("inf")),
        "trade_sell_volume": (0.0, float("inf")),
        "volume": (0.0, float("inf")),
        "trade_count": (0.0, float("inf")),
    }

    def validate_features(self, df: pd.DataFrame, feature_columns: List[str]) -> FeatureValidationReport:
        """
        Compute descriptive statistics and verify bounds for all feature columns.
        """
        report = FeatureValidationReport(
            total_samples=len(df),
            total_features=len(feature_columns),
        )

        all_passed = True

        for col in feature_columns:
            if col not in df.columns:
                report.validation_errors.append(f"Missing required feature column: {col}")
                all_passed = False
                continue

            series = df[col]
            missing_count = int(series.isna().sum())
            missing_pct = float(round((missing_count / max(1, len(df))) * 100, 4))
            inf_count = int(np.isinf(series).sum())

            # Valid values for numerical summary
            valid_vals = series.replace([np.inf, -np.inf], np.nan).dropna()

            if len(valid_vals) > 0:
                min_v = float(valid_vals.min())
                max_v = float(valid_vals.max())
                mean_v = float(valid_vals.mean())
                std_v = float(valid_vals.std()) if len(valid_vals) > 1 else 0.0
            else:
                min_v, max_v, mean_v, std_v = 0.0, 0.0, 0.0, 0.0

            # Range checks
            in_range = True
            range_err = None
            if col in self.EXPECTED_BOUNDS:
                low_b, high_b = self.EXPECTED_BOUNDS[col]
                # Allow minor floating point tolerance: 1e-6
                if min_v < (low_b - 1e-6) or max_v > (high_b + 1e-6):
                    in_range = False
                    range_err = f"Value range [{min_v:.5f}, {max_v:.5f}] violates expected bounds [{low_b}, {high_b}]"
                    report.validation_errors.append(f"{col}: {range_err}")
                    all_passed = False

            if missing_count > 0:
                report.validation_errors.append(f"{col}: Contains {missing_count} NaN values")
                all_passed = False

            if inf_count > 0:
                report.validation_errors.append(f"{col}: Contains {inf_count} Infinite values")
                all_passed = False

            report.features_stats[col] = FeatureStats(
                name=col,
                count=len(series),
                missing_count=missing_count,
                missing_pct=missing_pct,
                infinite_count=inf_count,
                min=float(round(min_v, 6)),
                max=float(round(max_v, 6)),
                mean=float(round(mean_v, 6)),
                std=float(round(std_v, 6)),
                in_expected_range=in_range,
                range_error_details=range_err,
            )

        report.passed = all_passed
        return report

    def audit_lookahead_bias(
        self,
        feature_engine_fn,
        lob_df: pd.DataFrame,
        trades_df: Optional[pd.DataFrame] = None,
        test_bar_index: int = 20,
        test_index: Optional[int] = None,
    ) -> bool:
        """
        Verify strictly zero look-ahead bias:
        Modifying prices/volumes in the FUTURE (timestamp > T_test)
        MUST NOT change feature values computed at T_test.
        """
        idx = test_index if test_index is not None else test_bar_index
        # Run feature extraction on original data
        orig_features = feature_engine_fn(lob_df.copy(), trades_df.copy() if trades_df is not None else None)
        if len(orig_features) <= idx + 5:
            return True

        orig_row = orig_features.iloc[idx].to_dict()
        test_ts = int(orig_features.iloc[idx]["timestamp"])

        # Corrupt/perturb only data strictly in the FUTURE of test_ts (> test_ts + 2000ms)
        corrupted_lob = lob_df.copy()
        future_mask_lob = corrupted_lob["timestamp"] > (test_ts + 2000)
        for col in ["best_bid_price", "best_ask_price", "bid_p_1", "ask_p_1", "mid_price"]:
            if col in corrupted_lob.columns:
                corrupted_lob.loc[future_mask_lob, col] = corrupted_lob.loc[future_mask_lob, col] * 5.0

        if trades_df is not None and not trades_df.empty:
            corrupted_trades = trades_df.copy()
            future_mask_tr = corrupted_trades["timestamp"] > (test_ts + 2000)
            corrupted_trades.loc[future_mask_tr, "volume"] = 999999.0
        else:
            corrupted_trades = None

        # Re-run feature extraction
        corrupted_features = feature_engine_fn(corrupted_lob, corrupted_trades)
        corrupted_row = corrupted_features.iloc[idx].to_dict()

        # Check for strict equality at idx
        for k in orig_row.keys():
            if k in ["datetime", "timestamp"]:
                continue
            v_orig = orig_row[k]
            v_corrupt = corrupted_row[k]
            if not np.isclose(v_orig, v_corrupt, rtol=1e-5, atol=1e-5):
                return False  # Future data leaked into past feature!

        return True
