"""Chronological Data Splitting & Leakage-Free Preprocessing Pipeline.

Enforces:
1. Strict chronological ordering (Train -> Validation -> Test).
2. Zero random shuffling.
3. Forward-horizon purging between splits to prevent label overlap.
4. Preprocessing fitted strictly and exclusively on training data.
5. Immutable dataset manifest tracking.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class SplitPeriodInfo:
    """Detailed temporal and sample metadata for a single partition."""
    name: str
    count: int
    start_timestamp: int
    end_timestamp: int
    start_utc: str
    end_utc: str


@dataclass
class DatasetManifest:
    """Complete dataset manifest recording data periods, feature names, and split metadata."""
    created_at_utc: str
    dataset_name: str
    total_rows: int
    purged_rows: int
    feature_columns: List[str]
    target_columns: List[str]
    train_split: SplitPeriodInfo
    val_split: SplitPeriodInfo
    test_split: SplitPeriodInfo
    scaling_method: Optional[str] = "StandardScaler"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "created_at_utc": self.created_at_utc,
            "dataset_name": self.dataset_name,
            "total_rows": self.total_rows,
            "purged_rows": self.purged_rows,
            "feature_columns": self.feature_columns,
            "target_columns": self.target_columns,
            "train_split": asdict(self.train_split),
            "val_split": asdict(self.val_split),
            "test_split": asdict(self.test_split),
            "scaling_method": self.scaling_method,
        }

    def save_json(self, file_path: Union[str, Path]) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


class ChronologicalSplitter:
    """
    Splits financial time-series strictly chronologically with optional horizon purging.
    """

    def __init__(
        self,
        train_ratio: float = 0.60,
        val_ratio: float = 0.20,
        test_ratio: float = 0.20,
        purge_window_bars: int = 30,
        timestamp_col: str = "timestamp",
    ):
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
            raise ValueError(f"Split ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio})")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.purge_window_bars = purge_window_bars
        self.timestamp_col = timestamp_col

    def split(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_cols: List[str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetManifest]:
        """
        Partition dataframe into Train, Validation, and Test datasets chronologically.
        
        Args:
            df: Full labeled time-series dataframe.
            feature_cols: List of predictor feature column names.
            target_cols: List of target label column names.
            
        Returns:
            (train_df, val_df, test_df, manifest)
        """
        if df.empty:
            raise ValueError("Input dataframe is empty")

        # 1. Sort strictly by timestamp
        sorted_df = df.sort_values(self.timestamp_col).reset_index(drop=True)
        n = len(sorted_df)

        # 2. Compute split indices
        train_end_idx = int(n * self.train_ratio)
        val_start_idx = train_end_idx + self.purge_window_bars
        val_end_idx = int(n * (self.train_ratio + self.val_ratio))
        test_start_idx = val_end_idx + self.purge_window_bars

        if val_start_idx >= val_end_idx or test_start_idx >= n:
            raise ValueError(
                f"Dataset size ({n} rows) is too small for purge window of {self.purge_window_bars} bars"
            )

        train_df = sorted_df.iloc[:train_end_idx].copy().reset_index(drop=True)
        val_df = sorted_df.iloc[val_start_idx:val_end_idx].copy().reset_index(drop=True)
        test_df = sorted_df.iloc[test_start_idx:].copy().reset_index(drop=True)

        purged_count = (val_start_idx - train_end_idx) + (test_start_idx - val_end_idx)

        # 3. Verify strict chronological ordering
        train_max_ts = int(train_df[self.timestamp_col].max())
        val_min_ts = int(val_df[self.timestamp_col].min())
        val_max_ts = int(val_df[self.timestamp_col].max())
        test_min_ts = int(test_df[self.timestamp_col].min())
        test_max_ts = int(test_df[self.timestamp_col].max())

        assert train_max_ts < val_min_ts, (
            f"LEAKAGE DETECTED: max(train_ts)={train_max_ts} >= min(val_ts)={val_min_ts}"
        )
        assert val_max_ts < test_min_ts, (
            f"LEAKAGE DETECTED: max(val_ts)={val_max_ts} >= min(test_ts)={test_min_ts}"
        )

        # Helper to format timestamp
        def get_period_info(name: str, split_df: pd.DataFrame) -> SplitPeriodInfo:
            start_ts = int(split_df[self.timestamp_col].min())
            end_ts = int(split_df[self.timestamp_col].max())
            start_utc = datetime.fromtimestamp(start_ts / 1000.0, timezone.utc).isoformat()
            end_utc = datetime.fromtimestamp(end_ts / 1000.0, timezone.utc).isoformat()
            return SplitPeriodInfo(
                name=name,
                count=len(split_df),
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                start_utc=start_utc,
                end_utc=end_utc,
            )

        manifest = DatasetManifest(
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_name="BTCUSDT_microstructure_dataset",
            total_rows=n,
            purged_rows=purged_count,
            feature_columns=feature_cols,
            target_columns=target_cols,
            train_split=get_period_info("TRAIN", train_df),
            val_split=get_period_info("VALIDATION", val_df),
            test_split=get_period_info("TEST", test_df),
        )

        return train_df, val_df, test_df, manifest


class ZeroLeakagePreprocessor:
    """
    Feature scaling pipeline fitted exclusively on the Training set.
    """

    def __init__(self, scaler_type: str = "StandardScaler"):
        self.scaler_type = scaler_type
        scaler_lower = scaler_type.lower()
        if scaler_lower in ["standardscaler", "standard"]:
            self.scaler = StandardScaler()
        elif scaler_lower in ["robustscaler", "robust"]:
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(self, X_train: pd.DataFrame) -> "ZeroLeakagePreprocessor":
        """Fit scaler strictly on training features."""
        self.feature_names = list(X_train.columns)
        self.scaler.fit(X_train.values)
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features using previously fitted training parameters."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fit on X_train before transforming data!")
        scaled_values = self.scaler.transform(X[self.feature_names].values)
        return pd.DataFrame(scaled_values, columns=self.feature_names, index=X.index)

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """Convenience method for training set."""
        return self.fit(X_train).transform(X_train)
