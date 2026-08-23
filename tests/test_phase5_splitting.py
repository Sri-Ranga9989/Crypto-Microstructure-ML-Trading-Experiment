"""Unit & Leakage Tests for Phase 5 Chronological Splitting & Preprocessing."""

import pytest
import numpy as np
import pandas as pd
from src.models.splitter import (
    ChronologicalSplitter,
    DatasetManifest,
    ZeroLeakagePreprocessor,
)


@pytest.fixture
def synthetic_time_series_df():
    """Create a 300-row synthetic labeled dataframe."""
    np.random.seed(42)
    n = 300
    base_ts = 1700000000000
    timestamps = [base_ts + i * 1000 for i in range(n)]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "feature_1": np.random.randn(n) * 10.0 + 50.0,
        "feature_2": np.random.randn(n) * 2.0,
        "target_label_5s": np.random.choice([-1, 0, 1], size=n),
        "target_label_10s": np.random.choice([-1, 0, 1], size=n),
    })
    return df


def test_chronological_ordering(synthetic_time_series_df):
    """Test 1: All train timestamps < validation timestamps < test timestamps."""
    df = synthetic_time_series_df
    splitter = ChronologicalSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, purge_window_bars=10)

    train_df, val_df, test_df, manifest = splitter.split(
        df, feature_cols=["feature_1", "feature_2"], target_cols=["target_label_5s"]
    )

    train_max = train_df["timestamp"].max()
    val_min = val_df["timestamp"].min()
    val_max = val_df["timestamp"].max()
    test_min = test_df["timestamp"].min()

    assert train_max < val_min, f"Train max ({train_max}) must be < Val min ({val_min})"
    assert val_max < test_min, f"Val max ({val_max}) must be < Test min ({test_min})"
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0


def test_no_random_shuffling(synthetic_time_series_df):
    """Test 2: Each partition maintains strictly ascending monotonic timestamps."""
    df = synthetic_time_series_df
    splitter = ChronologicalSplitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, purge_window_bars=5)

    train_df, val_df, test_df, _ = splitter.split(
        df, feature_cols=["feature_1", "feature_2"], target_cols=["target_label_5s"]
    )

    for name, partition in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        diffs = partition["timestamp"].diff().dropna()
        assert (diffs > 0).all(), f"{name} split contains non-monotonic timestamps!"


def test_purge_gap_between_splits(synthetic_time_series_df):
    """Test 3: Purge gap between Train and Val, and between Val and Test is strictly >= purge_window_bars."""
    df = synthetic_time_series_df
    purge_bars = 15
    splitter = ChronologicalSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, purge_window_bars=purge_bars)

    train_df, val_df, test_df, manifest = splitter.split(
        df, feature_cols=["feature_1", "feature_2"], target_cols=["target_label_5s"]
    )

    # Time step is 1000ms
    train_end_ts = train_df["timestamp"].iloc[-1]
    val_start_ts = val_df["timestamp"].iloc[0]
    time_gap_ms = val_start_ts - train_end_ts

    assert time_gap_ms >= (purge_bars * 1000), (
        f"Gap between Train and Val ({time_gap_ms}ms) must be >= {purge_bars * 1000}ms"
    )
    assert manifest.purged_rows == 2 * purge_bars


def test_scaler_fitted_on_train_only():
    """Test 4: Preprocessing scaler fitted strictly on X_train. Perturbing X_val or X_test has ZERO effect."""
    np.random.seed(42)
    X_train = pd.DataFrame({"f1": [10.0, 20.0, 30.0], "f2": [1.0, 2.0, 3.0]})
    X_val = pd.DataFrame({"f1": [15.0, 25.0], "f2": [1.5, 2.5]})
    X_test = pd.DataFrame({"f1": [100.0, 200.0], "f2": [10.0, 20.0]})

    preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
    preprocessor.fit(X_train)

    fitted_means = preprocessor.scaler.mean_.copy()
    fitted_scales = preprocessor.scaler.scale_.copy()

    # Verify parameters match X_train exactly
    expected_means = np.array([20.0, 2.0])
    np.testing.assert_allclose(fitted_means, expected_means)

    # Corrupt X_val and X_test wildly
    X_val_corrupt = X_val * 1000.0
    X_test_corrupt = X_test * 10000.0

    # Transform corrupted sets
    _ = preprocessor.transform(X_val_corrupt)
    _ = preprocessor.transform(X_test_corrupt)

    # Assert scaler parameters remained completely unchanged
    np.testing.assert_allclose(preprocessor.scaler.mean_, fitted_means)
    np.testing.assert_allclose(preprocessor.scaler.scale_, fitted_scales)


def test_unfitted_transform_raises():
    """Test 5: Calling transform before fit raises RuntimeError."""
    preprocessor = ZeroLeakagePreprocessor()
    df = pd.DataFrame({"f1": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="must be fit on X_train"):
        preprocessor.transform(df)


def test_dataset_manifest_generation(synthetic_time_series_df, tmp_path):
    """Test 6: Dataset manifest records all required split periods, features, and serialization."""
    df = synthetic_time_series_df
    splitter = ChronologicalSplitter(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, purge_window_bars=5)

    feat_cols = ["feature_1", "feature_2"]
    target_cols = ["target_label_5s", "target_label_10s"]

    _, _, _, manifest = splitter.split(df, feature_cols=feat_cols, target_cols=target_cols)

    assert manifest.total_rows == 300
    assert manifest.feature_columns == feat_cols
    assert manifest.target_columns == target_cols
    assert manifest.train_split.count == 180
    assert manifest.val_split.count == 60 - 5
    assert manifest.test_split.count == 60 - 5

    manifest_file = tmp_path / "manifest.json"
    saved_path = manifest.save_json(manifest_file)
    assert saved_path.exists()
    
    d = manifest.to_dict()
    assert "train_split" in d
    assert "val_split" in d
    assert "test_split" in d
