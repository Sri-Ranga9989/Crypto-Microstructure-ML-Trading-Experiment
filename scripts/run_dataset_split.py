"""Chronological Dataset Partitioning & Manifest Generation Runner.

Splits the labeled time series into Train, Validation, and Test sets with zero leakage,
fits feature preprocessing strictly on the training partition, and generates the dataset manifest.
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.models.splitter import ChronologicalSplitter, ZeroLeakagePreprocessor
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_split_pipeline():
    set_seed(42)
    logger = get_logger("dataset_split", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="dataset_split.log")
    logger.info("Starting Phase 5 Chronological Dataset Splitting Pipeline.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    labeled_path = PROJECT_ROOT / "data/features/labeled_dataset.parquet"

    if not labeled_path.exists():
        logger.error(f"Labeled dataset not found at: {labeled_path}. Please run target generation first.")
        raise FileNotFoundError(f"Missing {labeled_path}")

    labeled_df = pd.read_parquet(labeled_path)
    logger.info(f"Loaded labeled dataset with {len(labeled_df)} rows and {len(labeled_df.columns)} columns.")

    feature_cols = cfg.features.feature_names
    target_cols = [f"target_label_{h}s" for h in cfg.targets.horizons_sec]

    # Initialize Chronological Splitter
    splitter = ChronologicalSplitter(
        train_ratio=cfg.splitting.train_ratio,
        val_ratio=cfg.splitting.val_ratio,
        test_ratio=cfg.splitting.test_ratio,
        purge_window_bars=cfg.splitting.purge_overlap_sec,
        timestamp_col="timestamp",
    )

    logger.info(f"Splitting dataset: Train={cfg.splitting.train_ratio*100:.0f}%, Val={cfg.splitting.val_ratio*100:.0f}%, Test={cfg.splitting.test_ratio*100:.0f}% (Purge window: {cfg.splitting.purge_overlap_sec} bars).")
    train_df, val_df, test_df, manifest = splitter.split(
        labeled_df,
        feature_cols=feature_cols,
        target_cols=target_cols,
    )

    # Preprocessing: Fit scaler exclusively on Train features
    logger.info("Fitting ZeroLeakagePreprocessor (StandardScaler) strictly on Train features.")
    preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
    preprocessor.fit(train_df[feature_cols])

    # Transform all partitions using fitted scaler
    train_scaled_features = preprocessor.transform(train_df[feature_cols])
    val_scaled_features = preprocessor.transform(val_df[feature_cols])
    test_scaled_features = preprocessor.transform(test_df[feature_cols])

    # Add scaled feature columns with prefix 'scaled_'
    for col in feature_cols:
        train_df[f"scaled_{col}"] = train_scaled_features[col].values
        val_df[f"scaled_{col}"] = val_scaled_features[col].values
        test_df[f"scaled_{col}"] = test_scaled_features[col].values

    # Save partitioned parquet datasets
    processed_dir = PROJECT_ROOT / "data/processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    logger.info(f"Saved Train partition: {train_path} ({len(train_df)} rows)")
    logger.info(f"Saved Validation partition: {val_path} ({len(val_df)} rows)")
    logger.info(f"Saved Test partition: {test_path} ({len(test_df)} rows)")

    # Save manifest
    manifest_metadata_path = PROJECT_ROOT / "data/metadata/dataset_manifest.json"
    manifest_results_path = PROJECT_ROOT / "results/tables/dataset_manifest.json"
    manifest.save_json(manifest_metadata_path)
    manifest.save_json(manifest_results_path)

    logger.info(f"Dataset manifest written to: {manifest_metadata_path} and {manifest_results_path}")

    # Display split summary table
    split_summary_df = pd.DataFrame([
        {
            "Partition": "TRAIN",
            "Samples": manifest.train_split.count,
            "Start UTC": manifest.train_split.start_utc,
            "End UTC": manifest.train_split.end_utc,
            "Scaled": "Fit & Transform",
        },
        {
            "Partition": "PURGE GAP 1",
            "Samples": cfg.splitting.purge_overlap_sec,
            "Start UTC": "N/A",
            "End UTC": "N/A",
            "Scaled": "Purged",
        },
        {
            "Partition": "VALIDATION",
            "Samples": manifest.val_split.count,
            "Start UTC": manifest.val_split.start_utc,
            "End UTC": manifest.val_split.end_utc,
            "Scaled": "Transform Only",
        },
        {
            "Partition": "PURGE GAP 2",
            "Samples": cfg.splitting.purge_overlap_sec,
            "Start UTC": "N/A",
            "End UTC": "N/A",
            "Scaled": "Purged",
        },
        {
            "Partition": "TEST (Sealed)",
            "Samples": manifest.test_split.count,
            "Start UTC": manifest.test_split.start_utc,
            "End UTC": manifest.test_split.end_utc,
            "Scaled": "Transform Only",
        },
    ])

    print("\n" + "=" * 95)
    print(" PHASE 5: CHRONOLOGICAL DATASET SPLIT & MANIFEST SUMMARY")
    print("=" * 95)
    print(split_summary_df.to_string(index=False))
    print("-" * 95)
    print(f" Total Rows:         {manifest.total_rows}")
    print(f" Purged Rows:        {manifest.purged_rows}")
    print(f" Features Tracked:   {len(manifest.feature_columns)} features")
    print(f" Targets Tracked:    {len(manifest.target_columns)} horizons")
    print(f" Manifest JSON:      {manifest_metadata_path}")
    print("=" * 95 + "\n")

    return manifest


if __name__ == "__main__":
    run_split_pipeline()
