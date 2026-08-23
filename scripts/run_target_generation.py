"""Target Generation & Class Distribution Audit Runner.

Computes forward-looking targets for 5s, 10s, and 30s horizons and produces class-distribution reports.
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.synthetic import SyntheticMarketConfig, generate_synthetic_microstructure_data
from src.features.microstructure import MicrostructureFeatureEngine
from src.labels.target_generator import TargetGenerator
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_target_pipeline():
    set_seed(42)
    logger = get_logger("target_generation", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="target_generation.log")
    logger.info("Starting Phase 4 Target Generation & Class Distribution Analysis.")

    cfg = load_config(PROJECT_ROOT / "config/config.yaml")
    features_path = PROJECT_ROOT / "data/features/microstructure_features.parquet"

    if features_path.exists():
        logger.info(f"Loading existing feature store: {features_path}")
        features_df = pd.read_parquet(features_path)
    else:
        logger.info("Generating synthetic feature dataset.")
        synth_config = SyntheticMarketConfig(n_events=10000, initial_price=50000.0, seed=42)
        lob_df, trades_df = generate_synthetic_microstructure_data(synth_config)
        feature_engine = MicrostructureFeatureEngine()
        features_df = feature_engine.extract_features(lob_df, trades_df, resample_freq="1s")

    # Generate targets across 5s, 10s, 30s
    horizons = cfg.targets.horizons_sec  # [5, 10, 30]
    theta = cfg.targets.threshold_theta  # 0.0002 (2 bps)

    logger.info(f"Generating forward targets for horizons: {horizons} sec with threshold theta={theta} ({theta*10000:.1f} bps).")
    target_gen = TargetGenerator()
    labeled_df = target_gen.add_targets(
        features_df,
        horizons_sec=horizons,
        threshold_theta=theta,
        price_col="mid_price",
        bar_duration_sec=1,
    )

    # Save labeled dataset
    output_labeled_path = PROJECT_ROOT / "data/features/labeled_dataset.parquet"
    labeled_df.to_parquet(output_labeled_path, index=False)
    logger.info(f"Labeled dataset saved to: {output_labeled_path} (Shape: {labeled_df.shape})")

    # Generate Distribution Report
    report = target_gen.compute_distribution_report(
        labeled_df,
        horizons_sec=horizons,
        threshold_theta=theta,
    )

    report_path = PROJECT_ROOT / "results/tables/target_distribution_report.json"
    report.save_json(report_path)
    logger.info(f"Target distribution report written to: {report_path}")

    # Display distribution table
    dist_rows = []
    for h, info in report.horizons_report.items():
        dist_rows.append({
            "Horizon": f"{info.horizon_sec}s",
            "Threshold (bps)": f"{info.threshold_theta*10000:.1f}",
            "Valid Samples": info.total_valid_samples,
            "UP Count (%)": f"{info.up_count} ({info.up_pct}%)",
            "FLAT Count (%)": f"{info.flat_count} ({info.flat_pct}%)",
            "DOWN Count (%)": f"{info.down_count} ({info.down_pct}%)",
            "Imbalance Warning": "NONE" if not info.severe_imbalance_detected else info.imbalance_warning,
        })
    dist_summary_df = pd.DataFrame(dist_rows)

    print("\n" + "=" * 95)
    print(" PHASE 4: TARGET GENERATION & CLASS DISTRIBUTION REPORT")
    print("=" * 95)
    print(dist_summary_df.to_string(index=False))
    print("-" * 95)
    print(f" Labeled Dataset File:    {output_labeled_path}")
    print(f" Distribution JSON File:  {report_path}")
    print("=" * 95 + "\n")

    return report


if __name__ == "__main__":
    run_target_pipeline()
