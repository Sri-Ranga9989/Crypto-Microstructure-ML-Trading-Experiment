"""Feature Engineering & Validation Runner.

Generates the 16 microstructure features and outputs an audited statistical validation report.
"""

import json
import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.synthetic import SyntheticMarketConfig, generate_synthetic_microstructure_data
from src.features.microstructure import MicrostructureFeatureEngine
from src.features.validator import FeatureValidator
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_feature_pipeline():
    set_seed(42)
    logger = get_logger("feature_validation", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="feature_validation.log")
    logger.info("Starting Phase 3 Microstructure Feature Engineering & Validation Pipeline.")

    # 1. Generate realistic market microstructure feed
    logger.info("Generating 10,000 synthetic L2 book events and trade executions.")
    synth_config = SyntheticMarketConfig(n_events=10000, initial_price=50000.0, seed=42)
    lob_df, trades_df = generate_synthetic_microstructure_data(synth_config)

    # 2. Extract the exact 16 required microstructure features
    feature_engine = MicrostructureFeatureEngine()
    logger.info("Extracting 16 microstructure features (Price, OBI, Trade Flow, Volatility).")
    features_df = feature_engine.extract_features(lob_df, trades_df, resample_freq="1s", volatility_window_bars=60)

    # Save features to parquet
    output_feature_path = PROJECT_ROOT / "data/features/microstructure_features.parquet"
    output_feature_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_feature_path, index=False)
    logger.info(f"Features saved to: {output_feature_path} (Shape: {features_df.shape})")

    # 3. Validate features
    feature_cols = [
        "mid_price",
        "spread",
        "spread_pct",
        "OBI_1",
        "OBI_5",
        "OBI_10",
        "trade_buy_volume",
        "trade_sell_volume",
        "trade_imbalance",
        "trade_count",
        "volume",
        "return_1s",
        "return_5s",
        "return_10s",
        "return_30s",
        "rolling_volatility",
    ]

    validator = FeatureValidator()
    report = validator.validate_features(features_df, feature_cols)

    # Audit lookahead bias
    leakage_passed = validator.audit_lookahead_bias(
        feature_engine_fn=lambda lob, tr: feature_engine.extract_features(lob, tr, resample_freq="1s"),
        lob_df=lob_df,
        trades_df=trades_df,
        test_index=50,
    )
    report.leakage_audit_passed = leakage_passed

    report_path = PROJECT_ROOT / "results/tables/feature_validation_report.json"
    report.save_json(report_path)
    logger.info(f"Feature validation report written to: {report_path}")

    # Display table in terminal
    stats_rows = []
    for col in feature_cols:
        st = report.features_stats.get(col)
        if st:
            stats_rows.append({
                "Feature": st.name,
                "Missing": f"{st.missing_count} ({st.missing_pct}%)",
                "Inf": st.infinite_count,
                "Min": f"{st.min:.5f}",
                "Max": f"{st.max:.5f}",
                "Mean": f"{st.mean:.5f}",
                "Std": f"{st.std:.5f}",
                "Bounded": "PASS" if st.in_expected_range else "FAIL",
            })
    stats_summary_df = pd.DataFrame(stats_rows)

    print("\n" + "=" * 90)
    print(" PHASE 3: MICROSTRUCTURE FEATURE VALIDATION REPORT")
    print("=" * 90)
    print(stats_summary_df.to_string(index=False))
    print("-" * 90)
    print(f" Total Resampled Bars:      {report.total_samples}")
    print(f" Total Features:            {report.total_features}")
    print(f" Statistical Bounds Check:  {'PASS' if report.passed else 'FAIL'}")
    print(f" Zero Look-Ahead Bias Audit: {'PASS' if report.leakage_audit_passed else 'FAIL'}")
    print(f" Report JSON Saved To:      {report_path}")
    print("=" * 90 + "\n")

    return report


if __name__ == "__main__":
    run_feature_pipeline()
