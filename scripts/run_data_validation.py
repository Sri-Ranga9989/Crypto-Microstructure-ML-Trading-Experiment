"""Data Validation and Order Book Reconstruction Pipeline Runner.

Runs verification tests on simulated/real market feeds and outputs a formal validation report.
"""

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.order_book import LocalOrderBook, OrderBookStatus
from src.data.validator import DataValidator
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def generate_test_stream_with_injected_anomalies(n_events: int = 1000):
    """Generate a sequence of synthetic depth events with controlled injected anomalies."""
    set_seed(42)
    events = []
    base_ts = 1700000000000
    cur_u = 1000
    mid = 50000.0

    for i in range(n_events):
        ts = base_ts + i * 100
        first_u = cur_u + 1
        final_u = cur_u + 5

        # Normal event
        bids = [[round(mid - 0.5 - j * 0.1, 2), round(1.0 + j * 0.2, 4)] for j in range(5)]
        asks = [[round(mid + 0.5 + j * 0.1, 2), round(1.0 + j * 0.2, 4)] for j in range(5)]

        # Inject anomaly at event 200: sequence gap
        if i == 200:
            first_u += 50
            final_u += 50

        # Inject anomaly at event 400: duplicate update ID
        elif i == 400:
            final_u = cur_u

        # Inject anomaly at event 600: invalid negative price
        elif i == 600:
            bids.append([-50.0, 1.0])

        # Inject anomaly at event 800: non-monotonic timestamp
        elif i == 800:
            ts = base_ts + 100

        events.append({
            "E": ts,
            "U": first_u,
            "u": final_u,
            "b": bids,
            "a": asks,
        })
        cur_u = final_u

    return events


def run_validation():
    logger = get_logger("data_validation", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="data_validation.log")
    logger.info("Starting Phase 2 Data Validation & Order Book Reconstruction test run.")

    validator = DataValidator()
    events = generate_test_stream_with_injected_anomalies(n_events=1000)

    logger.info(f"Validating {len(events)} synthetic depth events (including 4 controlled injected corruption scenarios).")
    report = validator.validate_depth_diff_stream(events, initial_snapshot_update_id=1000)

    report_path = PROJECT_ROOT / "results/tables/data_validation_report.json"
    report.save_json(report_path)
    logger.info(f"Validation report successfully written to: {report_path}")

    # 1. Test clean LocalOrderBook reconstruction (first 100 clean events)
    clean_events = events[:100]
    clean_lob = LocalOrderBook(symbol="BTCUSDT")
    initial_bids = [(round(50000.0 - 0.5 - j * 0.1, 2), 1.0) for j in range(5)]
    initial_asks = [(round(50000.0 + 0.5 + j * 0.1, 2), 1.0) for j in range(5)]
    clean_lob.apply_snapshot(1000, initial_bids, initial_asks, clean_events[0]["E"] - 100)

    clean_applied = 0
    for ev in clean_events:
        applied = clean_lob.apply_diff(
            first_update_id=ev["U"],
            final_update_id=ev["u"],
            bids=ev["b"],
            asks=ev["a"],
            timestamp_ms=ev["E"],
        )
        if applied:
            clean_applied += 1

    logger.info(f"Clean LocalOrderBook applied {clean_applied}/{len(clean_events)} diff updates. Synced: {clean_lob.is_synced}")

    # 2. Test corruption detection on gap event
    corrupt_lob = LocalOrderBook(symbol="BTCUSDT")
    corrupt_lob.apply_snapshot(1000, initial_bids, initial_asks, events[0]["E"] - 100)
    for ev in events:
        applied = corrupt_lob.apply_diff(
            first_update_id=ev["U"],
            final_update_id=ev["u"],
            bids=ev["b"],
            asks=ev["a"],
            timestamp_ms=ev["E"],
        )
        if not applied:
            logger.info(f"Corruption detected at update {ev['U']}-{ev['u']}. Status: {corrupt_lob.status.value}")
            break

    print("\n" + "=" * 70)
    print(" PHASE 2 DATA VALIDATION REPORT SUMMARY")
    print("=" * 70)
    print(f" Total Events Tested:       {report.total_records}")
    print(f" Valid Events:              {report.valid_records}")
    print(f" Invalid / Anomaly Events:  {report.invalid_records}")
    print(f" Corrupted Intervals Found: {len(report.corrupted_intervals)}")
    print(f" Anomalies By Type:         {json.dumps(report.anomalies_count_by_type, indent=2)}")
    print(f" Clean LOB Test Status:     {clean_lob.status.value} (Applied: {clean_applied} diffs)")
    print(f" Corrupted LOB Test Status: {corrupt_lob.status.value}")
    print(f" Validation Report Saved:   {report_path}")
    print("=" * 70 + "\n")

    return report


if __name__ == "__main__":
    run_validation()
