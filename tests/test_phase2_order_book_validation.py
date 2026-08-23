"""Automated Unit & Integration Tests for Phase 2: Order Book Reconstruction & Data Validation."""

import pytest
import numpy as np
import pandas as pd
from src.data.order_book import LocalOrderBook, OrderBookStatus
from src.data.validator import DataValidator, ValidationReport


@pytest.fixture
def clean_snapshot():
    """Authoritative snapshot fixture for BTCUSDT."""
    last_update_id = 1000
    bids = [(50000.0 - i * 1.0, 1.5 + i * 0.2) for i in range(10)]
    asks = [(50001.0 + i * 1.0, 1.2 + i * 0.2) for i in range(10)]
    timestamp_ms = 1700000000000
    return last_update_id, bids, asks, timestamp_ms


def test_snapshot_initialization(clean_snapshot):
    """Test 1: Snapshot initialization initializes L2 book in SYNCED status with correct best bid/ask."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    assert lob.status == OrderBookStatus.UNINITIALIZED
    
    success = lob.apply_snapshot(last_u, bids, asks, ts)
    assert success is True
    assert lob.status == OrderBookStatus.SYNCED
    assert lob.last_update_id == 1000
    assert lob.last_timestamp_ms == ts

    best_b = lob.get_best_bid()
    best_a = lob.get_best_ask()
    assert best_b is not None and best_b[0] == 50000.0
    assert best_a is not None and best_a[0] == 50001.0
    assert lob.get_mid_price() == 50000.5
    assert lob.get_spread() == 1.0


def test_normal_update(clean_snapshot):
    """Test 2: Normal update applies in-sequence diff depth correctly."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # In-sequence diff: U=1001, u=1005
    diff_bids = [(50000.5, 2.0)]  # New tighter bid
    diff_asks = [(50001.5, 3.0)]  # Updated ask
    success = lob.apply_diff(
        first_update_id=1001,
        final_update_id=1005,
        bids=diff_bids,
        asks=diff_asks,
        timestamp_ms=ts + 100,
    )
    assert success is True
    assert lob.status == OrderBookStatus.SYNCED
    assert lob.last_update_id == 1005
    assert lob.get_best_bid()[0] == 50000.5
    assert lob.get_best_ask()[0] == 50001.0
    assert lob.get_mid_price() == 50000.75
    assert lob.get_spread() == 0.5


def test_multiple_updates(clean_snapshot):
    """Test 3: Multiple consecutive updates maintain book ordering and depth levels."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    cur_u = 1000
    for i in range(1, 6):
        next_u = cur_u + 5
        lob.apply_diff(
            first_update_id=cur_u + 1,
            final_update_id=next_u,
            bids=[(50000.0 - i, 1.0)],
            asks=[(50001.0 + i, 1.0)],
            timestamp_ms=ts + i * 100,
        )
        cur_u = next_u

    assert lob.status == OrderBookStatus.SYNCED
    assert lob.last_update_id == 1025
    top = lob.get_top_levels(5)
    assert len(top["bid_prices"]) == 5
    assert np.all(np.diff(top["bid_prices"]) < 0), "Bid prices must be strictly descending"
    assert np.all(np.diff(top["ask_prices"]) > 0), "Ask prices must be strictly ascending"


def test_update_deletion(clean_snapshot):
    """Test 4: Quantity 0.0 explicitly removes price level from the order book."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    assert lob.get_best_bid()[0] == 50000.0
    # Delete top bid level 50000.0 by sending qty = 0.0
    lob.apply_diff(
        first_update_id=1001,
        final_update_id=1002,
        bids=[(50000.0, 0.0)],
        asks=[],
        timestamp_ms=ts + 100,
    )
    assert lob.status == OrderBookStatus.SYNCED
    # Best bid should now fall back to the next level (49999.0)
    assert lob.get_best_bid()[0] == 49999.0


def test_sequence_gap_detection(clean_snapshot):
    """Test 5: Sequence gap (U > last_u + 1) marks book as CORRUPTED_SEQUENCE_GAP with zero silent fix."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # Injected gap: last_u=1000, next U=1010 (missing 1001..1009)
    success = lob.apply_diff(
        first_update_id=1010,
        final_update_id=1015,
        bids=[(50000.0, 2.0)],
        asks=[(50001.0, 2.0)],
        timestamp_ms=ts + 100,
    )
    assert success is False
    assert lob.status == OrderBookStatus.CORRUPTED_SEQUENCE_GAP
    assert lob.is_synced is False

    # Subsequent updates must be rejected while corrupted
    next_success = lob.apply_diff(
        first_update_id=1016,
        final_update_id=1020,
        bids=[(50000.0, 2.0)],
        asks=[(50001.0, 2.0)],
    )
    assert next_success is False


def test_reconnect_and_resync(clean_snapshot):
    """Test 6: Following a sequence gap or reconnect, a fresh snapshot is required to resync."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # Trigger sequence corruption
    lob.apply_diff(first_update_id=1050, final_update_id=1055, bids=[], asks=[])
    assert lob.status == OrderBookStatus.CORRUPTED_SEQUENCE_GAP

    # Reset upon reconnect
    lob.reset()
    assert lob.status == OrderBookStatus.UNINITIALIZED

    # Re-apply fresh authoritative snapshot
    new_snapshot_u = 2000
    resync_bids = [(50100.0, 1.0), (50099.0, 1.0)]
    resync_asks = [(50101.0, 1.0), (50102.0, 1.0)]
    success = lob.apply_snapshot(new_snapshot_u, resync_bids, resync_asks, ts + 5000)
    assert success is True
    assert lob.status == OrderBookStatus.SYNCED
    assert lob.last_update_id == 2000
    assert lob.get_best_bid()[0] == 50100.0


def test_duplicate_message_handling(clean_snapshot):
    """Test 7: Duplicate/stale updates with final_update_id <= last_update_id are safely ignored without corrupting book."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # Apply diff to reach 1010
    lob.apply_diff(first_update_id=1001, final_update_id=1010, bids=[(49999.5, 1.0)], asks=[])
    assert lob.last_update_id == 1010

    # Old/duplicate message with final_update_id=1005 (<= 1010)
    res = lob.apply_diff(first_update_id=1001, final_update_id=1005, bids=[(49000.0, 100.0)], asks=[])
    assert res is True  # Dropped safely
    assert lob.status == OrderBookStatus.SYNCED
    assert lob.last_update_id == 1010
    assert 49000.0 not in lob._bids  # Stale data not applied


def test_invalid_price_and_quantity_rejection(clean_snapshot):
    """Test 8: Negative/zero prices and negative quantities trigger corruption status."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # Negative price in bid
    res = lob.apply_diff(first_update_id=1001, final_update_id=1005, bids=[(-50.0, 1.0)], asks=[])
    assert res is False
    assert lob.status == OrderBookStatus.CORRUPTED_INVALID_DATA

    # Reset and test negative quantity
    lob.reset()
    lob.apply_snapshot(last_u, bids, asks, ts)
    res_qty = lob.apply_diff(first_update_id=1001, final_update_id=1005, bids=[], asks=[(50005.0, -2.0)])
    assert res_qty is False
    assert lob.status == OrderBookStatus.CORRUPTED_INVALID_DATA


def test_crossed_book_detection(clean_snapshot):
    """Test 9: Injected crossed book (best_bid >= best_ask) triggers CORRUPTED_CROSSED."""
    last_u, bids, asks, ts = clean_snapshot
    lob = LocalOrderBook(symbol="BTCUSDT")
    lob.apply_snapshot(last_u, bids, asks, ts)

    # Injected bid crosses best ask (50001.0)
    crossed_bid = [(50005.0, 1.0)]
    res = lob.apply_diff(first_update_id=1001, final_update_id=1005, bids=crossed_bid, asks=[])
    assert res is False
    assert lob.status == OrderBookStatus.CORRUPTED_CROSSED
    assert lob.is_synced is False


def test_validator_detects_corrupted_intervals_and_generates_report():
    """Test 10: DataValidator audits depth stream, identifies sequence gaps, invalid values, and marks corrupted intervals."""
    validator = DataValidator()

    # Create stream with clean events, then a gap, then negative price
    events = [
        {"E": 1700000000100, "U": 1001, "u": 1005, "b": [[50000.0, 1.0]], "a": [[50001.0, 1.0]]},
        {"E": 1700000000200, "U": 1006, "u": 1010, "b": [[50000.0, 1.5]], "a": [[50001.0, 1.2]]},
        # Gap here: U=1020 instead of 1011
        {"E": 1700000000300, "U": 1020, "u": 1025, "b": [[50000.0, 1.0]], "a": [[50001.0, 1.0]]},
        # Duplicate u
        {"E": 1700000000400, "U": 1026, "u": 1025, "b": [[50000.0, 1.0]], "a": [[50001.0, 1.0]]},
        # Negative price
        {"E": 1700000000500, "U": 1030, "u": 1035, "b": [[-100.0, 1.0]], "a": [[50001.0, 1.0]]},
        # Clean event
        {"E": 1700000000600, "U": 1036, "u": 1040, "b": [[50000.0, 1.0]], "a": [[50001.0, 1.0]]},
    ]

    report = validator.validate_depth_diff_stream(events, initial_snapshot_update_id=1000)
    assert report.passed is False
    assert report.total_records == 6
    assert report.valid_records == 2
    assert report.invalid_records == 4
    assert len(report.corrupted_intervals) == 1
    assert report.corrupted_intervals[0].start_index == 2
    assert report.corrupted_intervals[0].end_index == 5

    # Test JSON serialization of report
    report_dict = report.to_dict()
    assert "anomalies" in report_dict
    assert "corrupted_intervals" in report_dict
    assert report_dict["summary_stats"]["corrupted_events"] == 4


def test_validator_trades_stream():
    """Test 11: DataValidator checks trade streams for price, volume, side, and timestamps."""
    validator = DataValidator()
    trades = [
        {"timestamp": 1700000000100, "price": 50000.0, "volume": 0.5, "side": 1},
        {"timestamp": 1700000000200, "price": 50001.0, "volume": 1.2, "side": -1},
        # Invalid negative volume
        {"timestamp": 1700000000300, "price": 50000.5, "volume": -0.1, "side": 1},
        # Non-monotonic timestamp
        {"timestamp": 1700000000050, "price": 50000.0, "volume": 0.2, "side": -1},
    ]

    report = validator.validate_trades_stream(trades)
    assert report.passed is False
    assert report.total_records == 4
    assert report.valid_records == 2
    assert report.invalid_records == 2
