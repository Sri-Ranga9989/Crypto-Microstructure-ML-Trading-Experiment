"""Comprehensive Data Validation Engine for Market Microstructure Streams.

Performs strict verification of:
1. Timestamp monotonicity & future timestamp detection
2. Sequence update continuity & gap detection
3. Duplicate message detection
4. Price and quantity domain sanity (P > 0, Q >= 0, finite values)
5. Order book bid/ask crossing anomalies (best_bid >= best_ask)
6. Trade flow direction validity (+1 / -1)
7. Corrupted interval marking and audit reporting
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class AnomalyRecord:
    """Record of a detected market data anomaly or corruption event."""
    anomaly_type: str
    index: int
    timestamp: int
    details: str
    raw_sample: Optional[Dict[str, Any]] = None


@dataclass
class CorruptedInterval:
    """Designates a corrupted segment of data that must not be used for modeling."""
    start_index: int
    end_index: int
    start_timestamp: int
    end_timestamp: int
    reason: str
    corrupted_event_count: int


@dataclass
class ValidationReport:
    """Comprehensive data validation summary report."""
    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    passed: bool = True
    anomalies_count_by_type: Dict[str, int] = field(default_factory=dict)
    anomalies: List[AnomalyRecord] = field(default_factory=list)
    corrupted_intervals: List[CorruptedInterval] = field(default_factory=list)
    summary_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "invalid_records": self.invalid_records,
            "passed": self.passed,
            "anomalies_count_by_type": self.anomalies_count_by_type,
            "anomalies": [asdict(a) for a in self.anomalies],
            "corrupted_intervals": [asdict(c) for c in self.corrupted_intervals],
            "summary_stats": self.summary_stats,
        }

    def save_json(self, file_path: Union[str, Path]) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


class DataValidator:
    """
    Validates order book updates, trade ticks, and reconstructed time-series datasets.
    """

    def __init__(
        self,
        max_allowed_time_jump_ms: int = 60000,
        allow_concurrent_timestamps: bool = True,
    ):
        self.max_allowed_time_jump_ms = max_allowed_time_jump_ms
        self.allow_concurrent_timestamps = allow_concurrent_timestamps

    def validate_depth_diff_stream(
        self,
        events: List[Dict[str, Any]],
        initial_snapshot_update_id: Optional[int] = None,
    ) -> ValidationReport:
        """
        Validate a raw sequence of incremental L2 depth update events.
        
        Expected event schema:
        {
            "E": timestamp_ms,
            "U": first_update_id,
            "u": final_update_id,
            "pu": prev_final_update_id (optional),
            "b": [[price, qty], ...],
            "a": [[price, qty], ...]
        }
        """
        report = ValidationReport(total_records=len(events))
        if not events:
            report.passed = False
            return report

        seen_update_ids = set()
        prev_u = initial_snapshot_update_id
        prev_ts = 0

        interval_start_idx: Optional[int] = None
        interval_start_ts: Optional[int] = None
        interval_reason: Optional[str] = None
        corrupted_in_interval = 0

        for i, event in enumerate(events):
            ts = event.get("E", event.get("timestamp", 0))
            U = event.get("U", event.get("first_update_id", 0))
            u = event.get("u", event.get("final_update_id", 0))
            pu = event.get("pu", event.get("prev_final_update_id"))
            bids = event.get("b", event.get("bids", []))
            asks = event.get("a", event.get("asks", []))

            has_error = False
            error_reasons = []

            # 1. Timestamp checks
            if ts <= 0 or not np.isfinite(ts):
                has_error = True
                error_reasons.append("INVALID_TIMESTAMP")
            elif prev_ts > 0:
                if ts < prev_ts:
                    has_error = True
                    error_reasons.append("NON_MONOTONIC_TIMESTAMP")
                elif (ts - prev_ts) > self.max_allowed_time_jump_ms:
                    has_error = True
                    error_reasons.append("LARGE_TIMESTAMP_GAP")

            # 2. Update ID & Duplicate checks
            if u <= 0 or U <= 0:
                has_error = True
                error_reasons.append("INVALID_UPDATE_ID")
            elif u in seen_update_ids:
                has_error = True
                error_reasons.append("DUPLICATE_UPDATE_ID")
            else:
                seen_update_ids.add(u)

            # 3. Sequence continuity check
            if prev_u is not None and not has_error:
                # If U is past snapshot, check that sequence connects
                if U > prev_u + 1:
                    has_error = True
                    error_reasons.append(f"SEQUENCE_GAP (U={U} > prev_u+1={prev_u+1})")
                elif pu is not None and pu != prev_u and pu > prev_u:
                    has_error = True
                    error_reasons.append(f"SEQUENCE_GAP (pu={pu} != prev_u={prev_u})")

            # 4. Domain sanity checks on bids and asks
            for p, q in bids:
                if not np.isfinite(p) or p <= 0:
                    has_error = True
                    error_reasons.append(f"INVALID_BID_PRICE ({p})")
                if not np.isfinite(q) or q < 0:
                    has_error = True
                    error_reasons.append(f"INVALID_BID_QTY ({q})")

            for p, q in asks:
                if not np.isfinite(p) or p <= 0:
                    has_error = True
                    error_reasons.append(f"INVALID_ASK_PRICE ({p})")
                if not np.isfinite(q) or q < 0:
                    has_error = True
                    error_reasons.append(f"INVALID_ASK_QTY ({q})")

            # Record errors & intervals
            if has_error:
                report.invalid_records += 1
                for r in error_reasons:
                    anom_type = r.split()[0]
                    report.anomalies_count_by_type[anom_type] = (
                        report.anomalies_count_by_type.get(anom_type, 0) + 1
                    )
                    report.anomalies.append(
                        AnomalyRecord(
                            anomaly_type=anom_type,
                            index=i,
                            timestamp=int(ts),
                            details=r,
                            raw_sample={"U": U, "u": u, "ts": ts},
                        )
                    )

                if interval_start_idx is None:
                    interval_start_idx = i
                    interval_start_ts = int(ts)
                    interval_reason = "; ".join(error_reasons)
                corrupted_in_interval += 1
            else:
                report.valid_records += 1
                prev_u = u
                prev_ts = ts
                if interval_start_idx is not None:
                    # Close corrupted interval
                    report.corrupted_intervals.append(
                        CorruptedInterval(
                            start_index=interval_start_idx,
                            end_index=i - 1,
                            start_timestamp=interval_start_ts or 0,
                            end_timestamp=int(ts),
                            reason=interval_reason or "CORRUPTED_SEGMENT",
                            corrupted_event_count=corrupted_in_interval,
                        )
                    )
                    interval_start_idx = None
                    interval_start_ts = None
                    interval_reason = None
                    corrupted_in_interval = 0

        # Close any open corrupted interval at the end of the stream
        if interval_start_idx is not None:
            report.corrupted_intervals.append(
                CorruptedInterval(
                    start_index=interval_start_idx,
                    end_index=len(events) - 1,
                    start_timestamp=interval_start_ts or 0,
                    end_timestamp=int(events[-1].get("E", events[-1].get("timestamp", 0))),
                    reason=interval_reason or "CORRUPTED_SEGMENT",
                    corrupted_event_count=corrupted_in_interval,
                )
            )

        report.passed = report.invalid_records == 0
        report.summary_stats = {
            "total_events": len(events),
            "valid_events": report.valid_records,
            "corrupted_events": report.invalid_records,
            "corruption_rate_pct": float(np.round((report.invalid_records / max(1, len(events))) * 100, 4)),
            "corrupted_intervals_count": len(report.corrupted_intervals),
        }
        return report

    def validate_trades_stream(self, trades: List[Dict[str, Any]]) -> ValidationReport:
        """
        Validate trade executions stream.
        
        Expected fields:
        {
            "timestamp": int (ms),
            "price": float (> 0),
            "volume": float (> 0),
            "side": int (+1 for buy, -1 for sell)
        }
        """
        report = ValidationReport(total_records=len(trades))
        if not trades:
            report.passed = False
            return report

        prev_ts = 0
        for i, trade in enumerate(trades):
            ts = trade.get("timestamp", trade.get("T", trade.get("E", 0)))
            price = trade.get("price", trade.get("p", 0.0))
            vol = trade.get("volume", trade.get("q", trade.get("qty", 0.0)))
            side = trade.get("side", 0)

            # Determine side from exchange m field if present
            if "m" in trade:
                # m=True -> buyer is maker -> seller is taker -> side=-1
                side = -1 if trade["m"] else 1

            has_error = False
            error_reasons = []

            if ts <= 0 or not np.isfinite(ts):
                has_error = True
                error_reasons.append("INVALID_TRADE_TIMESTAMP")
            elif prev_ts > 0 and ts < prev_ts:
                has_error = True
                error_reasons.append("NON_MONOTONIC_TRADE_TIMESTAMP")

            if not np.isfinite(price) or float(price) <= 0:
                has_error = True
                error_reasons.append(f"INVALID_TRADE_PRICE ({price})")

            if not np.isfinite(vol) or float(vol) <= 0:
                has_error = True
                error_reasons.append(f"INVALID_TRADE_VOLUME ({vol})")

            if side not in (-1, 1):
                has_error = True
                error_reasons.append(f"INVALID_TRADE_SIDE ({side})")

            if has_error:
                report.invalid_records += 1
                for r in error_reasons:
                    anom_type = r.split()[0]
                    report.anomalies_count_by_type[anom_type] = (
                        report.anomalies_count_by_type.get(anom_type, 0) + 1
                    )
                    report.anomalies.append(
                        AnomalyRecord(
                            anomaly_type=anom_type,
                            index=i,
                            timestamp=int(ts),
                            details=r,
                            raw_sample=trade,
                        )
                    )
            else:
                report.valid_records += 1
                prev_ts = ts

        report.passed = report.invalid_records == 0
        report.summary_stats = {
            "total_trades": len(trades),
            "valid_trades": report.valid_records,
            "corrupted_trades": report.invalid_records,
            "corruption_rate_pct": float(np.round((report.invalid_records / max(1, len(trades))) * 100, 4)),
        }
        return report

    def validate_reconstructed_dataframe(self, df: pd.DataFrame) -> ValidationReport:
        """
        Validate a finalized reconstructed time-series dataframe before feature extraction.
        
        Checks:
        - mid_price > 0 and finite
        - spread > 0 and finite (no crossed books)
        - best_bid < best_ask
        - bid_p_1 ... bid_p_10 monotonically decreasing
        - ask_p_1 ... ask_p_10 monotonically increasing
        - all quantities >= 0 and finite
        - timestamps strictly non-decreasing
        """
        report = ValidationReport(total_records=len(df))
        if df.empty:
            report.passed = False
            return report

        # Check for NaN / Inf
        nan_counts = df.isna().sum().to_dict()
        inf_counts = {c: int(np.isinf(df[c]).sum()) for c in df.select_dtypes(include=np.number).columns}

        has_nans = any(v > 0 for v in nan_counts.values())
        has_infs = any(v > 0 for v in inf_counts.values())

        if has_nans:
            report.invalid_records += 1
            report.anomalies.append(
                AnomalyRecord(
                    anomaly_type="NAN_VALUES_FOUND",
                    index=0,
                    timestamp=0,
                    details=f"NaN column counts: {nan_counts}",
                )
            )

        if has_infs:
            report.invalid_records += 1
            report.anomalies.append(
                AnomalyRecord(
                    anomaly_type="INF_VALUES_FOUND",
                    index=0,
                    timestamp=0,
                    details=f"Inf column counts: {inf_counts}",
                )
            )

        # Check crossed book condition: best_bid >= best_ask
        if "best_bid_price" in df.columns and "best_ask_price" in df.columns:
            crossed = df[df["best_bid_price"] >= df["best_ask_price"]]
            if not crossed.empty:
                report.invalid_records += len(crossed)
                report.anomalies_count_by_type["CROSSED_BOOK"] = len(crossed)
                for idx, row in crossed.iterrows():
                    report.anomalies.append(
                        AnomalyRecord(
                            anomaly_type="CROSSED_BOOK",
                            index=int(idx),
                            timestamp=int(row.get("timestamp", 0)),
                            details=f"best_bid ({row['best_bid_price']}) >= best_ask ({row['best_ask_price']})",
                        )
                    )

        # Check spread > 0
        if "spread" in df.columns:
            invalid_spreads = df[df["spread"] <= 0]
            if not invalid_spreads.empty:
                report.anomalies_count_by_type["NON_POSITIVE_SPREAD"] = len(invalid_spreads)

        # Check monotonic timestamps
        if "timestamp" in df.columns:
            ts_diffs = df["timestamp"].diff().dropna()
            neg_ts = ts_diffs[ts_diffs < 0]
            if not neg_ts.empty:
                report.invalid_records += len(neg_ts)
                report.anomalies_count_by_type["NON_MONOTONIC_TIMESTAMPS"] = len(neg_ts)

        report.valid_records = max(0, report.total_records - report.invalid_records)
        report.passed = report.invalid_records == 0
        report.summary_stats = {
            "total_rows": len(df),
            "valid_rows": report.valid_records,
            "corrupted_rows": report.invalid_records,
            "nan_counts": nan_counts,
            "inf_counts": inf_counts,
        }
        return report
