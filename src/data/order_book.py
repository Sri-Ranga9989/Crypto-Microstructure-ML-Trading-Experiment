"""High-performance Local Limit Order Book (LOB) Reconstruction Engine.

Maintains an in-memory L2 Limit Order Book synchronized with exchange snapshots
and incremental diff streams according to exact exchange matching rules.
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class OrderBookStatus(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    SYNCED = "SYNCED"
    CORRUPTED_SEQUENCE_GAP = "CORRUPTED_SEQUENCE_GAP"
    CORRUPTED_CROSSED = "CORRUPTED_CROSSED"
    CORRUPTED_INVALID_DATA = "CORRUPTED_INVALID_DATA"


class LocalOrderBook:
    """
    Maintains a deterministic local L2 Limit Order Book.
    
    Supports:
    - Snapshot initialization
    - Incremental diff updates (absolute quantity overwrite & zero-quantity removal)
    - Sequence ID gap detection
    - Crossed book validation (best_bid >= best_ask detection)
    - Top-N depth extraction for bids and asks
    """

    def __init__(self, symbol: str = "BTCUSDT", max_depth: int = 100):
        self.symbol = symbol
        self.max_depth = max_depth
        self.status = OrderBookStatus.UNINITIALIZED
        self.last_update_id: int = 0
        self.last_timestamp_ms: int = 0
        
        # Internal price -> quantity mapping
        # Bids: sorted descending, Asks: sorted ascending
        self._bids: Dict[float, float] = {}
        self._asks: Dict[float, float] = {}
        self._corrupted_events_count: int = 0
        self._updates_applied_count: int = 0

    @property
    def is_synced(self) -> bool:
        return self.status == OrderBookStatus.SYNCED

    def reset(self) -> None:
        """Reset the order book to uninitialized state upon corruption or reconnect."""
        self._bids.clear()
        self._asks.clear()
        self.last_update_id = 0
        self.last_timestamp_ms = 0
        self.status = OrderBookStatus.UNINITIALIZED

    def apply_snapshot(
        self,
        last_update_id: int,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        timestamp_ms: int = 0,
    ) -> bool:
        """
        Initialize order book from an authoritative exchange snapshot.
        
        Args:
            last_update_id: Final sequence update ID of the snapshot.
            bids: List of (price, quantity) tuples.
            asks: List of (price, quantity) tuples.
            timestamp_ms: Snapshot timestamp in milliseconds.
            
        Returns:
            True if snapshot initialized validly, False if corrupted.
        """
        if last_update_id <= 0:
            self.status = OrderBookStatus.CORRUPTED_INVALID_DATA
            return False

        self._bids.clear()
        self._asks.clear()

        for price, qty in bids:
            if price <= 0 or qty < 0:
                self.status = OrderBookStatus.CORRUPTED_INVALID_DATA
                return False
            if qty > 0:
                self._bids[float(price)] = float(qty)

        for price, qty in asks:
            if price <= 0 or qty < 0:
                self.status = OrderBookStatus.CORRUPTED_INVALID_DATA
                return False
            if qty > 0:
                self._asks[float(price)] = float(qty)

        self.last_update_id = int(last_update_id)
        self.last_timestamp_ms = int(timestamp_ms)

        # Validate that the snapshot itself is not crossed
        best_b = self.get_best_bid()
        best_a = self.get_best_ask()
        if best_b is not None and best_a is not None and best_b[0] >= best_a[0]:
            self.status = OrderBookStatus.CORRUPTED_CROSSED
            return False

        self.status = OrderBookStatus.SYNCED
        self._updates_applied_count = 1
        return True

    def apply_diff(
        self,
        first_update_id: int,
        final_update_id: int,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        prev_final_update_id: Optional[int] = None,
        timestamp_ms: int = 0,
    ) -> bool:
        """
        Apply an incremental depth update event.
        
        Rules:
        1. If uninitialized, drop updates until snapshot is applied.
        2. If final_update_id <= last_update_id, drop as older/duplicate.
        3. For the first event post-snapshot: first_update_id <= last_update_id + 1 and final_update_id >= last_update_id + 1.
        4. For subsequent events: first_update_id == last_update_id + 1 (or prev_final_update_id == last_update_id).
        5. If a sequence gap is detected, mark CORRUPTED_SEQUENCE_GAP and refuse silent repair.
        6. Apply quantity overwrites: qty == 0 means remove price level, qty > 0 means update/insert.
        7. If best_bid >= best_ask after update, mark CORRUPTED_CROSSED.
        """
        if self.status != OrderBookStatus.SYNCED:
            return False

        # Drop old updates that arrived prior to or at snapshot
        if final_update_id <= self.last_update_id:
            return True  # Safely ignore already-processed sequence

        # Sequence gap check:
        # The update MUST connect directly to the last update ID
        if first_update_id > self.last_update_id + 1:
            self.status = OrderBookStatus.CORRUPTED_SEQUENCE_GAP
            self._corrupted_events_count += 1
            return False

        if prev_final_update_id is not None and prev_final_update_id != self.last_update_id:
            # When prev_final_update_id is provided by the exchange, verify exact continuity
            if prev_final_update_id > self.last_update_id:
                self.status = OrderBookStatus.CORRUPTED_SEQUENCE_GAP
                self._corrupted_events_count += 1
                return False

        # Apply Bids
        for price, qty in bids:
            price = float(price)
            qty = float(qty)
            if price <= 0 or qty < 0:
                self.status = OrderBookStatus.CORRUPTED_INVALID_DATA
                self._corrupted_events_count += 1
                return False
            if qty == 0.0:
                self._bids.pop(price, None)
            else:
                self._bids[price] = qty

        # Apply Asks
        for price, qty in asks:
            price = float(price)
            qty = float(qty)
            if price <= 0 or qty < 0:
                self.status = OrderBookStatus.CORRUPTED_INVALID_DATA
                self._corrupted_events_count += 1
                return False
            if qty == 0.0:
                self._asks.pop(price, None)
            else:
                self._asks[price] = qty

        self.last_update_id = int(final_update_id)
        if timestamp_ms > 0:
            self.last_timestamp_ms = int(timestamp_ms)

        # Check crossed book
        best_b = self.get_best_bid()
        best_a = self.get_best_ask()
        if best_b is not None and best_a is not None and best_b[0] >= best_a[0]:
            self.status = OrderBookStatus.CORRUPTED_CROSSED
            self._corrupted_events_count += 1
            return False

        self._updates_applied_count += 1
        return True

    def get_best_bid(self) -> Optional[Tuple[float, float]]:
        """Return (best_bid_price, best_bid_qty) or None."""
        if not self._bids:
            return None
        max_p = max(self._bids.keys())
        return max_p, self._bids[max_p]

    def get_best_ask(self) -> Optional[Tuple[float, float]]:
        """Return (best_ask_price, best_ask_qty) or None."""
        if not self._asks:
            return None
        min_p = min(self._asks.keys())
        return min_p, self._asks[min_p]

    def get_mid_price(self) -> Optional[float]:
        """Compute mid price: (best_bid + best_ask) / 2."""
        best_b = self.get_best_bid()
        best_a = self.get_best_ask()
        if best_b is None or best_a is None:
            return None
        return (best_b[0] + best_a[0]) / 2.0

    def get_spread(self) -> Optional[float]:
        """Compute bid-ask spread: best_ask - best_bid."""
        best_b = self.get_best_bid()
        best_a = self.get_best_ask()
        if best_b is None or best_a is None:
            return None
        return best_a[0] - best_b[0]

    def get_top_levels(self, n: int = 10) -> Dict[str, np.ndarray]:
        """
        Extract the top N depth levels for bids and asks.
        
        Returns:
            dict containing:
            - bid_prices: array of shape (n,) sorted descending
            - bid_quantities: array of shape (n,)
            - ask_prices: array of shape (n,) sorted ascending
            - ask_quantities: array of shape (n,)
        """
        sorted_bid_prices = sorted(self._bids.keys(), reverse=True)[:n]
        sorted_ask_prices = sorted(self._asks.keys())[:n]

        bid_p = np.zeros(n, dtype=np.float64)
        bid_q = np.zeros(n, dtype=np.float64)
        ask_p = np.zeros(n, dtype=np.float64)
        ask_q = np.zeros(n, dtype=np.float64)

        for i, p in enumerate(sorted_bid_prices):
            bid_p[i] = p
            bid_q[i] = self._bids[p]

        for i, p in enumerate(sorted_ask_prices):
            ask_p[i] = p
            ask_q[i] = self._asks[p]

        return {
            "bid_prices": bid_p,
            "bid_quantities": bid_q,
            "ask_prices": ask_p,
            "ask_quantities": ask_q,
        }

    def to_dict_snapshot(self, n_levels: int = 10) -> Dict[str, float]:
        """Export flat dict of top N levels, mid-price, spread, and timestamp."""
        best_b = self.get_best_bid()
        best_a = self.get_best_ask()
        mid = self.get_mid_price() or 0.0
        spread = self.get_spread() or 0.0

        res: Dict[str, float] = {
            "timestamp": float(self.last_timestamp_ms),
            "last_update_id": float(self.last_update_id),
            "mid_price": float(mid),
            "spread": float(spread),
            "best_bid_price": best_b[0] if best_b else 0.0,
            "best_bid_qty": best_b[1] if best_b else 0.0,
            "best_ask_price": best_a[0] if best_a else 0.0,
            "best_ask_qty": best_a[1] if best_a else 0.0,
        }

        top = self.get_top_levels(n_levels)
        for i in range(n_levels):
            lvl = i + 1
            res[f"bid_p_{lvl}"] = float(top["bid_prices"][i])
            res[f"bid_q_{lvl}"] = float(top["bid_quantities"][i])
            res[f"ask_p_{lvl}"] = float(top["ask_prices"][i])
            res[f"ask_q_{lvl}"] = float(top["ask_quantities"][i])

        return res
