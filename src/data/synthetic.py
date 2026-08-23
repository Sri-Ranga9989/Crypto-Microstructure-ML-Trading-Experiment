"""High-fidelity synthetic order book and trade generator for microstructure research."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class SyntheticMarketConfig:
    n_events: int = 10000
    initial_price: float = 50000.0
    volatility: float = 0.0002
    tick_size: float = 0.01
    n_depth_levels: int = 10
    base_spread_ticks: int = 2
    avg_trade_size: float = 0.5
    seed: int = 42


def generate_synthetic_microstructure_data(
    config: SyntheticMarketConfig = SyntheticMarketConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synchronized L2 Order Book snapshots and Trade execution ticks.
    
    Returns:
        lob_df: DataFrame with timestamps, bid/ask prices and volumes up to n_depth_levels.
        trades_df: DataFrame with timestamps, trade price, volume, and side (+1 for buy, -1 for sell).
    """
    np.random.seed(config.seed)
    
    # 1. Simulate mid-price process using jump-diffusion
    dt = 1.0 / 1000.0  # 1ms base step
    innovations = np.random.normal(0, config.volatility * np.sqrt(dt), config.n_events)
    # Poisson jumps
    jump_mask = np.random.poisson(0.01, config.n_events) > 0
    jumps = jump_mask * np.random.normal(0, config.volatility * 5, config.n_events)
    
    log_returns = innovations + jumps
    mid_prices = config.initial_price * np.exp(np.cumsum(log_returns))
    # Round mid prices to tick size
    mid_prices = np.round(mid_prices / config.tick_size) * config.tick_size
    
    # Start time in ms
    base_time_ms = 1700000000000
    timestamps = base_time_ms + np.cumsum(np.random.exponential(scale=50, size=config.n_events)).astype(np.int64)
    
    # 2. Generate L2 Order Book snapshots
    lob_records: List[Dict] = []
    trades_records: List[Dict] = []
    
    prev_mid = mid_prices[0]
    
    for i in range(config.n_events):
        ts = int(timestamps[i])
        mid = mid_prices[i]
        
        # Dynamic spread: wider when volatility is higher
        spread_ticks = max(1, int(config.base_spread_ticks + np.random.poisson(1)))
        half_spread = (spread_ticks * config.tick_size) / 2.0
        
        best_bid = np.round((mid - half_spread) / config.tick_size) * config.tick_size
        best_ask = np.round((mid + half_spread) / config.tick_size) * config.tick_size
        
        if best_bid >= best_ask:
            best_ask = best_bid + config.tick_size
            
        record = {
            "timestamp": ts,
            "mid_price": (best_bid + best_ask) / 2.0,
            "spread": best_ask - best_bid,
            "best_bid_price": best_bid,
            "best_ask_price": best_ask,
        }
        
        # Build 10 depth levels with exponential volume decay
        for lvl in range(1, config.n_depth_levels + 1):
            bid_p = best_bid - (lvl - 1) * config.tick_size
            ask_p = best_ask + (lvl - 1) * config.tick_size
            
            bid_v = float(np.round(np.random.lognormal(mean=0.5, sigma=0.6) * (1.0 + 0.1 * lvl), 4))
            ask_v = float(np.round(np.random.lognormal(mean=0.5, sigma=0.6) * (1.0 + 0.1 * lvl), 4))
            
            record[f"bid_p_{lvl}"] = bid_p
            record[f"bid_q_{lvl}"] = bid_v
            record[f"ask_p_{lvl}"] = ask_p
            record[f"ask_q_{lvl}"] = ask_v
            
        record["best_bid_qty"] = record["bid_q_1"]
        record["best_ask_qty"] = record["ask_q_1"]
        lob_records.append(record)
        
        # 3. Probabilistically generate trades
        if np.random.rand() < 0.35:
            side_prob = 0.5 + np.clip((mid - prev_mid) / (config.tick_size * 5), -0.35, 0.35)
            side = 1 if np.random.rand() < side_prob else -1
            trade_price = best_ask if side == 1 else best_bid
            trade_vol = float(np.round(np.random.exponential(scale=config.avg_trade_size) + 0.01, 4))
            
            trades_records.append({
                "timestamp": ts,
                "price": trade_price,
                "volume": trade_vol,
                "side": side,  # 1 = buy, -1 = sell
                "notional": float(np.round(trade_price * trade_vol, 2))
            })
            
        prev_mid = mid

    lob_df = pd.DataFrame(lob_records)
    trades_df = pd.DataFrame(trades_records)
    
    lob_df["datetime"] = pd.to_datetime(lob_df["timestamp"], unit="ms")
    trades_df["datetime"] = pd.to_datetime(trades_df["timestamp"], unit="ms")
    
    return lob_df, trades_df
