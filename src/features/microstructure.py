"""Microstructure Feature Engineering Engine.

Implements exact mathematical formulations for:
- Price features: mid_price, spread, spread_pct, return_1s, return_5s, return_10s, return_30s
- Order book features: OBI_1, OBI_5, OBI_10
- Trade flow features: trade_buy_volume, trade_sell_volume, trade_imbalance, trade_count, volume
- Volatility: rolling_volatility (strictly backward-looking)

Temporal Convention:
- Aggregation interval: (t - Delta_t, t]
- Timestamp convention: t represents the CLOSE of the 1-second aggregation interval
- Feature availability time: t (all tick events up to and including t are finalized)
- Decision time: t (model computes probabilities from features available at t)
- Execution time: t (simulated taker order executes against LOB snapshot at t)
"""

from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd


class MicrostructureFeatureEngine:
    """
    Computes microstructure and order-flow alpha features with strict causal temporal ordering.
    """

    @staticmethod
    def compute_mid_price(best_bid: Union[float, np.ndarray, pd.Series], best_ask: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
        """Formula: mid = (best_bid + best_ask) / 2.0"""
        return (best_bid + best_ask) / 2.0

    @staticmethod
    def compute_spread(best_bid: Union[float, np.ndarray, pd.Series], best_ask: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
        """Formula: spread = best_ask - best_bid"""
        return best_ask - best_bid

    @staticmethod
    def compute_spread_pct(spread: Union[float, np.ndarray, pd.Series], mid_price: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
        """Formula: spread_pct = spread / mid_price"""
        if isinstance(mid_price, (pd.Series, np.ndarray)):
            safe_mid = np.where(mid_price > 0, mid_price, np.nan)
            return spread / safe_mid
        return spread / mid_price if mid_price > 0 else 0.0

    @staticmethod
    def compute_obi(bid_volumes: np.ndarray, ask_volumes: np.ndarray) -> np.ndarray:
        """
        Formula: OBI = (bid_vol - ask_vol) / (bid_vol + ask_vol)
        
        Args:
            bid_volumes: Array of shape (N,) or (N, k) containing bid volume(s).
            ask_volumes: Array of shape (N,) or (N, k) containing ask volume(s).
            
        Returns:
            Array of shape (N,) bounded strictly in [-1.0, +1.0]. Zero when denominator is zero.
        """
        if bid_volumes.ndim > 1:
            total_bid = np.sum(bid_volumes, axis=1)
            total_ask = np.sum(ask_volumes, axis=1)
        else:
            total_bid = np.asarray(bid_volumes, dtype=np.float64)
            total_ask = np.asarray(ask_volumes, dtype=np.float64)

        denom = total_bid + total_ask
        numer = total_bid - total_ask

        # Safe division: where denom == 0, output 0.0
        obi = np.zeros_like(numer, dtype=np.float64)
        valid_mask = denom > 0
        obi[valid_mask] = numer[valid_mask] / denom[valid_mask]

        # Enforce mathematical bounds [-1.0, +1.0]
        return np.clip(obi, -1.0, 1.0)

    @staticmethod
    def compute_trade_imbalance(buy_volume: np.ndarray, sell_volume: np.ndarray) -> np.ndarray:
        """
        Formula: TI = (buy_volume - sell_volume) / (buy_volume + sell_volume)
        
        Returns:
            Array of shape (N,) bounded in [-1.0, +1.0]. Zero when denominator is zero.
        """
        bv = np.asarray(buy_volume, dtype=np.float64)
        sv = np.asarray(sell_volume, dtype=np.float64)
        denom = bv + sv
        numer = bv - sv

        ti = np.zeros_like(numer, dtype=np.float64)
        valid_mask = denom > 0
        ti[valid_mask] = numer[valid_mask] / denom[valid_mask]
        return np.clip(ti, -1.0, 1.0)

    def extract_features(
        self,
        lob_df: pd.DataFrame,
        trades_df: Optional[pd.DataFrame] = None,
        resample_freq: str = "1s",
        volatility_window_bars: int = 60,
    ) -> pd.DataFrame:
        """
        Extract all 16 required microstructure features from aligned LOB and trade records.
        
        Temporal Specification:
        - Downsamples continuous stream using right-closed, right-labeled intervals: (t - Delta_t, t]
        - A tick at t + 900ms belongs to (t, t + 1s] and CANNOT affect features stamped at t.
        - Robust against missing 'datetime' columns (converts integer timestamp in ms).
        
        Expected LOB columns:
        - timestamp (ms or datetime)
        - best_bid_price, best_bid_qty (or bid_p_1, bid_q_1)
        - best_ask_price, best_ask_qty (or ask_p_1, ask_q_1)
        - bid_q_1 ... bid_q_10, ask_q_1 ... ask_q_10 (or bid_vol_1 ... bid_vol_10)
        
        Returns:
            pd.DataFrame indexed chronologically with exactly the 16 features.
        """
        df = lob_df.copy()
        if "datetime" not in df.columns or not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        else:
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            
        df = df.sort_values("datetime").reset_index(drop=True)

        # Standardize column naming
        if "best_bid_price" not in df.columns:
            df["best_bid_price"] = df["bid_p_1"] if "bid_p_1" in df.columns else df["bid_price_1"]
            df["best_ask_price"] = df["ask_p_1"] if "ask_p_1" in df.columns else df["ask_price_1"]
            df["best_bid_qty"] = df["bid_q_1"] if "bid_q_1" in df.columns else df["bid_vol_1"]
            df["best_ask_qty"] = df["ask_q_1"] if "ask_q_1" in df.columns else df["ask_vol_1"]

        # Resample using causal right-closed, right-labeled bins: (t-1s, t] labeled at t
        df = df.set_index("datetime")
        resampled = df.resample(resample_freq, closed="right", label="right").last().ffill().dropna()

        features = pd.DataFrame(index=resampled.index)
        features["timestamp"] = [int(ts.timestamp() * 1000) for ts in resampled.index]

        # 1. Price Features
        best_bid = resampled["best_bid_price"].values
        best_ask = resampled["best_ask_price"].values
        mid = self.compute_mid_price(best_bid, best_ask)
        spread = self.compute_spread(best_bid, best_ask)
        spread_pct = self.compute_spread_pct(spread, mid)

        features["mid_price"] = mid
        features["spread"] = spread
        features["spread_pct"] = spread_pct

        # 2. Order Book Imbalance (OBI_1, OBI_5, OBI_10)
        def get_vols(prefix: str, levels: int) -> np.ndarray:
            cols = []
            for i in range(1, levels + 1):
                for candidate in [f"{prefix}_q_{i}", f"{prefix}_vol_{i}"]:
                    if candidate in resampled.columns:
                        cols.append(candidate)
                        break
            if len(cols) == levels:
                return resampled[cols].values
            # Fallback if top level only
            return resampled[f"best_{prefix}_qty"].values

        b_v1 = get_vols("bid", 1)
        a_v1 = get_vols("ask", 1)
        features["OBI_1"] = self.compute_obi(b_v1, a_v1)

        b_v5 = get_vols("bid", 5)
        a_v5 = get_vols("ask", 5)
        features["OBI_5"] = self.compute_obi(b_v5, a_v5)

        b_v10 = get_vols("bid", 10)
        a_v10 = get_vols("ask", 10)
        features["OBI_10"] = self.compute_obi(b_v10, a_v10)

        # 3. Trade Flow Features
        if trades_df is not None and not trades_df.empty:
            tdf = trades_df.copy()
            if "datetime" not in tdf.columns or not pd.api.types.is_datetime64_any_dtype(tdf["datetime"]):
                tdf["datetime"] = pd.to_datetime(tdf["timestamp"], unit="ms", utc=True)
            else:
                tdf["datetime"] = pd.to_datetime(tdf["datetime"], utc=True)
                
            tdf = tdf.sort_values("datetime").set_index("datetime")

            # Buy vs Sell volumes (aggressor side: +1 buy, -1 sell)
            buy_mask = tdf["side"] == 1
            sell_mask = tdf["side"] == -1

            tdf["buy_vol"] = np.where(buy_mask, tdf["volume"], 0.0)
            tdf["sell_vol"] = np.where(sell_mask, tdf["volume"], 0.0)
            tdf["trade_cnt"] = 1

            # Aggregate trades into causal right-closed intervals: (t-1s, t] labeled at t
            trade_agg = tdf.resample(resample_freq, closed="right", label="right").agg({
                "buy_vol": "sum",
                "sell_vol": "sum",
                "trade_cnt": "sum",
            }).reindex(features.index).fillna(0.0)

            features["trade_buy_volume"] = trade_agg["buy_vol"].values
            features["trade_sell_volume"] = trade_agg["sell_vol"].values
            features["volume"] = (trade_agg["buy_vol"] + trade_agg["sell_vol"]).values
            features["trade_count"] = trade_agg["trade_cnt"].values
            features["trade_imbalance"] = self.compute_trade_imbalance(
                trade_agg["buy_vol"].values, trade_agg["sell_vol"].values
            )
        else:
            # Fallback zero-filled if no trade feed
            features["trade_buy_volume"] = 0.0
            features["trade_sell_volume"] = 0.0
            features["volume"] = 0.0
            features["trade_count"] = 0.0
            features["trade_imbalance"] = 0.0

        # 4. Lagged Historical Returns (Strict backward looking: (mid[t] - mid[t-k]) / mid[t-k])
        # In 1s bars: 1s=1 bar, 5s=5 bars, 10s=10 bars, 30s=30 bars
        for k in [1, 5, 10, 30]:
            lagged_mid = features["mid_price"].shift(k)
            ret = (features["mid_price"] - lagged_mid) / lagged_mid
            features[f"return_{k}s"] = ret.fillna(0.0)

        # 5. Rolling Historical Volatility
        # Standard deviation of 1-second log returns over rolling window (e.g. 60 bars)
        log_ret = np.log(features["mid_price"] / features["mid_price"].shift(1)).fillna(0.0)
        # min_periods=2 ensures rolling volatility requires at least 2 past observations
        features["rolling_volatility"] = (
            log_ret.rolling(window=volatility_window_bars, min_periods=2).std().fillna(0.0)
        )

        return features.reset_index()
