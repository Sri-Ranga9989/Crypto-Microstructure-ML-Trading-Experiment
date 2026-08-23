"""Configuration models and loader with Pydantic validation."""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
import yaml
from pydantic import BaseModel, Field


class ResearchConfig(BaseModel):
    project_name: str = "crypto-ml-thesis"
    version: str = "1.0.0"
    random_seed: int = 42
    experiment_dir: str = "experiments"
    results_dir: str = "results"


class AssetConfig(BaseModel):
    symbol: str = "BTCUSDT"
    market: str = "spot"
    quote_currency: str = "USDT"
    base_currency: str = "BTC"
    price_precision: int = 2
    quantity_precision: int = 5
    tick_size: float = 0.01
    lot_size: float = 0.00001


class StreamEndpointsConfig(BaseModel):
    depth: str = "wss://stream.binance.com:9443/ws/btcusdt@depth@100ms"
    trades: str = "wss://stream.binance.com:9443/ws/btcusdt@trade"
    rest_snapshot: str = "https://api.binance.com/api/v3/depth?symbol=BTCUSDT&limit=1000"


class DataConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    features_dir: str = "data/features"
    metadata_dir: str = "data/metadata"
    book_depth_levels: int = 10
    sampling_frequency_ms: int = 100
    stream_endpoints: StreamEndpointsConfig = Field(default_factory=StreamEndpointsConfig)


class FeatureConfig(BaseModel):
    price_return_horizons_sec: List[int] = Field(default_factory=lambda: [1, 5, 10, 30])
    obi_depth_levels: List[int] = Field(default_factory=lambda: [1, 5, 10])
    rolling_volatility_window_sec: int = 60
    feature_names: List[str] = Field(
        default_factory=lambda: [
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
    )


class TargetConfig(BaseModel):
    horizons_sec: List[int] = Field(default_factory=lambda: [5, 10, 30])
    default_horizon_sec: int = 10
    threshold_theta: float = 0.0002
    classes: List[str] = Field(default_factory=lambda: ["DOWN", "FLAT", "UP"])


class SplittingConfig(BaseModel):
    method: Literal["chronological"] = "chronological"
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    purge_overlap_sec: int = 30


class LogisticBaselineConfig(BaseModel):
    name: str = "LogisticRegression"
    solver: str = "lbfgs"
    max_iter: int = 1000
    C: float = 1.0
    class_weight: Optional[str] = "balanced"
    random_state: int = 42


class CatBoostPrimaryConfig(BaseModel):
    name: str = "CatBoostClassifier"
    iterations: int = 500
    learning_rate: float = 0.03
    depth: int = 6
    loss_function: str = "MultiClass"
    eval_metric: str = "MultiClass"
    random_seed: int = 42
    early_stopping_rounds: int = 50
    verbose: int = 50


class ModelSectionConfig(BaseModel):
    baseline: LogisticBaselineConfig = Field(default_factory=LogisticBaselineConfig)
    primary: CatBoostPrimaryConfig = Field(default_factory=CatBoostPrimaryConfig)


class ExpectedValueConfig(BaseModel):
    min_net_ev_threshold: float = 0.0001
    win_gain_multiplier: float = 1.0
    loss_cost_multiplier: float = 1.0


class BacktestConfig(BaseModel):
    initial_capital_inr: float = 100.0
    taker_fee_bps: float = 10.0
    cost_sensitivity_grid_bps: List[float] = Field(default_factory=lambda: [0.0, 5.0, 10.0, 15.0, 20.0, 30.0])
    slippage_model: Literal["fixed", "book_walk"] = "book_walk"
    fixed_slippage_bps: float = 2.0
    max_position_notional_pct: float = 1.0
    allow_short: bool = False  # Spot trading only


class CircuitBreakerConfig(BaseModel):
    max_drawdown_pct: float = 5.0
    max_consecutive_losses: int = 5


class LivePaperConfig(BaseModel):
    enabled: bool = False
    update_interval_sec: float = 1.0
    log_every_n_steps: int = 10
    circuit_breakers: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class ThesisConfig(BaseModel):
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    asset: AssetConfig = Field(default_factory=AssetConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    targets: TargetConfig = Field(default_factory=TargetConfig)
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)
    models: ModelSectionConfig = Field(default_factory=ModelSectionConfig)
    expected_value: ExpectedValueConfig = Field(default_factory=ExpectedValueConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    live_paper: LivePaperConfig = Field(default_factory=LivePaperConfig)


def load_config(config_path: Union[str, Path] = "config/config.yaml") -> ThesisConfig:
    """Load, validate, and return the research configuration."""
    path = Path(config_path)
    if not path.exists():
        return ThesisConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f) or {}
    return ThesisConfig(**raw_dict)
