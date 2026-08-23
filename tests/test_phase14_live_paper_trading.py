"""Unit Tests for Phase 14 Live Paper-Trading System."""

import time
import pytest
import numpy as np
import pandas as pd
from src.features.microstructure import MicrostructureFeatureEngine
from src.live.health_monitor import HealthMonitor, HealthStatus
from src.live.paper_trader import LivePaperTrader
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds


@pytest.fixture
def trained_live_components():
    """Create trained CatBoost model and preprocessor for live paper trading tests."""
    np.random.seed(42)
    feature_names = ["mid_price", "spread", "spread_pct", "OBI_1", "return_1s"]
    n_samples = 50

    X = pd.DataFrame(np.random.randn(n_samples, len(feature_names)), columns=feature_names)
    X["mid_price"] = 36000.0 + np.random.randn(n_samples) * 10
    X["spread"] = 2.0
    X["spread_pct"] = 2.0 / 36000.0
    X["OBI_1"] = 0.5
    X["return_1s"] = 0.0001
    y = np.random.choice([-1, 0, 1], size=n_samples)

    preprocessor = ZeroLeakagePreprocessor()
    preprocessor.fit(X)

    scaled_X = preprocessor.transform(X)
    scaled_X.columns = [f"scaled_{c}" for c in feature_names]

    model = CatBoostMicrostructureModel(iterations=20, depth=3, random_seed=42, verbose=False)
    model.fit(scaled_X, y)

    return model, preprocessor, feature_names


def test_paper_trader_initialization_no_credentials_required(trained_live_components):
    """Test 1: Paper trader initializes completely self-contained with zero API credentials."""
    model, preprocessor, feature_names = trained_live_components
    trader = LivePaperTrader(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        initial_capital=100.0,
    )

    assert trader.portfolio.cash == 100.0
    assert not trader.portfolio.is_in_position
    assert len(trader.decision_logs) == 0


def test_paper_trader_simulated_execution_and_accounting(trained_live_components):
    """Test 2: Simulated live tick evaluates features, runs frozen model, and logs decision."""
    model, preprocessor, feature_names = trained_live_components
    trader = LivePaperTrader(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        initial_capital=100.0,
    )

    now_ts = int(time.time() * 1000)
    market_row = pd.Series({
        "timestamp": now_ts,
        "mid_price": 36000.0,
        "best_bid_price": 35999.0,
        "best_ask_price": 36001.0,
        "spread_pct": 2.0 / 36000.0,
        "rolling_volatility": 0.0010,
    })
    raw_feats = pd.DataFrame([{
        "mid_price": 36000.0,
        "spread": 2.0,
        "spread_pct": 2.0 / 36000.0,
        "OBI_1": 0.5,
        "return_1s": 0.0001,
    }])

    health, decision = trader.process_live_tick(market_row, raw_feats)

    assert isinstance(health, HealthStatus)
    assert health.is_healthy is True
    assert len(trader.decision_logs) == 1
    assert decision.mid_price == 36000.0
    assert decision.latency_ms >= 0.0


def test_emergency_shutdown_circuit_breaker(trained_live_components):
    """Test 3: Hard emergency shutdown immediately halts paper trading loops."""
    model, preprocessor, feature_names = trained_live_components
    monitor = HealthMonitor()
    trader = LivePaperTrader(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        health_monitor=monitor,
    )

    # Trigger emergency kill switch
    monitor.trigger_emergency_shutdown("User requested emergency stop")
    assert monitor.emergency_shutdown_flag is True

    market_row = pd.Series({"mid_price": 36000.0, "best_bid_price": 35999.0, "best_ask_price": 36001.0})
    raw_feats = pd.DataFrame([{"mid_price": 36000.0, "spread": 2.0, "spread_pct": 0.0001, "OBI_1": 0.0, "return_1s": 0.0}])

    health, decision = trader.process_live_tick(market_row, raw_feats)
    assert health.is_healthy is False
    assert health.emergency_shutdown_active is True
    assert decision.signal == "HALTED"
    assert decision.trade_executed is False


def test_feature_validity_check():
    """Test 4: Health monitor detects corrupted NaN or Inf features."""
    monitor = HealthMonitor()
    corrupted_feats = {"mid_price": 36000.0, "spread": float("nan"), "return_1s": 0.001}

    health = monitor.check_health(
        last_data_ts_ms=1000,
        model_available=True,
        feature_dict=corrupted_feats,
        prediction_latency_ms=5.0,
        current_equity=100.0,
    )

    assert health.features_valid is False
    assert health.is_healthy is False
    assert health.status_message == "INVALID_FEATURES_DETECTED"
