"""Phase 0 Environment & Infrastructure Test Suite."""

import json
from pathlib import Path
import pytest
from src.config import load_config, ThesisConfig
from src.utils.logger import get_logger
from src.utils.registry import ExperimentRecord, ExperimentRegistry
from src.utils.seed import set_seed


def test_directory_structure_exists():
    """Verify that all required thesis directories exist."""
    project_root = Path(__file__).resolve().parent.parent
    expected_directories = [
        "data/raw",
        "data/processed",
        "data/features",
        "data/metadata",
        "src/data",
        "src/features",
        "src/labels",
        "src/models",
        "src/backtest",
        "src/risk",
        "src/live",
        "src/utils",
        "experiments",
        "results/figures",
        "results/tables",
        "results/logs",
        "notebooks",
        "config",
        "tests",
        "scripts",
    ]
    for rel_path in expected_directories:
        full_path = project_root / rel_path
        assert full_path.exists(), f"Missing required directory: {rel_path}"
        assert full_path.is_dir(), f"Path is not a directory: {rel_path}"


def test_config_loading_and_validation():
    """Verify YAML configuration loads and validates against Pydantic schema."""
    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / "config/config.yaml"
    assert config_path.exists(), "config/config.yaml does not exist"

    cfg = load_config(config_path)
    assert isinstance(cfg, ThesisConfig)
    assert cfg.asset.symbol == "BTCUSDT"
    assert cfg.asset.market == "spot"
    assert cfg.targets.horizons_sec == [5, 10, 30]
    assert cfg.backtest.initial_capital_inr == 100.0
    assert cfg.backtest.cost_sensitivity_grid_bps == [0, 5, 10, 15, 20, 30]
    assert len(cfg.features.feature_names) == 16
    assert not cfg.backtest.allow_short, "Short selling must be disabled for spot market research"


def test_seed_reproducibility():
    """Verify deterministic seed behavior."""
    import numpy as np
    import random

    set_seed(42)
    val_py1 = random.random()
    val_np1 = np.random.rand()

    set_seed(42)
    val_py2 = random.random()
    val_np2 = np.random.rand()

    assert val_py1 == val_py2, "Python random seed is not reproducible"
    assert val_np1 == val_np2, "NumPy random seed is not reproducible"


def test_structured_logger(tmp_path):
    """Verify structured logging creates files and records messages."""
    log_file = "test_phase0.log"
    logger = get_logger("test_logger_phase0", log_dir=str(tmp_path), log_file=log_file)
    logger.info("Test message for Phase 0 logger")

    log_path = tmp_path / log_file
    assert log_path.exists(), "Log file was not created"
    content = log_path.read_text(encoding="utf-8")
    assert "Test message for Phase 0 logger" in content
    assert "[INFO]" in content


def test_experiment_registry(tmp_path):
    """Verify experiment registry registers and retrieves trial records without overwriting."""
    registry = ExperimentRegistry(registry_dir=str(tmp_path), manifest_file="manifest.jsonl")

    rec1 = ExperimentRecord(
        experiment_id="EXP-001",
        model_name="LogisticRegression",
        target_horizon_sec=5,
        threshold_theta=0.0002,
        cost_assumptions_bps=10.0,
        slippage_assumptions_bps=2.0,
        metrics={"accuracy": 0.52, "macro_f1": 0.49},
        notes="Trial baseline",
    )

    rec2 = ExperimentRecord(
        experiment_id="EXP-002",
        model_name="CatBoostClassifier",
        target_horizon_sec=5,
        threshold_theta=0.0002,
        cost_assumptions_bps=10.0,
        slippage_assumptions_bps=2.0,
        metrics={"accuracy": 0.58, "macro_f1": 0.55},
        notes="Trial CatBoost primary",
    )

    file1 = registry.register(rec1)
    file2 = registry.register(rec2)

    assert file1.exists()
    assert file2.exists()
    assert file1 != file2

    records = registry.list_experiments()
    assert len(records) == 2
    assert records[0]["experiment_id"] == "EXP-001"
    assert records[1]["experiment_id"] == "EXP-002"

    df = registry.to_dataframe()
    assert len(df) == 2
    assert "experiment_id" in df.columns
    assert "model_name" in df.columns


def test_safety_and_isolation():
    """Verify no live trading order placement or private credentials exist."""
    project_root = Path(__file__).resolve().parent.parent
    dangerous_keywords = ["place_order", "create_order", "send_order", "withdraw", "transfer", "API_SECRET"]
    
    for py_file in project_root.glob("src/**/*.py"):
        text = py_file.read_text(encoding="utf-8")
        for kw in dangerous_keywords:
            assert kw not in text, f"Safety violation: found '{kw}' in {py_file.name}"
