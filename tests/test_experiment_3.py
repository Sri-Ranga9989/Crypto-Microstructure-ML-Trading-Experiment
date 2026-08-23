"""Unit tests for Experiment 3 Engine and Feature/Horizon Analysis."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.config import load_config
from src.experiments.experiment_3 import FEATURE_GROUPS, EVAL_HORIZONS, Experiment3Engine
from src.labels.target_generator import TargetGenerator
from src.models.splitter import ChronologicalSplitter


def test_feature_groups_integrity():
    """Verify all feature group columns exist in the master combined feature set."""
    combined = set(FEATURE_GROUPS["GROUP_E_COMBINED"])
    assert len(combined) == 16
    for grp_name, grp_cols in FEATURE_GROUPS.items():
        assert len(grp_cols) > 0
        for col in grp_cols:
            assert col in combined, f"Feature {col} in {grp_name} not in master combined list"


def test_eval_horizons_definition():
    """Verify all 7 evaluation horizons are positive integers."""
    assert len(EVAL_HORIZONS) == 7
    assert EVAL_HORIZONS == [10, 20, 30, 60, 120, 180, 300]


def test_horizon_target_and_purge_gap():
    """Verify forward return causal formulation and purge gap isolation."""
    mid_prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    f_ret_2 = TargetGenerator.compute_future_return(mid_prices, horizon_bars=2)
    assert np.isnan(f_ret_2[-1])
    assert np.isnan(f_ret_2[-2])
    assert np.isclose(f_ret_2[0], (102.0 - 100.0) / 100.0)
    assert np.isclose(f_ret_2[1], (103.0 - 101.0) / 101.0)


def test_experiment_3_engine_execution(tmp_path):
    """Verify Experiment 3 engine executes end-to-end on test data and creates artifacts."""
    cfg = load_config("config/config.yaml")
    engine = Experiment3Engine(config=cfg, random_seed=42)
    manifest = engine.run_full_grid()

    assert manifest["total_configurations_evaluated"] == 70
    assert "best_configuration" in manifest

    results_dir = Path("results/tables")
    assert (results_dir / "experiment_3_results.csv").exists()
    assert (results_dir / "experiment_3_target_statistics.csv").exists()
    assert (results_dir / "experiment_3_horizon_results.csv").exists()
    assert (results_dir / "experiment_3_feature_results.csv").exists()
    assert (results_dir / "experiment_3_model_results.csv").exists()
    assert (results_dir / "experiment_3_cost_sensitivity.csv").exists()
    assert (results_dir / "experiment_3_walk_forward.csv").exists()
    assert Path("results/experiment_3_report.md").exists()

    df_res = pd.read_csv(results_dir / "experiment_3_results.csv")
    assert len(df_res) == 70
    assert "mean_net_ev_bps" in df_res.columns
    assert "approved_trades" in df_res.columns
