"""Unit tests for FastAPI REST analytical API."""

import pytest
from fastapi.testclient import TestClient
from src.api.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_api_overview_endpoint(client):
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.json()
    assert "project_name" in data
    assert "system_status" in data
    assert "best_candidate" in data
    assert "status_badges" in data
    assert len(data["status_badges"]) > 0


def test_api_horizons_endpoint(client):
    response = client.get("/api/horizons")
    assert response.status_code == 200
    data = response.json()
    assert "cost_hurdle_bps" in data
    assert data["cost_hurdle_bps"] == 24.01
    assert "target_move_statistics" in data
    assert "horizon_aggregates" in data


def test_api_models_endpoint(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "experiment_1_benchmark_strategies" in data
    assert "experiment_3_model_summary" in data


def test_api_features_endpoint(client):
    response = client.get("/api/features")
    assert response.status_code == 200
    data = response.json()
    assert "feature_group_aggregates" in data
    assert "feature_importances" in data
    assert "feature_definitions" in data


def test_api_backtest_endpoint(client):
    response = client.get("/api/backtest")
    assert response.status_code == 200
    data = response.json()
    assert "execution_type" in data
    assert "initial_capital_inr" in data
    assert "equity_curve" in data
    assert data["final_capital_inr"] == 100.0


def test_api_risk_endpoint(client):
    response = client.get("/api/risk")
    assert response.status_code == 200
    data = response.json()
    assert "total_cost_hurdle_bps" in data
    assert "barrier_comparison" in data
    assert "cost_sensitivity_scenarios" in data


def test_api_experiment_3_endpoint(client):
    response = client.get("/api/experiment/3")
    assert response.status_code == 200
    data = response.json()
    assert "report_markdown" in data
    assert "results_matrix" in data
