"""Unit Tests for Phase 6 Logistic Regression Baseline Model."""

import pytest
import numpy as np
import pandas as pd
from src.models.baseline import (
    LogisticRegressionBaseline,
    ModelEvaluationResult,
)
from src.utils.registry import ExperimentRecord, ExperimentRegistry


@pytest.fixture
def synthetic_classification_data():
    """Create synthetic training and test dataset for multiclass classification."""
    np.random.seed(42)
    n_train = 200
    n_val = 50
    n_features = 5

    X_train = pd.DataFrame(
        np.random.randn(n_train, n_features),
        columns=[f"f_{i}" for i in range(n_features)],
    )
    # Generate labels -1, 0, 1
    y_train = pd.Series(np.random.choice([-1, 0, 1], size=n_train, p=[0.3, 0.4, 0.3]))

    X_val = pd.DataFrame(
        np.random.randn(n_val, n_features),
        columns=[f"f_{i}" for i in range(n_features)],
    )
    y_val = pd.Series(np.random.choice([-1, 0, 1], size=n_val, p=[0.3, 0.4, 0.3]))

    return X_train, y_train, X_val, y_val


def test_logistic_baseline_fit_and_predict(synthetic_classification_data):
    """Test that Logistic Regression fits on X_train and outputs valid discrete classes in {-1, 0, 1}."""
    X_train, y_train, X_val, y_val = synthetic_classification_data
    model = LogisticRegressionBaseline(C=1.0, random_state=42)
    assert not model.is_fitted

    model.fit(X_train, y_train)
    assert model.is_fitted

    preds = model.predict(X_val)
    assert len(preds) == len(X_val)
    assert set(preds).issubset({-1, 0, 1})


def test_logistic_baseline_predict_proba_simplex(synthetic_classification_data):
    """Test that predict_proba returns matrix of shape (N, 3) where each row sums strictly to 1.0."""
    X_train, y_train, X_val, _ = synthetic_classification_data
    model = LogisticRegressionBaseline(C=1.0, random_state=42)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_val)
    assert probs.shape == (len(X_val), 3)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_val)), atol=1e-6)


def test_logistic_baseline_evaluation_metrics(synthetic_classification_data):
    """Test evaluation metrics (accuracy, precision, recall, F1, confusion matrix)."""
    X_train, y_train, X_val, y_val = synthetic_classification_data
    model = LogisticRegressionBaseline(C=1.0, random_state=42)
    model.fit(X_train, y_train)

    res = model.evaluate(X_val, y_val, partition_name="VALIDATION")
    assert isinstance(res, ModelEvaluationResult)
    assert res.partition_name == "VALIDATION"
    assert res.sample_count == len(y_val)
    assert 0.0 <= res.accuracy <= 1.0
    assert 0.0 <= res.f1_macro <= 1.0
    assert len(res.confusion_matrix) == 3
    assert len(res.confusion_matrix[0]) == 3
    assert "P_DOWN" in res.mean_probabilities
    assert "P_FLAT" in res.mean_probabilities
    assert "P_UP" in res.mean_probabilities


def test_unfitted_predict_raises():
    """Test that calling predict before fit raises RuntimeError."""
    model = LogisticRegressionBaseline()
    df = pd.DataFrame({"f1": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(df)


def test_experiment_registry_logging(synthetic_classification_data, tmp_path):
    """Test logging baseline evaluation results to immutable experiment registry."""
    X_train, y_train, X_val, y_val = synthetic_classification_data
    model = LogisticRegressionBaseline(C=1.0, random_state=42)
    model.fit(X_train, y_train)
    res = model.evaluate(X_val, y_val, partition_name="VALIDATION")

    registry = ExperimentRegistry(registry_dir=str(tmp_path), manifest_file="manifest.jsonl")
    record = ExperimentRecord(
        experiment_id="EXP-TEST-LOGISTIC-001",
        model_name="LogisticRegression",
        hyperparameters={"C": 1.0, "solver": "lbfgs"},
        target_horizon_sec=10,
        threshold_theta=0.0002,
        cost_assumptions_bps=10.0,
        slippage_assumptions_bps=2.0,
        metrics=res.to_dict(),
        notes="Automated test experiment record.",
    )

    saved_file = registry.register(record)
    assert saved_file.exists()

    all_exp = registry.list_experiments()
    assert len(all_exp) == 1
    assert all_exp[0]["experiment_id"] == "EXP-TEST-LOGISTIC-001"
    assert all_exp[0]["metrics"]["accuracy"] == res.accuracy
