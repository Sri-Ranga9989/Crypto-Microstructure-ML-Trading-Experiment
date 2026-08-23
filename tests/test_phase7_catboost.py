"""Unit Tests for Phase 7 CatBoost Primary Classification Model."""

import pytest
import numpy as np
import pandas as pd
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.baseline import ModelEvaluationResult


@pytest.fixture
def synthetic_classification_data():
    """Create synthetic training, validation, and test datasets."""
    np.random.seed(42)
    n_train = 200
    n_val = 50
    n_test = 50
    n_features = 6

    feature_cols = [f"f_{i}" for i in range(n_features)]
    X_train = pd.DataFrame(np.random.randn(n_train, n_features), columns=feature_cols)
    y_train = pd.Series(np.random.choice([-1, 0, 1], size=n_train, p=[0.3, 0.4, 0.3]))

    X_val = pd.DataFrame(np.random.randn(n_val, n_features), columns=feature_cols)
    y_val = pd.Series(np.random.choice([-1, 0, 1], size=n_val, p=[0.3, 0.4, 0.3]))

    X_test = pd.DataFrame(np.random.randn(n_test, n_features), columns=feature_cols)
    y_test = pd.Series(np.random.choice([-1, 0, 1], size=n_test, p=[0.3, 0.4, 0.3]))

    return X_train, y_train, X_val, y_val, X_test, y_test


def test_catboost_fit_and_predict(synthetic_classification_data):
    """Test CatBoost fitting and predicting discrete classes in {-1, 0, 1}."""
    X_train, y_train, X_val, _, _, _ = synthetic_classification_data
    model = CatBoostMicrostructureModel(iterations=50, depth=4, random_seed=42, verbose=False)
    assert not model.is_fitted

    model.fit(X_train, y_train)
    assert model.is_fitted

    preds = model.predict(X_val)
    assert len(preds) == len(X_val)
    assert set(preds).issubset({-1, 0, 1})


def test_catboost_early_stopping_with_eval_set(synthetic_classification_data):
    """Test CatBoost training with validation early stopping."""
    X_train, y_train, X_val, y_val, _, _ = synthetic_classification_data
    model = CatBoostMicrostructureModel(iterations=100, depth=4, early_stopping_rounds=10, random_seed=42, verbose=False)

    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    assert model.is_fitted

    res = model.evaluate(X_val, y_val, partition_name="VALIDATION")
    assert isinstance(res, ModelEvaluationResult)
    assert res.sample_count == len(y_val)


def test_catboost_predict_proba_simplex(synthetic_classification_data):
    """Test that CatBoost predict_proba returns (N, 3) matrix strictly summing to 1.0."""
    X_train, y_train, X_val, _, _, _ = synthetic_classification_data
    model = CatBoostMicrostructureModel(iterations=50, depth=4, random_seed=42, verbose=False)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_val)
    assert probs.shape == (len(X_val), 3)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_val)), atol=1e-6)


def test_catboost_feature_importance(synthetic_classification_data):
    """Test extraction of feature importances."""
    X_train, y_train, _, _, _, _ = synthetic_classification_data
    model = CatBoostMicrostructureModel(iterations=50, depth=4, random_seed=42, verbose=False)
    model.fit(X_train, y_train)

    df_imp = model.get_feature_importance()
    assert len(df_imp) == len(X_train.columns)
    assert "feature" in df_imp.columns
    assert "importance" in df_imp.columns
    assert df_imp["importance"].iloc[0] >= df_imp["importance"].iloc[-1]


def test_unfitted_catboost_raises():
    """Test that calling predict before fit raises RuntimeError."""
    model = CatBoostMicrostructureModel()
    df = pd.DataFrame({"f1": [1.0, 2.0]})
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(df)
