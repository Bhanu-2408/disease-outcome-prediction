"""
test_models.py — Unit tests for all three models.
Run with: python -m pytest tests/ -v
"""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import LogisticModel, RandomForestModel, NeuralNetworkModel

# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_data():
    """Small synthetic dataset that mimics heart disease features."""
    np.random.seed(42)
    X = np.random.randn(100, 13).astype(np.float32)
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    split = 80
    return X[:split], X[split:], y[:split], y[split:]


# ── Logistic Regression ───────────────────────────────────────────────────────

class TestLogisticModel:
    def test_train_predict(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = LogisticModel()
        model.train(X_tr, y_tr)
        preds = model.predict(X_te)
        assert preds.shape == y_te.shape
        assert set(preds).issubset({0, 1})

    def test_predict_proba_range(self, synthetic_data):
        X_tr, X_te, y_tr, _ = synthetic_data
        model = LogisticModel()
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        assert proba.min() >= 0.0 and proba.max() <= 1.0

    def test_evaluate_keys(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = LogisticModel()
        model.train(X_tr, y_tr)
        metrics = model.evaluate(X_te, y_te)
        for key in ["accuracy", "precision", "recall", "f1_score", "auc_roc"]:
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    def test_feature_importance_length(self, synthetic_data):
        X_tr, _, y_tr, _ = synthetic_data
        feature_names = [f"feat_{i}" for i in range(13)]
        model = LogisticModel()
        model.train(X_tr, y_tr)
        importance = model.feature_importance(feature_names)
        assert len(importance) == 13


# ── Random Forest ─────────────────────────────────────────────────────────────

class TestRandomForestModel:
    def test_train_predict(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = RandomForestModel(n_estimators=10)
        model.train(X_tr, y_tr)
        preds = model.predict(X_te)
        assert preds.shape == y_te.shape

    def test_evaluate_metrics(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = RandomForestModel(n_estimators=10)
        model.train(X_tr, y_tr)
        metrics = model.evaluate(X_te, y_te)
        assert "auc_roc" in metrics
        assert metrics["accuracy"] > 0

    def test_feature_importance_sums_to_one(self, synthetic_data):
        X_tr, _, y_tr, _ = synthetic_data
        names = [f"f{i}" for i in range(13)]
        model = RandomForestModel(n_estimators=10)
        model.train(X_tr, y_tr)
        importance = model.feature_importance(names)
        total = sum(v for _, v in importance)
        assert abs(total - 1.0) < 1e-5


# ── Neural Network ────────────────────────────────────────────────────────────

class TestNeuralNetworkModel:
    def test_train_predict(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = NeuralNetworkModel(input_dim=13, epochs=5)
        model.train(X_tr, y_tr)
        preds = model.predict(X_te)
        assert preds.shape == y_te.shape
        assert set(preds).issubset({0, 1})

    def test_predict_proba_range(self, synthetic_data):
        X_tr, X_te, y_tr, _ = synthetic_data
        model = NeuralNetworkModel(input_dim=13, epochs=5)
        model.train(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        assert proba.min() >= 0.0 and proba.max() <= 1.0

    def test_evaluate_complete(self, synthetic_data):
        X_tr, X_te, y_tr, y_te = synthetic_data
        model = NeuralNetworkModel(input_dim=13, epochs=5)
        model.train(X_tr, y_tr)
        metrics = model.evaluate(X_te, y_te)
        assert len(metrics) == 5

    def test_training_losses_recorded(self, synthetic_data):
        X_tr, X_te, y_tr, _ = synthetic_data
        model = NeuralNetworkModel(input_dim=13, epochs=10)
        model.train(X_tr, y_tr)
        assert len(model.train_losses) > 0
        assert len(model.val_losses) > 0
