"""
test_pipeline.py
----------------
Unit tests for the Disease Outcome Prediction pipeline.
Run with: python -m pytest tests/ -v
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocess import clean_data, engineer_features, split_and_scale, anonymize
from src.models.logistic import LogisticModel
from src.models.random_forest import RandomForestModel
from src.models.neural_network import NeuralNetworkModel, HeartDiseaseNet
import torch


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Create a minimal synthetic dataset for testing."""
    np.random.seed(42)
    n = 60
    return pd.DataFrame({
        "age":      np.random.randint(30, 75, n),
        "sex":      np.random.randint(0, 2, n),
        "cp":       np.random.randint(0, 4, n),
        "trestbps": np.random.randint(90, 180, n),
        "chol":     np.random.randint(150, 350, n),
        "fbs":      np.random.randint(0, 2, n),
        "restecg":  np.random.randint(0, 3, n),
        "thalach":  np.random.randint(70, 200, n),
        "exang":    np.random.randint(0, 2, n),
        "oldpeak":  np.round(np.random.uniform(0, 5, n), 1),
        "slope":    np.random.randint(0, 3, n),
        "ca":       np.random.randint(0, 4, n),
        "thal":     np.random.randint(1, 4, n),
        "target":   np.random.randint(0, 2, n),
    })

@pytest.fixture
def processed_data(sample_df):
    """Return processed train/test splits."""
    df = engineer_features(sample_df.copy())
    return split_and_scale(df)


# ── Preprocessing Tests ───────────────────────────────────────────────────────

class TestPreprocessing:

    def test_clean_data_no_missing(self, sample_df):
        cleaned = clean_data(sample_df.copy())
        assert cleaned.isnull().sum().sum() == 0, "Should have no missing values after cleaning"

    def test_clean_data_handles_question_marks(self, sample_df):
        df_dirty = sample_df.copy()
        df_dirty.loc[0, "ca"] = "?"
        df_dirty.loc[1, "thal"] = "?"
        cleaned = clean_data(df_dirty)
        assert cleaned.isnull().sum().sum() == 0

    def test_target_binarized(self, sample_df):
        df = sample_df.copy()
        df["target"] = [3, 2, 1, 0] * (len(df) // 4)
        cleaned = clean_data(df)
        assert cleaned["target"].isin([0, 1]).all(), "Target must be binary after cleaning"

    def test_engineer_features_adds_columns(self, sample_df):
        original_cols = set(sample_df.columns)
        engineered = engineer_features(sample_df.copy())
        new_cols = set(engineered.columns) - original_cols
        assert "age_group" in new_cols
        assert "high_chol" in new_cols
        assert "low_thalach" in new_cols
        assert "age_thalach_risk" in new_cols

    def test_split_returns_correct_shapes(self, sample_df):
        df = engineer_features(sample_df.copy())
        X_train, X_test, y_train, y_test, scaler, feat = split_and_scale(df)
        total = len(X_train) + len(X_test)
        assert total == len(df), "Train + test should equal full dataset size"
        assert X_train.shape[1] == X_test.shape[1], "Train and test must have same feature count"

    def test_anonymize_removes_pii(self, sample_df):
        df_with_pii = sample_df.copy()
        df_with_pii["patient_id"] = range(len(df_with_pii))
        df_with_pii["name"] = "John Doe"
        anonymized = anonymize(df_with_pii)
        assert "patient_id" not in anonymized.columns
        assert "name" not in anonymized.columns

    def test_anonymize_keeps_clean_data(self, sample_df):
        before_cols = list(sample_df.columns)
        after = anonymize(sample_df.copy())
        assert list(after.columns) == before_cols, "Should not remove non-PII columns"


# ── Logistic Regression Tests ─────────────────────────────────────────────────

class TestLogisticModel:

    def test_fit_and_predict(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = LogisticModel()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_range(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = LogisticModel()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert proba.min() >= 0.0 and proba.max() <= 1.0

    def test_evaluate_returns_all_metrics(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = LogisticModel()
        model.fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0


# ── Random Forest Tests ───────────────────────────────────────────────────────

class TestRandomForestModel:

    def test_fit_and_predict(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = RandomForestModel(n_estimators=20)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_feature_importance_sums_to_one(self, processed_data):
        X_train, X_test, y_train, y_test, scaler, feature_names = processed_data
        model = RandomForestModel(n_estimators=20)
        model.fit(X_train, y_train)
        importance = model.get_feature_importance(feature_names)
        total = sum(importance.values())
        assert abs(total - 1.0) < 1e-6, "Feature importances must sum to 1"

    def test_evaluate_returns_all_metrics(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = RandomForestModel(n_estimators=20)
        model.fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            assert key in metrics


# ── Neural Network Tests ──────────────────────────────────────────────────────

class TestNeuralNetwork:

    def test_architecture_forward_pass(self):
        net = HeartDiseaseNet(input_dim=17)
        x   = torch.randn(8, 17)
        out = net(x)
        assert out.shape == (8, 1), "Output must be (batch_size, 1)"
        assert (out >= 0).all() and (out <= 1).all(), "Output must be in [0, 1] (sigmoid)"

    def test_fit_and_predict(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = NeuralNetworkModel(input_dim=X_train.shape[1], epochs=5, patience=3)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_range(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = NeuralNetworkModel(input_dim=X_train.shape[1], epochs=5, patience=3)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert proba.min() >= 0.0 and proba.max() <= 1.0

    def test_training_history_recorded(self, processed_data):
        X_train, X_test, y_train, y_test, *_ = processed_data
        model = NeuralNetworkModel(input_dim=X_train.shape[1], epochs=10, patience=5)
        model.fit(X_train, y_train)
        assert len(model.history["train_loss"]) > 0
        assert len(model.history["val_loss"]) > 0
        assert len(model.history["train_loss"]) == len(model.history["val_loss"])
