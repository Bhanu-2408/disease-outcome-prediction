"""
random_forest.py — Random Forest model wrapper with cross-validation.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)


class RandomForestModel:
    """
    Random Forest ensemble classifier.
    Captures non-linear relationships and provides feature importance.
    """

    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.name = "Random Forest"

    def train(self, X_train, y_train):
        """Fit the ensemble on training data."""
        self.model.fit(X_train, y_train)
        print(f"[{self.name}] Training complete ({self.model.n_estimators} trees).")
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        """Compute all evaluation metrics."""
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        metrics = {
            "accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall":    round(recall_score(y_test, y_pred), 4),
            "f1_score":  round(f1_score(y_test, y_pred), 4),
            "auc_roc":   round(roc_auc_score(y_test, y_proba), 4),
        }
        return metrics

    def cross_validate(self, X, y, n_folds=5):
        """Run stratified k-fold cross-validation."""
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        cv_results = cross_validate(self.model, X, y, cv=cv, scoring=scoring)

        means = {metric: round(cv_results[f"test_{metric}"].mean(), 4)
                 for metric in scoring}
        print(f"[{self.name}] {n_folds}-Fold CV Results: {means}")
        return means

    def feature_importance(self, feature_names):
        """Return Gini-importance ranked features."""
        importances = self.model.feature_importances_
        ranked = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )
        return ranked
