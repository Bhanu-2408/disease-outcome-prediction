"""
logistic.py — Logistic Regression model wrapper with cross-validation.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)


class LogisticModel:
    """
    Logistic Regression classifier with built-in cross-validation support.
    Uses L2 regularization and is interpretable via feature coefficients.
    """

    def __init__(self, C=1.0, max_iter=1000, random_state=42):
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs"
        )
        self.name = "Logistic Regression"

    def train(self, X_train, y_train):
        """Fit the model on training data."""
        self.model.fit(X_train, y_train)
        print(f"[{self.name}] Training complete.")
        return self

    def predict(self, X):
        """Predict binary class labels."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities (for AUC-ROC)."""
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        """Compute all evaluation metrics on the test set."""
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
        """Run stratified k-fold cross-validation and return mean scores."""
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        cv_results = cross_validate(self.model, X, y, cv=cv, scoring=scoring)

        means = {metric: round(cv_results[f"test_{metric}"].mean(), 4)
                 for metric in scoring}
        print(f"[{self.name}] {n_folds}-Fold CV Results: {means}")
        return means

    def feature_importance(self, feature_names):
        """Return feature coefficients as a sorted list."""
        coefs = self.model.coef_[0]
        importance = sorted(
            zip(feature_names, coefs),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        return importance
