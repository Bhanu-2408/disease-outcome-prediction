"""
main.py — Full pipeline runner for the Intelligent Disease Outcome Prediction System.

Usage:
    python main.py                          # Run all models
    python main.py --model logistic         # Single model
    python main.py --model random_forest
    python main.py --model neural_network
    python main.py --folds 10               # Custom CV folds
    python main.py --data path/to/data.csv  # Custom dataset path
"""

import argparse
import os
import sys

from src.preprocess import run_preprocessing, FEATURE_COLS
from src.models import LogisticModel, RandomForestModel, NeuralNetworkModel
from src.evaluate import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_feature_importance,
    plot_training_loss,
    plot_metrics_comparison,
    print_summary_table,
)

os.makedirs("results", exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Intelligent Disease Outcome Prediction System"
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["all", "logistic", "random_forest", "neural_network"],
        help="Which model to run (default: all)"
    )
    parser.add_argument(
        "--folds", type=int, default=5,
        help="Number of cross-validation folds (default: 5)"
    )
    parser.add_argument(
        "--data", type=str, default="data/heart.csv",
        help="Path to CSV dataset"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Max training epochs for neural network"
    )
    return parser.parse_args()


def run_pipeline(args):
    print("\n" + "="*60)
    print("  INTELLIGENT DISEASE OUTCOME PREDICTION SYSTEM")
    print("  Author: Bhanu-2408")
    print("  Dataset: UCI Heart Disease")
    print("="*60)

    # ── 1. Preprocess ──────────────────────────────────────────
    X_train, X_test, y_train, y_test, scaler = run_preprocessing(
        filepath=args.data
    )
    X_all = __import__("numpy").vstack([X_train, X_test])
    y_all = __import__("numpy").concatenate([y_train, y_test])

    results    = {}
    roc_data   = []
    run_all    = args.model == "all"

    # ── 2. Logistic Regression ─────────────────────────────────
    if run_all or args.model == "logistic":
        print("\n[MODEL 1/3] Logistic Regression")
        print("-" * 40)
        lr = LogisticModel()
        lr.cross_validate(X_all, y_all, n_folds=args.folds)
        lr.train(X_train, y_train)
        metrics = lr.evaluate(X_test, y_test)
        print(f"  Test metrics: {metrics}")
        results[lr.name] = metrics

        plot_confusion_matrix(y_test, lr.predict(X_test), lr.name)
        plot_feature_importance(lr.feature_importance(FEATURE_COLS[:X_test.shape[1]]), lr.name)
        roc_data.append({"name": lr.name, "y_true": y_test, "y_proba": lr.predict_proba(X_test)})

    # ── 3. Random Forest ───────────────────────────────────────
    if run_all or args.model == "random_forest":
        print("\n[MODEL 2/3] Random Forest")
        print("-" * 40)
        rf = RandomForestModel()
        rf.cross_validate(X_all, y_all, n_folds=args.folds)
        rf.train(X_train, y_train)
        metrics = rf.evaluate(X_test, y_test)
        print(f"  Test metrics: {metrics}")
        results[rf.name] = metrics

        plot_confusion_matrix(y_test, rf.predict(X_test), rf.name)
        plot_feature_importance(rf.feature_importance(FEATURE_COLS[:X_test.shape[1]]), rf.name)
        roc_data.append({"name": rf.name, "y_true": y_test, "y_proba": rf.predict_proba(X_test)})

    # ── 4. Neural Network ──────────────────────────────────────
    if run_all or args.model == "neural_network":
        print("\n[MODEL 3/3] Neural Network (PyTorch)")
        print("-" * 40)
        nn_model = NeuralNetworkModel(
            input_dim=X_train.shape[1],
            epochs=args.epochs
        )
        nn_model.train(X_train, y_train)
        metrics = nn_model.evaluate(X_test, y_test)
        print(f"  Test metrics: {metrics}")
        results[nn_model.name] = metrics

        plot_confusion_matrix(y_test, nn_model.predict(X_test), nn_model.name)
        plot_training_loss(nn_model.train_losses, nn_model.val_losses)
        roc_data.append({"name": nn_model.name, "y_true": y_test, "y_proba": nn_model.predict_proba(X_test)})
        nn_model.save()

    # ── 5. Final comparison ────────────────────────────────────
    if len(results) > 1:
        plot_roc_curves(roc_data)
        plot_metrics_comparison(results)

    print_summary_table(results)
    print("[DONE] All results saved to the results/ directory.\n")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
