# 📊 Results

This folder stores all charts and outputs generated after running the pipeline.

After running `python main.py`, you will find:

| File | Description |
|---|---|
| `confusion_matrix_logistic_regression.png` | Confusion matrix — Logistic Regression |
| `confusion_matrix_random_forest.png` | Confusion matrix — Random Forest |
| `confusion_matrix_neural_network_(pytorch).png` | Confusion matrix — Neural Network |
| `feature_importance_random_forest.png` | Top features ranked by importance |
| `loss_curve_neural_network.png` | Training vs. validation loss over epochs |
| `roc_curves_comparison.png` | Overlaid ROC curves for all 3 models |
| `metrics_comparison.png` | Side-by-side bar chart of all metrics |

> These files are excluded from Git via `.gitignore`.
> Run the pipeline locally to generate them.
