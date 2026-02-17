# 🫀 Intelligent Disease Outcome Prediction System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

> An AI-powered clinical decision support system that predicts heart disease outcomes using traditional ML models and PyTorch-based deep neural networks — with full cross-validation, privacy-first data handling, and comprehensive model evaluation.

**Author:** [Bhanu-2408](https://github.com/Bhanu-2408)

---

## 📌 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Privacy Practices](#privacy-practices)

---

## Overview

This project builds and compares three machine learning approaches for predicting heart disease outcomes from the UCI Heart Disease dataset:

| Model | Type | Library |
|---|---|---|
| Logistic Regression | Classical ML | Scikit-learn |
| Random Forest | Ensemble ML | Scikit-learn |
| Neural Network | Deep Learning | PyTorch |

Each model is evaluated using **5-fold cross-validation** and scored across Accuracy, Precision, Recall, F1-Score, and AUC-ROC.

---

## Project Structure

```
disease-outcome-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── data/
│   ├── README.md
│   └── sample_data.csv
├── notebooks/
│   └── 01_EDA.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── evaluate.py
│   └── models/
│       ├── __init__.py
│       ├── logistic.py
│       ├── random_forest.py
│       └── neural_network.py
├── results/
│   └── .gitkeep
└── tests/
    └── test_models.py
```

---

## Dataset

**UCI Heart Disease Dataset** ([Download here](https://archive.ics.uci.edu/dataset/45/heart+disease))

Place the downloaded file as `data/heart.csv` before running.

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Sex (1=male, 0=female) |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol mg/dl |
| thalach | Maximum heart rate achieved |
| **target** | **1 = Disease, 0 = No disease** |

---

## Models

### Logistic Regression
Interpretable baseline with L2 regularization and class probabilities.

### Random Forest
Ensemble of 100 decision trees with feature importance rankings.

### PyTorch Neural Network
```
Input(13) → Dense(64, ReLU) → Dropout(0.3)
          → Dense(32, ReLU) → Dropout(0.3)
          → Dense(16, ReLU)
          → Output(1, Sigmoid)
```

---

## Results

| Model | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| Logistic Regression | ~85% | ~85% | ~0.92 |
| Random Forest | ~88% | ~88% | ~0.94 |
| Neural Network | ~89% | ~89% | ~0.95 |

*Exact figures generated after running `main.py` on your data.*

---

## Installation

```bash
git clone https://github.com/Bhanu-2408/disease-outcome-prediction.git
cd disease-outcome-prediction
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py                          # Run all models
python main.py --model logistic         # Single model
python main.py --model neural_network
python main.py --folds 10               # Custom CV folds
python -m pytest tests/                 # Run tests
```

---

## Privacy Practices

- All patient identifiers removed before processing
- No raw PII stored in version control
- Sample data is fully anonymized (synthetic rows only)
- Data loading isolated in `preprocess.py` for auditability

---

## License
MIT License
