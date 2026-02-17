"""
preprocess.py — Data loading, cleaning, anonymization, and preprocessing.

Privacy practices:
  - PII columns flagged and removed
  - No patient identifiers retained
  - Reproducible random seeds
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
TARGET_COL = "target"
PII_COLUMNS = ["name", "id", "patient_id", "ssn", "dob", "address", "phone"]


def remove_pii(df):
    """Drop any PII columns and log removals."""
    cols_to_drop = [c for c in df.columns if c.lower() in PII_COLUMNS]
    if cols_to_drop:
        print(f"[PRIVACY] Removing PII columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)
    else:
        print("[PRIVACY] No PII columns detected.")
    return df


def load_data(filepath="data/heart.csv"):
    """Load UCI Heart Disease CSV with format normalization."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Download from: https://archive.ics.uci.edu/dataset/45/heart+disease\n"
            "Save as: data/heart.csv"
        )
    df = pd.read_csv(filepath)
    if "num" in df.columns and "target" not in df.columns:
        df.rename(columns={"num": "target"}, inplace=True)
    if df[TARGET_COL].max() > 1:
        df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)
    df = remove_pii(df)
    print(f"[DATA] Loaded {len(df)} rows, {df.shape[1]} columns.")
    return df


def clean_data(df):
    """Handle missing values and type casting."""
    df.replace("?", np.nan, inplace=True)
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"[CLEAN] Missing values:\n{missing}")
        for col in missing.index:
            df[col].fillna(df[col].median(), inplace=True)
        print("[CLEAN] Filled with column medians.")
    else:
        print("[CLEAN] No missing values found.")
    return df


def prepare_data(df, test_size=0.2, random_state=42, scale=True):
    """Split into train/test and optionally standardize."""
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feature_cols].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)
        print("[PREP] Features standardized.")

    print(f"[PREP] Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"[PREP] Class balance — 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")
    return X_train, X_test, y_train, y_test, scaler


def run_preprocessing(filepath="data/heart.csv", **kwargs):
    """Full pipeline: load → clean → split → scale."""
    print("\n" + "="*50)
    print("  PREPROCESSING PIPELINE")
    print("="*50)
    df = load_data(filepath)
    df = clean_data(df)
    result = prepare_data(df, **kwargs)
    print("="*50 + "\n")
    return result
