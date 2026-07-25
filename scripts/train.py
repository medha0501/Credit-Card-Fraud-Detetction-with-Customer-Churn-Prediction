"""End-to-end training script: trains the fraud and churn models and saves them.

Usage:
    python scripts/train.py
"""

import os
import sys

import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.churn_model import evaluate_churn_model, train_churn_model
from src.data import load_churn_data, load_fraud_data
from src.fraud_model import evaluate_fraud_model, train_fraud_model

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading fraud data...")
    X_fraud, y_fraud = load_fraud_data()
    fraud_model, (_, X_test_f, _, y_test_f) = train_fraud_model(X_fraud, y_fraud)
    fraud_metrics = evaluate_fraud_model(fraud_model, X_test_f, y_test_f)
    print("--- FRAUD MODEL (SMOTE-balanced) ---")
    print(fraud_metrics["report"])
    print(f"AUC: {fraud_metrics['auc']:.4f}")
    joblib.dump(fraud_model, os.path.join(MODELS_DIR, "fraud_model.pkl"))

    print("\nLoading churn data...")
    X_churn, y_churn = load_churn_data()
    churn_model, scaler, (_, X_test_c, _, y_test_c) = train_churn_model(X_churn, y_churn)
    churn_metrics = evaluate_churn_model(churn_model, X_test_c, y_test_c)
    print("--- CHURN MODEL ---")
    print(churn_metrics["report"])
    print(f"AUC: {churn_metrics['auc']:.4f}")
    joblib.dump(churn_model, os.path.join(MODELS_DIR, "churn_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "churn_scaler.pkl"))

    print(f"\nSaved models to {os.path.abspath(MODELS_DIR)}")


if __name__ == "__main__":
    main()
