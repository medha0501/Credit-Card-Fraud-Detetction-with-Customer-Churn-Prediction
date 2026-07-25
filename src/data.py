"""Data loading and preprocessing for the fraud and churn datasets."""

import os

import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Resolve data/ relative to the project root, not the caller's working
# directory — otherwise paths break depending on where a notebook or
# script is run from (e.g. Jupyter defaults to the notebook's own folder).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")


def load_fraud_data(path=None):
    """Load the credit card transactions dataset and split into features/target."""
    path = path or os.path.join(_DATA_DIR, "creditcard.csv")
    df = pd.read_csv(path)
    X = df.drop(columns="Class", axis=1)
    y = df["Class"]
    return X, y


def load_churn_data(path=None):
    """Load and preprocess the customer churn dataset.

    Drops identifier columns, encodes Gender, and one-hot encodes Geography.
    """
    path = path or os.path.join(_DATA_DIR, "Churn_Modelling.csv")
    df = pd.read_csv(path)
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)

    X = df.drop("Exited", axis=1)
    y = df["Exited"]
    return X, y
