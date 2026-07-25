"""Data loading and preprocessing for the fraud and churn datasets."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_fraud_data(path="data/creditcard.csv"):
    """Load the credit card transactions dataset and split into features/target."""
    df = pd.read_csv(path)
    X = df.drop(columns="Class", axis=1)
    y = df["Class"]
    return X, y


def load_churn_data(path="data/Churn_Modelling.csv"):
    """Load and preprocess the customer churn dataset.

    Drops identifier columns, encodes Gender, and one-hot encodes Geography.
    """
    df = pd.read_csv(path)
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)

    X = df.drop("Exited", axis=1)
    y = df["Exited"]
    return X, y
