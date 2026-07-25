"""Fraud detection model: training and evaluation, with optional SMOTE balancing."""

from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split


def train_fraud_model(X, y, use_smote=True, test_size=0.3, random_state=42):
    """Train a logistic regression fraud model.

    If use_smote is True, the data is balanced with SMOTE before the
    train/test split (matches the original notebook's "newly detected" model).
    """
    if use_smote:
        sm = SMOTE(random_state=random_state)
        X, y = sm.fit_resample(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(max_iter=1000, solver="liblinear")
    model.fit(X_train, y_train)

    return model, (X_train, X_test, y_train, y_test)


def evaluate_fraud_model(model, X_test, y_test):
    """Return classification report, confusion matrix, and ROC-AUC for a fraud model."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    return {
        "report": classification_report(y_test, preds),
        "confusion_matrix": confusion_matrix(y_test, preds),
        "fpr": fpr,
        "tpr": tpr,
        "auc": roc_auc,
    }
