"""Customer churn model: training and evaluation."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def train_churn_model(X, y, test_size=0.2, random_state=42):
    """Train a logistic regression churn model on scaled features."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(solver="liblinear")
    model.fit(X_train, y_train)

    return model, scaler, (X_train, X_test, y_train, y_test)


def evaluate_churn_model(model, X_test, y_test):
    """Return classification report, confusion matrix, and ROC-AUC for a churn model."""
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
