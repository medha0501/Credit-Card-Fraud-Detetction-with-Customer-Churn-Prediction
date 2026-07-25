"""Plotting helpers for model evaluation and the risk dashboard."""

import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, title, ax=None, cmap="Blues", normalize=False):
    ax = ax or plt.gca()
    data = cm / cm.sum() if normalize else cm
    fmt = ".2%" if normalize else "d"
    sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, ax=ax)
    ax.set_title(title)
    return ax


def plot_roc_curve(fpr, tpr, roc_auc, title, ax=None, color="crimson"):
    ax = ax or plt.gca()
    ax.plot(fpr, tpr, color=color, lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_risk_dashboard(fraud_prob, churn_prob):
    """Bar chart of fraud vs. churn risk for a single scored transaction/customer."""
    labels = ["Fraud (Security Risk)", "Churn (Retention Risk)"]
    plt.figure(figsize=(8, 4))
    sns.barplot(
        x=labels,
        y=[fraud_prob, churn_prob],
        hue=labels,
        palette="magma",
        legend=False,
    )
    plt.axhline(0.5, color="black", linestyle="--")
    plt.title("Real-Time Financial Risk Dashboard")
    plt.ylim(0, 1)
    plt.show()
