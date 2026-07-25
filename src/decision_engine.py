"""Unified fraud/churn decision engine.

Combines a fraud probability and a churn probability into a single
context-aware action, instead of treating fraud and retention as
independent decisions.
"""


def decide(fraud_prob, churn_prob):
    """Map (fraud probability, churn probability) to a recommended action."""
    if fraud_prob > 0.85:
        return "HARD_BLOCK", "Fraud detected."
    elif fraud_prob > 0.4 and churn_prob > 0.6:
        return "SMART_MFA", "High churn risk; do not block, use SMS-OTP."
    elif churn_prob > 0.7:
        return "APPROVE_AND_REWARD", "User is safe but unhappy."
    else:
        return "AUTO_APPROVE", "No significant fraud or churn risk detected."


def get_probabilities(fraud_model, churn_model, transaction_row, customer_row):
    """Score a single transaction/customer pair with the fraud and churn models."""
    fraud_prob = fraud_model.predict_proba([transaction_row])[0][1]
    churn_prob = churn_model.predict_proba([customer_row])[0][1]
    return fraud_prob, churn_prob


def unified_decision(fraud_model, churn_model, transaction_row, customer_row):
    """Score a transaction/customer pair and return the recommended action."""
    fraud_prob, churn_prob = get_probabilities(
        fraud_model, churn_model, transaction_row, customer_row
    )
    action, reason = decide(fraud_prob, churn_prob)
    return {
        "fraud_probability": fraud_prob,
        "churn_probability": churn_prob,
        "action": action,
        "reason": reason,
    }
