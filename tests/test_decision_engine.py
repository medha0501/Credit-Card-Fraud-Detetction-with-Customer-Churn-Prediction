import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.decision_engine import decide


def test_hard_block_on_high_fraud():
    action, _ = decide(fraud_prob=0.9, churn_prob=0.1)
    assert action == "HARD_BLOCK"


def test_smart_mfa_on_moderate_fraud_and_high_churn():
    action, _ = decide(fraud_prob=0.5, churn_prob=0.7)
    assert action == "SMART_MFA"


def test_approve_and_reward_on_high_churn_only():
    action, _ = decide(fraud_prob=0.1, churn_prob=0.8)
    assert action == "APPROVE_AND_REWARD"


def test_auto_approve_on_low_risk():
    action, _ = decide(fraud_prob=0.1, churn_prob=0.1)
    assert action == "AUTO_APPROVE"
