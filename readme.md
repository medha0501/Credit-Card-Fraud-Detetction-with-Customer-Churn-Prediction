# Credit Card Fraud Detection with Churn Rate Prediction

A machine learning-based financial risk management system that combines **credit card fraud detection** and **customer churn prediction** into a unified decision framework. Unlike traditional approaches that address these tasks independently, this project integrates both predictions to enable smarter, context-aware decisions that improve security while enhancing customer retention.

---

## Features

- Credit card fraud detection using machine learning
- Customer churn prediction using behavioral data
- Handles class imbalance using **SMOTE**
- Performance evaluation using Accuracy, ROC-AUC, and Confusion Matrix
- Unified decision engine combining fraud and churn probabilities
- Context-aware actions for improved fraud prevention and customer experience

---

## Methodology

1. Data preprocessing and feature scaling
2. Handling imbalanced fraud data using SMOTE
3. Training fraud detection and churn prediction models
4. Evaluating model performance using standard classification metrics
5. Combining predictions through a unified decision framework

---

## Tech Stack

- Python
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Imbalanced-learn (SMOTE)

---

## Decision Framework

The system evaluates two probabilities:

- **Fraud Probability (FP)**
- **Churn Probability (CP)**

Based on these scores, the system recommends actions such as:

- Hard Block
- Smart Multi-Factor Authentication
- Approve & Reward
- Auto-Approve

---

## Results

### Fraud Detection

- Improved fraud detection using SMOTE-balanced data
- Significant increase in recall
- ROC-AUC improved compared to the baseline model

---

### Churn Prediction

- Logistic Regression Accuracy: **81.1%**
- Increased XGBoost Accuracy: **89.7%**

---

## Proposed Framework

The proposed framework integrates fraud detection and churn prediction into a single financial risk management system.


---

## Novelty

- Integrates fraud detection and churn prediction into a unified decision engine.
- Enables adaptive transaction decisions instead of simple approve/block logic.
- Balances fraud prevention with customer retention for improved user experience.

---

## Applications

- Banking
- Credit Card Fraud Detection
- FinTech
- Digital Payment Systems
- Customer Risk Analytics

---

## License

This project is licensed under the MIT License.