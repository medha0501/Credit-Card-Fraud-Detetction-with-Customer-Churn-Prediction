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
- Modular, tested `src/` codebase — no more copy-pasted notebook cells
- CLI training script (`scripts/train.py`) that trains and saves both models in one run

---

## Project Structure

```
├── data/                    # Datasets (see Datasets section below)
├── src/
│   ├── data.py               # Loading + preprocessing for both datasets
│   ├── fraud_model.py        # Fraud model training/evaluation (with/without SMOTE)
│   ├── churn_model.py        # Churn model training/evaluation
│   ├── decision_engine.py    # Unified fraud + churn decision logic
│   └── visualize.py          # Confusion matrix / ROC / risk dashboard plotting
├── scripts/
│   └── train.py               # End-to-end training run, saves models to models/
├── notebooks/
│   └── exploration.ipynb      # EDA + demo notebook, built on top of src/
├── tests/
│   └── test_decision_engine.py
├── requirements.txt
└── LICENSE
```

---

## Setup

```bash
git clone <this-repo>
cd Credit-Card-Fraud-Detetction-with-Customer-Churn-Prediction
pip install -r requirements.txt
```

### Datasets

- `data/Churn_Modelling.csv` is included in the repo.
- `data/creditcard.csv` (the Kaggle "Credit Card Fraud Detection" dataset, ~150MB) is **not** committed — it's too large for a git repo. Download it from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` before training.

### Run

```bash
python scripts/train.py          # trains + evaluates both models, saves to models/
pytest tests/                    # runs the test suite
jupyter notebook notebooks/exploration.ipynb   # interactive EDA + demo
```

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

### Churn Prediction

- Logistic Regression Accuracy: **81.1%**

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

## Roadmap

- XGBoost model for churn prediction, benchmarked against the current Logistic Regression baseline
- Persisted model artifacts + a lightweight API for real-time scoring

---

## Release Notes

### v1.0.0

- Restructured the project from a single monolithic notebook into a modular `src/` package (`data`, `fraud_model`, `churn_model`, `decision_engine`, `visualize`)
- Removed duplicated fraud/churn training code that previously existed as near-identical notebook cells
- Added a CLI training entry point (`scripts/train.py`) and a test suite (`tests/`)
- Added `requirements.txt` and `.gitignore`
- Added `data/creditcard.csv` handling: excluded from git (150MB, exceeds practical repo size) with download instructions documented above, instead of being silently missing
- Replaced `main.ipynb` with a slimmer `notebooks/exploration.ipynb` that imports from `src/` instead of duplicating logic
- Corrected the tech stack / results sections to reflect what's actually implemented (Logistic Regression); XGBoost moved to Roadmap since it wasn't in the training code

---

## License

This project is licensed under the MIT License.
