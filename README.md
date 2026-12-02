# Bank Account Fraud Detection (NeurIPS 2022 Dataset)

Detecting fraudulent bank-account applications on a highly imbalanced, one-million-row benchmark dataset. The project builds a reusable data-preparation and model-comparison pipeline, tracks every run with MLflow, and measures models on what matters for fraud (how much fraud they actually catch), not just overall accuracy.

**Dataset:** [Bank Account Fraud Dataset Suite (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), `Base.csv` variant: 1,000,000 applications, 31 features plus the target `fraud_bool`.

## Key finding so far

Only **1.10% of applications are fraudulent** (11,029 of 1,000,000). On the original, un-resampled data, eight standard classifiers reach **97.8% to 98.9% accuracy and a weighted F2 of 0.978 to 0.988**, yet most catch almost none of the fraud:

| Model | Fraud caught (recall on fraud) | False-positive rate |
|---|---|---|
| Logistic Regression | 0.0% | 0.000% |
| SVC | 0.0% | 0.000% |
| Random Forest | 0.3% | 0.001% |
| Gradient Boosting | 3.1% | 0.033% |
| XGBoost | 4.4% | 0.065% |
| LightGBM | 4.8% | 0.089% |
| AdaBoost | 6.0% | 0.079% |
| Decision Tree | 10.5% | 1.279% |

Accuracy and weighted scores look excellent because predicting "not fraud" for almost everything is right about 98.9% of the time. This is why the work focuses on imbalance-aware methods and fraud-specific metrics. (Source: `model_results.xlsx`, baseline run without resampling.)

## Resampling comparison results

Run with `compare_resampling.py` on a stratified 200,000-row sample of the training split (1.12% fraud) and scored on the full untouched test split (200,000 applications, 2,109 fraud cases). Models use default settings, a single random seed (42) and a 0.5 decision threshold.

| Model | Resampling | PR-AUC | Fraud caught at 5% FPR | Recall at 0.5 threshold | Precision at 0.5 threshold | False-positive rate at 0.5 threshold |
|---|---|---|---|---|---|---|
| Logistic Regression | None (baseline) | 0.126 | 50.1% | 1.2% | 53.1% | 0.01% |
| Logistic Regression | Random over-sampling | 0.121 | 49.2% | 77.8% | 4.2% | 18.86% |
| Logistic Regression | Class weights | 0.121 | 49.2% | 78.0% | 4.2% | 18.86% |
| Logistic Regression | Random under-sampling | 0.118 | 48.3% | 78.2% | 4.2% | 19.23% |
| Random Forest | None (baseline) | 0.114 | 45.3% | 0.1% | 50.0% | 0.00% |
| Random Forest | Random over-sampling | 0.096 | 45.2% | 0.6% | 30.0% | 0.01% |
| Random Forest | Random under-sampling | 0.094 | 46.4% | 78.3% | 3.9% | 20.46% |
| Random Forest | Class weights | 0.092 | 44.1% | 0.1% | 37.5% | 0.00% |

**What the results show**

1. **The baseline catches almost no fraud at the default threshold.** Logistic regression finds 1.2% of fraud and the random forest 0.05%, despite accuracy near 99%.
2. **Rebalancing moves the operating point; it does not improve the ranking.** Class weights, random over-sampling and random under-sampling lift recall at the 0.5 threshold to about 78%, but at roughly a 19% false-positive rate and 4% precision. PR-AUC and the share of fraud caught at 5% false positives stay the same or slip slightly (logistic regression PR-AUC 0.126 baseline versus 0.118 to 0.121 rebalanced). The better lever is choosing the decision threshold for the false-positive rate the business can tolerate.
3. **At a fixed 5% false-positive rate the best model catches about half of fraud** (logistic regression baseline, 50.1%).
4. **A simple model beat the default random forest on these ranking metrics** (PR-AUC 0.126 versus 0.114). The forest is untuned, so this is not a verdict on tree models.

**Caveats:** differences of about 0.01 PR-AUC come from one seed on a subsample and should not be over-read. SMOTE, ADASYN, XGBoost and LightGBM were not run here (the libraries were unavailable in the environment used); `python compare_resampling.py` runs them when `imbalanced-learn`, `xgboost` and `lightgbm` are installed. The full metric table is in `results.md`.

## What is in this repo

| File | Purpose |
|---|---|
| `eda.ipynb` | Sanity checks and exploration: no nulls or duplicates, class balance, age and employment-status distributions, summary statistics. |
| `one-hot-encoding.ipynb` | Groups rare categories (for example, employment status CC/CD/CE/CG into "other"), one-hot encodes categoricals, flags correlated features and creates the train/test split. |
| `classes.py` | Reusable pipeline: `DataPreparation` (cleaning, rare-category grouping, encoding, correlation filter, 80/20 split), `ModelTrainer` (trains and compares models, logs to MLflow, saves results to Excel) and `ModelTrainerWithBalance` (the same, across resampling methods). |
| `compare_resampling.py` | Standalone script that compares resampling strategies (none, class weights, random under/over-sampling, SMOTE, ADASYN, and with `--full` Tomek, NearMiss, SMOTE-Tomek, SMOTE-ENN) across Logistic Regression, Random Forest, XGBoost and LightGBM. Resampling is applied to the training split only. Reports fraud-class PR-AUC, ROC-AUC, TPR at 5% FPR, recall, precision, F2 and false-positive rate, and writes `results.md`. |
| `model_results.xlsx` | Baseline results for eight classifiers (plus two regression baselines) without resampling. |
| `summary_stats.csv`, `data/` | Summary statistics and train/test splits, stored with Git LFS. |

**Metrics tracked per run:** accuracy, precision, recall, F1, F2, false-positive rate, false-negative rate, true-positive rate and true-negative rate, all logged to MLflow.

**Resampling methods implemented for comparison** (`ModelTrainerWithBalance`): under-sampling (random, Edited Nearest Neighbours, Repeated ENN, AllKNN, Instance Hardness Threshold, NearMiss, Tomek Links), over-sampling (random, SMOTE, SMOTEN, ADASYN, KMeans-SMOTE) and combined methods (SMOTE-Tomek, SMOTE-ENN).

## Status and next steps

- [x] Exploration and data preparation pipeline
- [x] Baseline model comparison with MLflow tracking
- [x] Resampling comparison code (a missing-comma bug in the technique list was fixed; see the commit history)
- [x] Resampling comparison for logistic regression and random forest (see results above)
- [ ] Run the SMOTE / ADASYN / XGBoost / LightGBM part of `compare_resampling.py` and add it to the table
- [ ] Add PR-AUC (average precision) and per-class recall as the headline metrics
- [ ] Hyperparameter tuning of the best model (for example with Optuna)
- [ ] Explainability with SHAP
- [ ] Serve the final model through an API and containerise it with Docker

## Running it

```bash
git clone https://github.com/AyaTant/Fraud-detection-project.git
cd Fraud-detection-project
git lfs pull                      # fetch the stored data splits
pip install -r requirements.txt
jupyter notebook                  # run eda.ipynb, then one-hot-encoding.ipynb
python compare_resampling.py      # resampling comparison -> results.csv, results.md
```

`Base.csv` is not stored in the repository; download it from Kaggle (link above) and place it in `data/` before running the notebooks.
