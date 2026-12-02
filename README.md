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

## What is in this repo

| File | Purpose |
|---|---|
| `eda.ipynb` | Sanity checks and exploration: no nulls or duplicates, class balance, age and employment-status distributions, summary statistics. |
| `one-hot-encoding.ipynb` | Groups rare categories (for example, employment status CC/CD/CE/CG into "other"), one-hot encodes categoricals, flags correlated features and creates the train/test split. |
| `classes.py` | Reusable pipeline: `DataPreparation` (cleaning, rare-category grouping, encoding, correlation filter, 80/20 split), `ModelTrainer` (trains and compares models, logs to MLflow, saves results to Excel) and `ModelTrainerWithBalance` (the same, across resampling methods). |
| `compare_resampling.py` | Standalone script that compares resampling strategies (none, class weights, random under/over-sampling, SMOTE, ADASYN, and with `--full` Tomek, NearMiss, SMOTE-Tomek, SMOTE-ENN) across Logistic Regression, Random Forest, XGBoost and LightGBM. Resampling is applied to the training split only. Reports fraud-class PR-AUC, ROC-AUC, TPR at 5% FPR, recall, precision, F2 and false-positive rate, and writes `results.csv` and `results.md`. |
| `model_results.xlsx` | Baseline results for eight classifiers (plus two regression baselines) without resampling. |
| `summary_stats.csv`, `data/` | Summary statistics and train/test splits, stored with Git LFS. |

**Metrics tracked per run:** accuracy, precision, recall, F1, F2, false-positive rate, false-negative rate, true-positive rate and true-negative rate, all logged to MLflow.

**Resampling methods implemented for comparison** (`ModelTrainerWithBalance`): under-sampling (random, Edited Nearest Neighbours, Repeated ENN, AllKNN, Instance Hardness Threshold, NearMiss, Tomek Links), over-sampling (random, SMOTE, SMOTEN, ADASYN, KMeans-SMOTE) and combined methods (SMOTE-Tomek, SMOTE-ENN).

## Status and next steps

- [x] Exploration and data preparation pipeline
- [x] Baseline model comparison with MLflow tracking
- [x] Resampling comparison code (a missing-comma bug in the technique list was fixed; see the commit history)
- [ ] Run `python compare_resampling.py` and publish the results table here (script ready, results pending)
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
