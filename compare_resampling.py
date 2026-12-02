"""Compare resampling strategies for bank-account fraud detection.

Every strategy is fitted on the TRAINING split only and scored on the untouched
test split, using fraud-specific metrics (class 1 = fraud) rather than weighted
averages, which hide how little fraud imbalanced models actually catch.

Usage (from the repo root, after `git lfs pull`):
    python compare_resampling.py                       # fast set, 200k training rows
    python compare_resampling.py --train-rows 0        # use all training rows (slow)
    python compare_resampling.py --full                # also run the slow k-NN based methods

Outputs results.csv and results.md, sorted by PR-AUC.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42


def load(data_dir, train_rows):
    X_train = pd.read_csv(f"{data_dir}/X_train.csv")
    y_train = pd.read_csv(f"{data_dir}/y_train.csv").iloc[:, -1].astype(int)
    X_test = pd.read_csv(f"{data_dir}/X_test.csv")
    y_test = pd.read_csv(f"{data_dir}/y_test.csv").iloc[:, -1].astype(int)
    for X in (X_train, X_test):  # drop a saved index column if present
        X.drop(columns=[c for c in X.columns if c.startswith("Unnamed")], inplace=True)
    if train_rows and train_rows < len(X_train):  # stratified subsample keeps the fraud rate
        idx = (pd.concat([X_train, y_train.rename("y")], axis=1)
               .groupby("y", group_keys=False)
               .apply(lambda g: g.sample(frac=train_rows / len(X_train), random_state=SEED)).index)
        X_train, y_train = X_train.loc[idx], y_train.loc[idx]
    return X_train.reset_index(drop=True), y_train.reset_index(drop=True), X_test, y_test


def random_under(X, y):
    rng = np.random.RandomState(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keep = np.concatenate([pos, rng.choice(neg, size=len(pos), replace=False)])
    return X.iloc[keep], y.iloc[keep]


def random_over(X, y):
    rng = np.random.RandomState(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keep = np.concatenate([neg, rng.choice(pos, size=len(neg), replace=True)])
    return X.iloc[keep], y.iloc[keep]


def imblearn_strategies(full):
    """Library-based resamplers; skipped with a notice if imbalanced-learn is missing."""
    try:
        from imblearn.over_sampling import ADASYN, SMOTE
        from imblearn.combine import SMOTEENN, SMOTETomek
        from imblearn.under_sampling import NearMiss, TomekLinks
    except ImportError:
        print("imbalanced-learn not installed: skipping SMOTE / ADASYN / Tomek / NearMiss")
        return {}
    s = {"SMOTE": SMOTE(random_state=SEED), "ADASYN": ADASYN(random_state=SEED)}
    if full:
        s.update({"Tomek links": TomekLinks(), "NearMiss": NearMiss(),
                  "SMOTE + Tomek": SMOTETomek(random_state=SEED),
                  "SMOTE + ENN": SMOTEENN(random_state=SEED)})
    return s


def models(use_weights, pos_weight):
    m = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced" if use_weights else None)),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=SEED,
            class_weight="balanced_subsample" if use_weights else None),
    }
    try:
        import xgboost as xgb
        m["XGBoost"] = xgb.XGBClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                                         scale_pos_weight=pos_weight if use_weights else 1)
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        m["LightGBM"] = lgb.LGBMClassifier(n_estimators=200, random_state=SEED, verbose=-1,
                                           class_weight="balanced" if use_weights else None)
    except ImportError:
        pass
    return m


def score(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "pr_auc": average_precision_score(y_test, proba),
        "roc_auc": roc_auc_score(y_test, proba),
        "tpr_at_5pct_fpr": float(np.interp(0.05, fpr, tpr)),
        "recall_fraud": recall_score(y_test, pred, zero_division=0),
        "precision_fraud": precision_score(y_test, pred, zero_division=0),
        "f2_fraud": fbeta_score(y_test, pred, beta=2, zero_division=0),
        "fpr": float(((pred == 1) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--train-rows", type=int, default=200_000, help="0 = use all rows")
    ap.add_argument("--full", action="store_true", help="include slow k-NN based resamplers")
    a = ap.parse_args()

    X_tr, y_tr, X_te, y_te = load(a.data_dir, a.train_rows)
    print(f"train {X_tr.shape} fraud rate {y_tr.mean():.4%} | test {X_te.shape} fraud rate {y_te.mean():.4%}")
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    strategies = {"None (baseline)": ("data", None), "Class weights": ("weights", None),
                  "Random under-sampling": ("data", random_under),
                  "Random over-sampling": ("data", random_over)}
    for name, sampler in imblearn_strategies(a.full).items():
        strategies[name] = ("data", sampler)

    rows = []
    for sname, (kind, sampler) in strategies.items():
        if kind == "data" and sampler is not None:
            t0 = time.time()
            if callable(sampler):
                Xr, yr = sampler(X_tr, y_tr)
            else:
                Xr, yr = sampler.fit_resample(X_tr, y_tr)
                Xr, yr = pd.DataFrame(Xr, columns=X_tr.columns), pd.Series(yr)
            print(f"{sname}: resampled to {len(Xr):,} rows in {time.time()-t0:.0f}s")
        else:
            Xr, yr = X_tr, y_tr
        for mname, model in models(kind == "weights", pos_weight).items():
            t0 = time.time()
            model.fit(Xr, yr)
            res = score(model, X_te, y_te)
            res.update({"resampling": sname, "model": mname, "fit_seconds": round(time.time() - t0, 1)})
            rows.append(res)
            print(f"  {mname:20s} PR-AUC {res['pr_auc']:.4f}  TPR@5%FPR {res['tpr_at_5pct_fpr']:.3f}  recall {res['recall_fraud']:.3f}")

    cols = ["resampling", "model", "pr_auc", "roc_auc", "tpr_at_5pct_fpr",
            "recall_fraud", "precision_fraud", "f2_fraud", "fpr", "fit_seconds"]
    df = pd.DataFrame(rows)[cols].sort_values("pr_auc", ascending=False).round(4)
    df.to_csv("results.csv", index=False)
    with open("results.md", "w") as f:
        f.write(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    print("\nSaved results.csv and results.md")


if __name__ == "__main__":
    main()
