"""Fraud detection on PaySim using only information available before each transaction.
Trains LightGBM on account history; blends in TGAT scores if tgat_scores.csv (row,score) covers validation and test.
Usage: python train.py paysim.csv"""
import json, sys, pathlib
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, precision_score, recall_score, f1_score

df = pd.read_csv(sys.argv[1], usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"])
df = df.sort_values("step", kind="stable")

X = pd.DataFrame(index=df.index)
X["amount"] = df.amount
X["hour"] = df.step % 24
X["type"] = df.type.astype("category").cat.codes
for col, p in (("nameOrig", "src"), ("nameDest", "dst")):
    g = df.groupby(col, sort=False)
    n = g.cumcount()
    total = g.amount.cumsum() - df.amount
    X[f"{p}_count"] = n
    X[f"{p}_total"] = total
    X[f"{p}_ratio"] = df.amount / (total / n.replace(0, np.nan))
    X[f"{p}_gap"] = df.step - g.step.shift()
seen = df.groupby(["nameOrig", "nameDest"], sort=False).cumcount()
X["pair_count"] = seen

a, b = 323, 378
tr, va, te = df.step <= a, (df.step > a) & (df.step <= b), df.step > b
y = df.isFraud

model = lgb.train(
    {"objective": "binary", "metric": "average_precision", "learning_rate": 0.02, "num_leaves": 31,
     "min_data_in_leaf": 200, "feature_fraction": 0.8, "lambda_l2": 5.0, "seed": 42, "verbosity": -1},
    lgb.Dataset(X[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(X[va], y[va])],
    callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)])

pv, pt = model.predict(X[va]), model.predict(X[te])
runs = {"LightGBM": (pv, pt)}

if pathlib.Path("tgat_scores.csv").exists():
    s = pd.read_csv("tgat_scores.csv").set_index("row").score
    sv, st = s.reindex(df.index[va]).values, s.reindex(df.index[te]).values
    if np.isnan(sv).any() or np.isnan(st).any():
        print("tgat_scores.csv does not cover every validation and test row; skipping blend")
    else:
        blend = LogisticRegression().fit(np.c_[pv, sv], y[va])
        runs["TGAT"] = (sv, st)
        runs["Hybrid"] = (blend.predict_proba(np.c_[pv, sv])[:, 1], blend.predict_proba(np.c_[pt, st])[:, 1])

report = {}
for name, (v, t) in runs.items():
    prec, rec, thr = precision_recall_curve(y[va], v)
    cut = thr[np.argmax(2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12))]
    hit = t >= cut
    report[name] = {k: round(float(x), 4) for k, x in {
        "pr_auc": average_precision_score(y[te], t), "roc_auc": roc_auc_score(y[te], t),
        "precision": precision_score(y[te], hit, zero_division=0), "recall": recall_score(y[te], hit),
        "f1": f1_score(y[te], hit), "threshold": cut}.items()}

model.save_model("fraud_model.txt")
pathlib.Path("metrics.json").write_text(json.dumps(report, indent=2))
print(f"test rows {te.sum()}, frauds {y[te].sum()}")
print(pd.DataFrame(report).T)
