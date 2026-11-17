"""Pilot: on nodules seen at >= 2 rounds, compare last-scan CNN / FMCIB scores with growth, and their combination
(logistic regression on [score, growth], participant-level 5-fold CV, same folds)."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, CSV, folds

df = pd.read_csv(CSV); df["vol"] = np.load(f"{H}/feats/auto_vol.npy")
df["cnn"] = np.load(f"{EXP}/preds/luna25_cv_oof.npy"); df["fm"] = np.load(f"{H}/feats/fmcib_oof_nested.npy")
df["date"] = pd.to_datetime(df.StudyDate.astype(str)); df = df.sort_values(["NoduleID", "date"])
g = df.groupby("NoduleID"); f, l = g.first(), g.last()
dt = (l.date - f.date).dt.days / 365.25; keep = (g.size() >= 2) & (dt > 0)
f, l, dt = f[keep], l[keep], dt[keep]
growth = ((np.log(l.vol + 1) - np.log(f.vol + 1)) / dt).values; y = l.label.values; pid = l.PatientID.values
lg = lambda p: np.log(p / (1 - p + 1e-6) + 1e-6)
res = {"n": len(y), "n_malig": int(y.sum()), "growth": roc_auc_score(y, growth)}
fo = folds(pid)
for k in ("cnn", "fm"):
    res[f"{k}_last"] = roc_auc_score(y, l[k].values)
    res[f"{k}_delta"] = roc_auc_score(y, l[k].values - f[k].values)
    X = np.c_[lg(l[k].values), lg(l[k].values) - lg(f[k].values), growth]; oof = np.zeros(len(y))
    for j in range(5):
        tr, te = fo != j, fo == j
        oof[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res[f"{k}_last+change+growth"] = roc_auc_score(y, oof)
print(json.dumps(res, indent=1)); json.dump(res, open(f"{H}/longi_results.json", "w"), indent=1)

# paired participant-level bootstrap of the gain from adding change + growth to the last-scan CNN score
X = np.c_[lg(l.cnn.values), lg(l.cnn.values) - lg(f.cnn.values), growth]; comb = np.zeros(len(y))
for j in range(5):
    tr, te = fo != j, fo == j
    comb[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
up = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in up}; rng = np.random.RandomState(0); d = []
for _ in range(2000):
    s = np.concatenate([ix[p] for p in rng.choice(up, len(up))])
    if y[s].min() == y[s].max(): continue
    d.append(roc_auc_score(y[s], comb[s]) - roc_auc_score(y[s], l.cnn.values[s]))
d = np.array(d); print(f"gain {np.mean(d):.3f} 95% CI [{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}], P(gain<=0)={np.mean(d <= 0):.4f}")
