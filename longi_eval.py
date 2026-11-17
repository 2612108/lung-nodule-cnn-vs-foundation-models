"""Compare the learned longitudinal model with single-scan and simple longitudinal baselines on the same nodules
(first and last round of each LUNA25 nodule seen at >= 2 rounds), with a paired participant-level bootstrap."""
import json, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, folds

tag = sys.argv[1] if len(sys.argv) > 1 else "longi"
Z = np.load(f"{H}/feats/{tag}_oof.npz", allow_pickle=True)
y, pid, ic, ip = Z["y"], Z["pid"], Z["ic"], Z["ip"]
cnn = np.load(f"{EXP}/preds/luna25_cv_oof.npy"); vol = np.load(f"{H}/feats/auto_vol.npy")
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); d = pd.to_datetime(m["date"].astype(str))
dt = np.array((d[ic] - d[ip]).days) / 365.25
growth = (np.log(vol[ic] + 1) - np.log(vol[ip] + 1)) / dt
lg = lambda p: np.log(p / (1 - p + 1e-6) + 1e-6)
S = {"Growth only (auto volume)": growth, "CNN, last scan": cnn[ic], "CNN, first scan": cnn[ip]}
# simple late fusion (logistic regression on last-scan score, score change and growth), same participant folds
fo = folds(pid); X = np.c_[lg(cnn[ic]), lg(cnn[ic]) - lg(cnn[ip]), growth]; comb = np.zeros(len(y))
for k in range(5):
    tr, te = fo != k, fo == k
    comb[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
S["Late fusion: CNN + change + growth"] = comb
S["Learned longitudinal model (ours)"] = Z["ens"]
res = {k: roc_auc_score(y, v) for k, v in S.items()}
res["ours, per seed"] = [roc_auc_score(y, s) for s in Z["seeds"]]

up = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in up}; rng = np.random.RandomState(0); B = []
for _ in range(2000):
    s = np.concatenate([ix[p] for p in rng.choice(up, len(up))])
    if y[s].min() == y[s].max(): continue
    B.append({k: roc_auc_score(y[s], v[s]) for k, v in S.items()})
B = pd.DataFrame(B); ours = "Learned longitudinal model (ours)"
ci = {k: [float(B[k].quantile(0.025)), float(B[k].quantile(0.975))] for k in S}
diff = {}
for k in S:
    if k == ours: continue
    dd = B[ours] - B[k]; diff[k] = dict(d=float(res[ours] - res[k]), ci=[float(dd.quantile(0.025)), float(dd.quantile(0.975))], p=float(2 * min((dd <= 0).mean(), (dd >= 0).mean())))
out = dict(n=int(len(y)), n_malig=int(y.sum()), auc=res, ci=ci, ours_minus=diff)
print(json.dumps(out, indent=1)); json.dump(out, open(f"{H}/{tag}_eval.json", "w"), indent=1)
