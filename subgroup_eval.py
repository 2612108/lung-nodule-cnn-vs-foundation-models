"""Subgroup comparison on the 1,603 longitudinal nodules: CNN last scan, late fusion, learned Siamese model.
Paired participant-level bootstrap of (ours - late fusion) within each subgroup."""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, folds

Z = np.load(f"{H}/feats/longi_oof.npz", allow_pickle=True); y, pid, ic, ip = Z["y"], Z["pid"], Z["ic"], Z["ip"]
cnn = np.load(f"{EXP}/preds/luna25_cv_oof.npy"); vol = np.load(f"{H}/feats/auto_vol.npy")
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); d = pd.to_datetime(m["date"].astype(str))
dt = np.array((d[ic] - d[ip]).days) / 365.25; growth = (np.log(vol[ic] + 1) - np.log(vol[ip] + 1)) / dt
diam = (6 * vol[ic] / np.pi) ** (1 / 3)
lg = lambda p: np.log(p / (1 - p + 1e-6) + 1e-6)
fo = folds(pid); X = np.c_[lg(cnn[ic]), lg(cnn[ic]) - lg(cnn[ip]), growth]; lf = np.zeros(len(y))
for k in range(5):
    tr, te = fo != k, fo == k
    lf[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
S = {"CNN last": cnn[ic], "Late fusion": lf, "Ours": Z["ens"]}
vdt = np.log(2) / np.maximum(growth, 1e-6) * 365.25  # volume doubling time, days
G = {"All": np.ones(len(y), bool), "Diameter < 6 mm": diam < 6, "Diameter 6-8 mm": (diam >= 6) & (diam < 8),
     "Diameter >= 8 mm": diam >= 8, "Interval <= 1.2 y": dt <= 1.2, "Interval > 1.2 y": dt > 1.2,
     "No growth (VDT > 600 d or shrinking)": vdt > 600, "Growing (VDT <= 600 d)": vdt <= 600}
rng = np.random.RandomState(0); out = {}
for g, mask in G.items():
    yy, pp = y[mask], pid[mask]; r = dict(n=int(mask.sum()), n_malig=int(yy.sum()))
    if yy.min() == yy.max() or yy.sum() < 5: out[g] = r; continue
    r.update({k: round(roc_auc_score(yy, v[mask]), 3) for k, v in S.items()})
    up = np.unique(pp); ix = {p: np.where(pp == p)[0] for p in up}; D = []
    for _ in range(2000):
        s = np.concatenate([ix[p] for p in rng.choice(up, len(up))])
        if yy[s].min() == yy[s].max(): continue
        D.append(roc_auc_score(yy[s], S["Ours"][mask][s]) - roc_auc_score(yy[s], lf[mask][s]))
    D = np.array(D); r["ours-lf"] = [round(float(np.mean(D)), 3), *np.round(np.percentile(D, [2.5, 97.5]), 3).tolist(),
                                     round(float(2 * min((D <= 0).mean(), (D >= 0).mean())), 3)]
    out[g] = r; print(g, r, flush=True)
json.dump(out, open(f"{H}/subgroup_eval.json", "w"), indent=1)
