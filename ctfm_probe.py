"""Linear probe on CT-FM features (level-4, level-3, concat) with nested C, same folds; plus the multi-round combination."""
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, folds

mt = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = mt["label"].astype(int); pid = mt["pid"]; fo = folds(pid)
L4, L3 = np.load(f"{H}/feats/ctfm_luna25_l4.npy"), np.load(f"{H}/feats/ctfm_luna25_l3.npy")
Cs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
def nested(F):
    fit = lambda C, a, b: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(F[a], y[a]).predict_proba(F[b])[:, 1]
    oof = np.zeros(len(y)); ch = []
    for k in range(5):
        tr = np.where(fo != k)[0]; inner = folds(pid[tr], 4); best = None
        for C in Cs:
            p = np.zeros(len(tr))
            for j in range(4): p[inner == j] = fit(C, tr[inner != j], tr[inner == j])
            best = max(best or (0, C), (roc_auc_score(y[tr], p), C))
        ch.append(best[1]); oof[fo == k] = fit(best[1], tr, np.where(fo == k)[0])
    return roc_auc_score(y, oof), ch, oof
res = {}
for name, F in [("ctfm_l4", L4), ("ctfm_l3", L3), ("ctfm_l3l4", np.c_[L3, L4])]:
    a, ch, oof = nested(F); res[name] = {"auc": a, "C": ch}; np.save(f"{H}/feats/{name}_oof_nested.npy", oof); print(name, a, ch, flush=True)
json.dump(res, open(f"{H}/ctfm_results.json", "w"), indent=1)
