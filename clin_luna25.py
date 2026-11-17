"""Clinical branch on LUNA25: LUNA25 participants are NLST participants, so the public NLST clinical table
(IDC nlst_prsn) joins on PatientID. Features: age, sex, smoking status (current/former), race.
Outcome columns of nlst_prsn are never used as features. Same participant folds as the CIBM CNN."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, folds

m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"].astype(str)
p = pd.read_csv("/home/smart/nlst/clinical/nlst_prsn.csv", low_memory=False); p.index = p.pid.astype(str)
q = p.reindex(pid); print("matched", q.pid.notna().mean())
cnn = np.load(f"{EXP}/preds/luna25_cv_oof.npy"); lg = np.log(cnn / (1 - cnn + 1e-6) + 1e-6)
C = np.c_[m["age"].astype(float), (m["sex"] == "Male").astype(float), q.cigsmok.fillna(0.5).astype(float), (q.race.astype(float) == 1).astype(float)]
fo = folds(pid); res = {}
def cv(X):
    o = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        o[te] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o
S = {"CNN": cnn, "Clinical (age, sex, smoking, race)": cv(C), "Smoking only": cv(C[:, 2:3]), "CNN + clinical": cv(np.c_[lg, C])}
res = {k: roc_auc_score(y, v) for k, v in S.items()}
res["smoking_rate_malig_vs_benign"] = [float(C[y == 1, 2].mean()), float(C[y == 0, 2].mean())]
up = np.unique(pid); ix = {u: np.where(pid == u)[0] for u in up}; rng = np.random.RandomState(0); D = []
for _ in range(2000):
    s = np.concatenate([ix[u] for u in rng.choice(up, len(up))]); D.append(roc_auc_score(y[s], S["CNN + clinical"][s]) - roc_auc_score(y[s], cnn[s]))
res["gain_ci"] = [float(np.mean(D)), *np.percentile(D, [2.5, 97.5]).tolist()]
print(json.dumps(res, indent=1)); json.dump(res, open(f"{H}/clin_luna25.json", "w"), indent=1)
