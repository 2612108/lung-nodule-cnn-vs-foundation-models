"""Automatic nodule size from the 1 mm 64^3 crops: threshold at -400 HU, largest inscribed ball near the
crop centre (Euclidean distance transform), diameter = 2r.
Gives a size-only baseline and, for nodules seen at >= 2 rounds, growth (volume change per year)."""
import numpy as np, pandas as pd, json
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, CSV

R = np.load(f"{H}/feats/raw64_1mm_luna25.npy", mmap_mode="r")
ball = ndi.generate_binary_structure(3, 1); c = np.array([32, 32, 32])
dist = np.sqrt(((np.indices((64, 64, 64)).T - c) ** 2).sum(-1)).T

def vol(a):
    # equivalent volume of the largest ball inside the solid mask within 5 mm of the centre: robust to leakage
    # into vessels and the chest wall, which inflated the connected-component volume
    e = ndi.distance_transform_edt(a > -400)
    r = e[dist <= 5].max()
    return float(4 / 3 * np.pi * r ** 3)

V = np.array([vol(R[i]) for i in range(len(R))]); D = np.cbrt(6 * V / np.pi)
df = pd.read_csv(CSV); y = df.label.values
res = {"size_auc": roc_auc_score(y, D), "median_diam_mm_benign": float(np.median(D[y == 0])),
       "median_diam_mm_malig": float(np.median(D[y == 1])), "zero_vol_frac": float((V == 0).mean())}
df["vol"] = V; df["date"] = pd.to_datetime(df.StudyDate.astype(str))
df = df.sort_values(["NoduleID", "date"]); g = df.groupby("NoduleID")
first, last = g.first(), g.last(); multi = g.size() >= 2
dt = (last.date - first.date).dt.days / 365.25
growth = (np.log(last.vol + 1) - np.log(first.vol + 1)) / dt.replace(0, np.nan)
mm = multi & dt.gt(0)
res["n_multi"] = int(mm.sum()); res["n_multi_malig"] = int(last.label[mm].sum())
res["last_size_auc_multi"] = roc_auc_score(last.label[mm], np.cbrt(last.vol[mm]))
res["growth_auc_multi"] = roc_auc_score(last.label[mm], growth[mm])
np.save(f"{H}/feats/auto_vol.npy", V); print(json.dumps(res, indent=1)); json.dump(res, open(f"{H}/size_results.json", "w"), indent=1)
