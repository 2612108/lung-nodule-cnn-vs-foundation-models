"""Failure analysis on the independent NLST cohort (CLAIM item 39): confusion matrices at the threshold transferred from
LUNA25 (90% sensitivity in cross-validation) and Figure S1 with the most confident false negatives / false positives of the CNN.
Writes failures.json and manuscript/figures/Figure_S1.{tif,eps,png,pdf}."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_stats import H, EXP, save

m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int)
oof = {"CNN": np.mean([np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")], 0),
       "FMCIB frozen": np.load(f"{H}/feats/fmcib_oof_nested.npy")}
thr = {k: float(np.quantile(s[y == 1], 0.10)) for k, s in oof.items()}
M = pd.read_csv(f"{H}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{H}/feats/nlst_scores.npz")
key = {"CNN": "CNN", "FMCIB frozen": "FMCIB frozen + LR"}
pre = pd.read_csv(f"{H}/feats/nlst_meta_time.csv").prediag.values
ind = ((M.label >= 0) & ~M.in_luna25).values & ~pre; yy = M.label.values.astype(int)
out = {}
for k in key:
    s = Z[key[k]]; pos = s >= thr[k]
    out[k] = dict(threshold=thr[k], TP=int((pos & (yy == 1) & ind).sum()), FN=int((~pos & (yy == 1) & ind).sum()),
                  FP=int((pos & (yy == 0) & ind).sum()), TN=int((~pos & (yy == 0) & ind).sum()))
s = Z["CNN"]; dia = Z["Size (automatic)"]
fn = M.index[ind & (yy == 1) & (s < thr["CNN"])]; fp = M.index[ind & (yy == 0) & (s >= thr["CNN"])]
fn = fn[np.argsort(s[fn])][:4]; fp = fp[np.argsort(-s[fp])][:4]
# characteristics of the errors
out["FN_size_median_mm"] = float(np.median(dia[M.index[ind & (yy == 1) & (s < thr["CNN"])]]))
out["TP_size_median_mm"] = float(np.median(dia[M.index[ind & (yy == 1) & (s >= thr["CNN"])]]))
out["FN_by_source"] = M.loc[ind & (yy == 1) & (s < thr["CNN"]), "source"].value_counts().to_dict()
out["FP_size_median_mm"] = float(np.median(dia[M.index[ind & (yy == 0) & (s >= thr["CNN"])]]))
out["TN_size_median_mm"] = float(np.median(dia[M.index[ind & (yy == 0) & (s < thr["CNN"])]]))
json.dump(out, open(f"{H}/failures.json", "w"), indent=1); print(json.dumps(out, indent=1))

X = np.load(f"{H}/feats/nlst_cnn.npy", mmap_mode="r")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.7))
src = {"lidc_annot_nlst501": "LIDC-protocol", "nlst_sybil": "NLST-Sybil", "nlstseg": "NLSTSeg"}
for row, (idx, lab) in enumerate(((fn, "False negative"), (fp, "False positive"))):
    for j, i in enumerate(idx):
        a = axs[row, j]; im = np.asarray(X[i][32, 12:52, 12:52], np.float32)  # axial slice through the centre, 40 x 40 mm
        a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{lab}\nscore {s[i]:.2f}, {dia[i]:.0f} mm, {src[M.source[i]]}", fontsize=6.5)
        a.plot([3, 13], [36.5, 36.5], color="white", lw=1.2)  # 10-mm scale bar
for a in axs.ravel(): [sp.set_visible(False) for sp in a.spines.values()]
fig.tight_layout(h_pad=1.6); save(fig, "Figure_S1")
