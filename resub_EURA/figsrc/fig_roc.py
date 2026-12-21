"""Figure 3: ROC curves of the primary comparison (compact CNN vs fully fine-tuned FMCIB and CT-FM) with the best frozen configuration of
each foundation model (chosen by LUNA25 out-of-fold AUROC, rev_primary.json) and automatic size; panel d adds the Brock model and the
radiologist diameter. Every line has its own colour, dash pattern and marker (grayscale-readable).
Reads the saved predictions only. Writes figures/Figure_3.*"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
from sklearn.metrics import roc_curve, roc_auc_score
EXP = os.path.expanduser("~/paper_pathology/exp")
sig = lambda x: 1 / (1 + np.exp(-x))
STY = {"Compact CNN": ("#2a78d6", "-", "o", 2.0), "FMCIB fully fine-tuned": ("#d9622b", "-", "s", 1.3), "CT-FM fully fine-tuned": ("#1a8a5f", "-", "^", 1.3),
       "FMCIB frozen, best": ("#d9622b", (0, (5, 2)), "D", 1.1), "CT-FM frozen, best": ("#1a8a5f", (0, (5, 2)), "v", 1.1),
       "Size (automatic)": ("#555555", (0, (1, 1.2)), "x", 1.2), "Brock model": ("#111111", (0, (6, 2, 1, 2)), "P", 1.4),
       "Diameter (NLST radiologist)": ("#7a3b8f", (0, (3, 1.5)), "*", 1.3)}
PRJ = json.load(open(f"{P}/revision_EURA/results/rev_primary.json")); PD = f"{P}/revision_EURA/preds"
FILE = {"FMCIB frozen, 32 mm": "G3a_fmcib_off32", "FMCIB frozen, 50 mm": "G3a_fmcib_off50", "FMCIB frozen, 64 mm": "G3a_fmcib_off64",
        "FMCIB frozen, augmented features": "G3b_fmcib_aug8", "CT-FM frozen, 32 mm": "G3a_ctfm_32", "CT-FM frozen, 48 mm": "G3a_ctfm_48",
        "CT-FM frozen, augmented features": "G3b_ctfm_aug8"}
def best(fm):
    k = PRJ["selection_frozen_best"][fm]["chosen"]; assert k in FILE, k  # the original configuration is never the best one here
    return np.load(f"{PD}/{FILE[k]}_oof.npy"), np.load(f"{PD}/{FILE[k]}_nlst.npy")
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int)
fb, cb = best("FMCIB"), best("CT-FM")
L = {"Compact CNN": np.mean([np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")], 0),
     "FMCIB fully fine-tuned": np.load(f"{PD}/G9_fmcib_full32_ens_oof.npy"), "CT-FM fully fine-tuned": np.load(f"{PD}/G9_ctfm_full32_ens_oof.npy"),
     "FMCIB frozen, best": fb[0], "CT-FM frozen, best": cb[0], "Size (automatic)": np.cbrt(np.load(f"{P}/feats/auto_vol.npy"))}
M = pd.read_csv(f"{P}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{P}/feats/nlst_scores.npz")
pre = pd.read_csv(f"{P}/feats/nlst_meta_time.csv").prediag.values
NS = {"Compact CNN": Z["CNN"], "FMCIB fully fine-tuned": np.load(f"{PD}/G9_fmcib_full32_ens_nlst.npy"), "CT-FM fully fine-tuned": np.load(f"{PD}/G9_ctfm_full32_ens_nlst.npy"),
      "FMCIB frozen, best": fb[1], "CT-FM frozen, best": cb[1], "Size (automatic)": Z["Size (automatic)"]}
ind = (M.label.values >= 0) & ~pre & ~M.in_luna25.values; lidc = ind & (M.source == "lidc_annot_nlst501").values
B = M[["aid"]].merge(pd.read_csv(f"{P}/feats/nlst_brock.csv"), on="aid", how="left")
bm = B.matched.fillna(False).values.astype(bool) & np.isfinite(B.brock.values.astype(float)); selb = ind & bm
SB = {k: NS[k][selb] for k in ("Compact CNN", "FMCIB fully fine-tuned", "CT-FM fully fine-tuned")}; SB["Brock model"] = B.brock.values[selb]
SB["Diameter (NLST radiologist)"] = B.size_mm.values[selb]
# consistency with the scored JSON
assert abs(roc_auc_score(M.label.values[ind], NS["CT-FM fully fine-tuned"][ind]) - PRJ["nlst_independent"]["CT-FM fully fine-tuned"]["auc"]) < 1e-9
assert abs(roc_auc_score(y, L["FMCIB frozen, best"]) - PRJ["luna25"]["FMCIB frozen, best"]["auc"]) < 1e-9
assert abs(roc_auc_score(M.label.values[selb], SB["Brock model"]) - PRJ["linked"]["Brock model"]["auc"]) < 1e-9
LAB = {"FMCIB frozen, best": "FMCIB frozen (" + PRJ["selection_frozen_best"]["FMCIB"]["chosen"].split(", ", 1)[1] + ")",
       "CT-FM frozen, best": "CT-FM frozen (" + PRJ["selection_frozen_best"]["CT-FM"]["chosen"].split(", ", 1)[1] + ")"}


def panel(ax, yy, S, title):
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=0.8, ls=(0, (1, 2)), zorder=0)
    for k, s in S.items():
        fpr, tpr, _ = roc_curve(yy, s); c, ls, mk, lw = STY[k]
        idx = [int(np.searchsorted(fpr, q)) for q in (0.05, 0.15, 0.3, 0.5, 0.75)]
        ax.plot(fpr, tpr, color=c, ls=ls, lw=lw, label=LAB.get(k, k), marker=mk, markevery=[min(i, len(fpr) - 1) for i in idx], ms=4.2,
                mfc="white" if "frozen" in k or k == "Size (automatic)" else c, mew=1.0, zorder=3 if k == "Compact CNN" else 2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(color="#eeeeee", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]


fig, axs = plt.subplots(2, 2, figsize=(6.2, 6.6)); axs = axs.ravel()
panel(axs[0], y, L, "a  LUNA25 cross-validation")
panel(axs[1], M.label.values[ind].astype(int), {k: v[ind] for k, v in NS.items()}, "b  NLST independent cohort")
panel(axs[2], M.label.values[lidc].astype(int), {k: v[lidc] for k, v in NS.items()}, "c  NLST LIDC-protocol subset")
panel(axs[3], M.label.values[selb].astype(int), SB, "d  Nodules linked to NLST radiologist records")
for a in (axs[1], axs[3]): a.set_ylabel("")
for a in axs[:2]: a.set_xlabel("")
h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[3].get_legend_handles_labels()
for hh, ll in zip(h2, l2):
    if ll not in l: h.append(hh); l.append(ll)
from matplotlib.lines import Line2D
h.append(Line2D([], [], color="#c8c8c8", lw=0.8, ls=(0, (1, 2)))); l.append("Chance")
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=3.2)
fig.tight_layout(w_pad=1.0, h_pad=1.2, rect=(0, 0.1, 1, 1)); save(fig, "Figure_3")
