"""Figure 3: ROC curves (data as in the submitted Fig. 2, restyled after review: every line has its own colour, dash pattern and
marker so it stays readable in grayscale; the chance diagonal is a light dotted line; the radiologist diameter is dark and dashed).
Reads the saved predictions only. Writes figures/Figure_3.*"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
from sklearn.metrics import roc_curve, roc_auc_score
EXP = os.path.expanduser("~/paper_pathology/exp")
sig = lambda x: 1 / (1 + np.exp(-x))
STY = {"Compact CNN": ("#2a78d6", "-", "o", 2.0), "FMCIB frozen": ("#d9622b", "-", "s", 1.2), "FMCIB fine-tuned": ("#d9622b", (0, (5, 2)), "D", 1.2),
       "CT-FM frozen": ("#1a8a5f", "-", "^", 1.2), "CT-FM fine-tuned": ("#1a8a5f", (0, (5, 2)), "v", 1.2),
       "Size (automatic)": ("#555555", (0, (1, 1.2)), "x", 1.2), "Brock model": ("#111111", (0, (6, 2, 1, 2)), "P", 1.4),
       "Diameter (NLST radiologist)": ("#7a3b8f", (0, (3, 1.5)), "*", 1.3)}
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int)
L = {"Compact CNN": np.mean([np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")], 0),
     "FMCIB frozen": np.load(f"{P}/feats/fmcib_oof_nested.npy"), "FMCIB fine-tuned": sig(np.load(f"{P}/feats/ft_fmcib_oof.npy")).mean(0),
     "CT-FM frozen": np.load(f"{P}/feats/ctfm_l4_oof_nested.npy"), "CT-FM fine-tuned": sig(np.load(f"{P}/feats/ft_ctfm_oof.npy")).mean(0),
     "Size (automatic)": np.cbrt(np.load(f"{P}/feats/auto_vol.npy"))}
M = pd.read_csv(f"{P}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{P}/feats/nlst_scores.npz")
pre = pd.read_csv(f"{P}/feats/nlst_meta_time.csv").prediag.values
key = {"Compact CNN": "CNN", "FMCIB frozen": "FMCIB frozen + LR", "FMCIB fine-tuned": "FMCIB fine-tuned (last block)",
       "CT-FM frozen": "CT-FM frozen + LR", "CT-FM fine-tuned": "CT-FM fine-tuned (last block)", "Size (automatic)": "Size (automatic)"}
NS = {k: Z[v] for k, v in key.items()}
ind = (M.label.values >= 0) & ~pre & ~M.in_luna25.values; lidc = ind & (M.source == "lidc_annot_nlst501").values
B = M[["aid"]].merge(pd.read_csv(f"{P}/feats/nlst_brock.csv"), on="aid", how="left")
bm = B.matched.fillna(False).values.astype(bool) & np.isfinite(B.brock.values.astype(float)); selb = ind & bm
SB = {k: NS[k][selb] for k in ("Compact CNN", "FMCIB frozen", "CT-FM frozen")}; SB["Brock model"] = B.brock.values[selb]
SB["Diameter (NLST radiologist)"] = B.size_mm.values[selb]
R = json.load(open(f"{P}/paper_stats.json")); assert abs(roc_auc_score(M.label.values[selb], SB["Brock model"]) - R["nlst_brock"]["Brock model"]["auc"]) < 1e-9


def panel(ax, yy, S, title):
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=0.8, ls=(0, (1, 2)), zorder=0)
    for k, s in S.items():
        fpr, tpr, _ = roc_curve(yy, s); c, ls, mk, lw = STY[k]
        idx = [int(np.searchsorted(fpr, q)) for q in (0.05, 0.15, 0.3, 0.5, 0.75)]
        ax.plot(fpr, tpr, color=c, ls=ls, lw=lw, label=k, marker=mk, markevery=[min(i, len(fpr) - 1) for i in idx], ms=4.2,
                mfc="white" if "fine" in k or k == "Size (automatic)" else c, mew=1.0, zorder=3 if k == "Compact CNN" else 2)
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
