"""Figure 5 (calibration) and ESM Figure S3 (decision curves) for the primary comparison: compact CNN, fully fine-tuned FMCIB and CT-FM,
and the best frozen configuration of each foundation model; the linked panels add the Brock model. Every panel plots the same probabilities
that the matching ESM table reports (raw or recalibrated, as labelled). Reads revision_EURA/results/rev_primary.json only (vector output)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
Q = json.load(open(f"{P}/revision_EURA/results/rev_primary.json")); CAL = Q["calibration"]; DCA = Q["dca"]
sel = Q["selection_frozen_best"]
LAB = {"CNN": "Compact CNN", "FMCIB fully fine-tuned": "FMCIB fully fine-tuned", "CT-FM fully fine-tuned": "CT-FM fully fine-tuned",
       "FMCIB frozen, best": "FMCIB frozen (" + sel["FMCIB"]["chosen"].split(", ", 1)[1] + ")",
       "CT-FM frozen, best": "CT-FM frozen (" + sel["CT-FM"]["chosen"].split(", ", 1)[1] + ")", "Brock model": "Brock model"}
STY = {"CNN": ("#2a78d6", "-", "o", None), "FMCIB fully fine-tuned": ("#d9622b", "-", "s", None), "CT-FM fully fine-tuned": ("#1a8a5f", "-", "^", None),
       "FMCIB frozen, best": ("#d9622b", (0, (5, 2)), "D", "white"), "CT-FM frozen, best": ("#1a8a5f", (0, (5, 2)), "v", "white"),
       "Brock model": ("#111111", (0, (6, 2, 1, 2)), "P", None)}
pv = CAL["prevalence"]


def legend(fig, axs, ncol=3, y0=0.0):
    h, l = [], []
    for a in axs:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=ncol, fontsize=7.2, frameon=False, handlelength=3.2, bbox_to_anchor=(0.5, y0))


# ---------------- Figure 5: calibration
pan = [("a  LUNA25 cross-validation, raw", "luna25_raw", pv["luna25"]), ("b  NLST independent cohort, raw", "nlst_independent_raw", pv["nlst_independent"]),
       ("c  NLST independent, recalibrated on LUNA25", "nlst_independent_platt", pv["nlst_independent"]),
       ("d  Nodules linked to radiologist records, raw", "nlst_linked_raw", pv["nlst_linked"])]
fig, axs = plt.subplots(2, 2, figsize=(6.85, 7.3)); axs = axs.ravel()
for ax, (t, key, prev) in zip(axs, pan):
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls=(0, (1, 2)), zorder=0)
    for k, b in CAL["bins"][key].items():
        c, ls, mk, mf = STY[k]
        ax.plot([x[0] for x in b], [x[1] for x in b], color=c, ls=ls, marker=mk, ms=4.2, lw=1.2, mfc=mf or c, mew=1.0, label=LAB[k])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_title(t, fontsize=8.3, loc="left")
    ax.set_xlabel("Predicted probability (decile mean)", fontsize=8); ax.set_ylabel("Observed malignant fraction", fontsize=8)
    ax.grid(color="#eeeeee", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.text(0.98, 0.03, f"prevalence {100 * prev:.1f}%", ha="right", va="bottom", fontsize=7, transform=ax.transAxes)
legend(fig, axs); fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "Figure_5")

# ---------------- ESM Figure S3: decision curves (same probabilities as ESM Table S10)
pan = [("a  Independent cohort, raw", "nlst_independent_raw"), ("b  Independent cohort, recalibrated", "nlst_independent_platt"),
       ("c  Linked nodules, raw", "nlst_linked_raw")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3))
for ax, (t, key) in zip(axs, pan):
    r = DCA[key]; x = np.array(r["thresholds"]) * 100
    ax.plot(x, r["treat_all"], color="#7f7f7f", ls=(0, (4, 2)), lw=1.3, label="Treat all"); ax.axhline(0, color="#bbbbbb", lw=0.8, label="Treat none")
    for k, v in r["models"].items():
        c, ls, mk, mf = STY[k]
        ax.plot(x, v["net_benefit"], color=c, ls=ls, lw=1.2, marker=mk, markevery=4, ms=3.6, mfc=mf or c, label=LAB[k])
    top = max(r["prevalence_used"], max(max(v["net_benefit"]) for v in r["models"].values()))
    ax.set_ylim(-0.1 * top, top * 1.12); ax.set_xlim(0, 30); ax.set_title(t, fontsize=7.6, loc="left")
    ax.set_xlabel("Threshold probability (%)", fontsize=8); ax.grid(color="#eeeeee", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
axs[0].set_ylabel("Net benefit", fontsize=8)
legend(fig, axs, ncol=4); fig.tight_layout(rect=(0, 0.16, 1, 1)); save(fig, "Figure_S3")
