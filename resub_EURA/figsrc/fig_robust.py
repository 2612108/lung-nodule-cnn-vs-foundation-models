"""Figure 6: robustness of the primary comparison. AUROC (95% CI) of the compact CNN, fully fine-tuned FMCIB and CT-FM, and automatic size
in each subset. All numbers are read from revision_EURA/results/rev_primary.json
(participant-level bootstrap, 2000 resamples). Writes figures/Figure_6.*"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
R = json.load(open(f"{P}/paper_stats.json")); Q = json.load(open(f"{P}/revision_EURA/results/rev_primary.json"))
def n_(d): return f"{d['n']}; {d['malig']}"
S = Q["size_strata"]; SM = Q["size_matched"]; A = Q["actionable"]; SRC = Q["by_source"]
rows = [("LUNA25 cross-validation, all annotations", Q["luna25"], R["luna25_n"]),
        ("LUNA25, pre-diagnostic malignant removed", Q["luna25_excl_prediag"], Q["luna25_excl_prediag"]),
        ("NLST independent cohort (primary)", Q["nlst_independent"], Q["nlst_independent"]),
        ("Automatic diameter < 4 mm", S["< 4 mm"], S["< 4 mm"]), ("Automatic diameter 4–8 mm", S["4–8 mm"], S["4–8 mm"]),
        ("Automatic diameter ≥ 8 mm", S["≥ 8 mm"], S["≥ 8 mm"]),
        ("Automatic diameter ≥ 4 mm", A["auto_ge4"], A["auto_ge4"]), ("Automatic diameter ≥ 6 mm", A["auto_ge6"], A["auto_ge6"]),
        ("Pairs matched on automatic diameter", SM["auto_all"]["primary_seed0"], SM["auto_all"]["primary_seed0"]),
        ("Pairs matched on automatic diameter, LIDC-protocol only", SM["auto_lidc_only"]["primary_seed0"], SM["auto_lidc_only"]["primary_seed0"]),
        ("Pairs matched on radiologist diameter", SM["radiologist_linked"]["primary_seed0"], SM["radiologist_linked"]["primary_seed0"]),
        ("Pairs matched on annotation diameter", SM["annotation_diam_sensitivity"]["primary_seed0"], SM["annotation_diam_sensitivity"]["primary_seed0"]),
        ("Malignant from NLST-Sybil vs all benign", SRC["nlst_sybil"], SRC["nlst_sybil"]),
        ("Malignant from NLSTSeg vs all benign", SRC["nlstseg"], SRC["nlstseg"]),
        ("LIDC-protocol subset (same readers)", Q["lidc_protocol"], Q["lidc_protocol"]),
        ("Baseline (T0) screens only", Q["baseline_screens"], Q["baseline_screens"])]
MOD = (("CNN", "Compact CNN", "#2a78d6", "o", None), ("FMCIB fully fine-tuned", "FMCIB fully fine-tuned", "#d9622b", "s", None),
       ("CT-FM fully fine-tuned", "CT-FM fully fine-tuned", "#1a8a5f", "^", None), ("Size (automatic)", "Automatic size", "#555555", "x", None))
fig, ax = plt.subplots(figsize=(6.85, 7.0)); yl = np.arange(len(rows))[::-1]
for (lab, d, nn), yy in zip(rows, yl):
    for j, (k, nm, c, mk, mf) in enumerate(MOD):
        r = d.get(k)
        if not r: continue
        ax.errorbar(r["auc"], yy + 0.27 - 0.18 * j, xerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt=mk, color=c, mfc=mf or c, ms=4.2,
                    mew=1.1, elinewidth=0.9, capsize=0, label=nm if yy == yl[0] else None)
ax.set_yticks(yl); ax.set_yticklabels([f"{l}\n({n_(nn)})" for l, _, nn in rows], fontsize=6.4, linespacing=1.05)
for yy in (yl[2] + 0.5, yl[8] + 0.5, yl[12] + 0.5, yl[15] + 0.5): ax.axhline(yy, color="#aaaaaa", lw=0.5, ls=(0, (2, 2)))
ax.axvline(0.5, color="#c8c8c8", lw=0.8, ls=(0, (1, 2))); ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC (95% CI)")
ax.grid(axis="x", color="#eeeeee", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.35, 1.0), handletextpad=0.2)
fig.tight_layout(); save(fig, "Figure_6")
