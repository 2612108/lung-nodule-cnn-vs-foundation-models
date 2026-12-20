"""Figure 6: robustness of the main comparison. AUROC (95% CI) of the compact CNN, frozen FMCIB, frozen CT-FM and automatic size
in each prespecified or reviewer-requested subset. All numbers are read from paper_stats.json and revision_EURA/results/rev_cpu.json
(participant-level bootstrap, 2000 resamples). Writes figures/Figure_6.*"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
R = json.load(open(f"{P}/paper_stats.json")); C = json.load(open(f"{P}/revision_EURA/results/rev_cpu.json"))
def n_(d): return f"{d['n']}; {d['malig']}"
S = R["nlst_size_strata"]
rows = [("LUNA25 cross-validation, all annotations", R["luna25"], R["luna25_n"]),
        ("LUNA25, pre-diagnostic malignant removed", C["C7"]["luna25_auc"]["excl_prediag"], C["C7"]["luna25_auc"]["excl_prediag"]),
        ("NLST independent cohort (primary)", R["nlst_independent"], R["nlst_independent_n"]),
        ("Automatic diameter < 4 mm", S["< 4 mm"], S["< 4 mm"]), ("Automatic diameter 4–8 mm", S["4–8 mm"], S["4–8 mm"]),
        ("Automatic diameter ≥ 8 mm", S["≥ 8 mm"], S["≥ 8 mm"]),
        ("Automatic diameter ≥ 4 mm", C["C3"]["auto_ge4"], C["C3"]["auto_ge4"]), ("Automatic diameter ≥ 6 mm", C["C3"]["auto_ge6"], C["C3"]["auto_ge6"]),
        ("Size-matched pairs, all sources", C["C1"]["auto_all"]["primary_seed0"], C["C1"]["auto_all"]["primary_seed0"]),
        ("Size-matched pairs, LIDC-protocol only", C["C1"]["auto_lidc_only"]["primary_seed0"], C["C1"]["auto_lidc_only"]["primary_seed0"]),
        ("Malignant from NLST-Sybil vs all benign", C["C2"]["nlst_sybil"], C["C2"]["nlst_sybil"]),
        ("Malignant from NLSTSeg vs all benign", C["C2"]["nlstseg"], C["C2"]["nlstseg"]),
        ("LIDC-protocol subset (same readers)", C["C2"]["lidc_annot_nlst501"], C["C2"]["lidc_annot_nlst501"]),
        ("Baseline (T0) screens only", C["C5"]["independent_T0_all"], C["C5"]["independent_T0_all"])]
MOD = (("CNN", "Compact CNN", "#2a78d6", "o", None), ("FMCIB frozen", "FMCIB frozen", "#d9622b", "s", "white"),
       ("CT-FM frozen", "CT-FM frozen", "#1a8a5f", "^", "white"), ("Size (automatic)", "Automatic size", "#555555", "x", None))
fig, ax = plt.subplots(figsize=(6.85, 6.2)); yl = np.arange(len(rows))[::-1]
for (lab, d, nn), yy in zip(rows, yl):
    for j, (k, nm, c, mk, mf) in enumerate(MOD):
        r = d.get(k)
        if not r: continue
        ax.errorbar(r["auc"], yy + 0.27 - 0.18 * j, xerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt=mk, color=c, mfc=mf or c, ms=4.2,
                    mew=1.1, elinewidth=0.9, capsize=0, label=nm if yy == yl[0] else None)
ax.set_yticks(yl); ax.set_yticklabels([f"{l}\n({n_(nn)})" for l, _, nn in rows], fontsize=6.4, linespacing=1.05)
for yy in (yl[2] + 0.5, yl[8] + 0.5, yl[10] + 0.5, yl[13] + 0.5): ax.axhline(yy, color="#aaaaaa", lw=0.5, ls=(0, (2, 2)))
ax.axvline(0.5, color="#c8c8c8", lw=0.8, ls=(0, (1, 2))); ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC (95% CI)")
ax.grid(axis="x", color="#eeeeee", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.35, 1.0), handletextpad=0.2)
fig.tight_layout(); save(fig, "Figure_6")
