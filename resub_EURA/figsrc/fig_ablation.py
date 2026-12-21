"""Figure 4: ablation and learning curve. Numbers are read from the scored result files only:
revision_EURA/results/rev_gpu_G1G2G7.json (G1, G2, G7), rev_cpu.json (frozen-FM learning curve), rev_gpu_G10.json (fully fine-tuned FM learning curve) and paper_stats.json.
Arms G3, G5, G6 and G8 come from rev_gpu_G3G8.json.
Writes figures/Figure_4.*"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P, plt
RES = f"{P}/revision_EURA/results"
G = json.load(open(f"{RES}/rev_gpu_G1G2G7.json")); HG = json.load(open(f"{RES}/rev_gpu_G10.json")); C = json.load(open(f"{RES}/rev_cpu.json")); R = json.load(open(f"{P}/paper_stats.json"))
L, N = dict(G["LUNA25_5fold_OOF"]), dict(G["NLST_independent"])
for k in ("FMCIB frozen", "CT-FM frozen", "FMCIB fine-tuned", "CT-FM fine-tuned"): L[k] = R["luna25"][k]; N[k] = R["nlst_independent"][k]
rows = [("CNN", "Compact CNN, 32 mm, full augmentation (reference)"), ("G1 jitter only", "G1: ±4-voxel shift only"),
        ("G1 no augmentation", "G1: no augmentation"), ("G2 crop 50 mm", "G2: 50-mm cube"), ("G2 crop 64 mm", "G2: 64-mm cube (no shift possible)"),
        ("FMCIB frozen", "FMCIB frozen, 50 mm (original configuration)"), ("FMCIB fine-tuned", "FMCIB last block, 50 mm (original)"),
        ("CT-FM frozen", "CT-FM frozen, 64 mm (original configuration)"), ("CT-FM fine-tuned", "CT-FM last block, 64 mm (original)")]
F = json.load(open(f"{RES}/rev_gpu_G3G8.json")); FL, FN = F["LUNA25_OOF_ref_CNN"], F["NLST_ref_CNN"]
for k, lab in (("G3a FMCIB official 64 mm", "G3a: FMCIB frozen, 64 mm, official scaling"), ("G3b FMCIB augmented probe", "G3b: FMCIB frozen, augmented features"),
               ("G3a CT-FM 32 mm", "G3a: CT-FM frozen, 32 mm"), ("G5 FMCIB full fine-tuning", "G5: FMCIB full fine-tuning"),
               ("G5 CT-FM full fine-tuning", "G5: CT-FM full fine-tuning"), ("G6 CT-FM LoRA", "G6: CT-FM LoRA"),
               ("G8b LUNA25 baseline retrained", "G8b: LUNA25 baseline, retrained"), ("G8a LUNA25 baseline released", "G8a: LUNA25 baseline, released (NLST only)")):
    L[k] = FL.get(k); N[k] = FN.get(k); rows.append((k, lab))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.85, 5.2), gridspec_kw=dict(width_ratios=[1.55, 1]))
yl = np.arange(len(rows))[::-1]
for (k, lab), yy in zip(rows, yl):
    for blk, off, c, mk, mf in ((L, 0.17, "#2a78d6", "o", None), (N, -0.17, "#c23b6a", "s", "white")):
        r = blk.get(k)
        if not r: continue
        a.errorbar(r["auc"], yy + off, xerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt=mk, color=c, mfc=mf or c, ms=4.5, mew=1.1, elinewidth=1, capsize=0)
a.set_yticks(yl); a.set_yticklabels([l for _, l in rows], fontsize=6.6); a.set_xlim(0.6, 1.0); a.set_xlabel("AUROC (95% CI)")
a.axhline(yl[4] - 0.5, color="#999999", lw=0.6, ls=(0, (2, 2)))
a.axvline(L["CNN"]["auc"], color="#2a78d6", lw=0.6, ls=(0, (1, 2))); a.axvline(N["CNN"]["auc"], color="#c23b6a", lw=0.6, ls=(0, (1, 2)))
a.grid(axis="x", color="#eeeeee", lw=0.5); [a.spines[s].set_visible(False) for s in ("top", "right")]
a.plot([], [], "o", color="#2a78d6", label="LUNA25 cross-validation"); a.plot([], [], "s", color="#c23b6a", mfc="white", label="NLST independent cohort")
a.legend(fontsize=6.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=2, handletextpad=0.2)
a.set_title("a", loc="left", fontsize=10, fontweight="bold", x=-0.75)
fr = [0, 1, 2, 3]
cnn = [G["LUNA25_5fold_OOF"][f"G7 {p}% training"] for p in (10, 25, 50)] + [G["LUNA25_5fold_OOF"]["CNN"]]
for name, pts, c, mk, ls in (("Compact CNN", cnn, "#2a78d6", "o", "-"),
                            ("FMCIB frozen\n(original configuration)", [C["C10"]["FMCIB frozen"][s] for s in ("0.1", "0.25", "0.5", "1")], "#d9622b", "s", (0, (5, 2))),
                            ("CT-FM frozen\n(original configuration)", [C["C10"]["CT-FM frozen"][s] for s in ("0.1", "0.25", "0.5", "1")], "#1a8a5f", "^", (0, (1, 1.2))),
                            ("FMCIB fully fine-tuned (G10)", [HG["LUNA25_5fold_OOF"][f"FMCIB {p}% training"] for p in (10, 25, 50, 100)], "#d9622b", "S", "-"),
                            ("CT-FM fully fine-tuned (G10)", [HG["LUNA25_5fold_OOF"][f"CT-FM {p}% training"] for p in (10, 25, 50, 100)], "#1a8a5f", "T", "-")):
    pts = [dict(p, auc=p.get("auc", p.get("auc_mean_over_reps"))) for p in pts]
    m_ = [p["auc"] for p in pts]; lo = [p["auc"] - p["ci"][0] for p in pts]; hi = [p["ci"][1] - p["auc"] for p in pts]
    filled = mk in ("o", "S", "T"); mk = {"S": "s", "T": "^"}.get(mk, mk)
    b.errorbar(fr, m_, yerr=[lo, hi], color=c, marker=mk, ls=ls, ms=4.5, lw=1.3, capsize=2, label=name, mfc=c if filled else "white", mew=1.1)
b.set_xticks(fr); b.set_xticklabels(["10%", "25%", "50%", "100%"]); b.set_xlim(-0.3, 3.3)
b.set_xlabel("Training fraction"); b.tick_params(axis="x", labelsize=7.5); b.set_ylabel("Out-of-fold AUROC (95% CI)"); b.set_ylim(0.6, 0.92)
b.grid(color="#eeeeee", lw=0.5); [b.spines[s].set_visible(False) for s in ("top", "right")]
b.legend(fontsize=6.4, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, handlelength=2.2); b.set_title("b", loc="left", fontsize=10, fontweight="bold")
fig.tight_layout(w_pad=1.5); save(fig, "Figure_4")
