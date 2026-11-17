"""Statistics and figures for the European Radiology manuscript (CNN vs CT foundation models, LUNA25 CV + NLST external test).
Reads the saved out-of-fold / external predictions only; trains nothing. Writes paper_stats.json and manuscript/figures/Figure_*.
    python paper_stats.py"""
import os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from fm_pilot import H, EXP, folds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = f"{H}/manuscript/figures"; os.makedirs(OUT, exist_ok=True)
NB = 2000
C_CNN, C_FMCIB, C_CTFM, C_SIZE = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b"
STYLE = {"Brock model": ("#111111", "-."), "Diameter (NLST radiologist)": ("#9a9a9a", (0, (1, 1))), "CNN": (C_CNN, "-"), "FMCIB frozen": (C_FMCIB, "-"), "FMCIB fine-tuned": (C_FMCIB, "--"),
         "CT-FM frozen": (C_CTFM, "-"), "CT-FM fine-tuned": (C_CTFM, "--"), "Size (automatic)": (C_SIZE, ":")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42, "ps.fonttype": 42})


def sig(x):  # ft_stage saved logits; external scores are probabilities (mean of sigmoid over the 15 models)
    return 1 / (1 + np.exp(-x))


def boot_idx(pid, n=NB, seed=0):
    up = np.unique(pid); ix = {u: np.where(pid == u)[0] for u in up}; rng = np.random.RandomState(seed)
    return [np.concatenate([ix[u] for u in rng.choice(up, len(up))]) for _ in range(n)]


def summarise(y, pid, S, ref="CNN"):
    B = [b for b in boot_idx(pid) if 0 < y[b].sum() < len(b)]
    res = {}
    for k, s in S.items():
        a = np.array([roc_auc_score(y[b], s[b]) for b in B])
        r = dict(auc=float(roc_auc_score(y, s)), ci=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))])
        if k != ref:
            d = np.array([roc_auc_score(y[b], S[ref][b]) for b in B]) - a
            r["diff_vs_" + ref] = dict(d=float(roc_auc_score(y, S[ref]) - r["auc"]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                        p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
        res[k] = r
    return res


def sens_spec(y, pid, s, thr):
    B = [b for b in boot_idx(pid, seed=1) if 0 < y[b].sum() < len(b)]
    f = lambda i: ((s[i] >= thr)[y[i] == 1].mean(), (s[i] < thr)[y[i] == 0].mean())
    se, sp = f(np.arange(len(y))); bs = np.array([f(b) for b in B])
    return dict(sens=float(se), sens_ci=list(np.percentile(bs[:, 0], [2.5, 97.5])), spec=float(sp), spec_ci=list(np.percentile(bs[:, 1], [2.5, 97.5])))


def roc_panel(ax, y, S, title):
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, zorder=0)
    lines = []
    for k, s in S.items():
        fpr, tpr, _ = roc_curve(y, s); c, ls = STYLE[k]
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.6 if k == "CNN" else 1.1, label=k)
        lines.append(f"{k}  {roc_auc_score(y, s):.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(color="#eeeeee", lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)


def save(fig, name):
    for ext in ("pdf", "eps"): fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.tif", dpi=1200, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    R = {}
    # ---------------- LUNA25 cross-validation ----------------
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]; fo = folds(pid)
    seeds = [np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")]
    L = {"CNN": np.mean(seeds, 0), "FMCIB frozen": np.load(f"{H}/feats/fmcib_oof_nested.npy"),
         "FMCIB fine-tuned": sig(np.load(f"{H}/feats/ft_fmcib_oof.npy")).mean(0), "CT-FM frozen": np.load(f"{H}/feats/ctfm_l4_oof_nested.npy"),
         "CT-FM fine-tuned": sig(np.load(f"{H}/feats/ft_ctfm_oof.npy")).mean(0), "Size (automatic)": np.cbrt(np.load(f"{H}/feats/auto_vol.npy"))}
    R["luna25"] = summarise(y, pid, L)
    per_seed = {"CNN": seeds, "FMCIB fine-tuned": list(np.load(f"{H}/feats/ft_fmcib_oof.npy")), "CT-FM fine-tuned": list(np.load(f"{H}/feats/ft_ctfm_oof.npy"))}
    for k, v in per_seed.items(): R["luna25"][k]["per_seed"] = [float(roc_auc_score(y, s)) for s in v]
    for k, s in L.items():
        fa = [roc_auc_score(y[fo == f], s[fo == f]) for f in range(5)]; R["luna25"][k]["fold_mean_sd"] = [float(np.mean(fa)), float(np.std(fa, ddof=1))]
    R["luna25_n"] = dict(n=int(len(y)), malig=int(y.sum()), participants=int(len(np.unique(pid))))
    # operating point: threshold giving 90% sensitivity in LUNA25 cross-validation
    thr = {k: float(np.quantile(s[y == 1], 0.10)) for k, s in L.items() if k != "Size (automatic)"}
    R["luna25_op90"] = {k: sens_spec(y, pid, L[k], t) for k, t in thr.items()}

    # ---------------- NLST external ----------------
    M = pd.read_csv(f"{H}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{H}/feats/nlst_scores.npz")
    # NLST-Sybil also marks where a cancer later arose on screens before the diagnosis year; those are not visible malignant
    # nodules and are analysed separately (nlst_meta_time.csv: screen_T from the study year, cancyr from nlst_prsn)
    T = pd.read_csv(f"{H}/feats/nlst_meta_time.csv"); assert (T.aid.values == M.aid.values).all(); pre = T.prediag.values
    key = {"CNN": "CNN", "FMCIB frozen": "FMCIB frozen + LR", "FMCIB fine-tuned": "FMCIB fine-tuned (last block)",
           "CT-FM frozen": "CT-FM frozen + LR", "CT-FM fine-tuned": "CT-FM fine-tuned (last block)", "Size (automatic)": "Size (automatic)"}
    NS = {k: Z[v] for k, v in key.items()}
    lab = (M.label.values >= 0) & ~pre; ind = lab & ~M.in_luna25.values; lidc = ind & (M.source == "lidc_annot_nlst501").values
    prediag = (M.label.values == 0) & ~M.in_luna25.values | pre & ~M.in_luna25.values  # benign nodules + pre-diagnostic cancer locations
    cohorts = {"independent": ind, "lidc_protocol": lidc, "overlap": lab & M.in_luna25.values, "prediagnostic": prediag}
    for c, sel in cohorts.items():
        yy = M.label.values[sel].astype(int); pp = M.PatientID.values[sel]
        R[f"nlst_{c}"] = summarise(yy, pp, {k: v[sel] for k, v in NS.items()})
        R[f"nlst_{c}_n"] = dict(n=int(sel.sum()), malig=int(yy.sum()), participants=int(len(np.unique(pp))))
    prsn = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); prsn["pid"] = prsn.pid.astype(str)
    def demo(pids):
        q = prsn[prsn.pid.isin(set(pids))]
        return dict(participants=len(q), age_mean=float(q.age.mean()), age_sd=float(q.age.std()), men=int((q.gender == 1).sum()),
                    women=int((q.gender == 2).sum()), cancer=int(q.can_scr.ne(0).sum()))
    R["demo"] = {c: demo(M.PatientID.values[sel]) for c, sel in cohorts.items()}
    # flowchart counts
    R["flow"] = dict(labelled_nodules=int((M.label.values >= 0).sum()), labelled_participants=int(M.PatientID[M.label.values >= 0].nunique()),
                     prediag_excluded=int(pre.sum()), after_prediag_nodules=int(lab.sum()), after_prediag_participants=int(M.PatientID[lab].nunique()),
                     prediag_participants=int(M.PatientID[pre].nunique()))
    # nodules linked to the NLST radiologist record (>= 4 mm non-calcified nodules): comparison with the Brock model (brock.py)
    B = M[["aid"]].merge(pd.read_csv(f"{H}/feats/nlst_brock.csv"), on="aid", how="left"); bm = B.matched.fillna(False).values.astype(bool) & np.isfinite(B.brock.values.astype(float))  # NLST record without a diameter cannot be scored
    selb = ind & bm; yb = M.label.values[selb].astype(int); pb = M.PatientID.values[selb]
    SB = {k: NS[k][selb] for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned")}
    SB["Brock model"] = B.brock.values[selb]; SB["Diameter (NLST radiologist)"] = B.size_mm.values[selb]
    R["nlst_brock"] = summarise(yb, pb, SB); R["nlst_brock_n"] = dict(n=int(selb.sum()), malig=int(yb.sum()), participants=int(len(np.unique(pb))))
    R["nlst_brock_vs"] = summarise(yb, pb, {"Brock model": SB["Brock model"], "CNN": SB["CNN"], "FMCIB frozen": SB["FMCIB frozen"]}, ref="Brock model")
    bb = B[selb]; R["nlst_brock_features"] = dict(spiculated=int(bb.spic.sum()), nonsolid=int(bb.nonsolid.sum()), partsolid=int(bb.partsolid.sum()),
        upper=int(bb.upper.sum()), emphysema=int(bb.emphysema.sum()), size_median=float(bb.size_mm.median()),
        size_iqr=[float(bb.size_mm.quantile(.25)), float(bb.size_mm.quantile(.75))], linked_all=int(bm.sum()),
        **json.load(open(f"{H}/brock_checks.json")))
    yy = M.label.values[ind].astype(int); pp = M.PatientID.values[ind]
    R["nlst_independent_op90"] = {k: sens_spec(yy, pp, NS[k][ind], t) for k, t in thr.items()}
    # size strata (automatic diameter, mm) in the independent cohort
    dia = NS["Size (automatic)"]; strata = {"< 4 mm": dia < 4, "4–8 mm": (dia >= 4) & (dia < 8), "≥ 8 mm": dia >= 8}
    R["nlst_size_strata"] = {}
    for sn, sm in strata.items():
        sel = ind & sm; ys = M.label.values[sel].astype(int); ps = M.PatientID.values[sel]
        R["nlst_size_strata"][sn] = dict(n=int(sel.sum()), malig=int(ys.sum()),
                                         **summarise(ys, ps, {k: NS[k][sel] for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned")}))
    # annotation-source mix of malignant nodules
    R["nlst_independent_cnn_seeds"] = [float(roc_auc_score(M.label.values[ind].astype(int), Z[f"CNN seed {t}"][ind])) for t in ("cvck", "cv_s1", "cv_s2")]
    R["nlst_independent_sources"] = {f"{a}|{b}": int(v) for (a, b), v in M[ind].groupby(["source", "label"]).size().items()}
    json.dump(R, open(f"{H}/paper_stats.json", "w"), indent=1)

    # ---------------- Figure 2: ROC curves ----------------
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 6.3)); axs = axs.ravel()
    roc_panel(axs[0], y, L, "a  LUNA25 cross-validation")
    roc_panel(axs[1], M.label.values[ind].astype(int), {k: v[ind] for k, v in NS.items()}, "b  NLST independent cohort")
    roc_panel(axs[2], M.label.values[lidc].astype(int), {k: v[lidc] for k, v in NS.items()}, "c  NLST LIDC-protocol subset")
    roc_panel(axs[3], yb, {k: SB[k] for k in ("CNN", "FMCIB frozen", "CT-FM frozen", "Brock model", "Diameter (NLST radiologist)")},
              "d  Nodules recorded by NLST radiologists")
    for a in (axs[1], axs[3]): a.set_ylabel("")
    for a in axs[:2]: a.set_xlabel("")
    h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[3].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=2.6)
    fig.tight_layout(w_pad=1.0, h_pad=1.2, rect=(0, 0.08, 1, 1)); save(fig, "Figure_2")

    # ---------------- Figure 3: AUC by size stratum ----------------
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    mods = ["CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned"]; sn = list(strata)
    w = 0.15
    for j, k in enumerate(mods):
        c, ls = STYLE[k]
        for i, s in enumerate(sn):
            r = R["nlst_size_strata"][s][k]; x = i + (j - 2) * w
            ax.errorbar(x, r["auc"], yerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt="o" if ls == "-" else "s", ms=4.5,
                        color=c, mfc=c if ls == "-" else "white", mew=1.2, elinewidth=1, capsize=0, label=k if i == 0 else None)
    ax.set_xticks(range(len(sn))); ax.set_xticklabels([f"{s}\n{R['nlst_size_strata'][s]['n']} nodules\n({R['nlst_size_strata'][s]['malig']} malignant)" for s in sn], fontsize=7.5)
    ax.set_ylabel("AUC (95% CI)"); ax.axhline(0.5, color="#bbbbbb", lw=0.8); ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.0); ax.set_xlabel("Automatic nodule diameter")
    fig.tight_layout(); save(fig, "Figure_3")
    print(json.dumps({k: v for k, v in R.items() if not k.startswith("nlst_size")}, indent=1)[:6000])
    print(json.dumps(R["nlst_size_strata"], indent=1))
