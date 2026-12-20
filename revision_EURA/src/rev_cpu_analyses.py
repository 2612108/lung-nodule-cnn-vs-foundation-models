"""CPU-only revision analyses for the Eur Radiol resubmission (EURA-D-26-05973), PLAN.md section 2: C1, C2, C3, C4, C5, C7, C8, C10, C11.
Reads the saved (frozen) predictions only. Trains no network. Writes only to revision_EURA/results.
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 19 ~/paper_fm/venv/bin/python rev_cpu_analyses.py [--only C1,C2,...]
Uncertainty: 2000-resample participant-level bootstrap (paper_stats.boot_idx, seed 0); paired differences use the same resamples."""
import os, sys, json, argparse, time
import numpy as np, pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

FM = os.path.expanduser("~/paper_fm"); sys.path.insert(0, FM)
from paper_stats import summarise, boot_idx, sens_spec, sig  # noqa: E402,F401  (imports fm_pilot: H, EXP, folds)
from fm_pilot import EXP, folds  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.expanduser("~/paper_fm/revision_EURA/results"); os.makedirs(RES, exist_ok=True)
FIG = f"{RES}/figures"; os.makedirs(FIG, exist_ok=True)
JS = f"{RES}/rev_cpu.json"
NB = 2000
MODELS = ["CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Size (automatic)"]
PROB_MODELS = MODELS[:5]
# Okabe-Ito palette; each model also has its own marker and line style (grayscale-readable)
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7")
STY = {"CNN": (OI["blue"], "-", "o"), "FMCIB frozen": (OI["verm"], "--", "s"), "FMCIB fine-tuned": (OI["orange"], "-.", "^"),
       "CT-FM frozen": (OI["green"], ":", "D"), "CT-FM fine-tuned": (OI["purple"], (0, (6, 2)), "v"), "Brock model": (OI["black"], (0, (3, 1, 1, 1, 1, 1)), "X"),
       "Treat all": (OI["sky"], (0, (1, 1)), None), "Treat none": ("#555555", "-", None)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})


def jd(o):
    if isinstance(o, dict): return {str(k): jd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jd(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return jd(o.tolist())
    return o


def nsum(y, pid):
    return dict(n=int(len(y)), malig=int(np.sum(y)), participants=int(len(np.unique(pid))))


def boots(y, pid):
    return [b for b in boot_idx(pid) if 0 < y[b].sum() < len(b)]


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


# ------------------------------------------------------------------ data
def load():
    D = {}
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True)
    D["ly"] = m["label"].astype(int); D["lpid"] = m["pid"].astype(str); D["ldate"] = m["date"].astype(int); D["laid"] = m["aid"]
    seeds = [np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")]
    vol = np.load(f"{FM}/feats/auto_vol.npy")
    D["L"] = {"CNN": np.mean(seeds, 0), "FMCIB frozen": np.load(f"{FM}/feats/fmcib_oof_nested.npy"),
              "FMCIB fine-tuned": sig(np.load(f"{FM}/feats/ft_fmcib_oof.npy")).mean(0), "CT-FM frozen": np.load(f"{FM}/feats/ctfm_l4_oof_nested.npy"),
              "CT-FM fine-tuned": sig(np.load(f"{FM}/feats/ft_ctfm_oof.npy")).mean(0), "Size (automatic)": np.cbrt(6 * vol / np.pi)}  # diameter, same ranking as cbrt(vol)
    M = pd.read_csv(f"{FM}/feats/nlst_meta.csv", dtype={"PatientID": str}); T = pd.read_csv(f"{FM}/feats/nlst_meta_time.csv")
    assert (T.aid.values == M.aid.values).all()
    M["screen_T"] = T.screen_T.values; M["cancyr"] = T.cancyr.values; M["prediag"] = T.prediag.values.astype(bool)
    Z = np.load(f"{FM}/feats/nlst_scores.npz")
    key = {"CNN": "CNN", "FMCIB frozen": "FMCIB frozen + LR", "FMCIB fine-tuned": "FMCIB fine-tuned (last block)",
           "CT-FM frozen": "CT-FM frozen + LR", "CT-FM fine-tuned": "CT-FM fine-tuned (last block)", "Size (automatic)": "Size (automatic)"}
    D["NS"] = {k: Z[v] for k, v in key.items()}
    B = M[["aid"]].merge(pd.read_csv(f"{FM}/feats/nlst_brock.csv"), on="aid", how="left")
    assert (B.aid.values == M.aid.values).all()
    bm = B.matched.fillna(False).values.astype(bool) & np.isfinite(B.brock.values.astype(float))
    lab = (M.label.values >= 0) & ~M.prediag.values
    D["ind"] = lab & ~M.in_luna25.values; D["bm"] = bm; D["M"] = M; D["B"] = B
    D["NS"]["Brock model"] = B.brock.values.astype(float); D["NS"]["Diameter (NLST radiologist)"] = B.size_mm.values.astype(float)
    return D


def auc_block(D, sel, models, ref="CNN"):
    y = D["M"].label.values[sel].astype(int); p = D["M"].PatientID.values[sel]
    S = {k: D["NS"][k][sel] for k in models}
    return dict(**nsum(y, p), **summarise(y, p, S, ref=ref))


# ------------------------------------------------------------------ C1 size matching
def match(y, s, seed, caliper=1.0):
    rng = np.random.RandomState(seed); mal = np.where(y == 1)[0]; ben = rng.permutation(np.where(y == 0)[0])
    used = np.zeros(len(ben), bool); keep = []
    for i in rng.permutation(mal):
        d = np.abs(s[ben] - s[i]); d[used] = np.inf; j = int(np.argmin(d))  # ties broken by the random benign order
        if d[j] <= caliper: used[j] = True; keep += [i, ben[j]]
    return np.array(sorted(keep), int)


def c1(D, seeds=range(10)):
    M = D["M"]; out = {}
    lidc = (M.source == "lidc_annot_nlst501").values
    variants = {
        "auto_all": (D["ind"], D["NS"]["Size (automatic)"], MODELS),
        "auto_lidc_only": (D["ind"] & lidc, D["NS"]["Size (automatic)"], MODELS),
        "radiologist_linked": (D["ind"] & D["bm"], D["NS"]["Diameter (NLST radiologist)"], MODELS + ["Brock model", "Diameter (NLST radiologist)"]),
        "annotation_diam_sensitivity": (D["ind"], M.diam_mm.values.astype(float), MODELS),
    }
    for vn, (base, s, models) in variants.items():
        idx = np.where(base)[0]; y = M.label.values[idx].astype(int)
        per = []
        for sd in seeds:
            k = idx[match(y, s[idx], sd)]; sel = np.zeros(len(M), bool); sel[k] = True
            r = auc_block(D, sel, models); r["seed"] = int(sd); r["pairs"] = r["malig"]
            per.append(r); print(f"C1 {vn} seed {sd}: n={r['n']} CNN {r['CNN']['auc']:.3f} size {r['Size (automatic)']['auc']:.3f}", flush=True)
        agg = {m: dict(auc_median=float(np.median([r[m]["auc"] for r in per])), auc_range=[float(min(r[m]["auc"] for r in per)), float(max(r[m]["auc"] for r in per))])
               for m in models}
        out[vn] = dict(caliper_mm=1.0, available_malig=int(y.sum()), available_benign=int((y == 0).sum()), primary_seed0=per[0],
                       across_seeds=agg, per_seed_auc={m: [r[m]["auc"] for r in per] for m in models},
                       per_seed_n=[[r["n"], r["participants"]] for r in per])
    return out


# ------------------------------------------------------------------ C2 per source
def c2(D):
    M = D["M"]; ind = D["ind"]; ben = ind & (M.label.values == 0); out = {}
    out["benign_sources"] = M[ben].source.value_counts().to_dict()
    for src in ("nlst_sybil", "nlstseg", "lidc_annot_nlst501"):
        sel = ben | (ind & (M.label.values == 1) & (M.source == src).values)
        out[src] = auc_block(D, sel, MODELS)
    # LIDC-source only (benign and malignant from the same annotation protocol)
    out["lidc_source_both_classes"] = auc_block(D, ind & (M.source == "lidc_annot_nlst501").values, MODELS)
    return out


# ------------------------------------------------------------------ C3 actionable nodules
def c3(D):
    auto = D["NS"]["Size (automatic)"]; rad = D["NS"]["Diameter (NLST radiologist)"]; ind = D["ind"]; bm = D["bm"]; out = {}
    out["auto_ge4"] = auc_block(D, ind & (auto >= 4), MODELS)
    out["auto_ge6"] = auc_block(D, ind & (auto >= 6), MODELS)
    lm = MODELS + ["Brock model", "Diameter (NLST radiologist)"]
    out["radiologist_linked_ge4_all"] = auc_block(D, ind & bm & (rad >= 4), lm)
    out["radiologist_linked_ge6"] = auc_block(D, ind & bm & (rad >= 6), lm)
    out["linked_min_radiologist_diam"] = float(np.nanmin(rad[ind & bm]))
    # how many malignant nodules with auto < 4 mm are >= 4 mm by the NLST radiologist (subsolid underestimation)
    s = ind & bm & (D["M"].label.values == 1) & (auto < 4)
    out["malig_auto_lt4_but_linked"] = int(s.sum())
    return out


# ------------------------------------------------------------------ C4 calibration + DCA
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit_slope(y, lp):
    """Logistic regression of y on [1, lp] by Newton-Raphson (unpenalised)."""
    X = np.c_[np.ones_like(lp), lp]; b = np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ b)); W = mu * (1 - mu) + 1e-12
        g = X.T @ (y - mu); Hm = (X * W[:, None]).T @ X
        st = np.linalg.solve(Hm, g); b += st
        if np.abs(st).max() < 1e-9: break
    return b  # intercept, slope


def fit_citl(y, lp):
    f = lambda a: -np.sum(y * (a + lp) - np.logaddexp(0, a + lp))
    return float(optimize.minimize_scalar(f, bounds=(-15, 15), method="bounded", options={"xatol": 1e-8}).x)


def calib(y, p):
    lp = logit(p); a, b = fit_slope(y, lp)
    return dict(prevalence=float(y.mean()), mean_p=float(np.mean(p)), slope=float(b), intercept_with_slope=float(a),
                citl=fit_citl(y, lp), brier=float(np.mean((p - y) ** 2)), oe_ratio=float(y.mean() / np.mean(p)))


def calib_boot(y, pid, p):
    r = calib(y, p); B = boots(y, pid); bs = [calib(y[b], p[b]) for b in B]
    for k in ("slope", "citl", "brier", "mean_p", "oe_ratio"): r[k + "_ci"] = ci([x[k] for x in bs])
    # cross-check of the Newton slope with sklearn (unpenalised)
    sk = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p)[:, None], y); r["slope_sklearn_check"] = float(sk.coef_[0, 0])
    return r


def platt_fit(yl, pl):
    a, b = fit_slope(yl, logit(pl)); return float(a), float(b)


def platt_apply(ab, p):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * logit(p))))


def bins(y, p, k=10):
    q = np.unique(np.quantile(p, np.linspace(0, 1, k + 1))); g = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    return [(float(p[g == i].mean()), float(y[g == i].mean()), int((g == i).sum())) for i in range(len(q) - 1) if (g == i).any()]


THR = np.round(np.arange(0.01, 0.301, 0.01), 2)


def nb_curve(y, p, thr=THR, prev=None):
    """Net benefit. prev=None: empirical case mix. prev=pi: TPR/FPR from the data, reweighted to prevalence pi."""
    out = []
    for t in thr:
        pos = p >= t; tpr = pos[y == 1].mean(); fpr = pos[y == 0].mean(); w = t / (1 - t)
        pi = y.mean() if prev is None else prev
        out.append(pi * tpr - (1 - pi) * fpr * w)
    return np.array(out)


def treat_all(pi, thr=THR):
    return pi - (1 - pi) * thr / (1 - thr)


def prior_shift(p, pi_from, pi_to):
    return 1 / (1 + np.exp(-(logit(p) + logit(pi_to) - logit(pi_from))))


def c4(D):
    out = {}; ly, lpid, L = D["ly"], D["lpid"], D["L"]; M = D["M"]; ind = D["ind"]; sel_b = ind & D["bm"]
    y = M.label.values[ind].astype(int); pid = M.PatientID.values[ind]
    yb = M.label.values[sel_b].astype(int); pb = M.PatientID.values[sel_b]
    out["luna25_oof_raw"] = {k: calib_boot(ly, lpid, L[k]) for k in PROB_MODELS}
    out["nlst_independent_raw"] = {k: calib_boot(y, pid, D["NS"][k][ind]) for k in PROB_MODELS}
    platt = {k: platt_fit(ly, L[k]) for k in PROB_MODELS}; out["platt_luna25_oof"] = {k: dict(intercept=a, slope=b) for k, (a, b) in platt.items()}
    rec = {k: platt_apply(platt[k], D["NS"][k]) for k in PROB_MODELS}
    out["nlst_independent_platt"] = {k: calib_boot(y, pid, rec[k][ind]) for k in PROB_MODELS}
    out["nlst_linked_raw"] = {k: calib_boot(yb, pb, D["NS"][k][sel_b]) for k in ["CNN", "FMCIB frozen", "Brock model"]}
    out["nlst_linked_platt"] = {k: calib_boot(yb, pb, rec[k][sel_b]) for k in ["CNN", "FMCIB frozen"]}
    out["prevalence"] = dict(luna25=float(ly.mean()), nlst_independent=float(y.mean()), nlst_linked=float(yb.mean()))
    print("C4 calibration done", flush=True)
    # ---- decision curves (illustrative: enriched case mix)
    pl = float(ly.mean()); dca = {}
    sets = {"nlst_independent_raw": (y, pid, {k: D["NS"][k][ind] for k in PROB_MODELS}, None),
            "nlst_independent_platt": (y, pid, {k: rec[k][ind] for k in PROB_MODELS}, None),
            "nlst_linked_raw": (yb, pb, {k: D["NS"][k][sel_b] for k in ["CNN", "FMCIB frozen", "Brock model"]}, None),
            "nlst_linked_platt_vs_brock": (yb, pb, {"CNN": rec["CNN"][sel_b], "FMCIB frozen": rec["FMCIB frozen"][sel_b], "Brock model": D["NS"]["Brock model"][sel_b]}, None)}
    for pi in (0.02, 0.01):  # reweighted to a screening-like nodule malignancy rate; model risks prior-shifted from the LUNA25 prevalence
        sets[f"nlst_independent_platt_prev{pi:g}"] = (y, pid, {k: prior_shift(rec[k][ind], pl, pi) for k in PROB_MODELS}, pi)
    keyt = [0.02, 0.05, 0.10, 0.20]
    for sn, (yy, pp, S, pi) in sets.items():
        B = boots(yy, pp); prev = float(yy.mean()) if pi is None else pi
        r = dict(thresholds=THR.tolist(), prevalence_used=prev, treat_all=treat_all(prev).tolist(), models={})
        for k, s in S.items():
            cur = nb_curve(yy, s, prev=pi)
            bs = np.array([nb_curve(yy[b], s[b], thr=np.array(keyt), prev=pi) for b in B])
            ta = np.array([treat_all(prev if pi is not None else yy[b].mean(), np.array(keyt)) for b in B])
            r["models"][k] = dict(net_benefit=cur.tolist(), at={f"{t:g}": dict(nb=float(cur[np.argmin(np.abs(THR - t))]), ci=ci(bs[:, j]),
                                  nb_minus_treat_all_ci=ci(bs[:, j] - ta[:, j])) for j, t in enumerate(keyt)})
        dca[sn] = r
    out["dca"] = dca
    out["dca_note"] = ("Illustrative only: enriched case mix (prevalence 21.4% independent, 64.6% linked). Prevalence-reweighted curves use "
                       "TPR/FPR from the NLST independent cohort and Platt-recalibrated (LUNA25 OOF) risks prior-shifted from the LUNA25 prevalence.")
    D["_c4"] = dict(rec=rec, platt=platt)
    figs_c4(D, out)
    return out


def figs_c4(D, out):
    M = D["M"]; ind = D["ind"]; sel_b = ind & D["bm"]; rec = D["_c4"]["rec"]
    y = M.label.values[ind].astype(int); yb = M.label.values[sel_b].astype(int)
    panels = [("a  LUNA25 cross-validation (out-of-fold)", D["ly"], {k: D["L"][k] for k in PROB_MODELS}),
              ("b  NLST independent cohort, raw", y, {k: D["NS"][k][ind] for k in PROB_MODELS}),
              ("c  NLST independent, recalibrated on LUNA25", y, {k: rec[k][ind] for k in PROB_MODELS}),
              ("d  NLST nodules linked to radiologist records", yb, {k: D["NS"][k][sel_b] for k in ["CNN", "FMCIB frozen", "Brock model"]})]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4)); axs = axs.ravel()
    for ax, (t, yy, S) in zip(axs, panels):
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=(0, (1, 2)), zorder=0)
        for k, s in S.items():
            c, ls, mk = STY[k]; b = bins(yy, s)
            ax.plot([x[0] for x in b], [x[1] for x in b], color=c, ls=ls, marker=mk, ms=4.5, lw=1.3, mfc="white" if "frozen" in k else c, mew=1.1, label=k)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_title(t, fontsize=8.5, loc="left")
        ax.set_xlabel("Predicted probability (decile mean)"); ax.set_ylabel("Observed malignant fraction"); ax.grid(color="#eeeeee", lw=0.5)
        ax.text(0.98, 0.03, f"prevalence {yy.mean():.3f}", ha="right", va="bottom", fontsize=7, transform=ax.transAxes)
    h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[3].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False, handlelength=3.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "rev_calibration")
    # DCA
    dca = out["dca"]
    pans = [("a  NLST independent, raw risks", "nlst_independent_raw"), ("b  NLST independent, recalibrated on LUNA25", "nlst_independent_platt"),
            ("c  Linked nodules: Brock vs recalibrated CNN/FMCIB", "nlst_linked_platt_vs_brock"),
            ("d  Reweighted to 2% malignancy (illustrative)", "nlst_independent_platt_prev0.02")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6)); axs = axs.ravel()
    for ax, (t, sn) in zip(axs, pans):
        r = dca[sn]; x = np.array(r["thresholds"]) * 100
        c, ls, _ = STY["Treat all"]; ax.plot(x, r["treat_all"], color=c, ls=ls, lw=1.4, label="Treat all")
        c, ls, _ = STY["Treat none"]; ax.axhline(0, color=c, lw=0.8, label="Treat none")
        for k, v in r["models"].items():
            c, ls, mk = STY[k]; ax.plot(x, v["net_benefit"], color=c, ls=ls, lw=1.3, marker=mk, markevery=3, ms=4, mfc="white" if "frozen" in k else c, label=k)
        top = max(r["prevalence_used"], max(max(v["net_benefit"]) for v in r["models"].values()))
        ax.set_ylim(-0.1 * top, top * 1.12); ax.set_xlim(0, 30); ax.set_title(t, fontsize=8.5, loc="left")
        ax.set_xlabel("Threshold probability (%)"); ax.set_ylabel("Net benefit"); ax.grid(color="#eeeeee", lw=0.5)
    h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[2].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False, handlelength=3.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "rev_dca")


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    # grayscale preview for the B/W check
    from PIL import Image
    Image.open(f"{FIG}/{name}.png").convert("L").save(f"{FIG}/{name}_grayscale_check.png"); plt.close(fig)


# ------------------------------------------------------------------ C5 Brock on baseline screens
def c5(D):
    M = D["M"]; ind = D["ind"]; bm = D["bm"]; out = {}
    lm = ["CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Size (automatic)", "Brock model", "Diameter (NLST radiologist)"]
    t0 = M.screen_T.values == 0
    out["linked_all"] = auc_block(D, ind & bm, lm)
    out["linked_T0"] = auc_block(D, ind & bm & t0, lm)
    out["linked_T0_vs_brock"] = auc_block(D, ind & bm & t0, ["Brock model", "CNN", "FMCIB frozen", "CT-FM frozen"], ref="Brock model")
    out["linked_all_vs_brock"] = auc_block(D, ind & bm, ["Brock model", "CNN", "FMCIB frozen", "CT-FM frozen"], ref="Brock model")
    s = ind & bm & t0
    out["linked_T0_malignant_cancyr"] = {str(k): int(v) for k, v in pd.Series(M.cancyr.values[s & (M.label.values == 1)]).value_counts().items()}
    out["independent_T0_all"] = auc_block(D, ind & t0, MODELS)  # PLAN 4.9: screening round confounded with label
    out["independent_round_by_label"] = {f"T{t}|{l}": int(((M.screen_T.values == t) & (M.label.values == l) & ind).sum()) for t in (0, 1, 2) for l in (0, 1)}
    return out


# ------------------------------------------------------------------ C7 CV vs external gap
def c7(D):
    out = {}; ly, lpid, L, date = D["ly"], D["lpid"], D["L"], D["ldate"]
    P = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); P["pid"] = P.pid.astype(str); P = P.set_index("pid")
    S = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_screen.csv")); S["pid"] = S.pid.astype(str)
    C = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_ctab.csv")); C["pid"] = C.pid.astype(str)
    yr = date // 10000; mmdd = date % 10000; T = yr - 1999
    chk = dict(unique_dates={str(k): int(v) for k, v in pd.Series(date).value_counts().items()}, all_jan02=bool((mmdd == 102).all()),
               T_values={str(k): int(v) for k, v in pd.Series(T).value_counts().items()})
    pr = P.reindex(lpid); cancyr = pr.cancyr.values.astype(float); candx = pr.candx_days.values.astype(float)
    chk["luna25_pids_in_prsn"] = float(pr.age.notna().mean())
    scr = set(zip(S.pid, S.study_yr)); nod = set(zip(C.pid[C.sct_ab_desc == 51], C.study_yr[C.sct_ab_desc == 51]))
    anyab = set(zip(C.pid, C.study_yr))
    def check(shift):
        TT = T + shift; r = {}
        days = np.array([pr[f"scr_days{t}"].values[i] if 0 <= t <= 2 else np.nan for i, t in enumerate(TT)], float)
        res = np.array([pr[f"scr_res{t}"].values[i] if 0 <= t <= 2 else np.nan for i, t in enumerate(TT)], float)
        r["screen_record_exists_nlst_screen"] = float(np.mean([(p, t) in scr for p, t in zip(lpid, TT)]))
        r["scr_days_not_missing"] = float(np.isfinite(days).mean())
        r["scr_res_screened_code_1to6"] = float(np.isin(res, [1, 2, 3, 4, 5, 6]).mean())
        mal = ly == 1
        r["malig_scr_res_positive_4to6"] = float(np.isin(res[mal], [4, 5, 6]).mean())
        r["malig_with_ctab_nodule_record_at_T"] = float(np.mean([(p, t) in nod for p, t in zip(lpid[mal], TT[mal])]))
        r["malig_with_any_ctab_record_at_T"] = float(np.mean([(p, t) in anyab for p, t in zip(lpid[mal], TT[mal])]))
        ok = mal & np.isfinite(days) & np.isfinite(candx)
        r["malig_screen_day_le_diagnosis_day"] = float((days[ok] <= candx[ok]).mean()); r["malig_n_checked_days"] = int(ok.sum())
        r["malig_T_le_cancyr"] = float((TT[mal] <= cancyr[mal]).mean())
        r["malig_T_gt_cancyr_n"] = int((TT[mal] > cancyr[mal]).sum())
        return r
    chk["mapping_T_eq_year_minus_1999"] = check(0); chk["alt_shift_minus1"] = check(-1); chk["alt_shift_plus1"] = check(+1)
    # cancyr from study-year counting vs candx_days relative to the screen days (cancyr = screen year in which the diagnosis fell)
    mal = ly == 1; pm = pr[mal]
    def yr_from_days(row):
        d = row.candx_days; s = [row.scr_days0, row.scr_days1, row.scr_days2]
        if not np.isfinite(d): return np.nan
        # diagnosis in year k if after screen k and before screen k+1 (falls back to 365-day years after T2)
        for k in (2, 1, 0):
            if np.isfinite(s[k]) and d >= s[k]: return k if k < 2 else max(2, int(np.floor(d / 365.25)))
        return 0
    yd = pm.apply(yr_from_days, axis=1).values.astype(float); cy = pm.cancyr.values.astype(float); okc = np.isfinite(yd) & np.isfinite(cy)
    chk["cancyr_vs_candx_days_agreement"] = dict(exact=float((yd[okc] == cy[okc]).mean()), within1=float((np.abs(yd[okc] - cy[okc]) <= 1).mean()), n=int(okc.sum()),
                                                 note="per malignant annotation; year from candx_days vs scr_days0..2, 365.25-day years after T2")
    # cross-check with IDC: LUNA25 SeriesInstanceUID found in the NLST (IDC) cohort -> screen_T from nlst_meta_time
    csv = pd.read_csv(os.path.expanduser("~/paper_pathology/data/luna25/LUNA25_Public_Training_Development_Data.csv"))
    assert (csv.AnnotationID.values == D["laid"]).all()
    idc = D["M"].drop_duplicates("series").set_index("series").screen_T
    hit = csv.SeriesInstanceUID.isin(idc.index).values
    chk["idc_series_overlap"] = dict(n_annotations=int(hit.sum()), n_series=int(csv.SeriesInstanceUID[hit].nunique()),
                                     agreement=float((idc.reindex(csv.SeriesInstanceUID[hit]).values == T[hit]).mean()) if hit.any() else None)
    # NLST meta_time provenance: cancyr equals nlst_prsn and prediag = screen_T < cancyr
    M = D["M"]; pc = P.reindex(M.PatientID.astype(str)).cancyr.values.astype(float); mc = M.cancyr.values.astype(float)
    chk["nlst_meta_time_cancyr_matches_prsn"] = float(np.mean((pc == mc) | (np.isnan(pc) & np.isnan(mc))))
    chk["nlst_meta_time_prediag_rule"] = float(np.mean(M.prediag.values == ((M.label.values == 1) & (M.screen_T.values < mc))))
    chk["nlst_meta_time_prediag_rule_any_label"] = float(np.mean(M.prediag.values == (M.screen_T.values < mc)))  # NaN cancyr compares False
    out["year_mapping_check"] = chk
    # ---- analysis
    pre = (ly == 1) & (T < cancyr); diag = (ly == 1) & (T == cancyr); post = (ly == 1) & (T > cancyr); nan = (ly == 1) & ~np.isfinite(cancyr)
    out["luna25_malignant"] = dict(total=int(mal.sum()), prediagnostic=int(pre.sum()), diagnosis_year=int(diag.sum()), after_diag_year=int(post.sum()), cancyr_missing=int(nan.sum()),
                                   prediag_by_lag={str(int(k)): int(v) for k, v in pd.Series((cancyr - T)[pre]).value_counts().sort_index().items()})
    cohorts = {"all": np.ones(len(ly), bool), "excl_prediag": ~pre, "diag_year_vs_benign": (ly == 0) | diag, "prediag_vs_benign": (ly == 0) | pre}
    B = boots(ly, lpid); res = {}
    for cn, cm in cohorts.items():
        res[cn] = dict(**nsum(ly[cm], lpid[cm]), **summarise(ly[cm], lpid[cm], {k: L[k][cm] for k in MODELS}))
    # paired change all -> excl_prediag (same participant resamples)
    def auc_sub(s, b, cm):
        b = b[cm[b]]; return roc_auc_score(ly[b], s[b])
    res["change_excl_minus_all"] = {}
    for k in MODELS:
        s = L[k]; d = np.array([auc_sub(s, b, ~pre) - roc_auc_score(ly[b], s[b]) for b in B])
        res["change_excl_minus_all"][k] = dict(d=float(roc_auc_score(ly[~pre], s[~pre]) - roc_auc_score(ly, s)), ci=ci(d))
    out["luna25_auc"] = res
    # size distributions
    M = D["M"]; ind = D["ind"]; ny = M.label.values[ind].astype(int); na = D["NS"]["Size (automatic)"][ind]; la = L["Size (automatic)"]
    q = lambda a: [float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75))]
    out["size"] = dict(luna25_auto_auc=res["all"]["Size (automatic)"], luna25_excl_prediag_auto_auc=res["excl_prediag"]["Size (automatic)"],
                       nlst_independent_auto_auc=auc_block(D, ind, ["CNN", "Size (automatic)"])["Size (automatic)"],
                       median_iqr_mm=dict(luna25_benign=q(la[ly == 0]), luna25_malig=q(la[ly == 1]), luna25_malig_prediag=q(la[pre]), luna25_malig_diagyear=q(la[diag]),
                                          nlst_benign=q(na[ny == 0]), nlst_malig=q(na[ny == 1])))
    return out


# ------------------------------------------------------------------ C8 automatic size agreement
def c8(D):
    M = D["M"]; auto = D["NS"]["Size (automatic)"]; rad = D["NS"]["Diameter (NLST radiologist)"]; out = {}
    lab = M.label.values >= 0
    def sp(sel, ref, name):
        a, r, p = auto[sel], ref[sel], M.PatientID.values[sel]; rho = stats.spearmanr(a, r).statistic
        bs = [stats.spearmanr(a[b], r[b]).statistic for b in boot_idx(p)]
        out[name] = dict(n=int(sel.sum()), participants=int(len(np.unique(p))), spearman=float(rho), ci=ci(bs),
                         median_auto=float(np.median(a)), median_ref=float(np.median(r)), median_diff_auto_minus_ref=float(np.median(a - r)),
                         median_diff_ci=ci([np.median(a[b] - r[b]) for b in boot_idx(p)]), auto_zero_frac=float((a == 0).mean()))
    sp(D["bm"], rad, "vs_nlst_radiologist_all_linked")
    sp(D["bm"] & D["ind"], rad, "vs_nlst_radiologist_independent_linked")
    sp(lab & (M.source == "nlstseg").values, M.diam_mm.values, "vs_nlstseg_mask_equiv_diam")
    sp(lab & (M.source == "lidc_annot_nlst501").values, M.diam_mm.values, "vs_lidc_reader_median_volume_diam")
    sp(lab & (M.source == "nlst_sybil").values, M.diam_mm.values, "vs_sybil_box_extent_sensitivity")
    Bv = D["B"]; att = np.where(Bv.nonsolid.values == 1, "nonsolid", np.where(Bv.partsolid.values == 1, "partsolid", "solid"))
    out["by_attenuation_linked"] = {}
    for a_ in ("solid", "partsolid", "nonsolid"):
        s = D["bm"] & (att == a_)
        if s.sum() >= 5:
            r = auto[s] / rad[s]; out["by_attenuation_linked"][a_] = dict(n=int(s.sum()), median_ratio_auto_to_rad=float(np.median(r)),
                                                                           auto_zero_frac=float((auto[s] == 0).mean()), spearman=float(stats.spearmanr(auto[s], rad[s]).statistic))
    lz = np.load(f"{FM}/feats/auto_vol.npy"); out["luna25_auto_zero_frac"] = float((lz == 0).mean())
    return out


# ------------------------------------------------------------------ C10 learning curve, frozen FMs
def c10(D, fracs=(0.10, 0.25, 0.50), reps=3):
    y, pid = D["ly"], D["lpid"]; fo = folds(pid); out = {}
    feats = {"FMCIB frozen": (np.load(f"{FM}/feats/fmcib_luna25.npy"), [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], f"{FM}/feats/fmcib_oof_nested.npy"),
             "CT-FM frozen": (np.load(f"{FM}/feats/ctfm_luna25_l4.npy"), [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1], f"{FM}/feats/ctfm_l4_oof_nested.npy")}
    B = boots(y, pid)
    for name, (F, Cs, full) in feats.items():
        fit = lambda C, a, b_: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(F[a], y[a]).predict_proba(F[b_])[:, 1]
        R = {}
        for fr in fracs:
            oofs, chosen = [], []
            for rep in range(reps):
                oof = np.zeros(len(y)); ch = []
                for k in range(5):
                    trp = np.array(sorted(set(pid[fo != k]))); rng = np.random.RandomState(1000 * rep + k)
                    keep = set(rng.choice(trp, max(8, int(round(fr * len(trp)))), replace=False))
                    tr = np.where((fo != k) & np.isin(pid, list(keep)))[0]; inner = folds(pid[tr], 4); best = None
                    for C in Cs:
                        p = np.zeros(len(tr))
                        for j in range(4): p[inner == j] = fit(C, tr[inner != j], tr[inner == j])
                        best = max(best or (0, C), (roc_auc_score(y[tr], p), C))
                    ch.append(best[1]); oof[fo == k] = fit(best[1], tr, np.where(fo == k)[0])
                oofs.append(oof); chosen.append(ch)
                print(f"C10 {name} frac {fr} rep {rep}: {roc_auc_score(y, oof):.3f} C={ch}", flush=True)
            per = [float(roc_auc_score(y, o)) for o in oofs]
            bs = [np.mean([roc_auc_score(y[b], o[b]) for o in oofs]) for b in B]
            R[f"{fr:g}"] = dict(auc_mean_over_reps=float(np.mean(per)), ci=ci(bs), per_rep=per, chosen_C=chosen)
            np.save(f"{RES}/c10_{name.split()[0].lower().replace('-', '')}_frac{fr:g}_oof.npy", np.array(oofs))
        o = np.load(full); R["1"] = dict(auc_mean_over_reps=float(roc_auc_score(y, o)), ci=ci([roc_auc_score(y[b], o[b]) for b in B]), per_rep=None,
                                         note="saved nested OOF of the submitted analysis (same procedure, full training partition)")
        out[name] = R
    out["cnn_reference"] = dict(full_seed0=float(roc_auc_score(y, np.load(f"{EXP}/preds/luna25_cvck_oof.npy"))))
    pm = f"{EXP}/preds/luna25_matched_oof.npy"
    if os.path.exists(pm): out["cnn_reference"]["n_train_1930_seed0"] = float(roc_auc_score(y, np.load(pm)))
    out["note"] = "Fractions of training participants within each outer fold; nested 4-fold inner CV for C as fm_check.py/ctfm_probe.py; 3 random subsamples per fraction."
    return out


# ------------------------------------------------------------------ C11 montage of malignant < 4 mm nodules
def c11(D):
    M = D["M"]; auto = D["NS"]["Size (automatic)"]; rad = D["NS"]["Diameter (NLST radiologist)"]
    sel = np.where(D["ind"] & (M.label.values == 1) & (auto < 4))[0]
    X = np.load(f"{FM}/feats/nlst_cnn.npy", mmap_mode="r")
    Bv = D["B"]; info = []
    for i in sel:
        lk = bool(Bv.matched.fillna(False).values[i]) and np.isfinite(rad[i])
        att = "" if not lk else ("NS" if Bv.nonsolid.values[i] == 1 else "PS" if Bv.partsolid.values[i] == 1 else "S")
        info.append(dict(idx=int(i), aid=M.aid.values[i], source=M.source.values[i], auto_mm=float(auto[i]),
                         nlst_mm=float(rad[i]) if lk else None, linked=bool(Bv.matched.fillna(False).values[i]), att=att, screen_T=int(M.screen_T.values[i]), cnn=float(D["NS"]["CNN"][i])))
    src = {"nlst_sybil": "Sybil", "nlstseg": "NLSTSeg", "lidc_annot_nlst501": "LIDC"}
    per_page, files = 20, []
    tile, gap, lab_h, ncol = 1.15, 0.06, 0.42, 4  # inches
    for pg in range(int(np.ceil(len(info) / per_page))):
        chunk = info[pg * per_page:(pg + 1) * per_page]; nrow = int(np.ceil(len(chunk) / ncol))
        cw = 3 * tile + 2 * gap + 0.35; rh = tile + lab_h + 0.12; W_, H_ = ncol * cw + 0.2, nrow * rh + 0.45
        fig = plt.figure(figsize=(W_, H_))
        for j, d in enumerate(chunk):
            r, c = divmod(j, ncol); v = np.asarray(X[d["idx"]], np.float32)
            x0 = 0.1 + c * cw; y0 = H_ - 0.45 - (r + 1) * rh + 0.06
            for vi, im in enumerate([v[32], v[::-1, 32, :], v[::-1, :, 32]]):
                ax = fig.add_axes([(x0 + vi * (tile + gap)) / W_, y0 / H_, tile / W_, tile / H_]); ax.axis("off")
                ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                for (xa, ya, xb, yb) in ((32, 1, 32, 11), (32, 53, 32, 63), (1, 32, 11, 32), (53, 32, 63, 32)):  # centre ticks off the lesion
                    ax.plot([xa, xb], [ya, yb], color="#E69F00", lw=1.0)
                ax.plot([3, 13], [60, 60], color="white", lw=1.5)  # 10 mm scale bar
                ax.text(62, 2, "ACS"[vi], color="white", fontsize=6, ha="right", va="top")
            nl = ("NLST %.0f mm %s" % (d["nlst_mm"], d["att"])) if d["nlst_mm"] is not None else ("NLST linked, no diameter" if d["linked"] else "NLST not linked")
            fig.text(x0 / W_, (y0 + tile + 0.03) / H_, f"#{pg * per_page + j + 1}  {d['aid']}\n{src[d['source']]}, T{d['screen_T']}, auto {d['auto_mm']:.1f} mm, {nl}",
                     fontsize=6.5, va="bottom", ha="left")
        fig.text(0.5, 1 - 0.12 / H_, f"Malignant nodules with automatic diameter < 4 mm, NLST independent cohort, page {pg + 1}. A/C/S = axial/coronal/sagittal "
                 f"central slices of the 64 mm patch (1 mm voxels, -1000/400 HU). Orange ticks mark the annotation centre; white bar = 10 mm. "
                 f"NS/PS/S = NLST attenuation.", fontsize=7, ha="center", va="top", wrap=True)
        f = f"{FIG}/c11_malig_lt4mm_page{pg + 1}.png"; fig.savefig(f, dpi=200); plt.close(fig); files.append(f)
    pd.DataFrame(info).drop(columns="idx").assign(rating_on_lesion_off_lesion_ggn="").to_csv(f"{RES}/c11_malig_lt4mm_list.csv", index=False)
    I = pd.DataFrame(info)
    return dict(n=len(info), by_source=I.source.value_counts().to_dict(), linked=int(I.linked.sum()), linked_with_diameter=int(I.nlst_mm.notna().sum()),
                linked_median_nlst_mm=float(I.nlst_mm.median()), linked_attenuation=I[I.nlst_mm.notna()].att.value_counts().to_dict(),
                auto_zero=int((I.auto_mm == 0).sum()), files=files, rating_sheet=f"{RES}/c11_malig_lt4mm_list.csv")


# ------------------------------------------------------------------ readable summary with preview comparison
PREVIEW = {  # PLAN.md section 2 / 4.9 point estimates (no bootstrap)
    ("C1", "auto_all"): {"CNN": .910, "FMCIB frozen": .844, "CT-FM frozen": .678, "Size (automatic)": .501},
    ("C2", "nlst_sybil"): {"CNN": .938, "FMCIB frozen": .867, "CT-FM frozen": .747, "Size (automatic)": .726},
    ("C2", "nlstseg"): {"CNN": .952, "FMCIB frozen": .913, "CT-FM frozen": .691, "Size (automatic)": .803},
    ("C2", "lidc_annot_nlst501"): {"CNN": .958, "FMCIB frozen": .932, "CT-FM frozen": .694, "Size (automatic)": .823},
    ("C3", "auto_ge4"): {"CNN": .945, "FMCIB frozen": .907, "CT-FM frozen": .726, "Size (automatic)": .671},
    ("C3", "auto_ge6"): {"CNN": .955, "FMCIB frozen": .927, "CT-FM frozen": .747, "Size (automatic)": .646},
    ("C5", "linked_all"): {"CNN": .924, "Brock model": .887, "FMCIB frozen": .886, "Diameter (NLST radiologist)": .873},
    ("C5", "linked_T0"): {"CNN": .932, "Brock model": .888, "FMCIB frozen": .897, "Diameter (NLST radiologist)": .873},
    ("C5", "independent_T0_all"): {"CNN": .957, "FMCIB frozen": .916, "CT-FM frozen": .734, "Size (automatic)": .818},
}
PREVIEW_N = {("C1", "auto_all"): (842, 421, 444), ("C2", "nlst_sybil"): (None, 136, None), ("C2", "nlstseg"): (None, 307, None),
             ("C2", "lidc_annot_nlst501"): (None, 66, None), ("C3", "auto_ge4"): (1229, 435, 572), ("C3", "auto_ge6"): (884, 362, None),
             ("C5", "linked_all"): (477, 308, 377), ("C5", "linked_T0"): (298, 132, 214), ("C5", "independent_T0_all"): (2057, 219, None)}


def f3(r):
    return f"{r['auc']:.3f} ({r['ci'][0]:.3f}–{r['ci'][1]:.3f})"


def fd(r):
    d = r.get("diff_vs_CNN") or r.get("diff_vs_Brock model")
    return "" if d is None else f"{d['d']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}); p={d['p']:.3f}"


def auc_table(r, key=None, title="", ref="CNN"):
    L = [f"\n**{title}** — n={r['n']} nodules, {r['malig']} malignant, {r['participants']} participants\n",
         f"| Model | AUROC (95% CI) | {'CNN' if ref == 'CNN' else ref} minus model (95% CI); bootstrap p | Preview | Note |", "|---|---|---|---|---|"]
    pv = PREVIEW.get(key, {}); notes = []
    for m, v in r.items():
        if not isinstance(v, dict) or "auc" not in v: continue
        p = pv.get(m); note = ""
        if p is not None and abs(v["auc"] - p) > 0.01: note = f"differs from preview by {v['auc'] - p:+.3f}"
        L.append(f"| {m} | {f3(v)} | {fd(v)} | {'' if p is None else f'{p:.3f}'} | {note} |")
    pn = PREVIEW_N.get(key)
    if pn:
        got = (r["n"], r["malig"], r["participants"]); diff = [f"{n} {g} vs preview {e}" for n, g, e in zip(("n", "malignant", "participants"), got, pn) if e is not None and e != g]
        if diff: L.append(f"\nCount note: {'; '.join(diff)}.")
    return "\n".join(L)


def summary():
    R = json.load(open(JS)); W = ["# CPU revision analyses (EURA-D-26-05973 resubmission)\n",
        "Generated by `src/rev_cpu_analyses.py` from frozen predictions. 95% CIs: 2000-resample participant-level bootstrap; differences are paired "
        "(same resamples). 'Preview' = PLAN.md §2 point estimate; a note is added where the new point estimate differs by more than 0.01.\n"]
    if "C1" in R:
        W.append("\n## C1 Size-matched malignant vs benign (1:1 nearest neighbour, caliper 1 mm, without replacement, random order, 10 seeds)\n")
        for vn, t in [("auto_all", "Automatic diameter, NLST independent cohort"), ("auto_lidc_only", "Automatic diameter, LIDC annotation source only"),
                      ("radiologist_linked", "NLST radiologist diameter, linked nodules"), ("annotation_diam_sensitivity", "Annotation-derived diameter (sensitivity; meaning differs by source)")]:
            v = R["C1"][vn]
            W.append(auc_table(v["primary_seed0"], ("C1", vn), f"{t} — seed 0 (available: {v['available_malig']} malignant, {v['available_benign']} benign)"))
            W.append("\nAcross seeds (point AUROC median [min–max]): " + "; ".join(f"{m} {a['auc_median']:.3f} [{a['auc_range'][0]:.3f}–{a['auc_range'][1]:.3f}]" for m, a in v["across_seeds"].items())
                     + f". Matched n per seed: {sorted(set(x[0] for x in v['per_seed_n']))}.\n")
        if R["C1"]["auto_lidc_only"]["primary_seed0"]["malig"] != 59:
            W.append(f"\nCount note: LIDC-only matched malignant = {R['C1']['auto_lidc_only']['primary_seed0']['malig']} (preview 59).\n")
    if "C2" in R:
        W.append("\n## C2 Per annotation source (malignant of one source vs all benign, NLST independent)\n")
        W.append(f"Benign sources: {R['C2']['benign_sources']}. No benign control from Sybil/NLSTSeg exists (limitation).\n")
        for s, t in [("nlst_sybil", "NLST-Sybil malignant"), ("nlstseg", "NLSTSeg malignant"), ("lidc_annot_nlst501", "LIDC-protocol malignant"),
                     ("lidc_source_both_classes", "LIDC source only, both classes")]:
            W.append(auc_table(R["C2"][s], ("C2", s), t))
    if "C3" in R:
        W.append("\n## C3 Actionable nodules\n")
        for s, t in [("auto_ge4", "Automatic diameter ≥ 4 mm"), ("auto_ge6", "Automatic diameter ≥ 6 mm"),
                     ("radiologist_linked_ge4_all", "Linked nodules, NLST radiologist diameter ≥ 4 mm (all linked)"), ("radiologist_linked_ge6", "Linked nodules, NLST radiologist diameter ≥ 6 mm")]:
            W.append(auc_table(R["C3"][s], ("C3", s), t))
        W.append(f"\nMalignant nodules with automatic diameter < 4 mm that are linked to an NLST record (≥ 4 mm by definition): {R['C3']['malig_auto_lt4_but_linked']}.\n")
    if "C4" in R:
        c = R["C4"]; W.append("\n## C4 Calibration and decision curves\n")
        W.append(f"Prevalence: LUNA25 {c['prevalence']['luna25']:.3f}; NLST independent {c['prevalence']['nlst_independent']:.3f}; linked {c['prevalence']['nlst_linked']:.3f}.\n")
        pv = {("luna25_oof_raw", "CNN"): dict(mean_p=.283, slope=.92, citl=-2.13), ("nlst_independent_raw", "CNN"): dict(mean_p=.242, slope=1.18, citl=-.34, brier=.068),
              ("nlst_independent_raw", "FMCIB frozen"): dict(slope=1.28, citl=-.65, brier=.093), ("nlst_linked_raw", "Brock model"): dict(mean_p=.163, slope=.99, citl=3.81)}
        for sn, t in [("luna25_oof_raw", "LUNA25 OOF, raw"), ("nlst_independent_raw", "NLST independent, raw"), ("nlst_independent_platt", "NLST independent, Platt-recalibrated on LUNA25 OOF"),
                      ("nlst_linked_raw", "Linked nodules, raw"), ("nlst_linked_platt", "Linked nodules, Platt-recalibrated on LUNA25 OOF")]:
            W.append(f"\n**{t}**\n\n| Model | Mean p | Slope (95% CI) | CITL (95% CI) | Brier (95% CI) | O/E | Preview / note |\n|---|---|---|---|---|---|---|")
            for m, v in c[sn].items():
                p = pv.get((sn, m), {}); nt = [f"{k} {p[k]} (now {v[k]:.3f}{'; >0.01 off' if abs(v[k] - p[k]) > 0.01 else ''})" for k in p]
                W.append(f"| {m} | {v['mean_p']:.3f} | {v['slope']:.2f} ({v['slope_ci'][0]:.2f}–{v['slope_ci'][1]:.2f}) | {v['citl']:+.2f} ({v['citl_ci'][0]:+.2f} to {v['citl_ci'][1]:+.2f}) | "
                         f"{v['brier']:.3f} ({v['brier_ci'][0]:.3f}–{v['brier_ci'][1]:.3f}) | {v['oe_ratio']:.2f} | {'; '.join(nt)} |")
        W.append("\nCITL = intercept with logit(p) as offset (positive = model underestimates risk). Slope from logistic regression of outcome on logit(p).\n")
        W.append(f"\n**Decision curves.** {c['dca_note']} NB−treat-all compares with treating everyone; at low prevalence treat-all is negative, so compare with treat-none (0) as well.\n\n| Setting | Model | NB at 5% (95% CI) | NB at 10% (95% CI) | NB at 20% (95% CI) | NB−treat-all at 10% (95% CI) |\n|---|---|---|---|---|---|")
        for sn, r in c["dca"].items():
            for m, v in r["models"].items():
                a = v["at"]; g = lambda t: f"{a[t]['nb']:.4f} ({a[t]['ci'][0]:.4f}–{a[t]['ci'][1]:.4f})"
                W.append(f"| {sn} (prev {r['prevalence_used']:.3f}) | {m} | {g('0.05')} | {g('0.1')} | {g('0.2')} | {a['0.1']['nb_minus_treat_all_ci'][0]:+.4f} to {a['0.1']['nb_minus_treat_all_ci'][1]:+.4f} |")
        W.append("\nFigures: `results/figures/rev_calibration.{png,pdf}`, `results/figures/rev_dca.{png,pdf}` (+ `_grayscale_check.png`).\n")
    if "C5" in R:
        W.append("\n## C5 Brock model, baseline (T0) screens only\n")
        for s, t, ref in [("linked_all", "All linked nodules", "CNN"), ("linked_T0", "Linked nodules on T0 screens", "CNN"),
                          ("linked_all_vs_brock", "All linked, differences vs Brock (Brock minus model)", "Brock model"),
                          ("linked_T0_vs_brock", "T0 linked, differences vs Brock (Brock minus model)", "Brock model"),
                          ("independent_T0_all", "All independent nodules on T0 screens (PLAN 4.9)", "CNN")]:
            W.append(auc_table(R["C5"][s], ("C5", s), t, ref=ref))
        W.append(f"\nT0 linked malignant by cancer year: {R['C5']['linked_T0_malignant_cancyr']}. Screening round by label (independent): {R['C5']['independent_round_by_label']}.\n")
    if "C7" in R:
        c = R["C7"]; ch = c["year_mapping_check"]; W.append("\n## C7 LUNA25 pre-diagnostic labelling and the CV–external gap\n")
        W.append("**Year-mapping check (T = StudyDate year − 1999):**\n")
        W.append(f"- StudyDate values: {ch['unique_dates']} (all 2 January: {ch['all_jan02']}); LUNA25 participants in nlst_prsn: {ch['luna25_pids_in_prsn']:.3f}.")
        W.append("\n| Check | T = year−1999 | T−1 | T+1 |\n|---|---|---|---|")
        for k in ch["mapping_T_eq_year_minus_1999"]:
            W.append(f"| {k} | {ch['mapping_T_eq_year_minus_1999'][k]:.3f} | {ch['alt_shift_minus1'][k]:.3f} | {ch['alt_shift_plus1'][k]:.3f} |")
        W.append(f"\n- cancyr vs candx_days/scr_days: {ch['cancyr_vs_candx_days_agreement']}.")
        W.append(f"- IDC series overlap: {ch['idc_series_overlap']}.")
        W.append(f"- nlst_meta_time.csv: cancyr matches nlst_prsn {ch['nlst_meta_time_cancyr_matches_prsn']:.3f}; prediag == (malignant & screen_T < cancyr) {ch['nlst_meta_time_prediag_rule']:.3f}; prediag == (screen_T < cancyr, any label) {ch['nlst_meta_time_prediag_rule_any_label']:.3f}.\n")
        lm = c["luna25_malignant"]; W.append(f"\nLUNA25 malignant annotations: {lm} (preview 257 of 555 pre-diagnostic).\n")
        for s, t in [("all", "LUNA25 OOF, all annotations"), ("excl_prediag", "LUNA25 OOF, pre-diagnostic malignant removed"),
                     ("diag_year_vs_benign", "LUNA25 OOF, diagnosis-year malignant vs benign"), ("prediag_vs_benign", "LUNA25 OOF, pre-diagnostic malignant vs benign")]:
            W.append(auc_table(c["luna25_auc"][s], None, t))
        W.append("\n| Model | AUROC change, excl. pre-diagnostic minus all (95% CI) |\n|---|---|")
        for m, v in c["luna25_auc"]["change_excl_minus_all"].items(): W.append(f"| {m} | {v['d']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) |")
        a_all, a_ex = c["luna25_auc"]["all"]["CNN"]["auc"], c["luna25_auc"]["excl_prediag"]["CNN"]["auc"]
        if abs(a_all - .879) > .01 or abs(a_ex - .926) > .01: W.append(f"\nPreview note: CNN {a_all:.3f} → {a_ex:.3f} vs preview 0.879 → 0.926.")
        sz = c["size"]; W.append(f"\nAuto-size AUROC: LUNA25 {f3(sz['luna25_auto_auc'])} (preview 0.681); LUNA25 excl. pre-diagnostic {f3(sz['luna25_excl_prediag_auto_auc'])}; "
                                 f"NLST independent {f3(sz['nlst_independent_auto_auc'])} (preview 0.785). Median [IQR] auto diameter (mm): " +
                                 "; ".join(f"{k} {v[0]:.1f} [{v[1]:.1f}–{v[2]:.1f}]" for k, v in sz["median_iqr_mm"].items()) + " (preview benign 4.5 LUNA25 vs 2.8 NLST).\n")
    if "C8" in R:
        c = R["C8"]; W.append("\n## C8 Automatic size agreement\n\n| Comparison | n | Spearman (95% CI) | Median auto / ref (mm) | Median diff auto−ref (95% CI) | Auto = 0 | Preview |\n|---|---|---|---|---|---|---|")
        pv = {"vs_nlst_radiologist_all_linked": .62, "vs_nlstseg_mask_equiv_diam": .73, "vs_lidc_reader_median_volume_diam": .37}
        for k, v in c.items():
            if not isinstance(v, dict) or "spearman" not in v: continue
            p = pv.get(k); note = "" if p is None else f"{p:.2f}" + (" (>0.01 off)" if abs(v["spearman"] - p) > .01 else "")
            W.append(f"| {k} | {v['n']} | {v['spearman']:.3f} ({v['ci'][0]:.3f}–{v['ci'][1]:.3f}) | {v['median_auto']:.1f} / {v['median_ref']:.1f} | "
                     f"{v['median_diff_auto_minus_ref']:+.1f} ({v['median_diff_ci'][0]:+.1f} to {v['median_diff_ci'][1]:+.1f}) | {v['auto_zero_frac']:.3f} | {note} |")
        W.append(f"\nBy NLST attenuation (linked): {c['by_attenuation_linked']}. LUNA25 auto volume = 0: {c['luna25_auto_zero_frac']:.3f}. Preview LIDC auto=0: 0.118.\n")
    if "C10" in R:
        c = R["C10"]; W.append("\n## C10 Learning curve, frozen FM + logistic regression (LUNA25 OOF AUROC)\n\n| Training fraction | FMCIB frozen (95% CI) | CT-FM frozen (95% CI) |\n|---|---|---|")
        for fr in ("0.1", "0.25", "0.5", "1"):
            g = lambda m: f"{c[m][fr]['auc_mean_over_reps']:.3f} ({c[m][fr]['ci'][0]:.3f}–{c[m][fr]['ci'][1]:.3f})" + (f" reps {['%.3f' % x for x in c[m][fr]['per_rep']]}" if c[m][fr].get("per_rep") else "")
            W.append(f"| {fr} | {g('FMCIB frozen')} | {g('CT-FM frozen')} |")
        W.append(f"\nCNN reference: {c['cnn_reference']}. {c['note']} 100% = saved submitted nested OOF.\n")
    if "C11" in R:
        c = R["C11"]; W.append(f"\n## C11 Montage of malignant nodules with automatic diameter < 4 mm (not rated)\n\nn={c['n']}; by source {c['by_source']}; linked to NLST record {c['linked']} "
                               f"(median NLST diameter {c['linked_median_nlst_mm']:.1f} mm; attenuation {c['linked_attenuation']}); auto size 0: {c['auto_zero']}. "
                               f"Preview: 74 = 36 NLSTSeg, 34 Sybil, 4 LIDC; 37 linked, median 9 mm; 18 nonsolid, 4 part-solid; 18 auto 0.\n\nFiles: " + ", ".join(f"`{os.path.basename(f)}`" for f in c["files"]) +
                               f". Rating sheet (empty column for the human rater): `{os.path.basename(c['rating_sheet'])}`.\n")
    open(f"{RES}/rev_cpu_summary.md", "w").write("\n".join(W)); print("summary written")


SECTIONS = dict(C1=c1, C2=c2, C3=c3, C4=c4, C5=c5, C7=c7, C8=c8, C10=c10, C11=c11)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=",".join(SECTIONS)); ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.summary: summary(); sys.exit()
    D = load(); R = json.load(open(JS)) if os.path.exists(JS) else {}
    for s in a.only.split(","):
        t = time.time(); R[s] = jd(SECTIONS[s](D)); R.setdefault("_runtime_s", {})[s] = round(time.time() - t, 1)
        json.dump(R, open(JS, "w"), indent=1); print(f"== {s} done in {time.time() - t:.0f}s", flush=True)
    summary()
