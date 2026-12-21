"""Primary analysis of the resubmission (user decision 20/12/2026): compact CNN versus each foundation model in its best adaptation.
Primary comparators: FMCIB and CT-FM fully fine-tuned with the CNN augmentation under the CNN protocol (G9: 32 mm, 60 epochs, three seeds
averaged as for the CNN; prespecified 21/12/2026 before G9 NLST results). G5 (native input size, 15 epochs, one seed) is secondary.
Secondary comparators: the best frozen configuration of each foundation model, chosen by LUNA25 out-of-fold AUROC only (never NLST),
and the original configurations (old FMCIB scaling 50 mm, CT-FM 64 mm, frozen and last-block fine-tuned).
Reads saved predictions only; trains nothing. Writes revision_EURA/results/rev_primary.json (rev_cpu.json and paper_stats.json untouched).
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 ~/paper_fm/venv/bin/python -I rev_primary.py
Bootstrap: 2000 participant-level resamples (paper_stats.boot_idx, seed 0); diff = CNN AUROC minus arm AUROC (positive: arm worse)."""
import os, sys, json, time
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_cpu_analyses as rca  # noqa: E402
from rev_cpu_analyses import summarise, sens_spec, jd, RES, auc_block, calib_boot, platt_fit, platt_apply, bins, boots, nb_curve, treat_all, THR, ci  # noqa: E402

PR = os.path.expanduser("~/paper_fm/revision_EURA/preds")
t0 = time.time()
D = rca.load()
ld = lambda t: (np.load(f"{PR}/{t}_oof.npy"), np.load(f"{PR}/{t}_nlst.npy"))
ADD = {"FMCIB fully fine-tuned": "G9_fmcib_full32_ens", "CT-FM fully fine-tuned": "G9_ctfm_full32_ens",
       "FMCIB fully fine-tuned, native size": "G5_fmcib_full", "CT-FM fully fine-tuned, native size": "G5_ctfm_full"}
FROZEN_CAND = {"FMCIB": {"FMCIB frozen, original configuration": None, "FMCIB frozen, 32 mm": "G3a_fmcib_off32", "FMCIB frozen, 50 mm": "G3a_fmcib_off50",
                         "FMCIB frozen, 64 mm": "G3a_fmcib_off64", "FMCIB frozen, augmented features": "G3b_fmcib_aug8"},
               "CT-FM": {"CT-FM frozen, original configuration": None, "CT-FM frozen, 32 mm": "G3a_ctfm_32", "CT-FM frozen, 48 mm": "G3a_ctfm_48",
                         "CT-FM frozen, augmented features": "G3b_ctfm_aug8"}}
ORIG = {"FMCIB frozen, original configuration": "FMCIB frozen", "FMCIB last block, original configuration": "FMCIB fine-tuned",
        "CT-FM frozen, original configuration": "CT-FM frozen", "CT-FM last block, original configuration": "CT-FM fine-tuned"}
for k, src in ORIG.items(): D["L"][k] = D["L"][src]; D["NS"][k] = D["NS"][src]
for k, t in ADD.items(): D["L"][k], D["NS"][k] = ld(t)
ly = D["ly"]; sel_rule = {}
for fm, cands in FROZEN_CAND.items():
    a = {}
    for k, t in cands.items():
        if t is not None and k not in D["L"]: D["L"][k], D["NS"][k] = ld(t)
        a[k] = float(roc_auc_score(ly, D["L"][k]))
    best = max(a, key=a.get); sel_rule[fm] = dict(luna25_oof_auc=a, chosen=best)
    D["L"][f"{fm} frozen, best"] = D["L"][best]; D["NS"][f"{fm} frozen, best"] = D["NS"][best]
PRIMARY = ["CNN", "FMCIB fully fine-tuned", "CT-FM fully fine-tuned"]
BEST = ["FMCIB frozen, best", "CT-FM frozen, best"]
G5S = ["FMCIB fully fine-tuned, native size", "CT-FM fully fine-tuned, native size"]
ALL = PRIMARY + BEST + G5S + list(ORIG) + ["Size (automatic)"]
PROB = PRIMARY + BEST + G5S + list(ORIG)
SUB = PRIMARY + BEST + ["Size (automatic)"]          # models shown in subset analyses
rca.MODELS = SUB
out = {"note": __doc__, "selection_frozen_best": sel_rule, "primary": PRIMARY, "secondary_best_frozen": BEST, "secondary_ft_native": G5S, "original": list(ORIG)}

# ---------------- LUNA25 cross-validation and independent testing
M = D["M"]; ind = D["ind"]; y = M.label.values[ind].astype(int); pid = M.PatientID.values[ind]
out["luna25"] = summarise(ly, D["lpid"], {k: D["L"][k] for k in ALL})
out["nlst_independent"] = dict(**rca.nsum(y, pid), **summarise(y, pid, {k: D["NS"][k][ind] for k in ALL}))
# Holm adjustment over the two primary comparisons (independent cohort)
ps = sorted([(out["nlst_independent"][k]["diff_vs_CNN"]["p"], k) for k in PRIMARY[1:]])
holm = {}; run = 0.0
for i, (p, k) in enumerate(ps): run = max(run, min(1.0, (len(ps) - i) * p)); holm[k] = run
out["holm_primary_nlst"] = holm
nb = len(boots(y, pid)); out["bootstrap_valid_resamples_nlst"] = nb
# CNN per seed (variability)
Z = np.load(os.path.expanduser("~/paper_fm/feats/nlst_scores.npz"))
seeds_l = [np.load(f"{rca.EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")]
out["cnn_per_seed"] = dict(luna25=[float(roc_auc_score(ly, s)) for s in seeds_l],
                           nlst_independent=[float(roc_auc_score(y, Z[f"CNN seed {t}"][ind])) for t in ("cvck", "cv_s1", "cv_s2")])
# fully fine-tuned: per-fold AUROC in LUNA25 (one model per fold)
fo = rca.folds(D["lpid"])
out["per_fold_luna25"] = {k: [float(roc_auc_score(ly[fo == f], D["L"][k][fo == f])) for f in range(5)] for k in PRIMARY}
print(f"main blocks {time.time() - t0:.0f}s", flush=True)

# ---------------- operating point (90% sensitivity in LUNA25), transferred unchanged
thr = {k: float(np.quantile(D["L"][k][ly == 1], 0.10)) for k in PROB}
out["thresholds_op90"] = thr
out["luna25_op90"] = {k: sens_spec(ly, D["lpid"], D["L"][k], t) for k, t in thr.items()}
out["nlst_independent_op90"] = {k: sens_spec(y, pid, D["NS"][k][ind], t) for k, t in thr.items()}

# ---------------- subsets
lidc = (M.source == "lidc_annot_nlst501").values
out["lidc_protocol"] = auc_block(D, ind & lidc, SUB)
out["by_source"] = rca.c2(D)
out["actionable"] = rca.c3(D)
t0m = M.screen_T.values == 0
out["baseline_screens"] = auc_block(D, ind & t0m, SUB)
dia = D["NS"]["Size (automatic)"]; strata = {"< 4 mm": dia < 4, "4–8 mm": (dia >= 4) & (dia < 8), "≥ 8 mm": dia >= 8}
out["size_strata"] = {sn: auc_block(D, ind & sm, PRIMARY + BEST) for sn, sm in strata.items()}
print(f"subsets {time.time() - t0:.0f}s", flush=True)
out["size_matched"] = rca.c1(D)
print(f"size matching {time.time() - t0:.0f}s", flush=True)

# ---------------- linked nodules: Brock model and radiologist diameter
bm = D["bm"]; LM = PRIMARY + BEST + ["Brock model", "Diameter (NLST radiologist)"]
out["linked"] = auc_block(D, ind & bm, LM)                                   # ref CNN: includes CNN vs diameter
out["linked_vs_brock"] = auc_block(D, ind & bm, ["Brock model"] + PRIMARY + BEST, ref="Brock model")
out["linked_T0"] = auc_block(D, ind & bm & t0m, LM)
out["linked_T0_vs_brock"] = auc_block(D, ind & bm & t0m, ["Brock model"] + PRIMARY + BEST, ref="Brock model")
out["linked_n_with_radiologist_diameter"] = int((ind & bm & np.isfinite(D["NS"]["Diameter (NLST radiologist)"])).sum())
print(f"linked {time.time() - t0:.0f}s", flush=True)

# ---------------- LUNA25 without pre-diagnostic malignant annotations (C7 rule, recomputed for these models)
C = json.load(open(f"{RES}/rev_cpu.json"))
cancyr = None
import pandas as pd  # noqa: E402
P = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); P["pid"] = P.pid.astype(str); P = P.set_index("pid")
T = D["ldate"] // 10000 - 1999; cy = P.reindex(D["lpid"]).cancyr.values.astype(float); pre = (ly == 1) & (T < cy)
assert int(pre.sum()) == C["C7"]["luna25_malignant"]["prediagnostic"]
out["luna25_excl_prediag"] = dict(**rca.nsum(ly[~pre], D["lpid"][~pre]), **summarise(ly[~pre], D["lpid"][~pre], {k: D["L"][k][~pre] for k in SUB}))

# ---------------- calibration (raw and Platt recalibration fitted on LUNA25 out-of-fold) and decision curves
sel_b = ind & bm; yb = M.label.values[sel_b].astype(int); pb = M.PatientID.values[sel_b]
CAL = PRIMARY + BEST
platt = {k: platt_fit(ly, D["L"][k]) for k in CAL}; rec = {k: platt_apply(platt[k], D["NS"][k]) for k in CAL}
cal = {"luna25_raw": {k: calib_boot(ly, D["lpid"], D["L"][k]) for k in CAL},
       "nlst_independent_raw": {k: calib_boot(y, pid, D["NS"][k][ind]) for k in CAL},
       "nlst_independent_platt": {k: calib_boot(y, pid, rec[k][ind]) for k in CAL},
       "nlst_linked_raw": {k: calib_boot(yb, pb, D["NS"][k][sel_b]) for k in PRIMARY + ["Brock model"]},
       "platt_luna25_oof": {k: dict(intercept=a, slope=b) for k, (a, b) in platt.items()},
       "prevalence": dict(luna25=float(ly.mean()), nlst_independent=float(y.mean()), nlst_linked=float(yb.mean()))}
cal["bins"] = {"luna25_raw": {k: bins(ly, D["L"][k]) for k in CAL},
               "nlst_independent_raw": {k: bins(y, D["NS"][k][ind]) for k in CAL},
               "nlst_independent_platt": {k: bins(y, rec[k][ind]) for k in CAL},
               "nlst_linked_raw": {k: bins(yb, D["NS"][k][sel_b]) for k in PRIMARY + ["Brock model"]}}
out["calibration"] = cal
print(f"calibration {time.time() - t0:.0f}s", flush=True)
keyt = [0.02, 0.05, 0.10, 0.20]; dca = {}
sets = {"nlst_independent_raw": (y, pid, {k: D["NS"][k][ind] for k in CAL}),
        "nlst_independent_platt": (y, pid, {k: rec[k][ind] for k in CAL}),
        "nlst_linked_raw": (yb, pb, {k: D["NS"][k][sel_b] for k in PRIMARY + ["Brock model"]})}
for sn, (yy, pp, S) in sets.items():
    B = boots(yy, pp); prev = float(yy.mean())
    r = dict(thresholds=THR.tolist(), prevalence_used=prev, treat_all=treat_all(prev).tolist(), models={})
    for k, s in S.items():
        cur = nb_curve(yy, s)
        bs = np.array([nb_curve(yy[b], s[b], thr=np.array(keyt)) for b in B])
        ta = np.array([treat_all(yy[b].mean(), np.array(keyt)) for b in B])
        r["models"][k] = dict(net_benefit=cur.tolist(), at={f"{t:g}": dict(nb=float(cur[np.argmin(np.abs(THR - t))]), ci=ci(bs[:, j]),
                              nb_minus_treat_all_ci=ci(bs[:, j] - ta[:, j])) for j, t in enumerate(keyt)})
    dca[sn] = r
out["dca"] = dca
json.dump(jd(out), open(f"{RES}/rev_primary.json", "w"), indent=1)
print(f"done {time.time() - t0:.0f}s", flush=True)
for blk in ("luna25", "nlst_independent", "lidc_protocol", "linked"):
    print(blk)
    for k, r in out[blk].items():
        if isinstance(r, dict) and "auc" in r:
            d = r.get("diff_vs_CNN"); print(f"  {k:42s} {r['auc']:.3f}" + (f"  diff {d['d']:+.3f} ({d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}) p={d['p']:.3f}" if d else ""))
print("selection", json.dumps(sel_rule)); print("holm", holm); print("cnn seeds", out["cnn_per_seed"])
