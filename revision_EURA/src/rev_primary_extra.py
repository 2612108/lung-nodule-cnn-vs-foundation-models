"""Round-2 mock-review additions to the primary analysis (20/12/2026). Reads saved predictions only; trains nothing.
1. Like-for-like: each single CNN seed (5-fold ensemble of one seed) versus the fully fine-tuned foundation models (one model per fold),
   LUNA25 out-of-fold and independent NLST, paired participant-level bootstrap (2000 resamples).
2. Decision curves reweighted to 1% and 2% malignancy (Platt-recalibrated on LUNA25 out-of-fold, prior-shifted), primary + best frozen models.
3. ESM Tables S1/S2 for the primary models: NLST participants also in LUNA25, and pre-diagnostic NLST-Sybil locations vs benign.
Writes revision_EURA/results/rev_primary_extra.json.   CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 10 ~/paper_fm/venv/bin/python -I rev_primary_extra.py"""
import os, sys, json, time
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_cpu_analyses as rca  # noqa: E402
from rev_cpu_analyses import summarise, jd, RES, auc_block, platt_fit, platt_apply, boots, nb_curve, treat_all, prior_shift, THR, ci  # noqa: E402

PR = os.path.expanduser("~/paper_fm/revision_EURA/preds"); t0 = time.time()
D = rca.load(); ly, lpid = D["ly"], D["lpid"]
ld = lambda t: (np.load(f"{PR}/{t}_oof.npy"), np.load(f"{PR}/{t}_nlst.npy"))
FT = {"FMCIB fully fine-tuned": "G9_fmcib_full32_ens", "CT-FM fully fine-tuned": "G9_ctfm_full32_ens"}   # G9 primary (21/12)
FTS = {"seed 1": "s0", "seed 2": "s100", "seed 3": "s200"}   # G9 single seeds paired with CNN seeds (same base seeds 0/100/200)
BEST = {"FMCIB frozen, best": "G3a_fmcib_off64", "CT-FM frozen, best": "G3a_ctfm_32"}   # chosen by LUNA25 OOF in rev_primary.py
for k, t in {**FT, **BEST}.items(): D["L"][k], D["NS"][k] = ld(t)
M = D["M"]; ind = D["ind"]; y = M.label.values[ind].astype(int); pid = M.PatientID.values[ind]
Q = json.load(open(f"{RES}/rev_primary.json"))
assert Q["selection_frozen_best"]["FMCIB"]["chosen"] == "FMCIB frozen, 64 mm" and Q["selection_frozen_best"]["CT-FM"]["chosen"] == "CT-FM frozen, 32 mm"
out = {"note": __doc__}

# 1. single CNN seeds
Z = np.load(os.path.expanduser("~/paper_fm/feats/nlst_scores.npz"))
seeds = {"seed 1": "cvck", "seed 2": "cv_s1", "seed 3": "cv_s2"}
per = {}
for sn, t in seeds.items():
    sl = np.load(f"{rca.EXP}/preds/luna25_{t}_oof.npy"); sz = Z[f"CNN seed {t}"]
    ref = f"CNN {sn}"
    fs = {k: ld(t.replace("_ens", "_" + FTS[sn])) for k, t in FT.items()}   # the FM run with the same seed
    per[sn] = dict(luna25=summarise(ly, lpid, {ref: sl, **{k: fs[k][0] for k in FT}}, ref=ref),
                   nlst_independent=summarise(y, pid, {ref: sz[ind], **{k: fs[k][1][ind] for k in FT}}, ref=ref))
    print(sn, {c: {k: round(v["auc"], 3) for k, v in per[sn][c].items()} for c in per[sn]}, flush=True)
out["single_seed_vs_ft"] = per
print(f"seeds {time.time() - t0:.0f}s", flush=True)

# 2. reweighted decision curves
CAL = ["CNN", *FT, *BEST]; pl = float(ly.mean())
platt = {k: platt_fit(ly, D["L"][k]) for k in CAL}; rec = {k: platt_apply(platt[k], D["NS"][k]) for k in CAL}
keyt = [0.02, 0.05, 0.10, 0.20]; dca = {}
for pi in (0.02, 0.01):
    S = {k: prior_shift(rec[k][ind], pl, pi) for k in CAL}; B = boots(y, pid)
    r = dict(thresholds=THR.tolist(), prevalence_used=pi, treat_all=treat_all(pi).tolist(), models={})
    for k, s in S.items():
        cur = nb_curve(y, s, prev=pi); bs = np.array([nb_curve(y[b], s[b], thr=np.array(keyt), prev=pi) for b in B])
        ta = treat_all(pi, np.array(keyt))
        r["models"][k] = dict(net_benefit=cur.tolist(), at={f"{t:g}": dict(nb=float(cur[np.argmin(np.abs(THR - t))]), ci=ci(bs[:, j]),
                              nb_minus_treat_all_ci=ci(bs[:, j] - ta[j])) for j, t in enumerate(keyt)})
    dca[f"nlst_independent_platt_prev{pi:g}"] = r
out["dca_reweighted"] = dca
print(f"dca {time.time() - t0:.0f}s", flush=True)

# 3. overlap and pre-diagnostic cohorts (definitions as paper_stats.py)
pre = M.prediag.values.astype(bool); inl = M.in_luna25.values.astype(bool); lab = (M.label.values >= 0) & ~pre
MOD = ["CNN", *FT, *BEST]
out["nlst_overlap"] = auc_block(D, lab & inl, MOD)
out["nlst_prediagnostic"] = auc_block(D, ((M.label.values == 0) & ~inl) | (pre & ~inl), MOD)
json.dump(jd(out), open(f"{RES}/rev_primary_extra.json", "w"), indent=1)
for b in ("nlst_overlap", "nlst_prediagnostic"):
    print(b, {k: round(v["auc"], 3) for k, v in out[b].items() if isinstance(v, dict) and "auc" in v})
print(f"done {time.time() - t0:.0f}s", flush=True)
