"""G10 learning curve (user approved 21/12/2026, reviewer audit item 3): FMCIB and CT-FM fully fine-tuned under the G9 protocol
(32 mm, 60 epochs, lr from the G9 grid) on 10%, 25%, and 50% of the training participants (same subsamples as the CNN G7 arm),
three seeds averaged. Scored like rev_gpu_summary.py: AUROC with 2000-resample participant bootstrap; diff = original CNN (all
participants) minus arm. Also the paired comparison with the CNN trained on the same fraction (G7), diff = G7 CNN minus arm.
Writes results/rev_gpu_G10.json.  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 19 ~/paper_fm/venv/bin/python rev_gpu_summary_G10.py"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_cpu_analyses import load, summarise, jd, RES  # noqa: E402
P = os.path.expanduser("~/paper_fm/revision_EURA/preds"); SEEDS = (0, 100, 200); FR = ("0.1", "0.25", "0.5")
NAME = {"fmcib": "FMCIB", "ctfm": "CT-FM"}
D = load(); sel = D["ind"]; y = D["M"].label.values[sel].astype(int); pid = D["M"].PatientID.values[sel]
L = {"CNN": D["L"]["CNN"]}; N = {"CNN": D["NS"]["CNN"]}; seeds = {}
for m in NAME:
    for f in FR:
        k = f"{NAME[m]} {int(float(f) * 100)}% training"
        oo = [np.load(f"{P}/G10_{m}_f{f}_s{s}_oof.npy") for s in SEEDS]; nn = [np.load(f"{P}/G10_{m}_f{f}_s{s}_nlst.npy") for s in SEEDS]
        L[k], N[k] = np.mean(oo, 0), np.mean(nn, 0)
        assert len(L[k]) == len(D["ly"]) and len(N[k]) == len(D["M"]), k
        from sklearn.metrics import roc_auc_score
        seeds[k] = dict(luna25=[float(roc_auc_score(D["ly"], o)) for o in oo], nlst=[float(roc_auc_score(y, n[sel])) for n in nn])
for m, t in (("FMCIB", "G9_fmcib_full32_ens"), ("CT-FM", "G9_ctfm_full32_ens")):
    L[f"{m} 100% training"], N[f"{m} 100% training"] = np.load(f"{P}/{t}_oof.npy"), np.load(f"{P}/{t}_nlst.npy")
out = {"note": __doc__, "seeds": SEEDS, "per_seed": seeds,
       "LUNA25_5fold_OOF": summarise(D["ly"], D["lpid"], L),
       "NLST_independent": dict(n=int(sel.sum()), malig=int(y.sum()), **summarise(y, pid, {k: v[sel] for k, v in N.items()}))}
# paired with the CNN trained on the same fraction (G7)
out["vs_CNN_same_fraction"] = {}
for f in FR:
    g7 = f"G7_f{f}"; cl = np.mean([np.load(f"{P}/{g7}_s{s}_oof.npy") for s in SEEDS], 0); cn = np.mean([np.load(f"{P}/{g7}_s{s}_nlst.npy") for s in SEEDS], 0)
    pct = f"{int(float(f) * 100)}%"; arms = {"CNN": None}
    Lf = {"CNN": cl, **{f"{n} {pct} training": L[f"{n} {pct} training"] for n in NAME.values()}}
    Nf = {"CNN": cn[sel], **{f"{n} {pct} training": N[f"{n} {pct} training"][sel] for n in NAME.values()}}
    out["vs_CNN_same_fraction"][pct] = dict(LUNA25_5fold_OOF=summarise(D["ly"], D["lpid"], Lf), NLST_independent=summarise(y, pid, Nf))


import rev_cpu_analyses as rca  # noqa: E402
# participants actually trained on per fold: the fraction is drawn from the inner-training participants (after the 15% inner validation)
def n_inner_train(k):
    pats = np.array(sorted(set(D["lpid"]))); rng = np.random.RandomState(42); rng.shuffle(pats)
    trp = np.array([p for i, p in enumerate(pats) if i % 5 != k]); np.random.RandomState(k).shuffle(trp)
    return len(trp) - int(round(0.15 * len(trp)))
nt = [n_inner_train(k) for k in range(5)]
out["n_train_participants"] = {f: sorted({int(round(float(f) * n)) for n in nt}) for f in FR + ("1",)}
json.dump(jd(out), open(f"{RES}/rev_gpu_G10.json", "w"), indent=1)
for pct, b in out["vs_CNN_same_fraction"].items():
    for blk, r0 in b.items():
        print(pct, blk, {k: (round(r["auc"], 3), r.get("diff_vs_CNN", {}).get("d"), r.get("diff_vs_CNN", {}).get("p")) for k, r in r0.items() if isinstance(r, dict)})
