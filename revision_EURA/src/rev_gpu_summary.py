"""Score finished GPU ablations (G1 no-aug, G2 crop size, G7 learning curve) against the original CNN.
Seed-mean predictions; AUROC with 2000-resample participant bootstrap; diff = original CNN minus arm (positive = arm worse).
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 19 ~/paper_fm/venv/bin/python rev_gpu_summary.py"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from rev_cpu_analyses import load, summarise, jd, RES  # noqa: E402
P = os.path.expanduser("~/paper_fm/revision_EURA/preds")
ARMS = {"G1 no augmentation": "G1_none", "G1 jitter only": "G1_jit", "G2 crop 50 mm": "G2_c50", "G2 crop 64 mm": "G2_c64",
        "G7 10% training": "G7_f0.1", "G7 25% training": "G7_f0.25", "G7 50% training": "G7_f0.5"}
SEEDS = (0, 100, 200)
D = load(); out = {"note": "diff = original CNN AUROC minus arm AUROC; positive means the arm is worse", "seeds": SEEDS}
L = {"CNN": D["L"]["CNN"]}; N = {"CNN": D["NS"]["CNN"]}
for name, t in ARMS.items():
    L[name] = np.mean([np.load(f"{P}/{t}_s{s}_oof.npy") for s in SEEDS], 0)
    N[name] = np.mean([np.load(f"{P}/{t}_s{s}_nlst.npy") for s in SEEDS], 0)
    assert len(L[name]) == len(D["ly"]) and len(N[name]) == len(D["M"]), name
out["LUNA25_5fold_OOF"] = summarise(D["ly"], D["lpid"], L)
sel = D["ind"]; y = D["M"].label.values[sel].astype(int); pid = D["M"].PatientID.values[sel]
out["NLST_independent"] = dict(n=int(sel.sum()), malig=int(y.sum()), **summarise(y, pid, {k: v[sel] for k, v in N.items()}))
json.dump(jd(out), open(f"{RES}/rev_gpu_G1G2G7.json", "w"), indent=1)
for blk in ("LUNA25_5fold_OOF", "NLST_independent"):
    print(blk)
    for k, r in out[blk].items():
        if not isinstance(r, dict): continue
        d = r.get("diff_vs_CNN"); print(f"  {k:22s} AUROC {r['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})" + (f"  diff {d['d']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}) p={d['p']:.3f}" if d else ""))
