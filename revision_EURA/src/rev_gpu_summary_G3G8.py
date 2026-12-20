"""Score G3 (FMs at matched input size, official FMCIB scaling, augmented-feature probe) and G8 (public LUNA25 baseline)
against the original CNN and the submitted FMCIB frozen arm. 2000-resample participant bootstrap; diff = reference minus arm.
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 19 ~/paper_fm/venv/bin/python rev_gpu_summary_G3G8.py"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from rev_cpu_analyses import load, summarise, jd, RES  # noqa: E402
P = os.path.expanduser("~/paper_fm/revision_EURA/preds")
ARMS = {"G3a FMCIB official 32 mm": "G3a_fmcib_off32", "G3a FMCIB official 50 mm": "G3a_fmcib_off50", "G3a FMCIB official 64 mm": "G3a_fmcib_off64",
        "G3a CT-FM 32 mm": "G3a_ctfm_32", "G3a CT-FM 48 mm": "G3a_ctfm_48", "G3a CT-FM 64 mm (repeat)": "G3a_ctfm_64",
        "G3b FMCIB augmented probe": "G3b_fmcib_aug8", "G3b CT-FM augmented probe": "G3b_ctfm_aug8",
        "G8b LUNA25 baseline retrained": "G8b_luna25baseline",
        "G5 FMCIB full fine-tuning": "G5_fmcib_full", "G6 CT-FM LoRA": "G6_ctfm_lora", "G5 CT-FM full fine-tuning": "G5_ctfm_full"}
NLST_ONLY = {"G8a LUNA25 baseline released": "G8a_released"}
D = load(); out = {"note": "diff_vs_X = X AUROC minus arm AUROC; positive means the arm is worse than X. G8a weights were trained on all LUNA25, so only NLST is scored."}
L = {"CNN": D["L"]["CNN"], "FMCIB frozen (submitted)": D["L"]["FMCIB frozen"]}
N = {"CNN": D["NS"]["CNN"], "FMCIB frozen (submitted)": D["NS"]["FMCIB frozen"]}
for name, t in ARMS.items():
    f = f"{P}/{t}_oof.npy"
    if not os.path.exists(f): print("missing", t); continue
    L[name] = np.load(f); N[name] = np.load(f"{P}/{t}_nlst.npy")
for name, t in NLST_ONLY.items():
    f = f"{P}/{t}_nlst.npy"
    if os.path.exists(f): N[name] = np.load(f)
sel = D["ind"]; y = D["M"].label.values[sel].astype(int); pid = D["M"].PatientID.values[sel]
for ref in ("CNN", "FMCIB frozen (submitted)"):
    out[f"LUNA25_OOF_ref_{ref}"] = summarise(D["ly"], D["lpid"], L, ref=ref)
    out[f"NLST_ref_{ref}"] = dict(n=int(sel.sum()), malig=int(y.sum()), **summarise(y, pid, {k: v[sel] for k, v in N.items()}, ref=ref))
json.dump(jd(out), open(f"{RES}/rev_gpu_G3G8.json", "w"), indent=1)
for blk, r0 in out.items():
    if blk == "note": continue
    print(blk)
    for k, r in r0.items():
        if not isinstance(r, dict): continue
        d = [v for kk, v in r.items() if kk.startswith("diff_vs")]
        print(f"  {k:32s} {r['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})" + (f"  diff {d[0]['d']:+.3f} ({d[0]['ci'][0]:+.3f} to {d[0]['ci'][1]:+.3f}) p={d[0]['p']:.3f}" if d else ""))
