"""Item 1 follow-up (21/12/2026): primary comparison without the malignant test crops classed 'off lesion' by rev_c11_center.py
(4 of the 74 malignant nodules with automatic diameter < 4 mm; one crop lies wholly outside the scan). Same models, bootstrap and
diff convention as rev_primary.py. Writes results/rev_c11_sensitivity.json."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev_cpu_analyses as rca  # noqa: E402
from rev_cpu_analyses import auc_block  # noqa: E402
PR = os.path.expanduser("~/paper_fm/revision_EURA/preds"); RES = rca.RES
D = rca.load()
for k, t in {"FMCIB fully fine-tuned": "G9_fmcib_full32_ens", "CT-FM fully fine-tuned": "G9_ctfm_full32_ens"}.items():
    D["L"][k], D["NS"][k] = np.load(f"{PR}/{t}_oof.npy"), np.load(f"{PR}/{t}_nlst.npy")
P = ["CNN", "FMCIB fully fine-tuned", "CT-FM fully fine-tuned"]; rca.MODELS = P
T = pd.read_csv(f"{RES}/rev_c11_center.csv"); off = set(T.aid[T.category == "off lesion"])
M = D["M"]; drop = M.aid.isin(off).values
out = dict(note=__doc__, excluded=sorted(off), n_excluded_in_cohort=int((D["ind"] & drop).sum()),
           without_off_lesion=auc_block(D, D["ind"] & ~drop, P))
# mock review r5: the same rule applied to both classes (all test nodules; results/rev_center_all.csv)
AL = pd.read_csv(f"{RES}/rev_center_all.csv"); off2 = set(AL.aid[AL.category == "off lesion"]); drop2 = M.aid.isin(off2).values
out["both_classes"] = dict(n_excluded=int((D["ind"] & drop2).sum()), n_excluded_malig=int((D["ind"] & drop2 & (M.label.values == 1)).sum()),
                           without_off_lesion=auc_block(D, D["ind"] & ~drop2, P))
w = out["both_classes"]["without_off_lesion"]
print("both", w["n"], w["malig"], {m: (round(w[m]["auc"], 3), w[m].get("diff_vs_CNN", {}).get("d"), w[m].get("diff_vs_CNN", {}).get("ci"), w[m].get("diff_vs_CNN", {}).get("p")) for m in P})
r = out["without_off_lesion"]
print(r["n"], r["malig"], {m: (round(r[m]["auc"], 3), r[m].get("diff_vs_CNN", {}).get("d"), r[m].get("diff_vs_CNN", {}).get("ci"), r[m].get("diff_vs_CNN", {}).get("p")) for m in P})
json.dump(out, open(f"{RES}/rev_c11_sensitivity.json", "w"), indent=1)
