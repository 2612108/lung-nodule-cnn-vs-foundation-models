"""G9 (user approved 20/12/2026): FMCIB and CT-FM fully fine-tuned at 32 mm, 60 epochs, seeds 0/100/200 (per-fold seed = seed + k, as the
CNN), 5-value LR grid on fold-0 inner validation (seed 0), LR reused for seeds 100/200. PRESPECIFIED 21/12/2026 before any G9 NLST result
was computed: G9 (3-seed average, exactly as the CNN's 3-seed average) is the PRIMARY fully fine-tuned arm; G5 (native input size,
15 epochs, one seed) becomes a secondary arm.
Writes preds/G9_<m>_full32_ens_oof.npy / _nlst.npy (mean of the 3 seeds' probabilities) and results/rev_g9.json (LUNA25 OOF only)."""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.expanduser("~/paper_fm/revision_EURA"); P = f"{R}/preds"
y = np.load(os.path.expanduser("~/paper_pathology/exp/luna25_meta.npz"), allow_pickle=True)["label"].astype(int)
out = {"note": __doc__}
for m in ("fmcib", "ctfm"):
    T = [f"G9_{m}_full32_s{s}" for s in (0, 100, 200)]
    oo = [np.load(f"{P}/{t}_oof.npy") for t in T]; nn = [np.load(f"{P}/{t}_nlst.npy") for t in T]
    np.save(f"{P}/G9_{m}_full32_ens_oof.npy", np.mean(oo, 0)); np.save(f"{P}/G9_{m}_full32_ens_nlst.npy", np.mean(nn, 0))
    lr = json.load(open(f"{P}/{T[0]}_lr.json")); ft = [json.load(open(f"{P}/{t}_ft.json")) for t in T]
    out[m] = dict(grid=lr["grid"], inner_val_auc=lr["inner_val_auc"], chosen_lr=lr["chosen_lr"], epochs=60, mm=32, bs=lr["bs"],
                  luna25_oof_auc_per_seed=[float(roc_auc_score(y, o)) for o in oo], luna25_oof_auc_ensemble=float(roc_auc_score(y, np.mean(oo, 0))),
                  best_epoch_per_fold={t: [f["best_epoch"] for f in d["folds"]] for t, d in zip(T, ft)})
    print(m, json.dumps({k: v for k, v in out[m].items() if k != "best_epoch_per_fold"}))
json.dump(out, open(f"{R}/results/rev_g9.json", "w"), indent=1)
