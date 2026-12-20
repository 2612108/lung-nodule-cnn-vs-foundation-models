"""Revision G3 probe (CPU): the submitted frozen-FM logistic-regression probe, unchanged, on the new G3 features.
Same 5 participant-level folds (fm_pilot.folds, seed 42), StandardScaler + LogisticRegression(class_weight="balanced",
max_iter=3000), C chosen by inner 4-fold participant-level CV inside each training partition (fm_check.py / ctfm_probe.py),
C grid as submitted (FMCIB 1e-4..1e-2, CT-FM 1e-4..0.1). NLST = mean of the 5 fold models (as nlst_eval.probe).
Augmented-feature arm (--train_aug): the training rows are the augmented views of the training annotations (views x n rows);
inner-validation and test rows always use the un-augmented features. A participant's views never cross a fold boundary.
Writes preds/<tag>_oof.npy, preds/<tag>_nlst.npy, preds/<tag>_probe.json and appends to logs/rev_fm_log.jsonl.
    OMP_NUM_THREADS=4 nice -n 19 python -I src/rev_fm_probe.py --tag G3_fmcib_off50 --model fmcib --feat out/feats/X_luna25.npy
        --nlst out/feats/X_nlst.npy [--train_aug out/feats/X_luna25_aug8.npy] [--bench]
"""
import os, sys, json, time, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

H = os.path.expanduser("~/paper_fm"); OUT = f"{H}/revision_EURA"
sys.path.insert(0, f"{OUT}/src")
import rev_memwatch  # noqa: E402
EXP = os.path.expanduser("~/paper_pathology/exp")
CS = {"fmcib": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "ctfm": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]}


def folds(pid, k=5):  # = fm_pilot.folds
    pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fo = {p: i % k for i, p in enumerate(pats)}
    return np.array([fo[p] for p in pid])


def main(a):
    rev_memwatch.start(); t00 = time.time()
    out = f"{OUT}/preds/{a.tag}_oof.npy"
    if os.path.exists(out) and not a.bench: print("exists", out); return
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]; fo = folds(pid)
    F = np.load(a.feat).astype(np.float32); Fn = np.load(a.nlst).astype(np.float32)
    A = np.load(a.train_aug, mmap_mode="r") if a.train_aug else None
    assert len(F) == len(y) and Fn.shape[1] == F.shape[1]
    V = A.shape[0] if A is not None else 0

    def trainset(rows):
        if A is None: return F[rows], y[rows]
        return np.concatenate([A[v][rows].astype(np.float32) for v in range(V)]), np.tile(y[rows], V)

    def fit(C, rows):
        X, yy = trainset(rows)
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(X, yy)

    oof = np.zeros(len(y)); nl = []; chosen = []; inner_auc = []
    for k in range(5):
        tr = np.where(fo != k)[0]; te = np.where(fo == k)[0]; inner = folds(pid[tr], 4); best = None; ia = {}
        for C in CS[a.model]:
            p = np.zeros(len(tr)); t0 = time.time()
            for j in range(4):
                p[inner == j] = fit(C, tr[inner != j]).predict_proba(F[tr[inner == j]])[:, 1]
                if a.bench: print(f"BENCH one inner fit C={C}: {time.time() - t0:.1f}s on {V or 1} x {np.sum(inner != j)} rows", flush=True); return
            s = roc_auc_score(y[tr], p); ia[C] = s; best = max(best or (0, C), (s, C))
        chosen.append(best[1]); inner_auc.append(ia)
        clf = fit(best[1], tr); oof[te] = clf.predict_proba(F[te])[:, 1]; nl.append(clf.predict_proba(Fn)[:, 1])
        print(f"{a.tag} fold {k}: C={best[1]} inner {best[0]:.4f} test {roc_auc_score(y[te], oof[te]):.4f} ({time.time() - t00:.0f}s)", flush=True)
    res = dict(tag=a.tag, model=a.model, feat=a.feat, nlst=a.nlst, train_aug=a.train_aug, views=V, chosen_C=chosen,
               inner_auc=[{str(c): v for c, v in d.items()} for d in inner_auc], oof_auc=float(roc_auc_score(y, oof)), time_s=round(time.time() - t00))
    np.save(f"{OUT}/preds/{a.tag}_nlst.npy", np.mean(nl, 0)); json.dump(res, open(f"{OUT}/preds/{a.tag}_probe.json", "w"), indent=1)
    np.save(out, oof)  # last, so its presence marks a finished run
    with open(f"{OUT}/logs/rev_fm_log.jsonl", "a") as f: f.write(json.dumps({k: v for k, v in res.items() if k != "inner_auc"}) + "\n")
    print("pooled OOF AUC", res["oof_auc"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--model", choices=["fmcib", "ctfm"], required=True)
    ap.add_argument("--feat", required=True); ap.add_argument("--nlst", required=True); ap.add_argument("--train_aug", default="")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    for k in ("feat", "nlst", "train_aug"):
        v = getattr(a, k)
        if v and not os.path.isabs(v): setattr(a, k, f"{OUT}/{v}")
    main(a)
