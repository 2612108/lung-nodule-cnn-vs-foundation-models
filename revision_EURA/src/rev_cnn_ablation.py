"""Revision G1/G2/G7: the submitted LUNA25 CNN (paper_pathology/exp/cv_luna25.py) with ONE change at a time.

--aug full|jitter_only|none   full = submitted (jitter + flips/rot90/noise/intensity); jitter_only = +-4 voxel jitter only;
                              none = fixed centre crop, no augmentation at all.
--crop 32|50|64               input cube edge in mm (1 mm voxels, cut from the same 64^3 arrays). 64 allows no jitter.
--frac f                      participant-level training fraction (learning curve); the inner validation set is unchanged.
Folds, inner validation split, optimiser, schedule, epochs, class weights and checkpoint rule (best inner-validation AUROC)
are identical to the submitted script. Writes only under revision_EURA/{preds,ckpt,logs}. Also scores the NLST cohort
(feats/nlst_cnn.npy) with every fold model and saves the fold mean.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/paper_rating3_mbec/exp"))
import run_exps as R  # noqa: E402

EXP = os.path.expanduser("~/paper_pathology/exp")
H = os.path.expanduser("~/paper_fm")
OUT = os.path.join(H, "revision_EURA")
dev = R.dev


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


def crop(x, c, train, jitter):
    s = (64 - c) // 2
    if train and jitter:
        j = min(4, s); o = np.random.randint(-j, j + 1, 3) + s
    else:
        o = (s, s, s)
    return x[:, :, o[0]:o[0] + c, o[1]:o[1] + c, o[2]:o[2] + c]


@torch.no_grad()
def predict(model, fwd, X, idx, c, bs=64):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        xb = torch.tensor(X[np.sort(idx[i:i + bs])], device=dev).float().unsqueeze(1)
        out.append(torch.softmax(fwd(model, crop(xb, c, False, False)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main(a):
    tag = a.tag
    for d in ("preds", "ckpt", "logs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
    X = np.load(f"{EXP}/luna25_X.npy", mmap_mode="r")
    Xn = np.load(f"{H}/feats/nlst_cnn.npy", mmap_mode="r")
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]
    folds, epochs, bs = 5, a.epochs, 32
    pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fold_of = {p: i % folds for i, p in enumerate(pats)}
    f_id = np.array([fold_of[p] for p in pid])
    oof = np.full(len(y), np.nan); nl = []
    for k in range(folds if a.fold < 0 else 1):
        k = k if a.fold < 0 else a.fold
        out = f"{OUT}/preds/{tag}_fold{k}.npz"
        te = np.where(f_id == k)[0]
        if os.path.exists(out):
            z = np.load(out); oof[te] = z["p"]; nl.append(z["nlst"]); continue
        trp = np.array([p for p in pats if fold_of[p] != k]); r2 = np.random.RandomState(k); r2.shuffle(trp)
        vap = set(trp[:int(round(0.15 * len(trp)))])
        va = np.where((f_id != k) & np.isin(pid, list(vap)))[0]; tr = np.where((f_id != k) & ~np.isin(pid, list(vap)))[0]
        if a.frac < 1:
            tp = np.array(sorted(set(pid[tr]))); keep = np.random.RandomState(1000 + 10 * k + a.seed % 97).choice(tp, int(round(a.frac * len(tp))), replace=False)
            tr = tr[np.isin(pid[tr], keep)]
        torch.manual_seed(a.seed + k); np.random.seed(a.seed + k)
        model, fwd0 = R.build("resclf"); model.bin_head = torch.nn.Linear(3, 2)
        fwd = lambda mm, x: mm.bin_head(fwd0(mm, x)); model.to(dev)
        cnt = np.bincount(y[tr], minlength=2); w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3); warm = 5
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / (epochs - warm))))
        best, state, t0 = -1, None, time.time()
        for ep in range(epochs):
            model.train(); perm = np.random.permutation(tr)
            for i in range(0, len(perm) - bs + 1, bs):
                b = np.sort(perm[i:i + bs])
                xb = crop(torch.tensor(X[b], device=dev).float().unsqueeze(1), a.crop, True, a.aug != "none")
                if a.aug == "full": xb = R.augment(xb)
                loss = F.cross_entropy(fwd(model, xb), torch.tensor(y[b], device=dev), weight=w)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step()
            av = auc(y[va], predict(model, fwd, X, va, a.crop))
            if av > best: best, best_ep, state = av, ep, {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            if a.bench: print(f"epoch {ep} {time.time() - t0:.0f}s val {av:.3f}", flush=True)
            if a.bench and ep + 1 >= a.bench: return
        model.load_state_dict(state)
        p = predict(model, fwd, X, te, a.crop); oof[te] = p
        pn = predict(model, fwd, Xn, np.arange(len(Xn)), a.crop); nl.append(pn)
        np.savez(out, p=p, idx=te, nlst=pn); torch.save(model.state_dict(), f"{OUT}/ckpt/{tag}_fold{k}.pt")
        rec = dict(tag=tag, aug=a.aug, crop=a.crop, frac=a.frac, seed=a.seed, fold=k, val_auc=best, best_epoch=best_ep,
                   test_auc=auc(y[te], p), n_train=len(tr), n_val=len(va), n_test=len(te), time_s=time.time() - t0)
        print(rec, flush=True)
        with open(f"{OUT}/logs/rev_cnn_log.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    if a.fold < 0:
        np.save(f"{OUT}/preds/{tag}_oof.npy", oof); np.save(f"{OUT}/preds/{tag}_nlst.npy", np.mean(nl, 0))
        print("pooled OOF AUC", auc(y, oof), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", choices=["full", "jitter_only", "none"], default="full")
    ap.add_argument("--crop", type=int, default=32); ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--fold", type=int, default=-1); ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--tag", required=True)
    main(ap.parse_args())
