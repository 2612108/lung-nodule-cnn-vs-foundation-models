"""Longitudinal model on LUNA25 nodules seen at >= 2 screening rounds.

Siamese residual 3D CNN: one backbone (NoduleClassifier3D, initialised from the CIBM LUNA25 fold model of the same
fold, so no test participant was ever used) encodes the prior and the current scan. The output is a residual
correction of the single-scan logit of the current scan:
    logit = cnn_logit(current) + g([f_cur, f_cur - f_prev, dt, growth])
with the last layer of g initialised to zero, so training starts exactly at the single-scan CNN.
Training pairs: all ordered (earlier, later) pairs of a nodule's rounds. Evaluation: (first, last) pair per nodule.
Folds, inner-validation split and test folds are those of the CIBM cross-validation (cv_luna25.py).
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/paper_rating3_mbec/exp"))
import run_exps as R  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.expanduser("~/paper_pathology/exp")
dev = R.dev


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


class Longi(nn.Module):
    def __init__(self, ck):
        super().__init__()
        m, _ = R.build("resclf"); m.bin_head = nn.Linear(3, 2); m.load_state_dict(torch.load(ck, map_location="cpu"))
        self.b = m
        self.g = nn.Sequential(nn.Linear(32 * 2 + 2, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        nn.init.zeros_(self.g[-1].weight); nn.init.zeros_(self.g[-1].bias)

    def enc(self, x):  # NoduleClassifier3D up to the 32-d shared feature, plus its binary logit
        m = self.b
        h = m.pool1(F.relu(m.bn1(m.conv1(x)))); h = m.pool2(m.res1(h)); h = m.pool3(m.res2(h))
        f = m.dropout(F.relu(m.fc_common(torch.flatten(m.gap(h), 1))))
        lg = m.bin_head(m.head_malignancy_3cls(f)); return f, lg[:, 1] - lg[:, 0]

    def forward(self, xp, xc, extra):
        fp, _ = self.enc(xp); fc, lc = self.enc(xc)
        return lc + self.g(torch.cat([fc, fc - fp, extra], 1))[:, 0], lc


def pairs_table():
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True)
    df = pd.DataFrame({"i": np.arange(len(m["aid"])), "nod": m["nodule"], "pid": m["pid"], "y": m["label"].astype(int),
                       "date": pd.to_datetime(m["date"].astype(str))})
    df["vol"] = np.load(f"{H}/feats/auto_vol.npy")
    P, E = [], []
    for nod, g in df.sort_values("date").groupby("nod"):
        if len(g) < 2: continue
        r = g.to_dict("records")
        for a in range(len(r)):
            for b in range(a + 1, len(r)):
                dt = (r[b]["date"] - r[a]["date"]).days / 365.25
                if dt <= 0: continue
                row = dict(nod=nod, pid=r[a]["pid"], y=r[a]["y"], ip=r[a]["i"], ic=r[b]["i"], dt=dt,
                           growth=(np.log(r[b]["vol"] + 1) - np.log(r[a]["vol"] + 1)) / dt)
                P.append(row)
                if a == 0 and b == len(r) - 1: E.append(row)
    return pd.DataFrame(P), pd.DataFrame(E), m


def main(epochs=40, bs=32, seeds=(0, 1, 2), tag="longi"):
    X = np.load(f"{EXP}/luna25_X.npy", mmap_mode="r")
    P, E, m = pairs_table()
    pid_all = m["pid"]; pats = np.array(sorted(set(pid_all))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fold_of = {p: i % 5 for i, p in enumerate(pats)}
    P["fold"] = P.pid.map(fold_of); E["fold"] = E.pid.map(fold_of)
    ex = lambda d: np.c_[np.clip(d.dt.values, 0, 3) / 3, np.clip(d.growth.values, -1, 2)].astype(np.float32)
    def batch(d, idx, train):
        xp = torch.tensor(X[d.ip.values[idx]], device=dev).float().unsqueeze(1)
        xc = torch.tensor(X[d.ic.values[idx]], device=dev).float().unsqueeze(1)
        x = R.crop(torch.cat([xp, xc], 1), 32, train)  # same crop offset for both scans
        if train: x = R.augment(x)                      # same flips/rotation for both scans
        return x[:, :1], x[:, 1:], torch.tensor(ex(d)[idx], device=dev)

    @torch.no_grad()
    def predict(model, d):
        model.eval(); o, b = [], []
        for i in range(0, len(d), 128):
            idx = np.arange(i, min(i + 128, len(d))); xp, xc, e = batch(d, idx, False)
            lo, lc = model(xp, xc, e); o.append(lo.cpu().numpy()); b.append(lc.cpu().numpy())
        return np.concatenate(o), np.concatenate(b)

    res = {"n_eval": len(E), "n_malig": int(E.y.sum()), "n_train_pairs": len(P)}
    oof, base = np.zeros((len(seeds), len(E))), np.zeros(len(E)); log = []
    for k in range(5):
        trp = np.array([p for p in pats if fold_of[p] != k]); r2 = np.random.RandomState(k); r2.shuffle(trp)
        vap = set(trp[:int(round(0.15 * len(trp)))])
        Ptr = P[(P.fold != k) & ~P.pid.isin(vap)].reset_index(drop=True)
        Eva = E[(E.fold != k) & E.pid.isin(vap)].reset_index(drop=True)
        te = np.where(E.fold == k)[0]; Ete = E.iloc[te].reset_index(drop=True)
        for si, s in enumerate(seeds):
            torch.manual_seed(100 * k + s); np.random.seed(100 * k + s)
            model = Longi(f"{EXP}/ckpt_luna25/cvck_fold{k}.pt").to(dev)
            opt = torch.optim.AdamW([{"params": model.b.parameters(), "lr": 1e-4}, {"params": model.g.parameters(), "lr": 1e-3}], weight_decay=1e-3)
            yt = torch.tensor(Ptr.y.values, device=dev).float(); pw = torch.tensor((1 - Ptr.y.mean()) / Ptr.y.mean(), device=dev)
            if si == 0: base[te] = predict(model, Ete)[1]  # single-scan CNN logit of the last scan (fold model)
            best, state, t0 = auc(Eva.y.values, predict(model, Eva)[0]), {kk: v.clone() for kk, v in model.state_dict().items()}, time.time()
            best_ep = -1
            for ep in range(epochs):
                model.train(); perm = np.random.permutation(len(Ptr))
                for i in range(0, len(perm) - bs + 1, bs):
                    idx = np.sort(perm[i:i + bs]); xp, xc, e = batch(Ptr, idx, True)
                    lo, _ = model(xp, xc, e)
                    loss = F.binary_cross_entropy_with_logits(lo, yt[idx], pos_weight=pw)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                a = auc(Eva.y.values, predict(model, Eva)[0])
                if a > best: best, best_ep, state = a, ep, {kk: v.clone() for kk, v in model.state_dict().items()}
            model.load_state_dict(state); oof[si, te] = predict(model, Ete)[0]
            log.append(dict(fold=k, seed=s, val_auc=best, best_epoch=best_ep, test_auc=auc(Ete.y.values, oof[si, te]),
                            base_test_auc=auc(Ete.y.values, base[te]), n_train_pairs=len(Ptr), n_val=len(Eva), time_s=round(time.time() - t0)))
            print(log[-1], flush=True)
    ens = oof.mean(0); y = E.y.values
    res.update(longi_ens=auc(y, ens), longi_seeds=[auc(y, o) for o in oof], cnn_last_foldmodel=auc(y, base))
    np.savez(f"{H}/feats/{tag}_oof.npz", ens=ens, seeds=oof, base=base, nod=E.nod.values, pid=E.pid.values, y=y, ic=E.ic.values, ip=E.ip.values)
    json.dump(dict(res=res, log=log), open(f"{H}/{tag}_results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--tag", default="longi")
    a = ap.parse_args(); main(epochs=a.epochs, tag=a.tag)
