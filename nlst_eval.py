"""External validation on NLST lesions (expert annotations, IDC): every model is trained on LUNA25 only and
applied unchanged. For each model, the five LUNA25 fold models are averaged (and, where present, the three seeds).
Primary analysis: participants not in LUNA25. Writes feats/nlst_scores.npz and nlst_eval.json.
    python nlst_eval.py [--skip-ft]"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from fm_pilot import H, EXP, folds

sys.path.insert(0, os.path.expanduser("~/paper_rating3_mbec/exp"))
import run_exps as R  # noqa: E402

M = pd.read_csv(f"{H}/feats/nlst_meta.csv", dtype={"PatientID": str}); S = {}


@torch.no_grad()
def cnn_scores(X, tag):
    out = []
    for k in range(5):
        ck = f"{EXP}/ckpt_luna25/{tag}_fold{k}.pt"
        m, fwd0 = R.build("resclf"); m.bin_head = torch.nn.Linear(3, 2); m.load_state_dict(torch.load(ck, map_location="cpu")); m.to(R.dev).eval()
        p = []
        for i in range(0, len(X), 128):
            xb = R.crop(torch.tensor(X[i:i + 128], device=R.dev).float().unsqueeze(1), 32, False)
            p.append(torch.softmax(m.bin_head(fwd0(m, xb)).float(), 1)[:, 1].cpu().numpy())
        out.append(np.concatenate(p))
    return np.mean(out, 0)


def probe(Ftr, Fte, Cs):
    meta = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = meta["label"].astype(int); fo = folds(meta["pid"])
    return np.mean([make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(Ftr[fo != k], y[fo != k]).predict_proba(Fte)[:, 1]
                    for k, C in enumerate(Cs)], 0)


@torch.no_grad()
def fm_features(name, inp):
    from ft_stage import load
    m, trunk, last, _ = load(name); m.to("cuda").eval(); F, Hs = [], []
    for i in range(0, len(inp), 8):
        if name == "fmcib": b = torch.from_numpy(inp[i:i + 8].transpose(0, 3, 2, 1).copy())[:, None]
        else: b = torch.from_numpy(np.clip((inp[i:i + 8].astype(np.float32) + 1024) / 3072, 0, 1))[:, None]
        with torch.autocast("cuda", dtype=torch.float16):
            h = trunk(b.cuda()); F.append(last(h).float().mean((2, 3, 4)).cpu().numpy()); Hs.append(h.half().cpu())
    del m; torch.cuda.empty_cache()
    return np.concatenate(F), torch.cat(Hs)


@torch.no_grad()
def ft_scores(name, Hs):
    from ft_stage import Net
    out = []
    for k in range(5):
        for s in range(3):
            f = f"{H}/weights/ft_{name}_fold{k}_s{s}.pt"
            if not os.path.exists(f): continue
            net = Net(name); net.load_state_dict({kk: v.float() if v.is_floating_point() else v for kk, v in torch.load(f).items()}); net.cuda().eval()
            p = []
            for i in range(0, len(Hs), 128):
                with torch.autocast("cuda", dtype=torch.float16): p.append(torch.sigmoid(net(Hs[i:i + 128].cuda()).float()).cpu().numpy())
            out.append(np.concatenate(p))
    return np.mean(out, 0) if out else None


def size_auto(raw):
    c = np.array([32, 32, 32]); dist = np.sqrt(((np.indices((64, 64, 64)).T - c) ** 2).sum(-1)).T
    return np.array([2 * ndi.distance_transform_edt(a > -400)[dist <= 5].max() for a in raw])


def boot(y, pid, s1, s2=None, n=2000):
    up = np.unique(pid); ix = {u: np.where(pid == u)[0] for u in up}; rng = np.random.RandomState(0); B = []
    for _ in range(n):
        s = np.concatenate([ix[u] for u in rng.choice(up, len(up))])
        if y[s].min() == y[s].max(): continue
        B.append(roc_auc_score(y[s], s1[s]) - (roc_auc_score(y[s], s2[s]) if s2 is not None else 0))
    B = np.array(B); return [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5)), float(2 * min((B <= 0).mean(), (B >= 0).mean()))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-ft", action="store_true"); a = ap.parse_args()
    Xc = np.load(f"{H}/feats/nlst_cnn.npy"); Xf = np.load(f"{H}/feats/nlst_fmcib.npy"); Xr = np.load(f"{H}/feats/nlst_raw64.npy")
    S["Size (automatic)"] = size_auto(Xr)
    seeds = [t for t in ("cvck", "cv_s1", "cv_s2") if os.path.exists(f"{EXP}/ckpt_luna25/{t}_fold4.pt")]
    per = [cnn_scores(Xc, t) for t in seeds]; S["CNN"] = np.mean(per, 0)
    for t, p in zip(seeds, per): S[f"CNN seed {t}"] = p
    Ff, Hf = fm_features("fmcib", Xf); Fr, Hr = fm_features("ctfm", Xr)
    S["FMCIB frozen + LR"] = probe(np.load(f"{H}/feats/fmcib_luna25.npy"), Ff, json.load(open(f"{H}/check_results.json"))["chosen_C"])
    S["CT-FM frozen + LR"] = probe(np.load(f"{H}/feats/ctfm_luna25_l4.npy"), Fr, json.load(open(f"{H}/ctfm_results.json"))["ctfm_l4"]["C"])
    if not a.skip_ft:
        for n, Hs in (("fmcib", Hf), ("ctfm", Hr)):
            p = ft_scores(n, Hs)
            if p is not None: S[f"{'FMCIB' if n == 'fmcib' else 'CT-FM'} fine-tuned (last block)"] = p
    np.savez(f"{H}/feats/nlst_scores.npz", **{k: v for k, v in S.items()})
    res = {}
    lab = M.label.values >= 0
    for cohort, sel in (("independent", lab & ~M.in_luna25.values), ("LUNA25 overlap", lab & M.in_luna25.values), ("all", lab),
                        ("independent, LIDC-like protocol only", lab & ~M.in_luna25.values & (M.source == "lidc_annot_nlst501").values)):
        y = M.label.values[sel]; pid = M.PatientID.values[sel]
        if len(np.unique(y)) < 2: res[cohort] = dict(n=int(sel.sum())); continue
        r = dict(n=int(sel.sum()), n_malig=int(y.sum()), n_patients=int(len(np.unique(pid))))
        for k, v in S.items():
            r[k] = dict(auc=round(roc_auc_score(y, v[sel]), 4), ci=boot(y, pid, v[sel])[:2])
            if k != "CNN" and not k.startswith("CNN seed"): r[k]["CNN_minus"] = boot(y, pid, S["CNN"][sel], v[sel])
        res[cohort] = r
    print(json.dumps(res, indent=1)); json.dump(res, open(f"{H}/nlst_eval.json", "w"), indent=1)
