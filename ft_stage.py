"""Partial fine-tuning of a foundation model on LUNA25 (last stage + linear head), 5-fold participant-level CV,
same folds / inner-validation split / checkpoint selection as the CIBM CNN (cv_luna25.py), 3 seeds.

Full fine-tuning does not fit the T400 (one FMCIB forward pass over LUNA25 takes ~30 min; training the whole last stage
would take ~1.5 h (FMCIB) / ~3 h (CT-FM) per run), so the frozen trunk is run once and its feature maps are cached; the
last residual block (FMCIB layer4[2]; CT-FM level-4 block 3) and a linear head are then trained. The cache is checked against the frozen features of the probe.
    python ft_stage.py fmcib|ctfm [--epochs 30]
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from multiprocessing import Pool
from fm_pilot import H, EXP, patch, folds

dev = "cuda"


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


def load(name):
    if name == "fmcib":
        from monai.networks.nets import resnet50
        m = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
        ck = torch.load(f"{H}/weights/fmcib.torch", map_location="cpu")
        sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
        m.load_state_dict(sd, strict=False)
        trunk = lambda x: m.layer4[1](m.layer4[0](m.layer3(m.layer2(m.layer1(m.maxpool(m.act(m.bn1(m.conv1(x)))))))))
        return m, trunk, m.layer4[2], 4096
    from lighter_zoo import SegResEncoder
    m = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor", cache_dir=f"{H}/weights/ctfm")
    def trunk(x):
        x = m.conv_init(x)
        for lv in m.layers[:4]: x = lv["downsample"](lv["blocks"](x))
        return m.layers[4]["blocks"][:3](x)
    return m, trunk, m.layers[4]["blocks"][3], 512


@torch.no_grad()
def cache(name):
    out = f"{H}/feats/{name}_stagein.npy"
    if os.path.exists(out): return np.load(out, mmap_mode="r")
    m, trunk, last, _ = load(name); m.to(dev).eval(); t0 = time.time()
    if name == "fmcib":
        import pandas as pd
        from fm_pilot import CSV
        with Pool(8) as pool: X = np.stack(pool.map(patch, pd.read_csv(CSV).AnnotationID.tolist(), chunksize=32))
        prep = lambda b: torch.from_numpy(b.transpose(0, 3, 2, 1).copy())[:, None]  # (z,y,x) -> (x,y,z), as in fm_pilot
    else:
        X = np.load(f"{H}/feats/raw64_1mm_luna25.npy", mmap_mode="r")
        prep = lambda b: torch.from_numpy(np.clip((b.astype(np.float32) + 1024) / 3072, 0, 1))[:, None]
    print(f"inputs {X.shape} in {time.time() - t0:.0f}s", flush=True)
    M, chk = [], []
    for i in range(0, len(X), 8):
        with torch.autocast("cuda", dtype=torch.float16):
            h = trunk(prep(X[i:i + 8]).to(dev))
            if i < 64: chk.append(last(h).float().mean((2, 3, 4)).cpu().numpy())
        M.append(h.half().cpu().numpy())
        if i % 800 == 0: print(i, f"{time.time() - t0:.0f}s", flush=True)
    M = np.concatenate(M); np.save(out, M)
    ref = np.load(f"{H}/feats/{'fmcib_luna25' if name == 'fmcib' else 'ctfm_luna25_l4'}.npy")[:len(np.concatenate(chk))]
    a = np.concatenate(chk); cos = (a * ref).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(ref, axis=1)
    print(f"cache {M.shape} in {time.time() - t0:.0f}s; cosine with frozen features min {cos.min():.4f} mean {cos.mean():.4f}", flush=True)
    return np.load(out, mmap_mode="r")


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        _, _, last, d = load(name); self.last = last; self.drop = nn.Dropout(0.3); self.fc = nn.Linear(d, 1)

    def forward(self, h):
        return self.fc(self.drop(self.last(h).mean((2, 3, 4))))[:, 0]


def main(name, epochs=30, bs=32, seeds=(0, 1, 2), lr=1e-5):
    M = cache(name); M = np.ascontiguousarray(M)
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]
    f_id = folds(pid); pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fold_of = {p: i % 5 for i, p in enumerate(pats)}

    @torch.no_grad()
    def predict(net, idx):
        net.eval(); o = []
        for i in range(0, len(idx), 128):
            with torch.autocast("cuda", dtype=torch.float16):
                o.append(net(torch.from_numpy(M[idx[i:i + 128]]).to(dev)).float().cpu().numpy())
        return np.concatenate(o)

    oof = np.zeros((len(seeds), len(y))); log = []
    for k in range(5):
        trp = np.array([p for p in pats if fold_of[p] != k]); r2 = np.random.RandomState(k); r2.shuffle(trp)
        vap = set(trp[:int(round(0.15 * len(trp)))])
        va = np.where((f_id != k) & np.isin(pid, list(vap)))[0]; tr = np.where((f_id != k) & ~np.isin(pid, list(vap)))[0]
        te = np.where(f_id == k)[0]
        for si, s in enumerate(seeds):
            torch.manual_seed(100 * k + s); np.random.seed(100 * k + s)
            net = Net(name).to(dev)
            opt = torch.optim.AdamW([{"params": net.last.parameters(), "lr": lr}, {"params": net.fc.parameters(), "lr": 1e-3}], weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); scaler = torch.cuda.amp.GradScaler()
            yt = torch.tensor(y, device=dev).float(); pw = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)
            best, best_ep, state, t0 = -1, -1, None, time.time()
            for ep in range(epochs):
                net.train(); perm = np.random.permutation(tr)
                for i in range(0, len(perm) - bs + 1, bs):
                    b = np.sort(perm[i:i + bs])
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = F.binary_cross_entropy_with_logits(net(torch.from_numpy(M[b]).to(dev)).float(), yt[b], pos_weight=pw)
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sched.step()
                a = auc(y[va], predict(net, va))
                if a > best: best, best_ep, state = a, ep, {kk: v.detach().clone() for kk, v in net.state_dict().items()}
            net.load_state_dict(state); oof[si, te] = predict(net, te)
            torch.save({kk: v.half() if v.is_floating_point() else v for kk, v in state.items()}, f"{H}/weights/ft_{name}_fold{k}_s{s}.pt")  # for external validation
            log.append(dict(model=name, fold=k, seed=s, val_auc=best, best_epoch=best_ep, test_auc=auc(y[te], oof[si, te]), time_s=round(time.time() - t0)))
            print(log[-1], flush=True)
            del net, opt; torch.cuda.empty_cache()
    res = dict(model=name, ens=auc(y, oof.mean(0)), seeds=[auc(y, o) for o in oof])
    np.save(f"{H}/feats/ft_{name}_oof.npy", oof); json.dump(dict(res=res, log=log), open(f"{H}/ft_{name}_results.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name", choices=["fmcib", "ctfm"]); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: cache(a.name)
    else: main(a.name, epochs=a.epochs)
