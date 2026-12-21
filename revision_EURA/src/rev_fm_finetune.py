"""Revision G5 / G6 (PLAN.md §3.2): end-to-end fine-tuning of the CT foundation models with augmentation.

--model fmcib|ctfm  --mode full|lora
  full : G5. Every trunk parameter is trained (BatchNorm in train mode) + Dropout 0.3 + Linear(D,1) head (as ft_stage.Net).
  lora : G6. The pretrained trunk is frozen (BatchNorm in eval mode, running stats kept). Every Conv3d of the last two stages gets
         a rank-r LoRA branch (peft is not installed, so it is hand-coded): W x + (alpha/r) * Up(Down(x)), Down = Conv3d(in, r, same
         kernel/stride/padding as W, no bias), Up = 1x1x1 Conv3d(r, out), Up initialised to 0 so training starts at the pretrained
         model. This is exactly a rank-r update of W reshaped to (out, in*k^3). CT-FM: layers[3] (4 SegResBlocks + downsample conv)
         and layers[4] (4 SegResBlocks) = 17 convs. FMCIB: layer3 + layer4 bottleneck convs (incl. 1x1 downsample convs).
         Default r = 8, alpha = 8. Only LoRA + head are trained.
Inputs : the cached raw 1 mm HU crops (int16 64^3, -1024 pad; feats/raw64_1mm_luna25.npy, feats/nlst_raw64.npy), memory-mapped,
         as rev_fm_extract.py. Cube edge: FMCIB 50 mm, CT-FM 64 mm (the submitted/native sizes; --mm to change).
Scaling: FMCIB official (max(HU,-1024)+1024)/3072, no upper clip, then (z,y,x)->(x,y,z) (as G3); CT-FM clip((HU+1024)/3072, 0, 1).
Augment: the CNN recipe (run_exps.crop + run_exps.augment) applied in HU before the FM scaling. Per batch, as in the CNN: crop offset
         +-4 voxels per axis (limited by (64-c)/2, so none at 64 mm), flip of each axis p=0.5, in-plane rot90 k in {0..3} (y,x).
         Per sample with p=0.5 each: Gaussian noise sd 0.02, brightness shift U(-0.1,0.1), contrast x(1+U(-0.1,0.1)), in CNN-window
         units (1 unit = 1400 HU; contrast pivots at -1000 HU). The CNN's clamp to its [-1000,400] window is not applied (as G3b).
Training (ft_stage.py, unchanged except what is trained and the augmentation): same 5 participant-level folds (seed 42) and inner
         validation split (15% of training participants, RandomState(k)); AdamW, WD 1e-2, trunk/LoRA LR from the grid, head LR 1e-3,
         per-epoch cosine over 15 epochs, AMP fp16 + GradScaler, BCE with pos_weight = n_neg/n_pos, seed 100*k, last incomplete batch
         dropped; after each epoch the inner-validation AUROC is computed and the best state is kept (checkpoint choice, not early stop).
LR choice (once, on fold 0, then fixed for all folds): --stage grid trains fold 0 with each LR of the grid (full: 1e-5, 3e-5, 1e-4;
         lora: 1e-4, 3e-4, 1e-3), 15 epochs each, and picks the LR with the highest best-epoch inner-validation AUROC (ties -> smaller LR).
         Only inner-validation AUROC is used; the fold-0 test AUROC is NOT looked at. Written to preds/<tag>_lr.json. The fold-0 run of
         the chosen LR is the fold-0 model of the CV (same data, seed and schedule), so --stage cv trains folds 1-4 only.
Outputs (never overwritten; a finished file is skipped): preds/<tag>_grid_lr<lr>_fold0.npz, preds/<tag>_lr.json, preds/<tag>_fold<k>.npz,
         ckpt/<tag>_fold<k>.pt (trainable state, fp16), preds/<tag>_oof.npy (probabilities), preds/<tag>_nlst.npy (mean of the 5 fold
         models' probabilities), preds/<tag>_ft.json; appends to logs/rev_ft_log.jsonl.
    python -I src/rev_fm_finetune.py --model fmcib --mode full --tag G5_fmcib_full --stage grid|cv
    python -I src/rev_fm_finetune.py ... --bench 512          # 1 epoch on 512 training samples: time + peak GPU memory, writes nothing in preds
    python -I src/rev_fm_finetune.py ... --cpu_test /tmp/dir   # tiny CPU smoke test, all outputs under /tmp/dir
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

H = os.path.expanduser("~/paper_fm"); OUT = f"{H}/revision_EURA"
sys.path.insert(0, f"{OUT}/src")
import rev_memwatch  # noqa: E402
EXP = os.path.expanduser("~/paper_pathology/exp")
RAW = {"luna25": f"{H}/feats/raw64_1mm_luna25.npy", "nlst": f"{H}/feats/nlst_raw64.npy"}
U = 1400.0
GRID = {"full": [1e-5, 3e-5, 1e-4], "lora": [1e-4, 3e-4, 1e-3]}


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


# ---------------------------------------------------------------- LoRA
class LoRAConv3d(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        assert base.groups == 1
        self.base = base; self.scale = alpha / r
        for p in self.base.parameters(): p.requires_grad_(False)
        self.down = nn.Conv3d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation, bias=False)
        self.up = nn.Conv3d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5)); nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def add_lora(module, r, alpha):
    n = 0
    for name, ch in list(module.named_children()):
        if isinstance(ch, nn.Conv3d): setattr(module, name, LoRAConv3d(ch, r, alpha)); n += 1
        else: n += add_lora(ch, r, alpha)
    return n


# ---------------------------------------------------------------- models
class FMNet(nn.Module):
    def __init__(self, name, mode, r=8, alpha=8, gc=False, pretrained=True):
        super().__init__()
        self.name, self.mode, self.gc = name, mode, gc
        if name == "fmcib":
            from monai.networks.nets import resnet50
            m = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
            if pretrained:
                ck = torch.load(f"{H}/weights/fmcib.torch", map_location="cpu")
                sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
                miss = m.load_state_dict(sd, strict=False)
                assert not [k for k in miss.missing_keys if not k.startswith("fc.")], miss.missing_keys
            stem = nn.Sequential(m.conv1, m.bn1, m.act, m.maxpool)
            self.stages = nn.ModuleList([stem, m.layer1, m.layer2, m.layer3, m.layer4]); d = 4096
        else:
            from lighter_zoo import SegResEncoder
            m = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor", cache_dir=f"{H}/weights/ctfm")
            st = [m.conv_init] + [nn.Sequential(lv["blocks"], lv["downsample"]) for lv in m.layers]
            self.stages = nn.ModuleList(st); d = 512
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(d, 1)
        self.n_lora_convs = 0
        if mode == "lora":
            for p in self.stages.parameters(): p.requires_grad_(False)
            for part in self.stages[-2:]: self.n_lora_convs += add_lora(part, r, alpha)  # last two stages (FMCIB layer3+4; CT-FM levels 3+4)

    def train(self, flag=True):  # LoRA: the frozen trunk (BatchNorm) always stays in eval mode
        super().train(flag)
        if self.mode == "lora": self.stages.eval()
        return self

    def forward(self, x):
        for s in self.stages:
            x = checkpoint(s, x, use_reentrant=False) if (self.gc and self.training and torch.is_grad_enabled()) else s(x)
        return self.fc(self.drop(x.float().mean((2, 3, 4))))[:, 0]


def scale(name, hu):
    """hu: (B,1,z,y,x) float32 HU -> model input (official FMCIB / CT-FM scaling, as rev_fm_extract.scale)."""
    if name == "fmcib": return ((hu.clamp(min=-1024) + 1024) / 3072).permute(0, 1, 4, 3, 2).contiguous()
    return ((hu + 1024) / 3072).clamp(0, 1)


def augment_hu(hu, c):
    """CNN recipe in HU. hu: (B,1,64,64,64). Geometry per batch (run_exps.crop/augment), intensity per sample."""
    s = (64 - c) // 2; j = min(4, s); o = np.random.randint(-j, j + 1, 3) + s
    x = hu[:, :, o[0]:o[0] + c, o[1]:o[1] + c, o[2]:o[2] + c]
    for ax in (2, 3, 4):
        if np.random.rand() < 0.5: x = x.flip(ax)
    k = np.random.randint(4)
    if k: x = torch.rot90(x, k, (3, 4))
    B = x.shape[0]; r = lambda: (torch.rand(B, 1, 1, 1, 1, device=x.device) < 0.5).float()
    x = x + r() * torch.randn_like(x) * (0.02 * U)
    x = x + r() * (torch.rand(B, 1, 1, 1, 1, device=x.device) * 0.2 - 0.1) * U
    x = (x + 1000) * (1 + r() * (torch.rand(B, 1, 1, 1, 1, device=x.device) * 0.2 - 0.1)) - 1000
    return x


def centre(hu, c):
    s = (64 - c) // 2
    return hu[:, :, s:s + c, s:s + c, s:s + c]


def batch(X, b, dev):
    return torch.from_numpy(X[np.sort(b)].astype(np.float32))[:, None].to(dev)


@torch.no_grad()
def predict(net, a, X, idx, dev, bs=32):
    net.eval(); out = []
    for i in range(0, len(idx), bs):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            out.append(torch.sigmoid(net(scale(a.model, centre(batch(X, idx[i:i + bs], dev), a.mm))).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ---------------------------------------------------------------- data / folds
def splits(pid, k):  # = ft_stage / cv_luna25: folds seed 42, inner validation 15% of training participants, RandomState(k)
    pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fold_of = {p: i % 5 for i, p in enumerate(pats)}; f_id = np.array([fold_of[p] for p in pid])
    trp = np.array([p for p in pats if fold_of[p] != k]); r2 = np.random.RandomState(k); r2.shuffle(trp)
    vap = set(trp[:int(round(0.15 * len(trp)))])
    va = np.where((f_id != k) & np.isin(pid, list(vap)))[0]; tr = np.where((f_id != k) & ~np.isin(pid, list(vap)))[0]
    return tr, va, np.where(f_id == k)[0]


def tiny(idx, y, n, seed):  # CPU test only: n rows with both classes
    r = np.random.RandomState(seed); pos = idx[y[idx] == 1]; neg = idx[y[idx] == 0]; h = n // 2
    return np.sort(np.concatenate([r.choice(pos, h, replace=False), r.choice(neg, n - h, replace=False)]))


def train_fold(a, k, lr, X, Xn, y, pid, dev):
    tr, va, te = splits(pid, k)
    if a.cpu_test: tr, va, te = tiny(tr, y, 8, k), tiny(va, y, 6, k + 1), tiny(te, y, 6, k + 2)
    if a.bench: tr = np.random.RandomState(0).choice(tr, min(a.bench, len(tr)), replace=False)
    if a.frac < 1:  # G10 learning curve: same participant subsample as the CNN G7 arm (rev_cnn_ablation.py), inner validation unchanged
        tp = np.array(sorted(set(pid[tr]))); keep = np.random.RandomState(1000 + 10 * k + a.seed % 97).choice(tp, int(round(a.frac * len(tp))), replace=False)
        tr = tr[np.isin(pid[tr], keep)]
    sd = 100 * k if a.seed < 0 else a.seed + k  # G9: seed + k, as the CNN (cv_luna25.py: seed + k; seeds 0/100/200)
    torch.manual_seed(sd); np.random.seed(sd)
    net = FMNet(a.model, a.mode, a.rank, a.alpha, a.gc).to(dev)
    trunk_p = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad); n_all = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW([{"params": trunk_p, "lr": lr}, {"params": net.fc.parameters(), "lr": 1e-3}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    yt = torch.tensor(y, device=dev).float(); pw = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    best, best_ep, state, t0, hist = -1, -1, None, time.time(), []
    for ep in range(1 if a.bench else a.epochs):
        net.train(); perm = np.random.permutation(tr); te0 = time.time()
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            b = np.sort(perm[i:i + a.bs])
            x = scale(a.model, augment_hu(batch(X, b, dev), a.mm))
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = F.binary_cross_entropy_with_logits(net(x).float(), yt[b], pos_weight=pw)
            if not torch.isfinite(loss): raise SystemExit(f"non-finite loss at epoch {ep} step {i}")
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step(); t_tr = time.time() - te0
        if a.bench:
            n_done = (len(perm) // a.bs) * a.bs; tv = time.time(); nv = min(256, len(va)); predict(net, a, X, va[:nv], dev)
            t_inf = (time.time() - tv) / nv; full_tr, full_va, full_te = splits(pid, k)
            per_ep = t_tr / max(n_done, 1) * len(full_tr) + t_inf * len(full_va)
            rec = dict(bench=a.tag, model=a.model, mode=a.mode, bs=a.bs, gc=a.gc, mm=a.mm, n_samples=n_done, train_s=round(t_tr, 1),
                       train_ms_per_sample=round(1000 * t_tr / max(n_done, 1), 1), infer_ms_per_sample=round(1000 * t_inf, 1),
                       est_epoch_s=round(per_ep), est_fold_min=round((per_ep * a.epochs + t_inf * (len(full_te) + len(Xn))) / 60, 1),
                       peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None,
                       trainable_params=n_train, total_params=n_all, lora_convs=net.n_lora_convs)
            print("BENCH", json.dumps(rec), flush=True); return rec
        av = auc(y[va], predict(net, a, X, va, dev)); hist.append(round(av, 4))
        if av > best:
            best, best_ep = av, ep
            state = {kk: v.detach().to("cpu", copy=True) for kk, v in net.state_dict().items()}
        print(f"{a.tag} fold {k} lr {lr:g} epoch {ep}: train {t_tr:.0f}s loss {loss.item():.3f} val AUROC {av:.4f}", flush=True)
    net.load_state_dict(state)
    p = predict(net, a, X, te, dev)
    nidx = np.arange(8) if a.cpu_test else np.arange(len(Xn)); pn = predict(net, a, Xn, nidx, dev)
    rec = dict(tag=a.tag, model=a.model, mode=a.mode, fold=k, lr=lr, val_auc=best, best_epoch=best_ep, val_hist=hist, test_auc=auc(y[te], p),
               n_train=len(tr), n_val=len(va), n_test=len(te), bs=a.bs, gc=a.gc, mm=a.mm, epochs=a.epochs, seed=a.seed, rank=a.rank if a.mode == "lora" else None,
               trainable_params=n_train, total_params=n_all, lora_convs=net.n_lora_convs, time_s=round(time.time() - t0),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None)
    keep = {kk: (v.half() if v.is_floating_point() else v) for kk, v in state.items()
            if a.mode == "full" or ".down." in kk or ".up." in kk or kk.startswith("fc.")}
    del net, opt, state
    if dev == "cuda": torch.cuda.empty_cache()
    return p, te, pn, rec, keep


def save_npz(path, **kw):
    np.savez(path + ".tmp.npz", **kw); os.replace(path + ".tmp.npz", path)


def main(a):
    rev_memwatch.start()
    dev = "cpu" if a.cpu_test else "cuda"
    root = a.cpu_test or OUT
    for d in ("preds", "ckpt", "logs"): os.makedirs(f"{root}/{d}", exist_ok=True)
    P = f"{root}/preds/{a.tag}"
    X = np.load(RAW["luna25"], mmap_mode="r"); Xn = np.load(RAW["nlst"], mmap_mode="r")
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]
    assert len(X) == len(y)

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(f"{root}/logs/rev_ft_log.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

    if a.bench:
        rec = train_fold(a, 0, a.lr or GRID[a.mode][1], X, Xn, y, pid, dev)
        with open(f"{root}/logs/rev_ft_bench.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        return

    def run_and_save(k, lr, path, ck):
        if os.path.exists(path): return
        p, te, pn, rec, keep = train_fold(a, k, lr, X, Xn, y, pid, dev)
        if a.frac >= 1:  # G10 learning-curve weights are not kept (disk: ~24 GB for 90 folds); predictions are saved below
            torch.save(keep, ck + ".tmp"); os.replace(ck + ".tmp", ck)
        save_npz(path, p=p, idx=te, nlst=pn, val_auc=rec["val_auc"], best_epoch=rec["best_epoch"], lr=lr)  # last: marks a finished run
        log(rec)

    grid = [float(g) for g in a.grid.split(',')] if a.grid else GRID[a.mode]
    if a.cpu_test: grid = grid[:2]
    if a.stage == "grid":
        va = {}
        for lr in grid:
            path = f"{P}_grid_lr{lr:g}_fold0.npz"
            run_and_save(0, lr, path, f"{root}/ckpt/{a.tag}_grid_lr{lr:g}_fold0.pt")
            va[lr] = float(np.load(path)["val_auc"])
        chosen = sorted(va.items(), key=lambda t: (-t[1], t[0]))[0][0]
        res = dict(tag=a.tag, model=a.model, mode=a.mode, grid=[f"{g:g}" for g in grid], inner_val_auc={f"{g:g}": v for g, v in va.items()},
                   chosen_lr=chosen, rule="fold-0 inner-validation AUROC (best epoch); ties -> smaller LR; fold-0 test AUROC not used; LR then fixed for all folds",
                   head_lr=1e-3, seed=a.seed, epochs=a.epochs, bs=a.bs, mm=a.mm, rank=a.rank if a.mode == "lora" else None, alpha=a.alpha if a.mode == "lora" else None,
                   date=time.strftime("%Y-%m-%d %H:%M"))
        if not os.path.exists(f"{P}_lr.json"): json.dump(res, open(f"{P}_lr.json", "w"), indent=1)
        print("LR CHOSEN", json.dumps(res), flush=True); return

    # --stage cv
    lrj = json.load(open(a.lr_json or f"{P}_lr.json")); lr = float(lrj["chosen_lr"])
    f0 = f"{P}_fold0.npz"; g0 = f"{P}_grid_lr{lr:g}_fold0.npz"
    if not os.path.exists(f0) and os.path.exists(g0):  # fold 0 = the grid run of the chosen LR (same split, seed, schedule)
        z = np.load(g0); save_npz(f0, **{kk: z[kk] for kk in z.files}, from_grid=True)
    for k in range(0 if not os.path.exists(f0) else 1, 5 if not a.cpu_test else 2):
        run_and_save(k, lr, f"{P}_fold{k}.npz", f"{root}/ckpt/{a.tag}_fold{k}.pt")
    if a.cpu_test:
        print("CPU TEST cv ok (folds 0-1)", flush=True); return
    oof = np.full(len(y), np.nan); nl = []; per = []
    for k in range(5):
        z = np.load(f"{P}_fold{k}.npz"); oof[z["idx"]] = z["p"]; nl.append(z["nlst"])
        per.append(dict(fold=k, val_auc=float(z["val_auc"]), best_epoch=int(z["best_epoch"]), test_auc=auc(y[z["idx"]], z["p"])))
    assert np.isfinite(oof).all()
    res = dict(tag=a.tag, model=a.model, mode=a.mode, lr=lr, lr_json=lrj, folds=per, oof_auc=auc(y, oof), nlst="mean of the 5 fold models' probabilities")
    np.save(f"{P}_nlst.npy", np.mean(nl, 0)); json.dump(res, open(f"{P}_ft.json", "w"), indent=1)
    np.save(f"{P}_oof.npy", oof)  # last, so its presence marks a finished experiment
    log({kk: v for kk, v in res.items() if kk != "lr_json"}); print("pooled OOF AUC", res["oof_auc"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fmcib", "ctfm"], required=True); ap.add_argument("--mode", choices=["full", "lora"], required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--stage", choices=["grid", "cv"], default="grid")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--mm", type=int, default=0)
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--alpha", type=float, default=8.0); ap.add_argument("--gc", action="store_true")
    ap.add_argument("--lr", type=float, default=0.0, help="bench only"); ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--cpu_test", default="")
    ap.add_argument("--seed", type=int, default=-1, help="G9: base seed; per-fold seed = seed + k (CNN rule). -1 = old rule 100*k")
    ap.add_argument("--grid", default="", help="G9: comma-separated trunk LR grid (overrides GRID)")
    ap.add_argument("--frac", type=float, default=1.0, help="G10: participant-level training fraction (as CNN G7); needs --seed >= 0")
    ap.add_argument("--lr_json", default="", help="G9: take the chosen LR from this file (seeds 100/200 reuse the seed-0 grid choice)")
    a = ap.parse_args()
    a.mm = a.mm or (50 if a.model == "fmcib" else 64)
    if a.model == "ctfm": assert a.mm % 16 == 0
    if a.cpu_test: a.epochs = 2; a.bs = 2; torch.set_num_threads(4)
    main(a)
