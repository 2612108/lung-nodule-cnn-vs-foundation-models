"""Revision G3 (PLAN.md §3.2-3.3): frozen-FM feature extraction at matched input size and with augmented views. GPU only;
the logistic-regression probe is rev_fm_probe.py (CPU).

Input: the cached raw 1 mm HU crops (int16, 64^3, -1024 pad) of the submitted analysis, feats/raw64_1mm_luna25.npy and
feats/nlst_raw64.npy (memory-mapped). A centred c^3 crop of the 64^3 array equals the c^3 crop of the resampled block that
fm_pilot.patch / nlst_prep.one cut (pad_or_crop_3d is symmetric), so only the cube edge changes between arms.

--model fmcib : MONAI ResNet-50 x2 trunk (weights/fmcib.torch), (z,y,x)->(x,y,z) transpose and fp16 weights as fm_pilot.py.
                Intensity --scale official = FMCIB pretraining/fine-tuning configs and current fmcib.preprocessing:
                ThresholdIntensity(-1024) then NormalizeIntensity(subtrahend=-1024, divisor=3072), i.e. (max(HU,-1024)+1024)/3072,
                no upper clip. --scale orig4096 = the submitted run, clip((HU+1024)/4096, 0, 1) (fmcib 0.x ScaleIntensityRanged
                a_min=-1024, a_max=3072); used only by --check.
--model ctfm  : CT-FM SegResEncoder (lighter_zoo), clip((HU+1024)/3072, 0, 1), level-4 output averaged (= ctfm_luna25_l4), autocast fp16,
                as ctfm_extract.py. Cube edge must be divisible by 16.
--views 8     : 8 augmented views per annotation, the CNN recipe (run_exps.augment + crop jitter) applied in HU before FM scaling,
                drawn per sample: +-4 voxel offset per axis (limited by (64-c)/2, so none at 64 mm), flip of each axis p=0.5,
                in-plane rot90 k in {0..3} (y,x), and with p=0.5 each: Gaussian noise sd 0.02, brightness shift U(-0.1,0.1),
                contrast x(1+U(-0.1,0.1)), all in CNN-window units (1 unit = 1400 HU; contrast pivots at -1000 HU as the
                CNN's [0,1] window does). The CNN's final clamp to its [-1000,400] window is NOT applied (it would cut FM
                information above 400 HU); each FM's own scaling/clip is applied after augmentation. --views 0 = un-augmented.
Writes revision_EURA/out/feats/<model>_<scale>_<mm>mm_<set>[_aug8].npy (float16, (N,D) or (views,N,D)); never overwrites.
    python -I src/rev_fm_extract.py --model fmcib --mm 50 --set luna25 [--views 8] [--bench 256] [--check]
"""
import os, sys, time, argparse
import numpy as np
import torch

H = os.path.expanduser("~/paper_fm"); OUT = f"{H}/revision_EURA"; FEAT = f"{OUT}/out/feats"
sys.path.insert(0, f"{OUT}/src")
import rev_memwatch  # noqa: E402

RAW = {"luna25": f"{H}/feats/raw64_1mm_luna25.npy", "nlst": f"{H}/feats/nlst_raw64.npy"}
U = 1400.0  # one CNN-window unit in HU ([-1000, 400])


def load_model(name):
    if name == "fmcib":
        from monai.networks.nets import resnet50
        m = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
        ck = torch.load(f"{H}/weights/fmcib.torch", map_location="cpu")
        sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
        miss = m.load_state_dict(sd, strict=False); print("FMCIB missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
        m = m.cuda().eval().half()
        return lambda x: m(x.half()).float()
    from lighter_zoo import SegResEncoder
    m = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor", cache_dir=f"{H}/weights/ctfm").cuda().eval()

    def f(x):
        with torch.autocast("cuda", dtype=torch.float16): o = m(x)
        return o[-1].float().mean((2, 3, 4))
    return f


def scale(name, hu, how):
    """hu: (B,1,z,y,x) float32 on GPU -> model input."""
    if name == "fmcib":
        x = (hu.clamp(min=-1024) + 1024) / 3072 if how == "official" else ((hu + 1024) / 4096).clamp(0, 1)
        return x.permute(0, 1, 4, 3, 2).contiguous()  # (z,y,x) -> (x,y,z), as fm_pilot.py
    return ((hu + 1024) / 3072).clamp(0, 1)


def views_params(n_views, N, c):
    """Per-sample augmentation parameters, fixed by (view, index) so reruns are identical."""
    s = (64 - c) // 2; j = min(4, s); P = []
    for v in range(n_views):
        r = np.random.RandomState(7919 * (v + 1))
        P.append(dict(off=r.randint(-j, j + 1, (N, 3)) + s if j else np.full((N, 3), s), flip=r.rand(N, 3) < 0.5, k=r.randint(4, size=N),
                      on=r.rand(N, 3) < 0.5, shift=r.rand(N) * 0.2 - 0.1, contr=r.rand(N) * 0.2 - 0.1, nseed=r.randint(2**31 - 1, size=N)))
    return P


def augment(hu, idx, p):
    """hu: (B,1,64,64,64) raw HU on GPU; returns augmented (B,1,c,c,c) HU."""
    out = []
    for b, i in enumerate(idx):
        o = p["off"][i]; c = p["c"]; x = hu[b:b + 1, :, o[0]:o[0] + c, o[1]:o[1] + c, o[2]:o[2] + c]
        for ax in range(3):
            if p["flip"][i, ax]: x = x.flip(2 + ax)
        if p["k"][i]: x = torch.rot90(x, int(p["k"][i]), (3, 4))
        if p["on"][i, 0]:
            g = torch.Generator(device=x.device); g.manual_seed(int(p["nseed"][i]))
            x = x + torch.randn(x.shape, generator=g, device=x.device) * (0.02 * U)
        if p["on"][i, 1]: x = x + float(p["shift"][i]) * U
        if p["on"][i, 2]: x = (x + 1000) * (1 + float(p["contr"][i])) - 1000
        out.append(x)
    return torch.cat(out)


@torch.no_grad()
def run(a, R, f, idx, how, p=None, bs=16):
    c = a.mm; s = (64 - c) // 2; F = []; t0 = time.time()
    for i in range(0, len(idx), bs):
        ii = idx[i:i + bs]
        hu = torch.from_numpy(R[ii[0]:ii[-1] + 1].astype(np.float32))[:, None].cuda()  # idx is contiguous
        hu = augment(hu, ii, p) if p is not None else hu[:, :, s:s + c, s:s + c, s:s + c]
        F.append(f(scale(a.model, hu, how)).cpu().numpy())
        if i % 1600 == 0: print(f"  {i}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(F), time.time() - t0


def main(a):
    rev_memwatch.start(); os.makedirs(FEAT, exist_ok=True)
    if a.model == "ctfm": assert a.mm % 16 == 0, "CT-FM input must be divisible by 16"
    how = "official" if a.model == "fmcib" else "ctfm"
    name = f"{a.model}_{how}_{a.mm}mm_{a.set}" + (f"_aug{a.views}" if a.views else "")
    out = f"{FEAT}/{name}.npy"
    if os.path.exists(out) and not a.bench and not a.check: print("exists", out); return
    R = np.load(RAW[a.set], mmap_mode="r"); N = len(R); f = load_model(a.model)
    if a.check:  # the submitted features must be reproduced from the 64^3 cache with the submitted scaling
        ref = {"fmcib": f"{H}/feats/fmcib_luna25.npy", "ctfm": f"{H}/feats/ctfm_luna25_l4.npy"}[a.model]
        a2 = argparse.Namespace(**{**vars(a), "mm": 50 if a.model == "fmcib" else 64})
        F, _ = run(a2, R, f, np.arange(64), "orig4096" if a.model == "fmcib" else how)
        G = np.load(ref, mmap_mode="r")[:64]; cos = (F * G).sum(1) / np.linalg.norm(F, axis=1) / np.linalg.norm(G, axis=1)
        print(f"CHECK vs submitted {os.path.basename(ref)}: cosine min {cos.min():.5f} mean {cos.mean():.5f}", flush=True)
        if a.model == "fmcib":
            F2, _ = run(a2, R, f, np.arange(64), "official"); c2 = (F2 * G).sum(1) / np.linalg.norm(F2, axis=1) / np.linalg.norm(G, axis=1)
            print(f"CHECK official vs submitted scaling, same crops: cosine mean {c2.mean():.4f} (difference caused by the scaling only)", flush=True)
    idx = np.arange(a.bench if a.bench else N)
    if a.views:
        P = views_params(a.views, N, a.mm); Fv = []
        for v, p in enumerate(P):
            p["c"] = a.mm; F, t = run(a, R, f, idx, how, p); Fv.append(F.astype(np.float16)); print(f"view {v}: {F.shape} in {t:.0f}s", flush=True)
            if a.bench: break
        F = np.stack(Fv)
    else:
        F, t = run(a, R, f, idx, how); F = F.astype(np.float16); print(f"features {F.shape} in {t:.0f}s", flush=True)
    if not np.isfinite(F.astype(np.float32)).all(): raise SystemExit("non-finite features")
    if a.bench: print(f"BENCH {name}: {len(idx)} samples per view; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True); return
    np.save(out + ".tmp.npy", F); os.replace(out + ".tmp.npy", out); print("saved", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fmcib", "ctfm"], required=True); ap.add_argument("--mm", type=int, required=True)
    ap.add_argument("--set", choices=["luna25", "nlst"], default="luna25"); ap.add_argument("--views", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0); ap.add_argument("--check", action="store_true")
    main(ap.parse_args())
