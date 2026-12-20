"""Revision G8 (PLAN.md §3.2): the public LUNA25 baseline (DIAGNijmegen/luna25-baseline-public, Apache-2.0, commit eff2776) as an
established supervised comparator. Their code is used read-only from revision_EURA/ext/luna25-baseline-public: models/model_3d.py
(I3D) and dataloader.py (extract_patch, clip_and_scale) are loaded by file path (importlib, no sys.path change); their
experiment_config.py is NOT executed (it creates C:/temp paths) but replaced by a stub that holds the two values the modules read.
Their train.py is not run; its loop is re-implemented below line by line, with our folds.

--mode released : (G8a) their released 3D weights (results/LUNA25-baseline-3D-20250225/best_metric_model.pth), applied unchanged to
                  the NLST lesions. LUNA25 scores are written too, but they are in-sample for these weights (no CV possible).
--mode cv       : (G8b) retrain their published 3D recipe under our 5 participant-level folds and our 15% inner-validation split
                  (same as rev_cnn_ablation.py): I3D initialised from Kinetics RGB weights (resources/model_rgb.pth, LFS object
                  fetched to ext/luna25-baseline-lfs, sha256 9729d6f0...), BatchNorm frozen, 1-channel input repeated to 3;
                  patch 64^3 px covering 50 mm, centred on the block centre (32,64,64); training augmentation random rotation
                  U{-20..19} deg about each axis + random translation up to 2.5 mm; window [-1000, 400] -> [0, 1];
                  WeightedRandomSampler with balanced class weights (num_samples = n_train); batch 32; Adam lr 1e-4, weight decay 5e-4;
                  BCEWithLogits; 10 epochs; checkpoint with the best inner-validation AUROC (patience 20 > epochs, so no stop).
                  Seed 2025 (their config) + fold. Workers 6. Inference: no augmentation, sigmoid of the logit, NLST = mean of 5 folds.
Blocks are read from out/cache (rev_g8_pack.py must run first).
Writes preds/<tag>_fold<k>.npz, preds/<tag>_oof.npy, preds/<tag>_nlst.npy, ckpt/<tag>_fold<k>.pt, logs/rev_g8_log.jsonl.
    python -I src/rev_luna25_baseline.py --mode cv --tag G8b_luna25baseline [--bench 50]
"""
import os, sys, json, time, types, argparse, random, importlib.util
import numpy as np, pandas as pd
import torch

H = os.path.expanduser("~/paper_fm"); OUT = f"{H}/revision_EURA"; EXT = f"{OUT}/ext/luna25-baseline-public"
sys.path.insert(0, f"{OUT}/src")
import rev_memwatch  # noqa: E402
EXP = os.path.expanduser("~/paper_pathology/exp")
CACHE = f"{OUT}/out/cache"; LUNA, NLST = "luna25", "nlst"  # packed copies of the block folders (rev_g8_pack.py)
KINETICS = f"{OUT}/ext/luna25-baseline-lfs/model_rgb.pth"; RELEASED = f"{EXT}/results/LUNA25-baseline-3D-20250225/best_metric_model.pth"
SIZE_MM, SIZE_PX, BS, LR, WD, EPOCHS, ROT, SEED = 50, 64, 32, 1e-4, 5e-4, 10, ((-20, 20), (-20, 20), (-20, 20)), 2025

stub = types.ModuleType("experiment_config")
stub.config = types.SimpleNamespace(PATCH_SIZE=[64, 128, 128], MODEL_RGB_I3D=KINETICS)
sys.modules["experiment_config"] = stub


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


M3 = load_file("luna25bl_model_3d", f"{EXT}/models/model_3d.py")
DL = load_file("luna25bl_dataloader", f"{EXT}/dataloader.py")
dev = torch.device("cuda:0")
torch.backends.cudnn.benchmark = True


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


class Blocks(torch.utils.data.Dataset):
    """Same patch extraction as their CTCaseDataset.__getitem__ (3D mode). Blocks are read from the packed copy made by
    rev_g8_pack.py (identical values; NLST 'direction' stored as 'transform')."""
    def __init__(self, name, rows, train):
        self.name, self.rows, self.train = name, np.asarray(rows), train

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        X, md = pack(self.name); r = self.rows[i]
        img = np.asarray(X[r])
        patch = DL.extract_patch(CTData=img, coord=tuple(np.array(stub.config.PATCH_SIZE) // 2), srcVoxelOrigin=md["origin"][r],
                                 srcWorldMatrix=md["transform"][r], srcVoxelSpacing=md["spacing"][r], output_shape=(SIZE_PX, SIZE_PX, SIZE_PX),
                                 voxel_spacing=(SIZE_MM / SIZE_PX,) * 3, rotations=ROT if self.train else None,
                                 translations=2.5 if self.train else None, coord_space_world=False, mode="3D")
        return torch.from_numpy(DL.clip_and_scale(patch.astype(np.float32))), i


_P = {}


def pack(name):
    if name not in _P:
        _P[name] = (np.load(f"{CACHE}/{name}_blocks.npy", mmap_mode="r"), dict(np.load(f"{CACHE}/{name}_meta.npz", allow_pickle=True)))
    return _P[name]


def loader(name, rows, train=False, sampler=None):
    return torch.utils.data.DataLoader(Blocks(name, rows, train), batch_size=BS, shuffle=False, sampler=sampler, num_workers=6,
                                       pin_memory=True, worker_init_fn=DL.worker_init_fn, persistent_workers=False)


@torch.no_grad()
def predict(model, name, rows):
    model.eval(); out = np.zeros(len(rows))
    for x, i in loader(name, rows):
        out[i.numpy()] = torch.sigmoid(model(x.to(dev)).float().reshape(-1)).cpu().numpy()
    return out


def main(a):
    rev_memwatch.start()
    for d in ("preds", "ckpt", "logs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]; aid = m["aid"]
    nl_rows = np.arange(len(pd.read_csv(f"{H}/feats/nlst_meta.csv")))
    assert (pack(LUNA)[1]["aid"] == aid).all() and len(pack(NLST)[1]["aid"]) == len(nl_rows)
    tag = a.tag
    if a.mode == "released":
        model = M3.I3D(num_classes=1, pre_trained=False, input_channels=3).to(dev)
        model.load_state_dict(torch.load(RELEASED, map_location="cpu", weights_only=True)); t0 = time.time()
        if a.bench:
            p = predict(model, NLST, nl_rows[:a.bench]); print(f"BENCH released: {a.bench} NLST lesions in {time.time() - t0:.0f}s", flush=True); return
        pn = predict(model, NLST, nl_rows); np.save(f"{OUT}/preds/{tag}_luna25_insample.npy", predict(model, LUNA, np.arange(len(aid))))
        np.save(f"{OUT}/preds/{tag}_nlst.npy", pn)  # last: its presence marks a finished run
        print(f"released weights: NLST scored in {time.time() - t0:.0f}s; LUNA25 in-sample AUC {auc(y, np.load(f'{OUT}/preds/{tag}_luna25_insample.npy')):.4f}", flush=True)
        return
    pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fold_of = {p: i % 5 for i, p in enumerate(pats)}; f_id = np.array([fold_of[p] for p in pid])
    oof = np.full(len(y), np.nan); nl = []
    for k in range(5):
        out = f"{OUT}/preds/{tag}_fold{k}.npz"; te = np.where(f_id == k)[0]
        if os.path.exists(out):
            z = np.load(out); oof[te] = z["p"]; nl.append(z["nlst"]); continue
        trp = np.array([p for p in pats if fold_of[p] != k]); r2 = np.random.RandomState(k); r2.shuffle(trp)
        vap = set(trp[:int(round(0.15 * len(trp)))])
        va = np.where((f_id != k) & np.isin(pid, list(vap)))[0]; tr = np.where((f_id != k) & ~np.isin(pid, list(vap)))[0]
        torch.manual_seed(SEED + k); np.random.seed(SEED + k); random.seed(SEED + k)
        cnt = dict(zip(*np.unique(y[tr], return_counts=True))); w = torch.DoubleTensor([len(tr) / float(cnt[v]) for v in y[tr]])
        sampler = torch.utils.data.sampler.WeightedRandomSampler(w, len(tr))
        model = M3.I3D(num_classes=1, input_channels=3, pre_trained=True, freeze_bn=True).to(dev)
        lossf = torch.nn.BCEWithLogitsLoss(); opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        yt = torch.tensor(y[tr], dtype=torch.float32)
        best, best_ep, state, t0 = -1, -1, None, time.time()
        for ep in range(EPOCHS):
            model.train(); el, st = 0.0, 0
            for x, i in loader(LUNA, tr, train=True, sampler=sampler):
                opt.zero_grad(); loss = lossf(model(x.to(dev)).squeeze(), yt[i].to(dev).squeeze()); loss.backward(); opt.step()
                el += loss.item(); st += 1
                if a.bench and st >= a.bench:
                    dt = time.time() - t0; per = dt / st; n_ep = int(np.ceil(len(tr) / BS))
                    t1 = time.time(); predict(model, LUNA, va[:320]); pv = (time.time() - t1) / 320
                    print(f"BENCH cv: {st} steps in {dt:.0f}s ({per:.2f}s/step, {n_ep} steps/epoch -> {per * n_ep / 60:.1f} min/epoch train); "
                          f"inference {pv * 1000:.1f} ms/lesion; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True); return
            av = auc(y[va], predict(model, LUNA, va))
            print(f"{tag} fold {k} epoch {ep + 1}: train loss {el / max(st, 1):.4f} val AUC {av:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if av > best: best, best_ep, state = av, ep + 1, {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        model.load_state_dict(state)
        p = predict(model, LUNA, te); oof[te] = p; pn = predict(model, NLST, nl_rows); nl.append(pn)
        torch.save(state, f"{OUT}/ckpt/{tag}_fold{k}.pt"); np.savez(out, p=p, idx=te, nlst=pn)
        rec = dict(tag=tag, fold=k, val_auc=best, best_epoch=best_ep, test_auc=auc(y[te], p), n_train=len(tr), n_val=len(va), n_test=len(te), time_s=time.time() - t0)
        print(rec, flush=True)
        with open(f"{OUT}/logs/rev_g8_log.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        del model, opt, state; torch.cuda.empty_cache()
    np.save(f"{OUT}/preds/{tag}_nlst.npy", np.mean(nl, 0)); np.save(f"{OUT}/preds/{tag}_oof.npy", oof)
    print("pooled OOF AUC", auc(y, oof), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["released", "cv"], required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", type=int, default=0)
    main(ap.parse_args())
