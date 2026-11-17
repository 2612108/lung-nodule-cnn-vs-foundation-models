"""Pilot: frozen FMCIB (Pai et al. 2024) features + linear probe on LUNA25, same participant-level 5-fold split
as the CIBM study (seed 42, fold = rank % 5), compared with the CNN out-of-fold AUC and a size/age baseline.

FMCIB preprocessing (fmcib.preprocessing): 1 mm isotropic, HU window [-1024, 3072] -> [0, 1], 50^3 seed-centred crop.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
from multiprocessing import Pool
from monai.networks.nets import resnet50 as resnet50_monai
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.expanduser("~/lung-nodule-ai-8001/backend"))
from dicom_utils import resample_3d_volume, pad_or_crop_3d  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser("~/paper_pathology/data/luna25/luna25_nodule_blocks")
EXP = os.path.expanduser("~/paper_pathology/exp")
CSV = os.path.expanduser("~/paper_pathology/data/luna25/LUNA25_Public_Training_Development_Data.csv")
os.makedirs(f"{H}/feats", exist_ok=True)


def patch(aid):
    im = np.load(f"{SRC}/image/{aid}.npy").astype(np.float32)
    md = np.load(f"{SRC}/metadata/{aid}.npy", allow_pickle=True).item()
    p = resample_3d_volume(im, list(md["spacing"]), [1.0, 1.0, 1.0])
    p = pad_or_crop_3d(p, (50, 50, 50), pad_value=-1024.0)
    return np.clip((p + 1024.0) / 4096.0, 0, 1).astype(np.float16)


def extract():
    out = f"{H}/feats/fmcib_luna25.npy"
    if os.path.exists(out): return np.load(out)
    df = pd.read_csv(CSV)
    t0 = time.time()
    with Pool(8) as pool: X = np.stack(pool.map(patch, df.AnnotationID.tolist(), chunksize=32))
    print(f"patches {X.shape} in {time.time() - t0:.0f}s", flush=True)
    m = resnet50_monai(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
    ck = torch.load(f"{H}/weights/fmcib.torch", map_location="cpu")
    sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
    miss = m.load_state_dict(sd, strict=False); print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    m = m.cuda().eval().half()
    F = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            # our arrays are (z, y, x); FMCIB was trained on MONAI/ITK-loaded volumes, i.e. (x, y, z)
            b = torch.from_numpy(X[i:i + 16].transpose(0, 3, 2, 1).copy())[:, None].cuda().half()
            F.append(m(b).float().cpu().numpy())
    F = np.concatenate(F); np.save(out, F); print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)
    return F


def folds(pid, k=5):
    pats = np.array(sorted(set(pid))); rng = np.random.RandomState(42); rng.shuffle(pats)
    fo = {p: i % k for i, p in enumerate(pats)}
    return np.array([fo[p] for p in pid])


if __name__ == "__main__":
    F = extract()
    m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); pid = m["pid"]
    f_id = folds(pid)
    res = {}
    for C in (0.01, 0.1, 1.0):
        oof = np.zeros(len(y))
        for k in range(5):
            tr, te = f_id != k, f_id == k
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            clf.fit(F[tr], y[tr]); oof[te] = clf.predict_proba(F[te])[:, 1]
        res[f"fmcib_lr_C{C}"] = roc_auc_score(y, oof); np.save(f"{H}/feats/fmcib_oof_C{C}.npy", oof)
    cnn = np.load(f"{EXP}/preds/luna25_cv_oof.npy"); res["cnn_cv (CIBM)"] = roc_auc_score(y, cnn)
    res["age_only"] = roc_auc_score(y, m["age"].astype(float))
    print(json.dumps(res, indent=1)); json.dump(res, open(f"{H}/pilot_results.json", "w"), indent=1)
