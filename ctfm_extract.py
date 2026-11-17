"""CT-FM (project-lighter/ct_fm_feature_extractor, SegResEncoder) frozen features for LUNA25 nodules.
Model-card preprocessing: SPL orientation, HU [-1024, 2048] -> [0, 1]. Our blocks are ITK (z, y, x) arrays with identity
direction, i.e. already S-P-L, so no transpose. 1 mm isotropic, 64^3 nodule-centred crop (divisible by the 16x downsampling).
Raw 1 mm HU crops are cached as int16 for reuse by other models."""
import os, time, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from fm_pilot import SRC, CSV, H
import sys; sys.path.insert(0, os.path.expanduser("~/lung-nodule-ai-8001/backend"))
from dicom_utils import resample_3d_volume, pad_or_crop_3d

def raw64(aid):
    im = np.load(f"{SRC}/image/{aid}.npy").astype(np.float32)
    md = np.load(f"{SRC}/metadata/{aid}.npy", allow_pickle=True).item()
    p = resample_3d_volume(im, list(md["spacing"]), [1.0, 1.0, 1.0])
    return np.round(pad_or_crop_3d(p, (64, 64, 64), pad_value=-1024.0)).astype(np.int16)

if __name__ == "__main__":
    cache = f"{H}/feats/raw64_1mm_luna25.npy"
    if os.path.exists(cache): R = np.load(cache, mmap_mode="r")
    else:
        t0 = time.time(); ids = pd.read_csv(CSV).AnnotationID.tolist()
        with Pool(8) as pool: R = np.stack(pool.map(raw64, ids, chunksize=32))
        np.save(cache, R); print(f"raw crops {R.shape} in {time.time()-t0:.0f}s", flush=True)
    from lighter_zoo import SegResEncoder
    m = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor", cache_dir=f"{H}/weights/ctfm").cuda().eval()
    F4, F3 = [], []; t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(R), 8):
            b = torch.from_numpy(np.clip((R[i:i+8].astype(np.float32) + 1024) / 3072, 0, 1))[:, None].cuda()
            with torch.autocast("cuda", dtype=torch.float16): o = m(b)
            F4.append(o[-1].float().mean((2, 3, 4)).cpu().numpy()); F3.append(o[-2].float().mean((2, 3, 4)).cpu().numpy())
            if i % 800 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    np.save(f"{H}/feats/ctfm_luna25_l4.npy", np.concatenate(F4)); np.save(f"{H}/feats/ctfm_luna25_l3.npy", np.concatenate(F3))
    print(f"done in {time.time()-t0:.0f}s", flush=True)
