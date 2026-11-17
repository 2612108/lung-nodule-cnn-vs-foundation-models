"""Apply the LUNA25 preprocessing, unchanged, to the NLST lesion blocks (~/nlst/blocks, cut by ~/nlst/fetch_ct.py):
  CNN    1 mm, 64^3, [-1000, 400] HU -> [0, 1]  (prep_luna25.py)
  FMCIB  1 mm, 50^3, [-1024, 3072] HU -> [0, 1] (fm_pilot.patch)
  CT-FM  1 mm, 64^3 raw int16 HU                (ctfm_extract.raw64)
Writes feats/nlst_{cnn,fmcib,raw64}.npy and feats/nlst_meta.csv (lesions.csv + LUNA25 overlap flag + study date)."""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.expanduser("~/lung-nodule-ai-8001/backend"))
from dicom_utils import resample_3d_volume, normalize_intensity, pad_or_crop_3d  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.expanduser("~/nlst/blocks")


def one(aid):
    im = np.load(f"{SRC}/image/{aid}.npy").astype(np.float32)
    md = np.load(f"{SRC}/metadata/{aid}.npy", allow_pickle=True).item()
    p = resample_3d_volume(im, list(md["spacing"]), [1.0, 1.0, 1.0])
    cnn = normalize_intensity(pad_or_crop_3d(p, (64, 64, 64), pad_value=-1000.0)).astype(np.float16)
    fm = np.clip((pad_or_crop_3d(p, (50, 50, 50), pad_value=-1024.0) + 1024.0) / 4096.0, 0, 1).astype(np.float16)
    raw = np.round(pad_or_crop_3d(p, (64, 64, 64), pad_value=-1024.0)).astype(np.int16)
    return cnn, fm, raw


if __name__ == "__main__":
    L = pd.read_csv(os.path.expanduser("~/nlst/lesions.csv"), dtype={"PatientID": str}).drop_duplicates("aid")
    luna = set(pd.read_csv(os.path.expanduser("~/paper_pathology/data/luna25/LUNA25_Public_Training_Development_Data.csv")).PatientID.astype(str))
    L["in_luna25"] = L.PatientID.isin(luna)
    # one cancer can be annotated by several sources in the same series: keep one (LIDC-like > NLSTSeg > Sybil)
    L["prio"] = L.source.map({"lidc_annot_nlst501": 0, "nlstseg": 1, "nlst_sybil": 2}); L = L.sort_values(["series", "prio"]); keep = []
    for _, g in L.groupby("series", sort=False):
        kept = []
        for i, r in g.iterrows():
            p = np.array([r.x, r.y, r.z])
            if r.label == 1 and any(np.linalg.norm(p - q) < 10 for q in kept): continue
            if r.label == 1: kept.append(p)
            keep.append(i)
    print("duplicates removed", len(L) - len(keep)); L = L.loc[keep].drop(columns="prio").reset_index(drop=True)
    with Pool(6) as pool: out = pool.map(one, L.aid.tolist(), chunksize=16)
    for i, n in enumerate(("cnn", "fmcib", "raw64")): np.save(f"{H}/feats/nlst_{n}.npy", np.stack([o[i] for o in out]))
    L.to_csv(f"{H}/feats/nlst_meta.csv", index=False)
    print(len(L), "lesions;", L.groupby(["source", "label"]).size().to_dict(), "; independent patients", L[~L.in_luna25].PatientID.nunique())
