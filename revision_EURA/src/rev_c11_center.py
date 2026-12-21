"""Item 1 of the reviewer audit (user approved 21/12/2026): objective check of whether the 74 malignant test nodules with an
automatic diameter < 4 mm are centred on a lesion. The NLSTSeg masks were not kept (only centroid + volume), so the check uses
(i) the annotation diameter of each project (mask-equivalent sphere, box, or reader volumes; lesions.csv diam_mm) and
(ii) HU measured in the 1-mm test crop (feats/nlst_raw64.npy, 64^3, centred on the annotation):
  centre HU   = mean HU of the central 3x3x3 voxels
  d_tissue    = distance (mm) from the centre to the nearest voxel > -500 HU (soft tissue or dense ground glass)
  frac_ggo    = fraction of voxels > -750 HU inside a sphere of radius min(annotation radius, 6 mm)
Categories (fixed before looking at the result): solid at centre (centre HU > -300); ground glass at centre (-750 < HU <= -300);
near tissue (centre HU <= -750 but d_tissue <= annotation radius); off lesion (d_tissue > annotation radius).
Reference groups: malignant >= 4 mm and benign < 4 mm in the same cohort. CPU only. Writes results/rev_c11_center.json/.csv."""
import json, os
import numpy as np, pandas as pd
from scipy import ndimage

FM = os.path.expanduser("~/paper_fm"); RES = f"{FM}/revision_EURA/results"
M = pd.read_csv(f"{FM}/feats/nlst_meta.csv", dtype={"PatientID": str})
X = np.load(f"{FM}/feats/nlst_raw64.npy", mmap_mode="r")
auto = np.load(f"{FM}/feats/auto_vol.npy") if False else None
C11 = pd.read_csv(f"{RES}/c11_malig_lt4mm_list.csv")
idx = {a: i for i, a in enumerate(M.aid)}
zz, yy, xx = np.mgrid[:64, :64, :64]; R = np.sqrt((zz - 31.5) ** 2 + (yy - 31.5) ** 2 + (xx - 31.5) ** 2)


def measure(i, diam):
    v = X[i].astype(np.float32); r = float(np.clip(diam / 2 if np.isfinite(diam) else 3, 2, 15))
    c = v[30:33, 30:33, 30:33].mean()
    t = v > -500
    d = float(ndimage.distance_transform_edt(~t)[31:33, 31:33, 31:33].min()) if t.any() else 99.0
    frac = float((v[R <= min(r, 6)] > -750).mean())
    cat = "solid at centre" if c > -300 else "ground glass at centre" if c > -750 else "near tissue" if d <= r else "off lesion"
    return dict(centre_hu=float(c), d_tissue_mm=d, frac_ggo=frac, ann_radius_mm=r, category=cat)


rows = []
for _, q in C11.iterrows():
    i = idx[q.aid]; rows.append(dict(aid=q.aid, source=q.source, auto_mm=q.auto_mm, ann_diam_mm=float(M.diam_mm[i]), nlst_mm=q.nlst_mm, att=q.att, **measure(i, M.diam_mm[i])))
T = pd.DataFrame(rows); T.to_csv(f"{RES}/rev_c11_center.csv", index=False)


def ref(mask, n=400, seed=0):
    ii = np.where(mask)[0]; ii = np.random.RandomState(seed).choice(ii, min(n, len(ii)), replace=False)
    return pd.DataFrame([measure(i, M.diam_mm[i]) for i in ii])


test = (~M.in_luna25.astype(bool)).values
amm = None
cat_order = ["solid at centre", "ground glass at centre", "near tissue", "off lesion"]
out = dict(note=__doc__, n=len(T), by_source=T.source.value_counts().to_dict(),
           category=T.category.value_counts().reindex(cat_order, fill_value=0).to_dict(),
           category_by_source={s: g.category.value_counts().reindex(cat_order, fill_value=0).to_dict() for s, g in T.groupby("source")},
           ann_diam_median_iqr=[float(np.median(T.ann_diam_mm)), *map(float, np.percentile(T.ann_diam_mm, [25, 75]))],
           ann_diam_ge4=int((T.ann_diam_mm >= 4).sum()))
print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))
json.dump(out, open(f"{RES}/rev_c11_center.json", "w"), indent=1)

# reference groups in the independent cohort, same measures (auto diameter from the C8 size baseline used in the paper)
S = np.load(f"{FM}/feats/nlst_scores.npz")["Size (automatic)"]; T2 = pd.read_csv(f"{FM}/feats/nlst_meta_time.csv"); assert (T2.aid.values == M.aid.values).all()
test = test & ~T2.prediag.values.astype(bool) & (M.label.values >= 0)
if S is not None:
    lab = M.label.values.astype(int)
    for name, mask in (("malignant_auto_ge4", test & (lab == 1) & (S >= 4)), ("benign_auto_lt4", test & (lab == 0) & (S < 4)),
                       ("benign_auto_ge4", test & (lab == 0) & (S >= 4))):
        D = ref(mask); out.setdefault("reference", {})[name] = dict(n=int(mask.sum()), sampled=len(D),
            category=D.category.value_counts().reindex(cat_order, fill_value=0).to_dict(),
            centre_hu_median=float(D.centre_hu.median()), d_tissue_median=float(D.d_tissue_mm.median()))
    print(json.dumps(out["reference"], indent=1)); json.dump(out, open(f"{RES}/rev_c11_center.json", "w"), indent=1)
else:
    print("NO auto diameter file for references")

# mock review r5 (21/12/2026): apply the same rule to EVERY test nodule (both classes), not only the small malignant ones
ii = np.where(test)[0]
A = pd.DataFrame([dict(aid=M.aid[i], label=int(M.label[i]), auto_mm=float(S[i]), **measure(i, M.diam_mm[i])) for i in ii])
A.to_csv(f"{RES}/rev_center_all.csv", index=False)
out["all_test"] = {lab: A[A.label == v].category.value_counts().reindex(cat_order, fill_value=0).to_dict() for lab, v in (("malignant", 1), ("benign", 0))}
out["all_test_off_lt4"] = {lab: int(((A.label == v) & (A.auto_mm < 4) & (A.category == "off lesion")).sum()) for lab, v in (("malignant", 1), ("benign", 0))}
print(out["all_test"], out["all_test_off_lt4"]); json.dump(out, open(f"{RES}/rev_c11_center.json", "w"), indent=1)
