"""Brock (PanCan) malignancy model for the external NLST nodules (McWilliams et al, N Engl J Med 2013, full model with spiculation).

Each annotated nodule is linked to the NLST radiologist's record of the same nodule (nlst_ctab: non-calcified nodule >= 4 mm, same
participant and screening year) by the CT slice of its greatest diameter. NLST slice numbers follow the reading order of the series;
the block centre index is in the SimpleITK (ascending-position) order, so both directions are tried and the series-level direction with
the better agreement is kept. Lobe agreement (right/left from the x coordinate) and size agreement are reported as checks.
Variables: age, sex (nlst_prsn); nodule size = longest diameter, attenuation (ground glass = nonsolid, mixed = part-solid),
spiculation (margins = spiculated), upper lobe (RUL, LUL incl. lingula), nodule count (number of >= 4 mm nodules recorded at that screen),
emphysema (abnormality code 59 at that screen). Family history is not in the public NLST data and is set to 0 for everyone.
Writes feats/nlst_brock.csv (aid, matched, variables, brock probability)."""
import os
import numpy as np, pandas as pd, SimpleITK as sitk

H = os.path.dirname(os.path.abspath(__file__)); VOL = "/media/smart/USB_SSD/nlst/volumes"; BLK = os.path.expanduser("~/nlst/blocks")
M = pd.read_csv(f"{H}/feats/nlst_meta.csv", dtype={"PatientID": str}).merge(pd.read_csv(f"{H}/feats/nlst_meta_time.csv"), on="aid")
C = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_ctab.csv")); C["pid"] = C.pid.astype(str)
P = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); P["pid"] = P.pid.astype(str)
nod = C[(C.sct_ab_desc == 51) & C.sct_slice_num.notna()]
emph = set(zip(C.pid[C.sct_ab_desc == 59], C.study_yr[C.sct_ab_desc == 59]))
count = nod.groupby(["pid", "study_yr"]).size().to_dict()


def brock(age, female, famhx, emphysema, size_mm, nonsolid, partsolid, upper, n, spic):
    """McWilliams 2013, full model including spiculation (model 2b); returns probability."""
    x = (-6.7892 + 0.0287 * (age - 62) + 0.6011 * female + 0.2961 * famhx + 0.2953 * emphysema
         - 5.3854 * ((size_mm / 10) ** -0.5 - 1.58113883) + 0.3770 * partsolid - 0.1276 * nonsolid
         + 0.6581 * upper - 0.0824 * (n - 4) + 0.7729 * spic)
    return 1 / (1 + np.exp(-x))


rows, nz = [], {}
for s in M.series.unique():
    r = sitk.ImageFileReader(); r.SetFileName(f"{VOL}/{s}.nii.gz"); r.ReadImageInformation(); nz[s] = r.GetSize()[2]
for _, m in M[M.label >= 0].iterrows():
    md = np.load(f"{BLK}/metadata/{m.aid}.npy", allow_pickle=True).item(); z = int(md["center_index"][0]); n = nz[m.series]
    cand = nod[(nod.pid == m.PatientID) & (nod.study_yr == m.screen_T)]
    rows.append(dict(aid=m.aid, series=m.series, z_up=z + 1, z_down=n - z, cands=cand.index.tolist()))
R = pd.DataFrame(rows)
# series-level slice direction: the one giving more candidates within 3 slices
def best(r, key):
    if not r.cands: return None, 99
    d = (nod.loc[r.cands, "sct_slice_num"] - r[key]).abs(); return d.idxmin(), d.min()
for key in ("z_up", "z_down"):
    b = R.apply(lambda r: best(r, key), axis=1); R[key + "_idx"] = [x[0] for x in b]; R[key + "_d"] = [x[1] for x in b]
dirn = R.groupby("series").apply(lambda g: "z_up" if (g.z_up_d <= 3).sum() >= (g.z_down_d <= 3).sum() else "z_down").to_dict()
R["idx"] = [r[dirn[r.series] + "_idx"] if r[dirn[r.series] + "_d"] <= 3 else None for _, r in R.iterrows()]
R["dslice"] = [r[dirn[r.series] + "_d"] for _, r in R.iterrows()]
R = R.merge(M[["aid", "PatientID", "label", "source", "in_luna25", "prediag", "x", "screen_T"]], on="aid")
R["matched"] = R.idx.notna()
# one NLST record may match several annotations only if they are the same nodule; keep the closest slice per record
R = R.sort_values("dslice"); R.loc[R.matched & R.duplicated("idx"), "matched"] = False
out = []
for _, r in R.iterrows():
    d = dict(aid=r.aid, matched=bool(r.matched))
    if r.matched:
        c = nod.loc[int(r.idx)]; p = P[P.pid == r.PatientID].iloc[0]
        d.update(size_mm=float(c.sct_long_dia), nonsolid=int(c.sct_pre_att == 2), partsolid=int(c.sct_pre_att == 3), spic=int(c.sct_margins == 1),
                 upper=int(c.sct_epi_loc in (1, 4, 5)), right=int(c.sct_epi_loc in (1, 2, 3)), n=int(count.get((r.PatientID, r.screen_T), 1)),
                 emphysema=int((r.PatientID, r.screen_T) in emph), age=float(p.age), female=int(p.gender == 2), dslice=float(r.dslice), x=float(r.x))
        d["brock"] = float(brock(d["age"], d["female"], 0, d["emphysema"], max(d["size_mm"], 1), d["nonsolid"], d["partsolid"], d["upper"], d["n"], d["spic"]))
    out.append(d)
O = pd.DataFrame(out); O.to_csv(f"{H}/feats/nlst_brock.csv", index=False)
mm = O[O.matched]
print("matched", len(mm), "of", len(O), "| direction counts", pd.Series(dirn).value_counts().to_dict())
print("slice offset distribution", mm.dslice.value_counts().sort_index().to_dict())

# linkage checks: right/left lung from the annotation x coordinate (LPS: x increases towards the patient's left) vs NLST lobe;
# rank correlation of the NLST longest diameter with the automatic diameter
import json

cx = {}
for s in R.series.unique():
    r = sitk.ImageFileReader(); r.SetFileName(f"{VOL}/{s}.nii.gz"); r.ReadImageInformation()
    o, sp, n, dr = r.GetOrigin(), r.GetSpacing(), r.GetSize(), r.GetDirection(); cx[s] = o[0] + dr[0] * sp[0] * (n[0] - 1) / 2
L = O[O.matched].merge(M[["aid", "series"]], on="aid")
auto = dict(zip(M.aid, np.load(f"{H}/feats/nlst_scores.npz")["Size (automatic)"]))
chk = dict(linked=int(len(L)), lobe_side_agreement=float(((L.x < L.series.map(cx)) == L.right.astype(bool)).mean()),
           size_spearman=float(L[["size_mm"]].assign(a=L.aid.map(auto)).corr("spearman").iloc[0, 1]),
           slice_offset_0_1=float((L.dslice <= 1).mean()))
json.dump(chk, open(f"{H}/brock_checks.json", "w"), indent=1); print(chk)
