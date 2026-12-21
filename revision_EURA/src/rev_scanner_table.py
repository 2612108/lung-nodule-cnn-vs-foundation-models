"""Item 4 of the reviewer audit (user approved 21/12/2026), step B: acquisition characteristics of the LUNA25 development series
and the independent NLST test series (one row per CT series). Manufacturer/model from the IDC index (rev_scanner_dump.py),
kVp and effective mAs from the NLST screening table (pid x screening year), slice spacing from the crop metadata.
Tests: chi-square (categorical) and Mann-Whitney (continuous); standardized mean difference (SMD) for continuous and
Cramer's V for categorical. Writes results/rev_scanner.json."""
import os, json, numpy as np, pandas as pd
from scipy import stats
RES = os.path.expanduser("~/paper_fm/revision_EURA/results"); FM = os.path.expanduser("~/paper_fm")
S = pd.read_csv(f"{RES}/rev_scanner_series.csv", dtype={"PatientID": str, "study_date": str})
S["study_yr"] = pd.to_datetime(S.StudyDate).dt.year - 1999
C = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_screen.csv"))[["pid", "study_yr", "techpara_kvp", "techpara_effmas"]]
C["PatientID"] = C.pid.astype(str); S = S.merge(C.drop(columns="pid"), on=["PatientID", "study_yr"], how="left")
# slice spacing (z) from the crop metadata: LUNA25 blocks are named <pid>_<n>_<date>; NLST blocks <pid>_<series tail>_<k>
def zsp_luna(r):
    import glob
    f = glob.glob(os.path.expanduser(f"~/paper_pathology/data/luna25/luna25_nodule_blocks/metadata/{r.PatientID}_*_{r.study_date}.npy"))
    return float(np.load(f[0], allow_pickle=True).item()["spacing"][0]) if f else np.nan
M = pd.read_csv(f"{FM}/feats/nlst_meta.csv", dtype={"PatientID": str})
first = M.drop_duplicates("series").set_index("series").aid
def zsp_nlst(r):
    a = first.get(r.series); return float(np.load(os.path.expanduser(f"~/nlst/blocks/metadata/{a}.npy"), allow_pickle=True).item()["spacing"][0]) if a else np.nan
S["slice_mm"] = [zsp_luna(r) if r.cohort.startswith("LUNA") else zsp_nlst(r) for r in S.itertuples()]
S["Manufacturer"] = S.Manufacturer.str.upper().str.replace(" MEDICAL SYSTEMS", "").str.replace(" HEALTHCARE", "").str.strip()
top = S.ManufacturerModelName.value_counts().index[:6]; S["model"] = np.where(S.ManufacturerModelName.isin(top), S.ManufacturerModelName, "Other")
S["kvp"] = np.where(S.techpara_kvp.isna(), "Missing", np.where(S.techpara_kvp == 120, "120", np.where(S.techpara_kvp == 140, "140", "Other")))
A, B = (S[S.cohort == c] for c in ("LUNA25 development", "NLST independent test"))
out = dict(note=__doc__, n_series={"LUNA25 development": len(A), "NLST independent test": len(B)})
for var in ("Manufacturer", "model", "kvp"):
    tab = pd.crosstab(S[var], S.cohort); chi = stats.chi2_contingency(tab)
    out[var] = dict(counts={k: {c: int(v) for c, v in row.items()} for k, row in tab.iterrows()},
                    pct={k: {c: float(v) for c, v in (100 * tab / tab.sum()).loc[k].items()} for k in tab.index},
                    p=float(chi.pvalue), cramers_v=float(np.sqrt(chi.statistic / tab.values.sum() / (min(tab.shape) - 1))))
for var in ("techpara_effmas", "slice_mm"):
    a, b = A[var].dropna(), B[var].dropna()
    out[var] = dict(median_iqr={c: [float(x.median()), float(x.quantile(.25)), float(x.quantile(.75))] for c, x in (("LUNA25 development", a), ("NLST independent test", b))},
                    n={"LUNA25 development": len(a), "NLST independent test": len(b)}, p=float(stats.mannwhitneyu(a, b).pvalue),
                    smd=float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)))
json.dump(out, open(f"{RES}/rev_scanner.json", "w"), indent=1)
for k, v in out.items():
    if k != "note": print(k, json.dumps(v)[:600])
