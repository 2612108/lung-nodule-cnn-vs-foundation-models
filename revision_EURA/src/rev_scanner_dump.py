"""Item 4 of the reviewer audit (user approved 21/12/2026), step A: per-series scanner metadata from the local IDC index
(Manufacturer, ManufacturerModelName; metadata only, no image download) for the LUNA25 development series and the independent
NLST test series. Run with ~/nlst/venv (idc_index). Writes results/rev_scanner_series.csv."""
import os, numpy as np, pandas as pd
from idc_index import IDCClient
RES = os.path.expanduser("~/paper_fm/revision_EURA/results"); FM = os.path.expanduser("~/paper_fm")
L = pd.read_csv(os.path.expanduser("~/paper_pathology/data/luna25/LUNA25_Public_Training_Development_Data.csv"), dtype={"PatientID": str})
M = pd.read_csv(f"{FM}/feats/nlst_meta.csv", dtype={"PatientID": str}); T = pd.read_csv(f"{FM}/feats/nlst_meta_time.csv")
ind = (~M.in_luna25.astype(bool)) & ~T.prediag.astype(bool) & (M.label >= 0)
S = pd.concat([pd.DataFrame(dict(cohort="LUNA25 development", PatientID=L.PatientID, series=L.SeriesInstanceUID, study_date=L.StudyDate.astype(str))),
               pd.DataFrame(dict(cohort="NLST independent test", PatientID=M.PatientID[ind], series=M.series[ind], study_date=""))]).drop_duplicates(["cohort", "series"])
I = IDCClient().index[["SeriesInstanceUID", "Manufacturer", "ManufacturerModelName", "StudyDate", "instanceCount"]].drop_duplicates("SeriesInstanceUID")
S = S.merge(I, left_on="series", right_on="SeriesInstanceUID", how="left").drop(columns="SeriesInstanceUID")
S.to_csv(f"{RES}/rev_scanner_series.csv", index=False)
print(S.groupby("cohort").size().to_dict(), "unmatched", S.Manufacturer.isna().groupby(S.cohort).sum().to_dict())
