"""Electronic Supplementary Material (out/ESM.docx): implementation details, per-fold AUC, overlap cohort, size strata,
longitudinal and clinical-variable analyses. All numbers come from the saved result files.
    python build_esm.py"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from docx.shared import Pt
from build_docx import new_doc, para, heading, table, f3, pfmt, R, P, OUT
import sys, os
sys.path.insert(0, P)
from fm_pilot import EXP, folds


def sig(x): return 1 / (1 + np.exp(-x))


def auc_ci(r): return f"{f3(r['auc'])} ({f3(r['ci'][0])}, {f3(r['ci'][1])})"
def dif(r): d = r.get("diff_vs_CNN"); return f"{f3(d['d'])} ({f3(d['ci'][0])}, {f3(d['ci'][1])}); {pfmt(d['p']).replace('*', '')}" if d else "Reference"


d = new_doc()
para(d, "Electronic Supplementary Material", bold=True, size=14)
para(d, "Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT", size=12)

heading(d, "Supplementary Methods", 1)
from omml import eq_paragraph, EQ
METHODS = [
    "**S1. Reference standard and lesion matching.** A lesion was malignant if it was a cancer annotated in NLST-Sybil or NLSTSeg, or an "
    "LIDC-protocol nodule whose centre lay within 10 mm of such a cancer in the same series, and benign if it was an LIDC-protocol nodule in a "
    "participant never diagnosed with lung cancer during the trial. LIDC-protocol nodules in participants with cancer that did not lie within 10 mm "
    "of the annotated cancer, and NLSTSeg lesions not labelled as tumour, had no reliable reference standard and were excluded. When several "
    "collections marked the same cancer in the same series (centres within 10 mm), one annotation was kept. NLST-Sybil boxes on screening "
    "examinations before the year of diagnosis (pre-diagnostic locations) were excluded from the primary analysis and analysed separately (Table S3).",
    "**S2. Preprocessing.** All models received crops resampled to 1-mm isotropic voxels (linear interpolation) from LUNA25-format blocks "
    "(64 × 128 × 128 voxels at native spacing, centred on the annotation, padded with −1024 HU). Intensities *x* (HU) were mapped to [0, 1] by",
    ("window", "S1"),
    "where (*L*, *U*) = (−1000, 400) HU for the CNN, (−1024, 3072) HU for FMCIB and (−1024, 2048) HU for CT-FM, as in the original releases. "
    "The CNN used the central 32-mm cube of a 64-mm crop, with a random shift of up to ±4 voxels during training; FMCIB used a 50-mm cube and CT-FM a 64-mm cube.",
    "**S3. Automatic nodule size.** In the 1-mm crop, *D*(*v*) is the Euclidean distance from voxel *v* to the nearest voxel at or below −400 HU "
    "(distance transform of the mask of voxels above −400 HU), and *c* is the annotation centre. Diameter *d* and equivalent volume *V* were",
    ("diameter", "S2"),
    "so that the largest sphere of solid-appearing tissue near the centre is measured, which is robust to leakage into vessels and the chest wall.",
    "**S4. CNN training.** Batch size 32; AdamW (learning rate 10⁻³, weight decay 10⁻³); 5-epoch linear warm-up followed by cosine decay over 60 "
    "epochs; augmentation by random flips along each axis, in-plane rotation by multiples of 90°, Gaussian noise (σ = 0.02), and brightness and "
    "contrast changes of ±10%. The loss was class-weighted cross-entropy over a mini-batch *B*,",
    ("ce", "S3"),
    "where *N* and *N*_{c} are the numbers of training nodules overall and in class *c*, and *p*_{i,c} is the predicted probability of class *c*. "
    "The epoch with the highest AUC on the inner validation set was kept. Seeds: 0, 100, and 200.",
    "**S5. Frozen foundation models.** Features were extracted once with half-precision inference; agreement with single-precision features was "
    "verified (mean cosine similarity > 0.9999). Logistic regression with standardised features and balanced class weights; the inverse regularisation "
    "strength C was selected per fold on the inner validation set from {10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, 10⁻²} for FMCIB and "
    "{10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻², 10⁻¹} for CT-FM.",
    "**S6. Partial fine-tuning.** The output of all layers before the last residual block was computed once and cached; the last block "
    "(FMCIB: layer4[2]; CT-FM: last block of the deepest stage) and a dropout (0.3) plus linear head were trained for 15 epochs with AdamW "
    "(learning rate 10⁻⁵ for the block and 10⁻³ for the head, weight decay 10⁻²), cosine schedule and mixed precision, with the "
    "positive-class-weighted binary cross-entropy",
    ("bce", "S4"),
    "where *z*_{i} is the output logit, σ the logistic function, and *N*_{0} and *N*_{1} the numbers of benign and malignant training nodules. The epoch "
    "with the highest inner-validation AUC was kept. Training the whole last stage was tested and required 86 (FMCIB) and 189 (CT-FM) minutes per fold "
    "and seed on the available graphics processor and was therefore not pursued.",
    "**S7. Ensembling for external testing.** For each method, the predicted probability for an external nodule *x* was the mean over the five fold "
    "models *k* and the *S* training seeds *s* (*S* = 3 for trained models, *S* = 1 for frozen models with logistic regression),",
    ("ensemble", "S5"),
    "without recalibration. LUNA25 results use the out-of-fold prediction of each fold model averaged over seeds.",
    "**S8. Longitudinal analysis.** For LUNA25 nodules annotated at two or more screening rounds, the first and last examinations were paired. "
    "The volume growth rate per year, with Δ*t* the interval in years and *V* the automatic volume (Eq. S2) in mm³, was",
    ("growth", "S6"),
    "Late fusion was a logistic regression fitted within the same participant folds on the CNN logit ℓ of the last examination, its change since the "
    "first examination, and the growth rate:",
    ("latefusion", "S7"),
    "The Siamese network used the CNN *f* of the same fold to encode both examinations and added a learned correction *h* to the single-scan logit ℓ "
    "of the current examination,",
    ("siamese", "S8"),
    "where *h* is a two-layer perceptron whose last layer was initialised at zero (so training starts from the single-scan model), "
    "and the interval and growth rate were rescaled as min(Δ*t*, 3)/3 and clipped to [−1, 2]. Training used all ordered pairs of rounds of the "
    "training participants (40 epochs, AdamW, three seeds).",
    "**S9. Brock model and linkage to NLST radiologist records.** External nodules were linked to the NLST abnormality table (nlst_ctab; abnormality "
    "code 51, non-calcified nodule or mass ≥ 4 mm) of the same participant and screening round by the slice of greatest diameter recorded by the NLST "
    "radiologist. NLST slice numbers follow the reading order, whereas the block centre index follows ascending patient position; for each series the "
    "numbering direction giving more matches within three slices was used, each record was linked to at most one annotation (closest slice), and records "
    "without a diameter were not scored. The Brock probability was computed with the published coefficients of the full model with spiculation (Table S9).",
    "**S10. Demographic and smoking variables.** Age, sex, race, and smoking status at enrolment were obtained from the public NLST participant "
    "table and joined to LUNA25 by participant identifier; logistic regression with the same folds was fitted on these variables alone and "
    "combined with the CNN logit.",
]
for item in METHODS:
    if isinstance(item, tuple): eq_paragraph(d, EQ[item[0]], item[1])
    else: para(d, item)

# per-fold AUC
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); fo = folds(m["pid"])
S = {"CNN": np.mean([np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")], 0),
     "FMCIB frozen": np.load(f"{P}/feats/fmcib_oof_nested.npy"), "FMCIB fine-tuned": sig(np.load(f"{P}/feats/ft_fmcib_oof.npy")).mean(0),
     "CT-FM frozen": np.load(f"{P}/feats/ctfm_l4_oof_nested.npy"), "CT-FM fine-tuned": sig(np.load(f"{P}/feats/ft_ctfm_oof.npy")).mean(0)}
rows = [[k] + [f3(roc_auc_score(y[fo == f], s[fo == f])) for f in range(5)] for k, s in S.items()]
rows.insert(0, ["Nodules (malignant)"] + [f"{(fo == f).sum()} ({y[fo == f].sum()})" for f in range(5)])
heading(d, "Supplementary Tables", 1)
table(d, ["Model", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"], rows, [4.0, 2.4, 2.4, 2.4, 2.4, 2.4],
      "**Table S1** AUC per held-out fold in LUNA25 cross-validation (seed-averaged predictions)", "AUC, area under the receiver operating characteristic curve")

O = R["nlst_overlap"]; no = R["nlst_overlap_n"]
rows = [[k, auc_ci(O[k]), dif(O[k])] for k in O]
table(d, ["Model", "AUC (95% CI)", "Difference from CNN (95% CI); p"], rows, [4.5, 4.5, 6.0],
      f"**Table S2** External testing on NLST participants who were also in LUNA25 ({no['participants']} participants, {no['n']} nodules, {no['malig']} malignant)",
      "These participants contributed CT examinations to model development; their nodules were annotated independently by the NLST-Sybil, NLSTSeg "
      "and LIDC-annot-NLST501 projects. Results are therefore not an independent test and are shown for completeness.")

Q = R["nlst_prediagnostic"]; nq = R["nlst_prediagnostic_n"]
rows = [[k, auc_ci(Q[k]), dif(Q[k])] for k in Q]
table(d, ["Model", "AUC (95% CI)", "Difference from CNN (95% CI); p"], rows, [4.5, 4.5, 6.0],
      f"**Table S3** Pre-diagnostic NLST-Sybil cancer locations versus benign nodules in participants not in LUNA25 ({nq['participants']} participants, "
      f"{nq['n']} nodules, {nq['malig']} pre-diagnostic cancer locations)",
      "Pre-diagnostic locations are NLST-Sybil boxes on screening examinations preceding the year in which the cancer was diagnosed; a visible "
      "nodule is not guaranteed at these locations. Benign nodules as in the primary cohort. Exploratory analysis.")
rows = []
for s, v in R["nlst_size_strata"].items():
    for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned"):
        rows.append([f"{s} ({v['n']}; {v['malig']})" if k == "CNN" else "", k, auc_ci(v[k]), dif(v[k])])
table(d, ["Automatic diameter (nodules; malignant)", "Model", "AUC (95% CI)", "Difference from CNN (95% CI); p"], rows, [4.2, 3.4, 3.6, 4.8],
      "**Table S4** AUC by automatic nodule diameter in the independent NLST cohort (data of Fig. 3)", "Participant-level bootstrap, 2000 resamples.")

L = json.load(open(f"{P}/longi_eval.json")); SG = json.load(open(f"{P}/subgroup_eval.json"))
nm = {"Growth only (auto volume)": "Volume growth rate only", "CNN, last scan": "CNN, last examination", "CNN, first scan": "CNN, first examination",
      "Late fusion: CNN + change + growth": "Late fusion (CNN last, CNN change, growth)", "Learned longitudinal model (ours)": "Siamese network"}
rows = []
for k, lab in nm.items():
    c = L["ci"][k]; dd = L["ours_minus"].get(k)
    rows.append([lab, f"{f3(L['auc'][k])} ({f3(c[0])}, {f3(c[1])})",
                 f"{f3(dd['d'])} ({f3(dd['ci'][0])}, {f3(dd['ci'][1])}); {pfmt(dd['p']).replace('*', '')}" if dd else "–"])
table(d, ["Model", "AUC (95% CI)", "Siamese network minus model (95% CI); p"], rows, [6.0, 4.0, 5.5],
      f"**Table S5** Exploratory longitudinal analysis: LUNA25 nodules annotated at two or more screening rounds ({L['n']} nodules, {L['n_malig']} malignant)",
      "Out-of-fold predictions of the same five participant folds; CNN scores from the first training seed. Siamese network per seed: " + ", ".join(f3(x) for x in L["auc"]["ours, per seed"]) + ".")
SGN = {"Diameter 6-8 mm": "Diameter 6–8 mm", "Diameter >= 8 mm": "Diameter ≥ 8 mm", "Interval <= 1.2 y": "Interval ≤ 1.2 years",
       "Interval > 1.2 y": "Interval > 1.2 years", "No growth (VDT > 600 d or shrinking)": "No growth (VDT > 600 days or shrinking)",
       "Growing (VDT <= 600 d)": "Growing (VDT ≤ 600 days)"}
rows = [[SGN.get(k, k), str(v["n"]), str(v["n_malig"]), f3(v["CNN last"]), f3(v["Late fusion"]), f3(v["Ours"]),
         f"{f3(v['ours-lf'][0])} ({f3(v['ours-lf'][1])}, {f3(v['ours-lf'][2])}); p = {v['ours-lf'][3]:.2f}"] for k, v in SG.items()]
table(d, ["Subgroup", "Nodules", "Malignant", "CNN last", "Late fusion", "Siamese", "Siamese minus late fusion (95% CI); p"], rows,
      [4.4, 1.6, 1.7, 1.6, 1.8, 1.6, 4.2], "**Table S6** Longitudinal analysis by subgroup (AUC)",
      "VDT, volume doubling time computed from the automatic volumes.", size=8)
C = json.load(open(f"{P}/clin_luna25.json"))
rows = [["CNN (first seed)", f3(C["CNN"])], ["Age, sex, race, smoking status", f3(C["Clinical (age, sex, smoking, race)"])],
        ["Smoking status only", f3(C["Smoking only"])], ["CNN + age, sex, race, smoking status", f3(C["CNN + clinical"])],
        ["Difference (95% CI)", "{:.4f} ({:.4f}, {:.4f})".format(*C["gain_ci"]).replace("-", "−")]]
table(d, ["Model", "AUC"], rows, [9.0, 4.0], "**Table S7** Demographic and smoking variables in LUNA25 cross-validation",
      f"Current smokers at enrolment: {100 * C['smoking_rate_malig_vs_benign'][0]:.1f}% of participants with malignant and "
      f"{100 * C['smoking_rate_malig_vs_benign'][1]:.1f}% with benign nodules.")
F = json.load(open(f"{P}/failures.json"))
rows = [[k, f"{F[k]['TP']}", f"{F[k]['FN']}", f"{F[k]['FP']}", f"{F[k]['TN']}"] for k in ("CNN", "FMCIB frozen")]
table(d, ["Model", "True positive", "False negative", "False positive", "True negative"], rows, [4.0, 2.6, 2.6, 2.6, 2.6],
      "**Table S8** Cross-tabulation of model results and reference standard in the independent NLST cohort at the threshold transferred from LUNA25",
      f"Threshold giving 90% sensitivity in LUNA25 cross-validation. Median automatic diameter of CNN false negatives {F['FN_size_median_mm']:.1f} mm "
      f"versus {F['TP_size_median_mm']:.1f} mm for true positives; false negatives by source: "
      + ", ".join(f"{ {'nlst_sybil': 'NLST-Sybil', 'nlstseg': 'NLSTSeg', 'lidc_annot_nlst501': 'LIDC-protocol'}[s]} {n}" for s, n in F["FN_by_source"].items())
      + ". Examples in Fig. S1.")
BF = R["nlst_brock_features"]
rows = [["Intercept", "−6.7892", "–"], ["Age (years − 62)", "0.0287", "Participant table (age at randomisation)"],
        ["Female sex", "0.6011", "Participant table"], ["Family history of lung cancer", "0.2961", "Not publicly available; set to 0"],
        ["Emphysema", "0.2953", "Abnormality code 59 at the same screening round"],
        ["Nodule size: (d/10)^−0.5 − 1.58113883, d in mm", "−5.3854", "Longest diameter recorded by the NLST radiologist"],
        ["Part-solid", "0.3770", "Predominant attenuation: mixed"], ["Nonsolid (ground glass)", "−0.1276", "Predominant attenuation: ground glass"],
        ["Upper lobe", "0.6581", "Epicentre in right or left upper lobe (including lingula)"],
        ["Nodule count − 4", "−0.0824", "Number of nodules ≥ 4 mm recorded at that screening round"],
        ["Spiculation", "0.7729", "Margins: spiculated"]]
table(d, ["Variable", "Coefficient", "Source in public NLST data"], rows, [6.0, 2.4, 7.6],
      "**Table S9** Brock model (full model with spiculation; McWilliams et al, N Engl J Med 2013) and the NLST variables used",
      f"Probability = 1/(1 + exp(−linear predictor)). Linkage checks: {BF['linked']} external nodules linked; lung side agreed with the annotation position "
      f"in {100 * BF['lobe_side_agreement']:.1f}%; {100 * BF['slice_offset_0_1']:.1f}% within one slice; Spearman correlation of recorded and automatic "
      f"diameters {BF['size_spearman']:.2f}.")
from docx.shared import Cm
heading(d, "Supplementary Figure", 1)
d.add_picture(f"{P}/manuscript/figures/Figure_S1.png", width=Cm(16))
para(d, "**Fig. S1** Most confident errors of the CNN in the independent NLST cohort at the threshold transferred from LUNA25: axial 1-mm sections "
        "(40 × 40 mm, window −1000 to 400 HU) through the annotation centre. Top row, malignant nodules with the lowest CNN scores (false negatives); "
        "bottom row, benign nodules with the highest scores (false positives). Titles give the CNN score, the automatic diameter, and the annotation "
        "source. The white bar measures 10 mm. Images are unmodified apart from resampling and windowing.")
d.save(f"{OUT}/ESM.docx"); print("ESM written")
