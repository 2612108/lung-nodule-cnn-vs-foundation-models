"""Electronic Supplementary Material for the resubmission (out/ESM_1.docx). All numbers come from the saved result files
(paper_stats.json, revision_EURA/results/rev_cpu.json, rev_gpu_G1G2G7.json, rev_gpu_G3G8.json, rev_primary.json, and the exploratory JSONs).
Numbering follows the first citation in manuscript_src.md.
    ~/paper_fm/venv/bin/python build_esm.py"""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from docx.shared import Cm
from build_docx import new_doc, para, heading, table, f3, fx, pfmt, R, C, G, P, H, OUT, ref_no, pct, RES
from omml import eq_paragraph, EQ
sys.path.insert(0, P)
from fm_pilot import EXP, folds


def sig(x): return 1 / (1 + np.exp(-x))
def auc_of(r): return r["auc"] if "auc" in r else r["auc_mean_over_reps"]
def ac(r): return f"{f3(auc_of(r))} ({f3(r['ci'][0])}, {f3(r['ci'][1])})"
def dif(r, key="diff_vs_CNN"):
    d = r.get(key); return f"{f3(d['d'])} ({f3(d['ci'][0])}, {f3(d['ci'][1])}); {pfmt(d['p']).replace('*', '')}" if d else "Reference"
Q = json.load(open(f"{P}/revision_EURA/results/rev_primary.json")); SEL = Q["selection_frozen_best"]
X = json.load(open(f"{P}/revision_EURA/results/rev_primary_extra.json"))
NAME = {"CNN": "Compact CNN", "FMCIB frozen": "FMCIB frozen, original configuration", "FMCIB fine-tuned": "FMCIB last block, original configuration",
        "CT-FM frozen": "CT-FM frozen, original configuration", "CT-FM fine-tuned": "CT-FM last block, original configuration",
        "FMCIB frozen, best": SEL["FMCIB"]["chosen"] + " (best frozen)", "CT-FM frozen, best": SEL["CT-FM"]["chosen"] + " (best frozen)"}
PRIM = ["CNN", "FMCIB fully fine-tuned", "CT-FM fully fine-tuned"]; BEST = ["FMCIB frozen, best", "CT-FM frozen, best"]
MODELS = ["CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Size (automatic)"]
AB = ("AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, convolutional neural network; "
      "CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial")

d = new_doc()
para(d, "Electronic Supplementary Material 1", bold=True, size=14)
para(d, "Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT", size=12)
para(d, "Primary comparators are FMCIB and CT-FM fully fine-tuned with the CNN augmentation. The best frozen configuration of each foundation "
        "model was chosen by LUNA25 out-of-fold AUROC. The original configuration is FMCIB with clip((HU + 1024)/4096, 0, 1) at 50 mm and CT-FM at 64 mm, "
        "used frozen or with the last block fine-tuned. Equations are numbered S1–S8; Eqs. 1–4 are in the main text.")

heading(d, "Supplementary Methods", 1)
c8 = C["C8"]
METHODS = [
    "**S1. Reference standard and lesion matching.** A lesion was malignant if it was a cancer annotated in NLST-Sybil or NLSTSeg, or an "
    "LIDC-protocol nodule whose center lay within 10 mm of such a cancer in the same series. A lesion was benign if it was an LIDC-protocol nodule "
    "in a participant never diagnosed with lung cancer during the trial. LIDC-protocol nodules in participants with cancer that were not within "
    "10 mm of the annotated cancer, and NLSTSeg lesions not labeled as tumor, had no reliable reference standard and were excluded. When several "
    "collections marked the same cancer in the same series (centers within 10 mm), one annotation was kept. NLST-Sybil boxes on screens before "
    "the year of diagnosis (pre-diagnostic locations) were set aside from the primary analysis and analyzed separately (Table S2). LUNA25 "
    "participants and NLST participants were matched by the participant identifier, which is the same in both datasets; whole participants were "
    "excluded from the independent cohort when they appeared in LUNA25 (Table S1).",
    "**S2. Preprocessing.** All models received cubes resampled to 1-mm voxels (linear interpolation) from blocks of 64 × 128 × 128 voxels at "
    "native spacing, centered on the annotation. Voxels outside the scan were set to −1024 HU. For the CNN this value lies below the lower window "
    "limit of −1000 HU and maps to 0, as air does; for both foundation models it maps to 0 as well. Intensities *x* (HU) were mapped to [0, 1] by",
    ("window", "S1"),
    "where (*L*, *U*) = (−1000, 400) HU for the CNN, (−1024, 3072) HU for FMCIB in the original configuration, and (−1024, 2048) HU for CT-FM. "
    "The FMCIB setting followed an earlier release of its software package. The official FMCIB scaling, (max(*x*, −1024) + 1024)/3072 without an "
    "upper clip, was used for ablation G3 and for full fine-tuning (G5, G9). The CNN used the central 32-mm cube of a 64-mm crop; FMCIB used a 50-mm "
    "cube and CT-FM a 64-mm cube.",
    "**S3. CompactRes3D and its training.** CompactRes3D is a generic small residual 3D network written in PyTorch for this project, not a new architecture; its code is in the GitHub repository. Table S3 lists the layers. The network has 213,345 parameters; 213,147 are on the inference path "
    "(Table S3). The other 198 belong to six single-output heads of the original multi-task network (a malignancy score and five morphology "
    "attributes); they are not connected to the binary output, receive no gradient, and are not used. Training used batch size 32 (the last incomplete batch was "
    "dropped), AdamW (learning rate 10⁻³, weight decay 10⁻³), a 5-epoch linear warm-up followed by cosine decay over 60 epochs, and seeds 0, 100, "
    "and 200. Augmentation: a random shift of up to ±4 voxels, flips along each axis (probability 0.5), and in-plane rotation by multiples of 90°, "
    "each drawn once per mini-batch and applied to all its samples; and, per sample with probability 0.5 each, Gaussian noise (σ = 0.02), "
    "brightness shift U(−0.1, 0.1), and contrast scaling by 1 + U(−0.1, 0.1). The loss was class-weighted cross-entropy over a mini-batch *B*,",
    ("ce", "S2"),
    "where *N* and *N*_{c} are the numbers of training nodules overall and in class *c*, and *p*_{i,c} is the predicted probability of class *c*. "
    "All 60 epochs were run and the checkpoint with the highest inner-validation AUROC was kept. These settings were fixed before this study "
    "and were not tuned on LUNA25.",
    "**S4. Foundation models.** *Frozen.* Features were extracted once with half-precision inference (mean cosine similarity with single-precision "
    "features > 0.9999). Logistic regression used standardized features and balanced class weights. The inverse regularization strength C was "
    "chosen within each training partition by inner four-fold participant-level cross-validation from {10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, 10⁻²} "
    "(FMCIB) or {10⁻⁴, …, 10⁻¹} (CT-FM). *Last block fine-tuned.* The output of all layers before the last residual block was cached; the last "
    "block (FMCIB: layer4[2], 36.7 million parameters; CT-FM: last block of the deepest stage, 14.2 million) plus dropout (0.3) and a linear head "
    "were trained for 15 epochs with AdamW (learning rate 10⁻⁵ for the block and 10⁻³ for the head, weight decay 10⁻²), cosine schedule, and mixed "
    "precision, with the positive-class-weighted binary cross-entropy",
    ("bce", "S3"),
    "where *z*_{i} is the output logit, σ the logistic function, and *N*_{0} and *N*_{1} the numbers of benign and malignant training nodules. "
    "Because features were cached, no augmentation was possible in this arm. *Full fine-tuning at 32 mm (G9; primary).* With a 12-GB graphics processor, FMCIB and CT-FM were each fine-tuned end to end on the CNN input (32-mm cube at 1 mm, scaled as in G3) with the CNN augmentation, for 60 epochs with cosine decay, AdamW, mixed precision, and batch size 16, with three seeds (0, 100, 200; fold seed = seed + fold index, as for the CNN). The learning rate was chosen with seed 0 on the inner validation set of fold 1 from {10⁻⁶, 3·10⁻⁶, 10⁻⁵, 3·10⁻⁵, 10⁻⁴} (FMCIB) and {10⁻⁵, 3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 10⁻³} (CT-FM), and reused for the other seeds. Inner-validation AUROCs were 0.850, 0.865, 0.871, 0.899, 0.811 (FMCIB) and 0.887, 0.907, 0.899, 0.900, 0.887 (CT-FM); 3·10⁻⁵ was chosen for both, inside each grid. Pooled out-of-fold AUROCs per seed were 0.867, 0.858, 0.858 (FMCIB) and 0.876, 0.869, 0.858 (CT-FM). G9 was fixed as the primary arm before any G9 run was scored on the test cohort. Run time on one RTX 3060 was 9.3 h (FMCIB) and 6.7 h (CT-FM) for the grid and three seeds. *Full fine-tuning at native size (G5; secondary) and LoRA (G6).* Before G9, FMCIB (50 mm) and CT-FM (64 mm) were fine-tuned end to end with the CNN augmentation and a learning rate chosen from {10⁻⁵, 3·10⁻⁵, 10⁻⁴} on the inner validation set of fold 1, for 15 epochs and one seed, otherwise as G9. For CT-FM LoRA, low-rank adapters (rank 8, scale 1) were added to the 17 convolutions of the last two stages and trained with the head (1.4 of 79.2 million parameters); the learning rate was chosen from {10⁻⁴, 3·10⁻⁴, 10⁻³}. The chosen rates were 10⁻⁵ (FMCIB G5), 10⁻⁴ (CT-FM G5), and 10⁻³ (CT-FM LoRA); for both CT-FM arms this was the largest rate in the grid. The checkpoint with the highest inner-validation AUROC was kept in every fold.",
    "**S5. Automatic nodule size.** In the 1-mm crop, *D*(*v*) is the Euclidean distance from voxel *v* to the nearest voxel at or below −400 HU, "
    "and *c* is the annotation center. Diameter *d* and equivalent volume *V* were",
    ("diameter", "S4"),
    "that is, the largest sphere of solid-appearing tissue within 5 mm of the center. Agreement with reference measurements was moderate: "
    f"Spearman {c8['vs_nlst_radiologist_all_linked']['spearman']:.2f} with the NLST radiologist diameter "
    f"({c8['vs_nlst_radiologist_all_linked']['n']} linked nodules with a recorded diameter), {c8['vs_nlstseg_mask_equiv_diam']['spearman']:.2f} with the equivalent diameter "
    f"of NLSTSeg masks, and {c8['vs_lidc_reader_median_volume_diam']['spearman']:.2f} with the LIDC reader volumes. The measure was smaller than "
    f"the radiologist diameter (median difference {fx(c8['vs_nlst_radiologist_all_linked']['median_diff_auto_minus_ref'], 1)} mm) and "
    "underestimated nonsolid nodules most, because ground-glass voxels lie below −400 HU.",
    "**S6. Brock model and linkage to NLST radiologist records.** Independent-cohort nodules were linked to the NLST abnormality table (non-calcified "
    "nodule or mass ≥ 4 mm) of the same participant and screen by the slice of greatest diameter recorded by the NLST radiologist. NLST slice "
    "numbers follow the reading order, whereas the block center index follows ascending patient position. For each series, the numbering "
    "direction giving more matches within three slices was used; this choice did not use labels or model scores. Each record was linked to at "
    "most one annotation (closest slice), and records without a diameter were not scored. The Brock probability used the published coefficients "
    f"of the full model with spiculation [{ref_no('brock')}] (Table S4). Family history is not in the public NLST data and was set to absent; "
    "this lowers the predicted risk of participants with a family history by a factor of exp(0.2961) ≈ 1.34 in odds.",
    "**S7. Ablation protocol.** The ablation endpoints and comparisons were written down before the runs: pooled "
    "out-of-fold AUROC in LUNA25, AUROC in the independent cohort, and the paired difference from the reference CNN. G1 removed all "
    "augmentation (G1b) or kept only the shift (G1a). G2 trained the CNN on 50-mm and 64-mm cubes; at 64 mm no shift was possible within the "
    "64-mm crop. G7 kept 10%, 25%, or 50% of the training participants of each fold (three seeds); the frozen foundation models used the same "
    "fractions with three random draws. G10 fully fine-tuned FMCIB and CT-FM under the primary protocol (32 mm, 60 epochs, "
    "learning rate of the primary runs, no new search) on the same participant subsamples as G7, with three seeds; each seed drew its own subsample (three draws per fraction), and the reference CNN used the same three draws; the "
    "inner validation set was unchanged, and its reference is the CNN of G7 at the same fraction (Table 4). G3a re-extracted foundation model features at 32 and 64 mm (FMCIB) and 32 and 48 mm (CT-FM) with "
    "the official scaling; G3b fitted the logistic regression on eight augmented views of each training annotation, using the CNN augmentation "
    "applied in HU before scaling. G4, last-block fine-tuning with augmentation, was planned but not run because full fine-tuning (G5) superseded it. G8 used the public LUNA25 baseline (inflated three-dimensional network; 50-mm cube resampled to 64³ voxels; "
    "10 epochs; batch 32; learning rate 10⁻⁴; weight decay 5 × 10⁻⁴; rotation ±20° and translation), either with its released weights applied to "
    "the independent cohort (G8a) or retrained in our folds (G8b).",
    "**S8. Secondary analyses, calibration, and decision curves.** Size-matched pairs: each malignant nodule was matched 1:1 without replacement "
    "to the benign nodule with the closest automatic diameter,",
    ("nearest", "S5"),
    "where 𝒩_{0} is the set of unmatched benign nodules and *d* the diameter; the primary match used seed 0, and the AUROC range over 10 random "
    "matching orders is reported. The match was repeated within LIDC-protocol nodules only and, for linked nodules, on the radiologist diameter. "
    "Source analyses compared the malignant nodules of one collection with all benign nodules. In LUNA25, a malignant annotation was "
    "pre-diagnostic when its screening year was earlier than the year of lung cancer diagnosis in the NLST participant table (screen year = "
    "study year + 1999, verified for all participants). Calibration (Eq. 3) used the raw ensemble probabilities, and also probabilities "
    "recalibrated by logistic regression of the outcome on the logit of the LUNA25 out-of-fold probability (Platt scaling). Calibration-in-the-large "
    "was the intercept with the slope fixed at 1; the observed-to-expected ratio was the number of malignant nodules divided by the sum of "
    "predicted probabilities. CIs came from 2000 participant-level bootstrap samples. Decision curves (Eq. 4) were computed at threshold "
    "probabilities from 1% to 30%. To show how the curves change at screening prevalence, the independent cohort was also reweighted to 1% and 2% "
    "malignancy, with recalibrated probabilities (Table S9, settings d and e); these values are illustrative only.",
    "**S9. Longitudinal analysis (exploratory).** For LUNA25 nodules annotated at two or more screens, the first and last examinations were paired. "
    "The volume growth rate per year, with Δ*t* the interval in years and *V* the automatic volume (Eq. S4) in mm³, was",
    ("growth", "S6"),
    "Late fusion was a logistic regression, fitted within the same participant folds, on the CNN logit ℓ of the last examination, its change "
    "since the first examination, and the growth rate:",
    ("latefusion", "S7"),
    "The Siamese network used the CNN *f* of the same fold to encode both examinations and added a learned correction *h* to the single-scan "
    "logit ℓ of the current examination,",
    ("siamese", "S8"),
    "where *h* is a two-layer perceptron whose last layer was initialized at zero, so training starts from the single-scan model. The interval "
    "and growth rate were rescaled as min(Δ*t*, 3)/3 and clipped to [−1, 2]. Training used all ordered pairs of screens of the training "
    "participants (40 epochs, AdamW, three seeds).",
    "**S10. Demographic and smoking variables (exploratory).** Age, sex, race, and smoking status at enrollment were taken from the public NLST "
    "participant table and joined to LUNA25 by participant identifier. Logistic regression with the same folds was fitted on these variables "
    "alone and combined with the CNN logit.",
    "**S11. Reporting details (STARD 2015, CLAIM 2024).** This is a retrospective secondary analysis of public data. No sample size was "
    "calculated in advance: all eligible annotations in the public collections were used, so the cohorts are convenience series defined by "
    "annotation availability, and precision is given by the 95% CIs. The NLST is registered at ClinicalTrials.gov (NCT00047385); this "
    "analysis was not registered separately. Images followed the NLST low-dose protocol (multidetector CT, 120–140 kVp, 40–80 mAs) described "
    "in the NLST report cited in the main text. We used the native series and did not select by scanner, kernel, or slice thickness (Table S16). The index "
    "tests received only the image cube and no clinical data. The reference standard came from trial records and from annotations made before "
    "and independently of this study. Thresholds were fixed in LUNA25 before the independent cohort was scored. Every eligible nodule received "
    "a score from every model, so no index-test result was missing. Annotator numbers and qualifications are those of the public annotation "
    "projects (described in their dataset publications); we did not measure inter-reader agreement. Trained model weights are available from "
    "the corresponding author on request; the code is public.",
    "**S12. Centering check and acquisition characteristics.** *Centering.* The NLSTSeg masks were not kept after the lesion centers and "
    "volumes were extracted, so centering was checked from the annotation geometry and the 1-mm test crop. For each nodule we used the "
    "annotation diameter (sphere-equivalent mask diameter, box size, or reader volumes), the mean HU of the central 3 × 3 × 3 voxels, and the "
    "distance from the center to the nearest voxel above −500 HU. The categories were fixed before the results were seen: solid at the "
    "center (mean > −300 HU), ground glass at the center (−750 to −300 HU), near tissue (lower, but tissue within the annotation radius), and "
    "off lesion (no tissue within the annotation radius). The same rule was then applied to every test nodule of both "
    "classes (Table S12), and the primary comparison was repeated without all off-lesion crops (Table S11). *Acquisition.* Manufacturer and scanner model were read "
    "from the Imaging Data Commons index for every CT series, peak kilovoltage and effective tube current–time product from the NLST "
    "screening table, and the slice spacing from the crop metadata (Table S16).",
]
for item in METHODS:
    if isinstance(item, tuple): eq_paragraph(d, EQ[item[0]], item[1])
    else: para(d, item)

heading(d, "Supplementary Tables", 1)
# S1 overlap
O = {k: v for k, v in X["nlst_overlap"].items() if isinstance(v, dict) and "auc" in v}; no = R["nlst_overlap_n"]
table(d, ["Model", "AUROC (95% CI)", "Difference from CNN (95% CI); p"], [[NAME.get(k, k), ac(O[k]), dif(O[k])] for k in O], [4.5, 4.5, 6.0],
      f"**Table S1** NLST participants who were also in LUNA25 ({no['participants']} participants, {no['n']} nodules, {no['malig']} malignant)",
      "These participants contributed CT examinations to model development; their nodules were annotated separately by the NLST-Sybil, NLSTSeg, "
      "and LIDC-annot-NLST501 projects. The results are not an independent test and are shown for completeness. " + AB)
# S2 prediagnostic
QP = {k: v for k, v in X["nlst_prediagnostic"].items() if isinstance(v, dict) and "auc" in v}; nq = R["nlst_prediagnostic_n"]
table(d, ["Model", "AUROC (95% CI)", "Difference from CNN (95% CI); p"], [[NAME.get(k, k), ac(QP[k]), dif(QP[k])] for k in QP], [4.5, 4.5, 6.0],
      f"**Table S2** Pre-diagnostic NLST-Sybil cancer locations versus benign nodules in independent participants ({nq['participants']} participants, "
      f"{nq['n']} nodules, {nq['malig']} pre-diagnostic locations)",
      "Pre-diagnostic locations are NLST-Sybil boxes on screens before the year of diagnosis; a visible nodule is not guaranteed there. Benign "
      "nodules as in the primary cohort. Exploratory analysis. " + AB)
# S3 layer table
rows = [["conv1", "Conv3d 1→16, kernel 3, stride 1, padding 1, no bias; batch normalization; ReLU", "16 × 32³"],
        ["pool1", "MaxPool3d, kernel 2", "16 × 16³"],
        ["res1", "Residual block 16→32: two Conv3d (kernel 3) with batch normalization and ReLU; shortcut Conv3d 1 × 1 × 1 with batch normalization", "32 × 16³"],
        ["pool2", "MaxPool3d, kernel 2", "32 × 8³"],
        ["res2", "Residual block 32→64 (as res1)", "64 × 8³"],
        ["pool3", "MaxPool3d, kernel 2", "64 × 4³"],
        ["gap", "AdaptiveAvgPool3d to 1", "64"],
        ["fc", "Linear 64→32; ReLU; dropout 0.4", "32"],
        ["head", "Linear 32→3, then Linear 3→2 (binary head); softmax", "2"]]
table(d, ["Layer", "Operation", "Output (channels × voxels)"], rows, [2.0, 10.5, 3.5],
      "**Table S3** CompactRes3D layers (input 1 × 32³ voxels, 1-mm spacing)",
      "Total 213,345 parameters: 213,147 on the inference path listed here (conv1 with normalization 464, res1 42,176, res2 168,320, fc 2,080, Linear 32→3 99, Linear 3→2 8) and 198 in six unused single-output heads (ESM Methods S3). The three-class layer reflects the earlier three-level malignancy task from which "
      "the architecture was taken; only the binary output was trained and used. ReLU, rectified linear unit.")
# S4 Brock
BF = R["nlst_brock_features"]
rows = [["Intercept", "−6.7892", "–"], ["Age (years − 62)", "0.0287", "Participant table (age at randomization)"],
        ["Female sex", "0.6011", "Participant table"], ["Family history of lung cancer", "0.2961", "Not publicly available; set to 0"],
        ["Emphysema", "0.2953", "Abnormality code 59 at the same screen"],
        ["Nodule size: (d/10)^−0.5 − 1.58113883, d in mm", "−5.3854", "Longest diameter recorded by the NLST radiologist"],
        ["Part-solid", "0.3770", "Predominant attenuation: mixed"], ["Nonsolid (ground glass)", "−0.1276", "Predominant attenuation: ground glass"],
        ["Upper lobe", "0.6581", "Epicenter in right or left upper lobe (including lingula)"],
        ["Nodule count − 4", "−0.0824", "Number of nodules ≥ 4 mm recorded at that screen"],
        ["Spiculation", "0.7729", "Margins: spiculated"]]
table(d, ["Variable", "Coefficient", "Source in public NLST data"], rows, [6.0, 2.4, 7.6],
      f"**Table S4** Brock model (full model with spiculation [{ref_no('brock')}]) and the NLST variables used",
      f"Probability = 1/(1 + exp(−linear predictor)). Linkage checks: {BF['linked']} nodules linked (independent and overlap cohorts), "
      f"{BF['linked_all']} of them with a recorded diameter so that the Brock model could be computed; lung side agreed "
      f"with the annotation position in {100 * BF['lobe_side_agreement']:.1f}%; {100 * BF['slice_offset_0_1']:.1f}% were within one slice; Spearman "
      f"correlation of recorded and automatic diameters {BF['size_spearman']:.2f}.")
# S5 per fold
m = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = m["label"].astype(int); fo = folds(m["pid"])
S = {"CNN": np.mean([np.load(f"{EXP}/preds/luna25_{t}_oof.npy") for t in ("cvck", "cv_s1", "cv_s2")], 0),
     "FMCIB frozen": np.load(f"{P}/feats/fmcib_oof_nested.npy"), "FMCIB fine-tuned": sig(np.load(f"{P}/feats/ft_fmcib_oof.npy")).mean(0),
     "CT-FM frozen": np.load(f"{P}/feats/ctfm_l4_oof_nested.npy"), "CT-FM fine-tuned": sig(np.load(f"{P}/feats/ft_ctfm_oof.npy")).mean(0)}
for k, t in (("FMCIB fully fine-tuned", "G9_fmcib_full32_ens"), ("CT-FM fully fine-tuned", "G9_ctfm_full32_ens")):
    S[k] = np.load(f"{P}/revision_EURA/preds/{t}_oof.npy"); assert abs(roc_auc_score(y, S[k]) - Q["luna25"][k]["auc"]) < 1e-9
S = {k: S[k] for k in ("CNN", "FMCIB fully fine-tuned", "CT-FM fully fine-tuned", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned")}
assert abs(roc_auc_score(y, S["CNN"]) - R["luna25"]["CNN"]["auc"]) < 1e-3
rows = [[NAME.get(k, k)] + [f3(roc_auc_score(y[fo == f], s[fo == f])) for f in range(5)] for k, s in S.items()]
rows.insert(0, ["Annotations (malignant)"] + [f"{(fo == f).sum()} ({y[fo == f].sum()})" for f in range(5)])
sd = R["luna25"]["CNN"]
table(d, ["Model", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"], rows, [4.0, 2.4, 2.4, 2.4, 2.4, 2.4],
      "**Table S5** AUROC per held-out fold in LUNA25 cross-validation",
      "CNN: mean of three seeds; pooled out-of-fold AUROC per seed " + ", ".join(f3(x) for x in Q["cnn_per_seed"]["luna25"]) + ", and in independent "
      "testing " + ", ".join(f3(x) for x in Q["cnn_per_seed"]["nlst_independent"]) + ". Fully fine-tuned models: mean of three seeds (G9); native-size fine-tuning (G5): one seed. " + AB)
# S6 single seeds
SS = X["single_seed_vs_ft"]; rows = []
for c, lab in (("luna25", "LUNA25 cross-validation"), ("nlst_independent", "NLST independent cohort")):
    rows.append([lab, "", "", ""])
    for sn, v in SS.items():
        ref = f"CNN {sn}"
        rows.append([f"CNN {sn}", ac(v[c][ref]), dif(v[c]["FMCIB fully fine-tuned"], "diff_vs_" + ref), dif(v[c]["CT-FM fully fine-tuned"], "diff_vs_" + ref)])
bold = tuple(i for i, r in enumerate(rows) if r[1] == "")
table(d, ["Cohort / CNN seed", "AUROC (95% CI)", "Minus FMCIB fully fine-tuned (95% CI); p", "Minus CT-FM fully fine-tuned (95% CI); p"], rows,
      [3.6, 3.4, 4.6, 4.6], "**Table S6** Single CNN seeds versus fully fine-tuned foundation models of the same seed",
      "Each row pairs one CNN seed with the fully fine-tuned foundation models of the same seed; each is five fold models. The primary analysis "
      "averaged three seeds for every model. Foundation model AUROCs by seed (FMCIB; CT-FM): " + "; ".join(
          f"{sn}, {f3(v['luna25']['FMCIB fully fine-tuned']['auc'])} and {f3(v['luna25']['CT-FM fully fine-tuned']['auc'])} in cross-validation, "
          f"{f3(v['nlst_independent']['FMCIB fully fine-tuned']['auc'])} and {f3(v['nlst_independent']['CT-FM fully fine-tuned']['auc'])} in testing"
          for sn, v in SS.items()) + ". Paired participant-level bootstrap. " + AB, size=8, bold_rows=bold)

# S6 operating point
F = json.load(open(f"{P}/failures.json"))
OPM = PRIM + BEST + ["FMCIB frozen, original configuration", "FMCIB last block, original configuration", "CT-FM frozen, original configuration", "CT-FM last block, original configuration"]
def ss(r, k): c = r[k + "_ci"]; return f"{100 * r[k]:.1f} ({100 * c[0]:.1f}, {100 * c[1]:.1f})"
rows = [[NAME.get(k, k), ss(Q["luna25_op90"][k], "spec"), ss(Q["nlst_independent_op90"][k], "sens"), ss(Q["nlst_independent_op90"][k], "spec")] for k in OPM]
table(d, ["Model", "LUNA25 specificity, % (95% CI)", "NLST sensitivity, % (95% CI)", "NLST specificity, % (95% CI)"], rows, [6.2, 3.3, 3.3, 3.3],
      "**Table S7** Results at the LUNA25 threshold (90% sensitivity in cross-validation), applied unchanged to the independent NLST cohort",
      f"CNN at this threshold: {F['CNN']['TP']} true positives, {F['CNN']['FN']} false negatives, {F['CNN']['FP']} false positives, {F['CNN']['TN']} true negatives. "
      f"Median automatic diameter of CNN false negatives {F['FN_size_median_mm']:.1f} mm versus {F['TP_size_median_mm']:.1f} mm for true positives; "
      "false negatives by source: " + ", ".join(f"{ {'nlst_sybil': 'NLST-Sybil', 'nlstseg': 'NLSTSeg', 'lidc_annot_nlst501': 'LIDC-protocol'}[s]} {n}"
                                               for s, n in F["FN_by_source"].items()) + ". Examples in Fig. S1. " + AB, size=8)
# S9 calibration (primary comparison)
c4 = Q["calibration"]; pv = c4["prevalence"]
rows = []
for sn, lab, pr in (("luna25_raw", "LUNA25 out-of-fold, raw", pv["luna25"]), ("nlst_independent_raw", "NLST independent, raw", pv["nlst_independent"]),
                    ("nlst_independent_platt", "NLST independent, recalibrated on LUNA25", pv["nlst_independent"]),
                    ("nlst_linked_raw", "Linked nodules, raw", pv["nlst_linked"])):
    rows.append([f"{lab} (prevalence {100 * pr:.1f}%)", "", "", "", "", ""])
    for k, v in c4[sn].items():
        rows.append([NAME.get(k, k), f"{v['slope']:.2f} ({v['slope_ci'][0]:.2f}, {v['slope_ci'][1]:.2f})",
                     f"{fx(v['citl'], 2)} ({fx(v['citl_ci'][0], 2)}, {fx(v['citl_ci'][1], 2)})",
                     f"{v['brier']:.3f} ({v['brier_ci'][0]:.3f}, {v['brier_ci'][1]:.3f})",
                     f"{v['oe_ratio']:.2f} ({v['oe_ratio_ci'][0]:.2f}, {v['oe_ratio_ci'][1]:.2f})", f"{v['mean_p']:.3f}"])
bold = tuple(i for i, r in enumerate(rows) if r[1] == "")
table(d, ["Setting / model", "Calibration slope", "Calibration-in-the-large", "Brier score", "Observed/expected", "Mean predicted"], rows,
      [5.2, 2.4, 2.6, 2.4, 2.4, 1.8],
      "**Table S8** Calibration (95% CI) of the predicted probabilities (data of Fig. 5)",
      "Slope < 1 indicates too extreme predictions; positive calibration-in-the-large and observed/expected > 1 indicate underestimated risk. "
      "Recalibration: logistic recalibration fitted on LUNA25 out-of-fold predictions and applied unchanged. Prevalence differs strongly between "
      "settings (LUNA25 counts pre-diagnostic annotations as malignant), so calibration-in-the-large is not transferable to a screening population. " + AB,
      size=7.5, bold_rows=bold)
# S10 DCA (same probabilities as Fig. S2)
dca = Q["dca"]; rows = []
for sn, lab in (("nlst_independent_raw", "a. NLST independent, raw"), ("nlst_independent_platt", "b. NLST independent, recalibrated on LUNA25"),
                ("nlst_linked_raw", "c. Linked nodules, raw")):
    r = dca[sn]; rows.append([f"{lab} (prevalence {100 * r['prevalence_used']:.1f}%)", "", "", "", ""])
    ta = dict(zip([round(t, 2) for t in r["thresholds"]], r["treat_all"]))
    rows.append(["Treat all"] + [f"{ta[float(t)]:.3f}" for t in ("0.02", "0.05", "0.1", "0.2")])
    for k, v in r["models"].items():
        rows.append([NAME.get(k, k)] + [f"{v['at'][t]['nb']:.3f}" for t in ("0.02", "0.05", "0.1", "0.2")])
for pi, lab in (("0.02", "d. NLST independent, recalibrated, reweighted"), ("0.01", "e. NLST independent, recalibrated, reweighted")):
    r = X["dca_reweighted"][f"nlst_independent_platt_prev{pi}"]; rows.append([f"{lab} (prevalence {100 * r['prevalence_used']:.1f}%)", "", "", "", ""])
    ta = dict(zip([round(t, 2) for t in r["thresholds"]], r["treat_all"]))
    rows.append(["Treat all"] + [f"{ta[float(t)]:.4f}" for t in ("0.02", "0.05", "0.1", "0.2")])
    for k, v in r["models"].items():
        rows.append([NAME.get(k, k)] + [f"{v['at'][t]['nb']:.4f}" for t in ("0.02", "0.05", "0.1", "0.2")])
rows = [[c.replace("-", "−") if c[:1] == "-" else c for c in r] for r in rows]
bold = tuple(i for i, r in enumerate(rows) if r[1] == "")
table(d, ["Setting / model", "2%", "5%", "10%", "20%"], rows, [7.6, 2.2, 2.2, 2.2, 2.2],
      "**Table S9** Net benefit at selected threshold probabilities (a–c, data of Fig. S2; d–e, independent cohort reweighted to screening prevalence)",
      "Treat none has a net benefit of 0. In d and e, sensitivity and specificity come from the independent cohort and the malignancy prevalence is set to 2% or 1%; probabilities were recalibrated on LUNA25 and shifted to that prevalence. The case mix is enriched, so these values are illustrative and do not estimate benefit in screening. " + AB,
      size=8, bold_rows=bold)
# S7 C7
c7 = C["C7"]; A7 = c7["luna25_auc"]; sz = c7["size"]
rows = []
for k in PRIM + BEST:
    rows.append([NAME.get(k, k), ac(Q["luna25"][k]), ac(Q["luna25_excl_prediag"][k]), "–", ac(Q["nlst_independent"][k])])
for k in MODELS[1:]:
    rows.append([NAME.get(k, k), ac(A7["all"][k]), ac(A7["excl_prediag"][k]), ac(A7["prediag_vs_benign"][k]) if k in A7["prediag_vs_benign"] else "–",
                 ac(R["nlst_independent"][k])])
mi = sz["median_iqr_mm"]
table(d, ["Model", f"All ({A7['all']['n']}; {A7['all']['malig']})", f"Without pre-diagnostic ({A7['excl_prediag']['n']}; {A7['excl_prediag']['malig']})",
          f"Pre-diagnostic vs benign ({A7['prediag_vs_benign']['n']}; {A7['prediag_vs_benign']['malig']})", "NLST independent (reference)"],
      rows, [3.6, 3.1, 3.3, 3.3, 3.1],
      f"**Table S10** LUNA25 cross-validation AUROC (95% CI) with and without the {c7['luna25_malignant']['prediagnostic']} malignant annotations on "
      f"screens before the diagnosis year",
      f"Numbers in brackets: annotations; malignant. Of {c7['luna25_malignant']['total']} malignant LUNA25 annotations, {c7['luna25_malignant']['prediagnostic']} "
      f"were pre-diagnostic. Median automatic diameter: pre-diagnostic {mi['luna25_malig_prediag'][0]:.1f} mm, diagnosis-year "
      f"{mi['luna25_malig_diagyear'][0]:.1f} mm, benign {mi['luna25_benign'][0]:.1f} mm. Predictions are the same out-of-fold predictions; models "
      "were not retrained. –, pre-diagnostic versus benign not computed for the fully fine-tuned and best frozen arms. " + AB, size=8)
# S8 robustness (primary comparison)
blocks = []
for sn, v in Q["size_strata"].items(): blocks.append((f"Automatic diameter {sn}", v))
c1 = Q["size_matched"]
for key, lab in (("auto_all", "Pairs matched on automatic diameter, all sources"), ("auto_lidc_only", "Pairs matched on automatic diameter, LIDC-protocol only"),
                 ("radiologist_linked", "Pairs matched on radiologist diameter, linked nodules"),
                 ("annotation_diam_sensitivity", "Pairs matched on annotation diameter")):
    v = dict(c1[key]["primary_seed0"]); rng = c1[key]["across_seeds"]["CNN"]
    v["_note"] = f"; CNN range over 10 matching orders {f3(rng['auc_range'][0])}–{f3(rng['auc_range'][1])}"; blocks.append((lab, v))
for key, lab in (("nlst_sybil", "Malignant source: NLST-Sybil"), ("nlstseg", "Malignant source: NLSTSeg"), ("lidc_annot_nlst501", "Malignant source: LIDC-protocol (same readers for both classes)")):
    blocks.append((lab, Q["by_source"][key]))
for key, lab in (("auto_ge4", "Automatic diameter ≥ 4 mm"), ("auto_ge6", "Automatic diameter ≥ 6 mm"),
                 ("radiologist_linked_ge4_all", "Linked, radiologist diameter ≥ 4 mm"), ("radiologist_linked_ge6", "Linked, radiologist diameter ≥ 6 mm")):
    blocks.append((lab, Q["actionable"][key]))
KS0 = json.load(open(f"{RES}/rev_c11_sensitivity.json"))["both_classes"]["without_off_lesion"]
blocks.append(("Without off-lesion crops, both classes (ESM Methods S12)", KS0))
blocks.append(("Baseline screen (T0) only", Q["baseline_screens"]))
rows = []
for lab, v in blocks:
    n = v.get("n", v.get("pairs")); mg = v.get("malig", v.get("pairs"))
    rows.append([f"{lab} ({n}; {mg}){v.get('_note', '')}", "", "", ""])
    for k in PRIM + BEST + ["Size (automatic)", "Diameter (NLST radiologist)", "Brock model"]:
        if k in v and isinstance(v[k], dict): rows.append(["", NAME.get(k, k), ac(v[k]), dif(v[k])])
bold = tuple(i for i, r in enumerate(rows) if r[1] == "")
table(d, ["Subset (nodules; malignant)", "Model", "AUROC (95% CI)", "CNN minus model (95% CI); p"], rows, [6.0, 4.0, 3.0, 3.8],
      "**Table S11** Robustness analyses in the independent NLST cohort (includes the data of Fig. 6)",
      "Matched pairs: 1:1 on the stated diameter, caliper 1 mm; nodules = 2 × pairs. Source rows compare the malignant lesions of one collection with "
      "all benign nodules (all LIDC-protocol). Participant-level bootstrap with 2000 resamples. " + AB, size=7.0, bold_rows=bold)
# centering check (cited in Results before the exploratory tables)
K = json.load(open(f"{RES}/rev_c11_center.json")); KS = json.load(open(f"{RES}/rev_c11_sensitivity.json"))
CAT = ["solid at centre", "ground glass at centre", "near tissue", "off lesion"]
CATL = ["Solid at center", "Ground glass at center", "Near tissue", "Off lesion"]
grp = [("Malignant, automatic diameter < 4 mm", K["n"], K["category"]), ("All malignant test nodules", sum(K["all_test"]["malignant"].values()), K["all_test"]["malignant"]),
       ("All benign test nodules", sum(K["all_test"]["benign"].values()), K["all_test"]["benign"])]
rows = [[g, str(n)] + [f"{c[k]} ({100 * c[k] / n:.0f}%)" for k in CAT] for g, n, c in grp]
w = KS["without_off_lesion"]
table(d, ["Test nodules", "n"] + CATL, rows, [4.6, 1.2, 2.2, 2.4, 2.2, 2.2], "**Table S12** Automatic centering check of the test crops",
      f"Categories as defined in ESM Methods S12. Of the {K['n']} malignant nodules with an automatic diameter below 4 mm, {K['ann_diam_ge4']} had an "
      f"annotation diameter of 4 mm or more (median {K['ann_diam_median_iqr'][0]:.0f} mm, IQR {K['ann_diam_median_iqr'][1]:.0f}–{K['ann_diam_median_iqr'][2]:.0f}); "
      f"by source, {K['by_source'].get('nlstseg', 0)} NLSTSeg, {K['by_source'].get('nlst_sybil', 0)} NLST-Sybil, and {K['by_source'].get('lidc_annot_nlst501', 0)} LIDC-protocol. "
      f"One off-lesion crop lay wholly outside the scan. The rule was applied to every test nodule of both classes; most off-lesion benign crops "
      f"were below 4 mm ({K['all_test_off_lt4']['benign']} of {K['all_test']['benign']['off lesion']}). Results without all off-lesion crops are in Table S11. "
      f"Without only the {K['category']['off lesion']} malignant off-lesion crops ({w['n']} nodules, {w['malig']} malignant), "
      f"the CNN reached {f3(w['CNN']['auc'])}, fully fine-tuned FMCIB {f3(w['FMCIB fully fine-tuned']['auc'])} (difference "
      f"{f3(w['FMCIB fully fine-tuned']['diff_vs_CNN']['d'])}; 95% CI: {f3(w['FMCIB fully fine-tuned']['diff_vs_CNN']['ci'][0])}, {f3(w['FMCIB fully fine-tuned']['diff_vs_CNN']['ci'][1])}; "
      f"{pfmt(w['FMCIB fully fine-tuned']['diff_vs_CNN']['p'])}), and fully fine-tuned CT-FM {f3(w['CT-FM fully fine-tuned']['auc'])} (difference "
      f"{f3(w['CT-FM fully fine-tuned']['diff_vs_CNN']['d'])}; 95% CI: {f3(w['CT-FM fully fine-tuned']['diff_vs_CNN']['ci'][0])}, {f3(w['CT-FM fully fine-tuned']['diff_vs_CNN']['ci'][1])}; "
      f"{pfmt(w['CT-FM fully fine-tuned']['diff_vs_CNN']['p'])}). " + AB, size=8)

# S11/S12 longitudinal
L = json.load(open(f"{P}/longi_eval.json")); SG = json.load(open(f"{P}/subgroup_eval.json"))
nm = {"Growth only (auto volume)": "Volume growth rate only", "CNN, last scan": "CNN, last examination", "CNN, first scan": "CNN, first examination",
      "Late fusion: CNN + change + growth": "Late fusion (CNN last, CNN change, growth)", "Learned longitudinal model (ours)": "Siamese network"}
rows = []
for k, lab in nm.items():
    c = L["ci"][k]; dd = L["ours_minus"].get(k)
    rows.append([lab, f"{f3(L['auc'][k])} ({f3(c[0])}, {f3(c[1])})",
                 f"{f3(dd['d'])} ({f3(dd['ci'][0])}, {f3(dd['ci'][1])}); {pfmt(dd['p']).replace('*', '')}" if dd else "–"])
table(d, ["Model", "AUROC (95% CI)", "Siamese network minus model (95% CI); p"], rows, [6.0, 4.0, 5.5],
      f"**Table S13** Exploratory longitudinal analysis: LUNA25 nodules annotated at two or more screens ({L['n']} nodules, {L['n_malig']} malignant)",
      "Out-of-fold predictions of the same five participant folds; CNN scores from the first training seed. Siamese network per seed: "
      + ", ".join(f3(x) for x in L["auc"]["ours, per seed"]) + ". " + AB)
SGN = {"Diameter 6-8 mm": "Diameter 6–8 mm", "Diameter >= 8 mm": "Diameter ≥ 8 mm", "Interval <= 1.2 y": "Interval ≤ 1.2 years",
       "Interval > 1.2 y": "Interval > 1.2 years", "No growth (VDT > 600 d or shrinking)": "No growth (VDT > 600 days or shrinking)",
       "Growing (VDT <= 600 d)": "Growing (VDT ≤ 600 days)"}
LF = L["ours_minus"]["Late fusion: CNN + change + growth"]
SG["All"]["ours-lf"] = [LF["d"], LF["ci"][0], LF["ci"][1], LF["p"]]  # exact values of Table S13 (subgroup file stores them pre-rounded)
rows = [[SGN.get(k, k), str(v["n"]), str(v["n_malig"]), f3(v["CNN last"]), f3(v["Late fusion"]), f3(v["Ours"]),
         f"{f3(v['ours-lf'][0])} ({f3(v['ours-lf'][1])}, {f3(v['ours-lf'][2])}); p = {v['ours-lf'][3]:.2f}"] for k, v in SG.items()]
table(d, ["Subgroup", "Nodules", "Malignant", "CNN last", "Late fusion", "Siamese", "Siamese minus late fusion (95% CI); p"], rows,
      [4.4, 1.6, 1.7, 1.6, 1.8, 1.6, 4.2], "**Table S14** Exploratory longitudinal analysis by subgroup (AUROC)",
      "VDT, volume doubling time from the automatic volumes. " + AB, size=8)
CL = json.load(open(f"{P}/clin_luna25.json"))
rows = [["CNN (first seed)", f3(CL["CNN"])], ["Age, sex, race, smoking status", f3(CL["Clinical (age, sex, smoking, race)"])],
        ["Smoking status only", f3(CL["Smoking only"])], ["CNN + age, sex, race, smoking status", f3(CL["CNN + clinical"])],
        ["Difference (95% CI)", "{:.4f} ({:.4f}, {:.4f})".format(*CL["gain_ci"]).replace("-", "−")]]
table(d, ["Model", "AUROC"], rows, [9.0, 4.0], "**Table S15** Demographic and smoking variables in LUNA25 cross-validation (exploratory)",
      f"Current smokers at enrollment: {100 * CL['smoking_rate_malig_vs_benign'][0]:.1f}% of participants with malignant and "
      f"{100 * CL['smoking_rate_malig_vs_benign'][1]:.1f}% with benign nodules. " + AB)

# S15 acquisition, S16 centering (reviewer audit items 1 and 4, 21/12/2026)
SC = json.load(open(f"{RES}/rev_scanner.json"))
COH = ["LUNA25 development", "NLST independent test"]; rows = []
def cat_rows(var, lab, order=None):
    rows.append([f"{lab} (p = {SC[var]['p']:.2f}; Cramér's V {SC[var]['cramers_v']:.2f})".replace("p = 0.00", "p < 0.01"), "", ""])
    for k in (order or sorted(SC[var]["counts"], key=lambda q: -SC[var]["counts"][q][COH[0]])):
        rows.append(["  " + k] + [f"{SC[var]['counts'][k][c]} ({SC[var]['pct'][k][c]:.1f}%)" for c in COH])
cat_rows("Manufacturer", "Manufacturer"); cat_rows("model", "Scanner model (six most frequent)"); cat_rows("kvp", "Peak kilovoltage", ["120", "140", "Other", "Missing"])
for var, lab in (("techpara_effmas", "Effective mAs, median (IQR)"), ("slice_mm", "Slice spacing, mm, median (IQR)")):
    v = SC[var]; rows.append([f"{lab} (p = {v['p']:.2f}; SMD {v['smd']:.2f})"] + [f"{v['median_iqr'][c][0]:.1f} ({v['median_iqr'][c][1]:.1f}–{v['median_iqr'][c][2]:.1f}); n = {v['n'][c]}" for c in COH])
bold = tuple(i for i, r in enumerate(rows) if r[1] == "")
table(d, ["Characteristic", f"LUNA25 development ({SC['n_series'][COH[0]]} series)", f"NLST independent test ({SC['n_series'][COH[1]]} series)"], rows,
      [6.6, 4.6, 4.6], "**Table S16** Acquisition characteristics of the development and independent test CT series",
      "One row per CT series. Manufacturer and model from the Imaging Data Commons index; peak kilovoltage and effective mAs from the NLST "
      "screening table (effective mAs is missing for many examinations); slice spacing from the crop metadata. Chi-square tests for categories "
      "and Mann–Whitney tests for continuous variables; with many series, small differences reach significance, so effect sizes are given. "
      "IQR, interquartile range; NLST, National Lung Screening Trial; SMD, standardized mean difference", size=8, bold_rows=bold)
heading(d, "Supplementary Figures", 1)
d.add_picture(f"{H}/figures/Figure_S1.png", width=Cm(16))
para(d, "**Fig. S1** Most confident errors of the compact CNN in the independent NLST cohort at the LUNA25 threshold: axial 1-mm sections "
        "(40 × 40 mm, window −1000 to 400 HU) through the annotation center. Top row, malignant nodules with the lowest CNN scores (false "
        "negatives); bottom row, benign nodules with the highest scores (false positives). Titles give the CNN score, the automatic diameter, and "
        "the annotation source. The white bar measures 10 mm.")
d.add_picture(f"{H}/figures/Figure_S3.png", width=Cm(16))
para(d, "**Fig. S2** Decision curves (data of Table S9). **a** Independent NLST cohort, raw probabilities. **b** Independent cohort, "
        "probabilities recalibrated on LUNA25 out-of-fold predictions. **c** Nodules linked to NLST radiologist records, raw probabilities, with the "
        "Brock model. Treat all and treat none are the reference strategies. Each model has its own color, line style, and marker. CNN, compact "
        "convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial")
c11 = C["C11"]
for pg in range(1, 5):  # rotated montage pages (rotate the page to read), one per page so the labels stay legible
    d.add_picture(f"{H}/figures/Figure_S2_page{pg}.png", height=Cm(22.5))
att = c11["linked_attenuation"]
para(d, f"**Fig. S3** All {c11['n']} malignant nodules in the independent NLST cohort with an automatic diameter below 4 mm (four pages). "
        "Axial (A), coronal (C), and sagittal (S) central sections of the 64-mm cube (1-mm voxels, window −1000 to 400 HU); orange ticks mark "
        "the annotation center and the white bar measures 10 mm. Labels give the annotation source, screen (T0–T2), automatic diameter, and the "
        f"linked NLST radiologist diameter and attenuation (S, solid; PS, part-solid; NS, nonsolid). Pages are rotated 90°. Of these nodules, {c11['linked']} were linked "
        f"(median diameter {c11['linked_median_nlst_mm']:.0f} mm; attenuation recorded for {sum(att.values())}: {att.get('NS', 0)} nonsolid, {att.get('PS', 0)} part-solid, {att.get('S', 0)} solid); "
        f"{c11['auto_zero']} had an automatic diameter of 0 mm. Sources: NLSTSeg {c11['by_source']['nlstseg']}, NLST-Sybil "
        f"{c11['by_source']['nlst_sybil']}, LIDC-protocol {c11['by_source']['lidc_annot_nlst501']}. The automatic centering check of these crops is in Table S12 and ESM Methods S12. "
        "Identifiers are public NLST identifiers.")
d.save(f"{OUT}/ESM_1.docx"); print("ESM_1 written")
