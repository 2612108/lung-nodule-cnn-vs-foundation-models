# TITLE PAGE (separate file)

**Title:** Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT

Quang-Tuyen Lai¹, Thanh-Nghia Nguyen¹*

¹ Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCMUTE), 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam

Quang-Tuyen Lai: 2612108@student.hcmute.edu.vn, ORCID 0009-0003-9898-9696
\*Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn, ORCID 0000-0001-7366-2257

---

# MAIN DOCUMENT (blinded)

## Abstract

**Objectives** To compare a compact three-dimensional convolutional neural network (CNN) trained from scratch with two publicly released CT foundation models for estimating the malignancy of screen-detected lung nodules, and to test all models on independent, expert-annotated screening CT.

**Materials and methods** This retrospective diagnostic accuracy study used public, de-identified National Lung Screening Trial (NLST) data. Models were developed on the LUNA25 dataset with five-fold participant-level cross-validation and three random seeds: the CNN (0.21 million parameters), and the FMCIB and CT-FM foundation models, each used as frozen feature extractors with logistic regression and with partial fine-tuning. All models were then applied unchanged to NLST participants absent from LUNA25, whose nodules were labelled with three independent expert annotation sets. The primary outcome was the area under the receiver operating characteristic curve (AUC), compared with participant-level paired bootstrap.

**Results** The development set comprised 2120 participants (mean age, 62.3 years ± 5.1 [standard deviation], 1211 men) with 6163 nodule annotations (555 malignant); the external set comprised 648 participants (mean age, 62.8 years ± 5.3, 402 men) with 2617 nodules (745 malignant). In cross-validation, the CNN reached an AUC of 0.871–0.879 across seeds, versus 0.836 for frozen FMCIB and 0.749 for frozen CT-FM; fine-tuning did not improve either foundation model. In external testing, the CNN reached an AUC of 0.928 (95% CI: 0.911, 0.943), exceeding FMCIB (0.863; difference, 0.065; *p* < 0.001), CT-FM (0.692; *p* < 0.001), and automatic nodule size (0.719; *p* < 0.001).

**Conclusion** For lung nodule malignancy estimation at screening CT, a compact task-specific network outperformed two CT foundation models in development and in independent external testing.

(word count ≈ 250 — recheck at final)

## Key points

**Question** Large CT foundation models are promoted for low-data imaging tasks, but it is unclear whether they outperform small networks for screen-detected lung nodule malignancy.

**Findings** A compact network trained from scratch outperformed two foundation models, frozen or fine-tuned, in cross-validation and in 648 independent screening participants.

**Clinical relevance** For nodule malignancy estimation in lung cancer screening, a small task-specific network trained on a few thousand annotated nodules offered higher and more stable discrimination than adapting general-purpose CT foundation models.

## Keywords
Lung neoplasms; Solitary pulmonary nodule; Tomography, X-ray computed; Deep learning; Early detection of cancer

## Abbreviations
AUC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, convolutional neural network; CT-FM, CT foundation model (project-lighter); FMCIB, foundation model for cancer imaging biomarkers; IDC, Imaging Data Commons; LIDC, Lung Image Database Consortium; NLST, National Lung Screening Trial

## Introduction

Low-dose CT screening reduces lung cancer mortality [1, 2], but most screen-detected nodules are benign, and deciding which nodules need short-interval follow-up or work-up remains the main source of false-positive procedures [1, 3]. Deep learning models trained on screening data estimate nodule malignancy with high discrimination [4–6], and external testing has become the accepted benchmark for such models [7, 8].

Foundation models, large networks pretrained on unlabelled or weakly labelled data, are now proposed as general starting points for imaging tasks with few labels [9–11]. Two have been released for CT: FMCIB, pretrained with self-supervision on lesion-centred CT volumes and reported to outperform conventional transfer learning for several cancer imaging tasks, including nodule malignancy [12], and CT-FM, pretrained on a large public CT corpus [13]. Whether such models are preferable to a small network trained directly on a screening cohort has not been tested under identical splits, repeated training runs, and independent external data. Previous comparisons used single training runs, different data partitions, or internal test sets only [12, 14, 15].

We therefore compared a compact three-dimensional CNN trained from scratch with FMCIB and CT-FM, each used both as a frozen feature extractor and with partial fine-tuning. All models were developed on the LUNA25 dataset under the same participant-level cross-validation and then applied unchanged to NLST participants not included in LUNA25, whose nodules were labelled by three independent expert annotation projects.

## Materials and methods

### Study design and ethics
This retrospective study used only publicly available, de-identified data from the NLST (ClinicalTrials.gov NCT00047385) [1]. NLST participants gave written informed consent at enrolment, and the trial was approved by the institutional review boards of all participating centres. ⟨CONFIRM WITH ADVISOR/INSTITUTION: "The need for additional institutional review board approval was waived for this secondary analysis of public de-identified data" — or obtain a waiver letter.⟩ Images and annotations were used under their public data-use terms (Creative Commons Attribution 4.0 for the annotation collections). The study followed the STARD 2015 [16] and CLAIM [17] guidelines (checklists in Electronic Supplementary Material).

### Development data
The LUNA25 public training set [18] contains low-dose screening CT examinations from the NLST, acquired between 2002 and 2004 (screening rounds T0–T2), with one annotation per nodule per examination and a malignancy label derived from the trial's histopathological and follow-up data. We included all 6163 annotations (3762 unique nodules, 348 of them malignant) from 2120 participants without exclusion. Nodules visible at several screening rounds contribute one annotation per round; all analyses were therefore grouped by participant.

### External test data
CT series and three expert annotation collections were retrieved from the National Cancer Institute Imaging Data Commons (IDC, data release v25) [19]: NLST-Sybil, bounding boxes of the screen-detected cancers delineated for the Sybil study [6, 20]; NLSTSeg, volumetric segmentations of the same cancers and of other suspicious lesions [21]; and LIDC-annot-NLST501, nodules marked independently by four radiologists per scan following the LIDC protocol in 501 participants, most of them without lung cancer [22]. The reference standard was the NLST outcome record [1, 23]. A lesion was considered malignant if it was a cancer annotated in NLST-Sybil or NLSTSeg, or an LIDC-protocol nodule within 10 mm of such a cancer; it was considered benign if it was an LIDC-protocol nodule in a participant never diagnosed with lung cancer during the trial. LIDC-protocol nodules in participants with cancer that did not co-localise with the annotated cancer, and NLSTSeg lesions not labelled as tumour, had no reliable reference standard and were excluded. When several annotation sets marked the same cancer in the same series (centres within 10 mm), one annotation was kept. Participants included in LUNA25 were analysed separately; the primary external cohort consisted of the remaining participants (Fig. 1).

For every lesion, a 64 × 128 × 128-voxel block centred on the annotation centroid was cut from the native-resolution CT volume, reproducing the LUNA25 block format exactly, so that the same preprocessing applied to both datasets without modification.

### Index tests
**CNN.** A residual three-dimensional CNN with three convolutional stages (16, 32, and 64 channels) and global average pooling (0.21 million parameters) [24, 25] received a 32-mm cube resampled to 1-mm isotropic voxels and windowed to −1000 to 400 HU. It was trained from random initialisation for 60 epochs with class-weighted cross-entropy, AdamW optimisation, a cosine learning-rate schedule, and flip, rotation, translation, and intensity augmentation.

**FMCIB.** The FMCIB encoder [12] (three-dimensional ResNet-50 with doubled width, 184 million parameters) received a 50-mm cube at 1-mm voxels with the intensity normalisation of the original release. Its 4096-dimensional output was used (a) frozen, with an L2-regularised logistic regression, and (b) with partial fine-tuning of its last residual block (36.7 million trainable parameters) and a linear classifier for 15 epochs.

**CT-FM.** The CT-FM encoder [13] (77.8 million parameters) received a 64-mm cube at 1-mm voxels with the normalisation of the original release. Its 512-dimensional output was used frozen with logistic regression and with partial fine-tuning of its last block (14.2 million trainable parameters), as for FMCIB. Full fine-tuning of either model was not feasible on the available graphics processor (NVIDIA T400, 4 GB) ⟨rephrase: trade name + manufacturer in parentheses, no country⟩; partial fine-tuning of the last block is the common lightweight alternative [12].

**Size baseline.** Nodule diameter was measured automatically as the largest sphere inscribed in voxels above −400 HU within 5 mm of the annotation centre, to test whether discrimination exceeded what nodule size alone provides.

### Training and evaluation protocol
On LUNA25, participants were assigned to five folds at random (fixed seed); all annotations of a participant were in the same fold. Within each training partition, 15% of participants formed an inner validation set used to select the training epoch (CNN, fine-tuned models) or the regularisation strength (logistic regression); the held-out fold was scored once. Every trainable model was trained with three random seeds. For external testing, the predictions of the five fold models (and three seeds) were averaged and applied to NLST without recalibration, retraining, or threshold adjustment.

### Statistical analysis
Discrimination was summarised with the AUC of out-of-fold predictions pooled across folds (development) and of the averaged predictions (external testing). Ninety-five percent confidence intervals were obtained by participant-level bootstrap (2000 resamples) [26], which accounts for several nodules per participant. Models were compared with the CNN by paired participant-level bootstrap of the AUC difference, with two-sided *p* values. ⟨TBD: operating point — sensitivity/specificity on NLST at the threshold giving 90% sensitivity in LUNA25 cross-validation⟩. Prespecified secondary analyses were: the LIDC-protocol subset of the external cohort (benign and malignant nodules marked by the same readers, removing differences in annotation protocol); the overlapping participants; strata of automatic nodule diameter ⟨TBD⟩; and, in the Electronic Supplementary Material, a longitudinal analysis of nodules seen at two or more screening rounds and the added value of demographic and smoking variables. Analyses used Python ⟨version⟩, PyTorch ⟨version⟩, MONAI ⟨version⟩, and scikit-learn ⟨version⟩. *p* < 0.05 was considered significant.

## Results

### Participants
The development cohort comprised 2120 participants (mean age, 62.3 years ± 5.1; 1211 men and 909 women) with 6163 nodule annotations, 555 of them malignant. Of the 990 NLST participants with at least one expert annotation, 974 had lesions within the CT volume and 970 had at least one lesion with a reference standard; 322 of them were also in LUNA25, leaving 648 participants in the primary external cohort (mean age, 62.8 years ± 5.3; 402 men and 246 women; 347 with lung cancer) with 2617 nodules, 745 of them malignant (Fig. 1, Table 1). Malignant nodules came from NLST-Sybil (*n* = 372), NLSTSeg (*n* = 307), and the LIDC-protocol readings (*n* = 66); all 1872 benign nodules came from the LIDC-protocol readings.

### Cross-validation on LUNA25
The CNN reached a pooled out-of-fold AUC of 0.871, 0.874, and 0.879 for the three seeds ⟨TBD: seed-ensemble AUC and CI⟩ (Table 2, Fig. 2a). Frozen FMCIB with logistic regression reached 0.836 ⟨CI, p⟩ and frozen CT-FM 0.749 ⟨CI, p⟩. Partial fine-tuning lowered both: FMCIB to 0.814 (seeds 0.768–0.817) and CT-FM to 0.725 (seeds 0.661–0.726). Automatic size reached 0.681.

### External testing on NLST
Applied unchanged to the 648 independent participants, the CNN reached an AUC of 0.928 (95% CI: 0.911, 0.943), with seeds between 0.925 and 0.929 (Table 3, Fig. 2b). Frozen FMCIB reached 0.863 (95% CI: 0.839, 0.885; difference from CNN, 0.065; 95% CI: 0.050, 0.080; *p* < 0.001) and fine-tuned FMCIB 0.859 (difference, 0.069; 95% CI: 0.054, 0.085; *p* < 0.001). CT-FM reached 0.692 frozen and 0.675 fine-tuned (both *p* < 0.001). Automatic size reached 0.719 (95% CI: 0.687, 0.751; *p* < 0.001).

In the LIDC-protocol subset (356 participants; 1938 nodules, 66 malignant), the CNN reached 0.958 (95% CI: 0.930, 0.978), frozen FMCIB 0.932 (difference, 0.026; 95% CI: 0.005, 0.054; *p* = 0.01), fine-tuned FMCIB 0.929 (*p* < 0.01), CT-FM 0.694 and 0.679 (both *p* < 0.001), and automatic size 0.823 (95% CI: 0.765, 0.873; *p* < 0.001) (Fig. 2c). Among the 322 overlapping participants, the CNN reached 0.921 and fine-tuned FMCIB 0.908 (*p* = 0.34) (ESM Table S⟨n⟩). ⟨TBD: size strata (Fig. 3) and operating-point results.⟩

### Secondary analyses
For the 1603 nodules seen at two or more screening rounds (149 malignant), adding the prior examination raised the AUC from 0.919 (CNN, last examination) to 0.954 with a simple logistic combination of the two CNN scores and the volume growth rate; a learned Siamese network reached 0.951, not different from the simple combination (*p* = 0.50) (ESM). Age, sex, race, and smoking status alone reached an AUC of 0.537 and did not improve the CNN (difference, −0.004; 95% CI: −0.007, −0.0004) (ESM).

## Discussion

In this study, a compact three-dimensional CNN with 0.21 million parameters, trained from scratch on about 6000 annotated screening nodules, discriminated malignant from benign nodules better than two publicly released CT foundation models with 78 and 184 million parameters, whether these were used as frozen feature extractors or partially fine-tuned. The advantage was consistent across training seeds, persisted when all models were applied unchanged to 648 independent screening participants annotated by three separate expert projects, and remained in the subset where benign and malignant nodules were marked by the same readers. All models outperformed automatic nodule size except CT-FM, so the CNN result is not explained by size alone.

These findings qualify the expectation that foundation models are the better starting point for small labelled datasets [9–11]. FMCIB was reported to outperform supervised baselines for nodule malignancy when the downstream data were limited [12]; our development set is larger than the low-data regimes in which pretrained representations help most, and the target, a single lesion type in a homogeneous screening population, is narrow. In this setting, the inductive bias of a small network trained directly on the task appears sufficient, consistent with observations that pretraining speeds up convergence but does not necessarily improve final accuracy when target data are adequate [27, 28]. The lower performance after fine-tuning suggests that adapting a single block of a large network with a few thousand examples tends to overfit, despite early stopping on an inner validation set [29]. Reported discrimination of dedicated nodule malignancy networks on screening data [5, 6, 30] is in the same range as our CNN, although differences in cohorts and endpoints preclude direct comparison.

This study has limitations. First, both datasets derive from the NLST; the external cohort is independent at the participant level and in its annotations, but not in scanners, protocols, or population, and testing in other screening programmes, including Asian cohorts, is needed. Second, most malignant nodules in the external cohort were screen-detected cancers, which tend to be larger than benign nodules; we addressed this with an automatic size baseline and with the LIDC-protocol subset, where the advantage of the CNN persisted, but the subset contains only 66 cancers. Third, only two foundation models were evaluated, and full fine-tuning was not feasible on our hardware; larger compute budgets or other models may perform differently. Fourth, calibration was not assessed because the case mix of the external cohort, selected by annotation availability, does not reflect screening prevalence.

In conclusion, for malignancy estimation of screen-detected lung nodules, a compact network trained directly on a screening cohort outperformed two CT foundation models in cross-validation and in independent external testing, at a fraction of their size. Such models can be trained and run on modest hardware, which supports their use for nodule risk estimation in screening programmes with limited computational resources.

## Statements (to be moved into the Disclosure Paragraph template)
- Guarantor: Thanh-Nghia Nguyen.
- Conflict of interest: none ⟨confirm⟩.
- Statistics and biometry: no complex statistical methods beyond those described; ⟨one author has statistical expertise?⟩.
- Informed consent: obtained by the NLST at enrolment; waived for this secondary analysis ⟨confirm⟩.
- Ethical approval: ⟨institutional waiver – confirm⟩.
- Study subjects or cohorts overlap: LUNA25 and NLST participants have been reported in previous publications [1, 6, 18]; ⟨if the ICISN conference paper is published, declare it here⟩.
- Methodology: retrospective; diagnostic or prognostic study; multicentre (NLST, 33 centres).
- Use of AI tools: An AI assistant (Claude, Anthropic) was used to help write analysis code and to draft and edit the manuscript text; the authors reviewed all analyses and text and take full responsibility for the content. ⟨Wording per Springer Nature policy: document in Methods.⟩
- Data availability: all data are public (IDC, TCIA, LUNA25). Code available from the corresponding author on reasonable request.
- Funding: The authors state that this work has not received any funding.

## Tables (captions)
**Table 1** Characteristics of the development and external test cohorts. Data are numbers of participants or nodules, or mean ± standard deviation.
**Table 2** Discrimination in five-fold participant-level cross-validation on LUNA25.
**Table 3** Discrimination in external testing on NLST participants not included in LUNA25, with paired differences from the CNN.

## Figure captions
**Fig. 1** Flowchart of the study cohorts, from all NLST participants with expert annotations in the Imaging Data Commons to the primary external test cohort.
**Fig. 2** Receiver operating characteristic curves. **a** Cross-validation on LUNA25 (pooled out-of-fold predictions). **b** External testing on 648 independent NLST participants. **c** External LIDC-protocol subset.
**Fig. 3** ⟨Area under the curve of each model by automatic nodule diameter in the external cohort; bars show 95% confidence intervals.⟩

## References (verified on Crossref; final numbering by order of appearance)
1 National Lung Screening Trial Research Team, Aberle DR, Adams AM et al (2011) Reduced lung-cancer mortality with low-dose computed tomographic screening. N Engl J Med 365:395–409. DOI:10.1056/NEJMoa1102873
2 de Koning HJ, van der Aalst CM, de Jong PA et al (2020) Reduced lung-cancer mortality with volume CT screening in a randomized trial. N Engl J Med 382:503–513. DOI:10.1056/NEJMoa1911793 ⟨verify DOI⟩
3 McWilliams A, Tammemagi MC, Mayo JR et al (2013) Probability of cancer in pulmonary nodules detected on first screening CT. N Engl J Med 369:910–919. DOI:10.1056/NEJMoa1214726
4 Ardila D, Kiraly AP, Bharadwaj S et al (2019) End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography. Nat Med 25:954–961. DOI:10.1038/s41591-019-0447-x
5 Venkadesh KV, Setio AAA, Schreuder A et al (2021) Deep learning for malignancy risk estimation of pulmonary nodules detected at low-dose screening CT. Radiology 300:438–447. DOI:10.1148/radiol.2021204433
6 Mikhael PG, Wohlwend J, Yala A et al (2023) Sybil: a validated deep learning model to predict future lung cancer risk from a single low-dose chest computed tomography. J Clin Oncol 41:2191–2200. DOI:10.1200/JCO.22.01345
7 Yu AC, Mohajer B, Eng J (2022) External validation of deep learning algorithms for radiologic diagnosis: a systematic review. Radiol Artif Intell 4:e210064. DOI:10.1148/ryai.210064
8 Varoquaux G, Cheplygina V (2022) Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med 5:48. DOI:10.1038/s41746-022-00592-y
9 Moor M, Banerjee O, Abad ZSH et al (2023) Foundation models for generalist medical artificial intelligence. Nature 616:259–265. DOI:10.1038/s41586-023-05881-4
10 Zhang S, Metaxas D (2024) On the challenges and perspectives of foundation models for medical image analysis. Med Image Anal 91:102996. DOI:10.1016/j.media.2023.102996
11 Paschali M et al (2025) Foundation models in radiology: what, how, why, and why not. Radiology. DOI:10.1148/radiol.240597
12 Pai S, Bontempi D, Hadzic I et al (2024) Foundation model for cancer imaging biomarkers. Nat Mach Intell 6:354–367. DOI:10.1038/s42256-024-00807-9
13 CT-FM ⟨find published version / DOI; arXiv 2501.09001⟩
14 ⟨Hosseinzadeh Taher 2025 MedIA 10.1016/j.media.2025.103487⟩
15 ⟨Rajendran 2027 MedIA 10.1016/j.media.2026.104293⟩
16 STARD 2015 ⟨Bossuyt BMJ 10.1136/bmj.h5527 – verify⟩
17 CLAIM 2024 ⟨Tejani Radiol AI 10.1148/ryai.240300 – verify⟩
18 LUNA25 ⟨dataset DOI – verify⟩
19 Fedorov A et al (2023) National Cancer Institute Imaging Data Commons. Radiographics. DOI:10.1148/rg.230180
20 Krishnaswamy D, Clunie DA, Fedorov A (2025) NLST-Sybil [dataset]. Zenodo. DOI:10.5281/zenodo.15643334
21 Krishnaswamy D, Clunie DA, Fedorov A (2025) NLSTSeg [dataset]. Zenodo. DOI:10.5281/zenodo.17362624
22 Renoust B et al (2026) LIDC-annot-NLST501 [dataset]. TCIA. DOI:10.7937/Y2DX-E334
23 NLST TCIA collection ⟨10.7937/TCIA.HMQ8-J677 – verify⟩
24 He K, Zhang X, Ren S, Sun J (2016) Deep residual learning for image recognition. CVPR. DOI:10.1109/CVPR.2016.90
25 Hara K, Kataoka H, Satoh Y (2018) Can spatiotemporal 3D CNNs retrace the history of 2D CNNs and ImageNet? CVPR. DOI:10.1109/CVPR.2018.00685
26 Efron B, Tibshirani RJ (1994) An introduction to the bootstrap. Chapman & Hall/CRC. DOI:10.1201/9780429246593
27 He K, Girshick R, Dollár P (2019) Rethinking ImageNet pre-training. ICCV. DOI:10.1109/ICCV.2019.00502
28 Zhou Z et al (2021) Models Genesis. Med Image Anal 67:101840. DOI:10.1016/j.media.2020.101840
29 ⟨fine-tuning overfit reference – find published⟩
30 Vaidhya Venkadesh K et al (2023) Prior CT improves deep learning for malignancy risk estimation of screening-detected pulmonary nodules. Radiology. DOI:10.1148/radiol.223308
(+ further verified references to add: Bray 2024, Siegel 2025, Lee 2025 Radiology 10.1148/radiol.243393, Hamamci 2026, RAD-DINO, MedSAM, Tang 2022, Krishnan 2022, Geirhos 2020, Horeweg 2014, Veasey 2020, Xue 2025 CMIG, Setio 2017, Liao 2019, TRIPOD+AI, recent Eur Radiol nodule-AI papers)
