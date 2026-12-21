"""STARD 2015 (item text from Bossuyt et al, BMJ 2015, Table 1, via Europe PMC PMC4623764) and CLAIM 2024 (items abbreviated from
Tejani et al, Radiol Artif Intell 2024, Table 1, PMC11304031) with the location of each item in the RESUBMITTED manuscript
(manuscript_src.md, Tables 1-5 and Figs 1-6 in build_docx.py, ESM Methods S1-S10, Tables S1-S14, Figs S1-S3 in build_esm.py).
    ~/paper_fm/venv/bin/python build_checklists.py -> out/STARD_2015_checklist.docx, out/CLAIM_2024_checklist.docx"""
import re
from build_docx import new_doc, para, table, OUT

TITLE = "Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT"
XML = "/home/smart/paper_fm/manuscript/tmpl/STARD2015_PMC4623764.xml"

E = "ESM Methods S11"; SD = "Methods – Study design and data"; MC = "Methods – Models compared"; TE = "Methods – Training and evaluation protocol"
AB = "Methods – Ablations"; ST = "Methods – Statistical analysis"
RP = "Results – Participants"; RPC = "Results – Primary comparison"; RSC = "Results – Secondary comparisons"; RAB = "Results – Ablation"
RBR = "Results – Comparison with the Brock model and calibration"; RWT = "Results – Why testing exceeded cross-validation"
RAS = "Results – Annotation source and size"; REX = "Results – Exploratory analyses"
DI = "Discussion"; CO = "Conclusion"; DCA = "Data and code availability (after the Conclusion)"; DISC = "Disclosure paragraph"

# ---------------- STARD 2015 ----------------
X = open(XML, encoding="utf8").read()
t1 = re.findall(r"<table-wrap.*?</table-wrap>", X, flags=re.S)[0]
items, section = [], ""
for row in re.findall(r"<tr.*?</tr>", t1, flags=re.S):
    cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S)]
    cells = [c for c in cells if c != ""]
    if not cells or cells[0] == "Section and topic": continue
    if len(cells) == 1: section = cells[0]; continue
    if len(cells) == 3: section = cells[0]; cells = cells[1:]
    items.append((section, cells[0], cells[1]))
LOC = {
    "1": "Title (\"malignancy at screening CT\"); Abstract – Results (AUROC)",
    "2": "Abstract (Objectives, Materials and methods, Results, Conclusion)",
    "3": "Introduction, paragraphs 1–3 (clinical background; intended use: malignancy estimation of screen-detected nodules)",
    "4": "Introduction, paragraph 4 (hypothesis: CNN versus fully fine-tuned foundation models); Abstract – Objectives",
    "5": f"{SD}, paragraph 1 (retrospective); Fig. 1",
    "6": f"{SD}, paragraphs 2–3; ESM Methods S1; Fig. 2",
    "7": f"{SD}, paragraphs 2–3 (all LUNA25 annotations; independent participants with expert annotations in the IDC); Table 1",
    "8": f"{SD}, paragraph 2 (NLST, 33 centers, 2002–2004); paragraph 3 (IDC release v25, October 2026)",
    "9": f"{SD}, paragraphs 2–3 (all LUNA25 annotations; all eligible annotated lesions in the IDC collections); {E} (convenience series)",
    "10a": f"{MC}; {TE}; Table 2; ESM Methods S2–S5 (Eqs. S1–S4); ESM Table S3",
    "10b": f"{SD}, paragraph 3; ESM Methods S1; Table 1",
    "11": f"{SD}, paragraph 3; {DI}, paragraph 3 (second and third limitations)",
    "12a": f"{TE}, Eq. 1 (threshold at 90% sensitivity, fixed in LUNA25 and applied unchanged); AUROC is threshold-free",
    "12b": f"{SD}, paragraph 3 (malignant and benign definitions); ESM Methods S1",
    "13a": f"{MC}, paragraph 1 and {TE} – automated models received only the image cube and were applied without retraining; {E}",
    "13b": f"{SD}, paragraph 3 – reference standard from NLST trial records and public annotation collections made before this study; {E}",
    "14": f"{ST} (Eq. 2); {TE} (Eq. 1)",
    "15": f"ESM Methods S1 (lesions without a reliable reference standard excluded); {SD}, paragraph 3 (pre-diagnostic locations set aside); index test output is continuous",
    "16": f"{E} (no missing index-test results); Fig. 2; ESM Methods S1 and S6 (records without a diameter not scored by the Brock model)",
    "17": f"{ST} (secondary analyses: LIDC-protocol subset, diameter strata, ≥ 4 mm and ≥ 6 mm, size-matched pairs, annotation source, baseline screens; "
          "ESM Methods S8); exploratory: ESM Methods S9–S10",
    "18": f"{E}: no a priori sample size; all eligible annotations used; precision given by 95% CIs",
    "19": "Fig. 2",
    "20": f"{RP}; Table 1",
    "21a": f"Table 1 (automatic diameter of malignant nodules); {RAS}; ESM Table S11 (diameter strata); ESM Fig. S2",
    "21b": "Table 1 (benign nodules); no other target categories (benign versus malignant only)",
    "22": f"{SD}, paragraph 3 (cancer during NLST follow-up; pre-diagnostic locations set aside); {RWT}",
    "23": "ESM Table S7 (footnote: true and false positives and negatives of the CNN at the LUNA25 threshold)",
    "24": f"{RPC}; {RSC}; {RAB}; {RBR}; {RAS}; Tables 3–5; ESM Tables S5–S11",
    "25": "Not applicable (retrospective analysis of existing images)",
    "26": f"{DI}, paragraph 3",
    "27": f"{DI}, paragraphs 1 and 4; {CO}",
    "28": f"{E}: NLST NCT00047385; this secondary analysis was not registered",
    "29": f"No separate protocol; ablation endpoints written down before the runs (ESM Methods S7); primary comparison not prespecified ({ST}; {DI}, paragraph 3)",
    "30": f"{DISC} – Funding (none)"}
d = new_doc(numbered=True, landscape=True)
para(d, f"**STARD 2015 checklist** – {TITLE}", single=True)
para(d, "Item text from Bossuyt PM et al (2015) BMJ 351:h5527 (Table 1). Locations refer to section headings of the manuscript, its tables "
        "and figures, and the Electronic Supplementary Material (ESM); line numbers are added by the submission system.", size=9, single=True)
table(d, ["Section and topic", "No", "Item", "Reported in"], [[s, n, t, LOC.get(n, "")] for s, n, t in items], [3.2, 1.0, 10.5, 9.0], "", "", size=8)
d.save(f"{OUT}/STARD_2015_checklist.docx"); print("STARD items", len(items), "missing loc", [n for _, n, _ in items if n not in LOC])

# ---------------- CLAIM 2024 ----------------
C = [("Title or abstract", "Identification as a study of AI methodology, specifying the category of technology used", "Title; Abstract (CNN, CT foundation models)"),
     ("Abstract", "Structured summary of design, data, partitions, statistics, outcomes and availability of software, data and models", f"Abstract; {DCA}"),
     ("Introduction", "Scientific and clinical background, current practice, rationale and intended role of the AI approach", "Introduction, paragraphs 1–3"),
     ("Introduction", "Study aims, objectives and hypotheses", "Introduction, paragraph 4"),
     ("Methods – study design", "Prospective or retrospective study", f"{SD}, paragraph 1"),
     ("Methods – study design", "Study goal, intended use, prediction target and type of modelling", f"Introduction, paragraph 4; {MC}; {ST} (primary outcome)"),
     ("Methods – data", "Data sources, including public data, and how well they match the intended population", f"{SD}, paragraphs 2–3; Table 1"),
     ("Methods – data", "Inclusion and exclusion criteria; how eligible cases were identified and selected", f"{SD}, paragraphs 2–3; ESM Methods S1; Fig. 2"),
     ("Methods – data", "Data pre-processing steps, software and settings", f"{MC}, paragraph 1; Table 2; ESM Methods S2 (Eq. S1) and S5 (Eq. S4)"),
     ("Methods – data", "Selection of data subsets, if applicable", f"{SD}, paragraph 3 (overlap participants and pre-diagnostic locations analyzed separately; ESM Tables S1–S2); {ST} (LIDC-protocol subset)"),
     ("Methods – data", "De-identification methods and regulatory compliance", f"{SD}, paragraph 1 (public de-identified data); {DISC} – Ethical approval"),
     ("Methods – data", "Handling of missing data", f"ESM Methods S1 (lesions without a reliable reference standard excluded) and S6; Fig. 2; {MC}, paragraph 1 (voxels outside the scan)"),
     ("Methods – data", "Image acquisition protocol", f"{SD}, paragraph 2 (NLST screening CT, 33 centers); Table 1 (NLST low-dose CT); ESM Methods S2 (resampling to 1 mm); {E} (NLST low-dose protocol, native series)"),
     ("Methods – reference standard", "Definition of the reference standard in replicable detail", f"{SD}, paragraph 3; ESM Methods S1; Table 1"),
     ("Methods – reference standard", "Rationale for the reference standard and its limitations", f"{SD}, paragraph 3; {DI}, paragraph 3 (second and third limitations)"),
     ("Methods – reference standard", "Source of annotations; number and qualifications of annotators", f"{SD}, paragraph 3 (NLST-Sybil, NLSTSeg; LIDC-annot-NLST501, four radiologists per scan); Table 1; {E}"),
     ("Methods – reference standard", "Annotation methods for the test set, tools and versions", f"{SD}, paragraph 3 (public IDC collections, release v25); Table 1 (boxes, segmentations, reader marks)"),
     ("Methods – reference standard", "Inter- and intrarater variability and resolution of discrepancies", f"ESM Methods S1 (lesions within 10 mm matched; one annotation kept when collections marked the same cancer); {E} (inter-reader agreement not measured)"),
     ("Methods – data partitions", "How data were assigned to training, validation and test partitions; proportions", f"{TE} (five folds; 15% inner validation); {SD}, paragraph 3 (independent cohort)"),
     ("Methods – data partitions", "Level at which partitions are disjoint", f"{TE} (participant level); {SD}, paragraph 3 (LUNA25 participants excluded from the test cohort); ESM Methods S1"),
     ("Methods – testing data", "Size of the test set and how it was determined", f"{RP}; Fig. 2; Table 1 (all eligible participants; no sample size calculation stated)"),
     ("Methods – model", "Detailed model description or reference, with modifications", f"{MC}; Table 2; Fig. 1c; ESM Methods S3–S4; ESM Table S3"),
     ("Methods – model", "Software libraries, frameworks, packages and hardware", f"{ST} (Python, PyTorch, MONAI, scikit-learn versions); ESM Methods S4 (12-GB graphics processor)"),
     ("Methods – model", "Initialisation of model parameters, including transfer learning", f"{MC}, paragraphs 2–4 (CNN from random initialization; released FMCIB and CT-FM weights); Fig. 1c"),
     ("Methods – training", "Training details: augmentation, hyperparameters, stopping criteria, objective function",
      f"{MC}, paragraphs 2 and 4; Table 2 (full fine-tuning G5 and G9, LoRA G6, learning-rate grids); {AB}; ESM Methods S3 (Eq. S2), S4 (Eq. S3)"),
     ("Methods – training", "Method to select the final model", f"{TE} (checkpoint with highest inner-validation AUROC); {MC}, paragraph 4 (learning rate); {ST} (best frozen configuration)"),
     ("Methods – training", "Ensembling techniques", f"{TE} (fold and seed models averaged); Table 2 (footnote)"),
     ("Methods – evaluation", "Performance metrics relevant to the clinical problem; comparison with published models",
      f"{ST}; {MC}, paragraphs 4–5 (LUNA25 baseline, Brock model); Tables 3 and 5; {DI}, paragraph 2"),
     ("Methods – evaluation", "Statistical measures of significance and uncertainty; statistical software", f"{ST} (Eqs. 2–4; Holm adjustment; software versions)"),
     ("Methods – evaluation", "Robustness or sensitivity analysis", f"{ST} (secondary analyses; ESM Methods S8); {AB}; Table 4; Fig. 6; ESM Tables S6 and S11"),
     ("Methods – evaluation", "Methods for explainability or interpretability, if used", "Not used; failure examples in ESM Fig. S1"),
     ("Methods – evaluation", "Internal evaluation and differences from the training data", f"{TE}; {RPC} (cross-validation); {RWT}; Table 3; ESM Tables S5 and S10"),
     ("Methods – evaluation", "External testing data and differences, or justification of its absence",
      f"No external validation: independent testing within the NLST at participant and annotation level ({SD}, paragraph 3; {DI}, paragraph 3, first limitation)"),
     ("Methods – evaluation", "Clinical trial registration, if applicable", "Not applicable (retrospective secondary analysis; not registered)"),
     ("Results – data", "Numbers of patients, examinations and images included and excluded; flow diagram", f"{RP}; Fig. 2; Table 1"),
     ("Results – data", "Demographic and clinical characteristics of each partition", f"Table 1 (part B); {RP}"),
     ("Results – model performance", "Performance on all data partitions and subgroups with uncertainty", "Tables 3–5; Figs. 3, 4, and 6; ESM Tables S5–S11"),
     ("Results – model performance", "Diagnostic accuracy estimates with confidence intervals; ROC analysis; class imbalance",
      "Tables 3 and 5; Fig. 3 (ROC curves); ESM Table S7; class-weighted losses in ESM Methods S3–S4 (Eqs. S2–S3)"),
     ("Results – model performance", "Failure analysis of incorrectly classified cases", f"ESM Table S7 (footnote); ESM Figs. S1–S2; {RAS} (last sentence)"),
     ("Discussion", "Study limitations, including biases, statistical uncertainty and generalisability", f"{DI}, paragraph 3"),
     ("Discussion", "Implications for practice, intended use and possible clinical role", f"{DI}, paragraph 4; {CO}; Key Points – Clinical relevance"),
     ("Other information", "Where the full protocol or additional technical details can be accessed", f"ESM Methods S1–S10; code on GitHub ({DCA})"),
     ("Other information", "Availability of software, trained models and data",
      f"{DCA} – data public (NLST, LUNA25, IDC); code public on GitHub, link on the title page only (double-blind review); {E} (trained weights on request)"),
     ("Other information", "Sources of funding and role of funders; independence of authors", f"{DISC} – Funding (none)")]
d = new_doc(numbered=True, landscape=True)
para(d, f"**CLAIM 2024 checklist** – {TITLE}", single=True)
para(d, "Items abbreviated from Tejani AS et al (2024) Radiol Artif Intell 6:e240300 (Table 1); see the source for the full wording. Locations refer "
        "to section headings of the manuscript, its tables and figures, and the Electronic Supplementary Material (ESM).", size=9, single=True)
table(d, ["Section", "No", "Item (abbreviated)", "Reported in"], [[s, str(i + 1), t, l] for i, (s, t, l) in enumerate(C)], [3.6, 1.0, 9.6, 9.5], "", "", size=8)
d.save(f"{OUT}/CLAIM_2024_checklist.docx"); print("CLAIM items", len(C))
