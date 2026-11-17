"""STARD 2015 (item text from Bossuyt et al, BMJ 2015, Table 1, via Europe PMC PMC4623764) and CLAIM 2024 (items abbreviated from
Tejani et al, Radiol Artif Intell 2024, Table 1, PMC11304031) with the location of each item in the manuscript.
    python build_checklists.py -> out/STARD_2015_checklist.docx, out/CLAIM_2024_checklist.docx"""
import re, os
from build_docx import new_doc, para, table, OUT

SM = "Methods – Study design and data"; IT = "Methods – Index tests"; TE = "Methods – Training and evaluation protocol"; ST = "Methods – Statistical analysis"
RP = "Results – Participants"; RC = "Results – Cross-validation on LUNA25"; RE = "Results – External testing on NLST"; DI = "Discussion"

# ---------------- STARD 2015 ----------------
X = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmpl/STARD2015_PMC4623764.xml"), encoding="utf8").read()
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
    "1": "Title (\"screening CT\"); Abstract – AUC, sensitivity/specificity", "2": "Abstract (structured)",
    "3": "Introduction, paragraphs 1–2 (intended use: malignancy estimation of screen-detected nodules)", "4": "Introduction, paragraph 3",
    "5": f"{SM}, sentence 1 (retrospective)", "6": f"{SM}, paragraphs 2–3 (inclusion/exclusion; Fig. 1)",
    "7": f"{SM}, paragraphs 2–3 (LUNA25 participants; expert annotations in IDC)", "8": f"{SM}, paragraph 2 (NLST, 33 centres, 2002–2004; data retrieved October 2026)",
    "9": f"{SM} – all eligible annotations (convenience series defined by public annotation availability); Discussion, limitations",
    "10a": f"{IT}; {TE}; ESM Methods S1–S7 (Eqs. S1–S5)", "10b": f"{SM}, paragraph 3 (NLST outcome record); ESM Methods S1 (annotation rules)",
    "11": f"{SM}, paragraph 3; Discussion, limitations (fifth)", "12a": f"{TE}, Eq. 1 (threshold for 90% sensitivity, prespecified); AUC threshold-free",
    "12b": f"{SM}, paragraph 3 (malignant / benign definitions)", "13a": f"{TE} – index tests are automated and received only the image crop; no clinical information",
    "13b": f"{SM} – reference standard from trial records and annotations made before and independently of this study",
    "14": f"{ST} (Eq. 2)", "15": f"{SM}, paragraph 3 (lesions without reference standard excluded; Fig. 1)", "16": f"{SM}; Fig. 1 (no missing index test results)",
    "17": f"{ST}, Eqs. 1–2 (prespecified subgroups: LIDC-protocol subset, size strata, overlap, pre-diagnostic; exploratory: ESM)",
    "18": f"{ST} – no a priori sample size; all available participants used; precision given by 95% CIs",
    "19": "Fig. 1", "20": f"{RP}; Table 1", "21a": "Table 1 (diameter of malignant nodules); Fig. 3; ESM Table S4",
    "21b": "Table 1 (benign nodules); not applicable beyond benign/malignant", "22": f"{SM} – reference standard from NLST follow-up after the screening examination; pre-diagnostic locations analysed separately",
    "23": "ESM Table S8 (cross-tabulation at the transferred threshold)", "24": f"{RC}; {RE}; Results – Comparison with the Brock model; Tables 2–4",
    "25": "Not applicable (retrospective analysis of existing images)", "26": f"{DI}, paragraph 3", "27": f"{DI}, paragraphs 1 and 4",
    "28": "NLST: ClinicalTrials.gov NCT00047385 (" + SM + "); this secondary analysis was not registered", "29": "No separate protocol; methods fully described in the manuscript and ESM",
    "30": "Disclosure paragraph – Funding (none)"}
d = new_doc(numbered=True, landscape=True)
para(d, "**STARD 2015 checklist** – Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT", single=True)
para(d, "Item text from Bossuyt PM et al (2015) BMJ 351:h5527 (Table 1). Locations refer to section headings of the manuscript; line numbers are "
        "added by the submission system.", size=9, single=True)
table(d, ["Section and topic", "No", "Item", "Reported in"], [[s, n, t, LOC.get(n, "")] for s, n, t in items], [3.2, 1.0, 10.5, 9.0], "", "", size=8)
d.save(f"{OUT}/STARD_2015_checklist.docx"); print("STARD items", len(items), "missing loc", [n for _, n, _ in items if n not in LOC])

# ---------------- CLAIM 2024 ----------------
C = [("Title or abstract", "Identification as a study of AI methodology, specifying the category of technology used", "Title; Abstract (CNN, foundation models)"),
     ("Abstract", "Structured summary of design, data, partitions, statistics, outcomes and availability of software, data and models", "Abstract; Disclosure – data availability"),
     ("Introduction", "Scientific and clinical background, current practice, rationale and intended role of the AI approach", "Introduction, paragraphs 1–2"),
     ("Introduction", "Study aims, objectives and hypotheses", "Introduction, paragraph 3"),
     ("Methods – study design", "Prospective or retrospective study", f"{SM}, sentence 1"),
     ("Methods – study design", "Study goal, intended use, prediction target and type of modelling", f"Introduction; {IT}"),
     ("Methods – data", "Data sources, including public data, and how well they match the intended population", f"{SM}, paragraphs 2–3"),
     ("Methods – data", "Inclusion and exclusion criteria; how eligible cases were identified and selected", f"{SM}; Fig. 1"),
     ("Methods – data", "Data pre-processing steps, software and settings", f"{SM} (block extraction); {IT}; ESM Methods S2 (Eq. S1)"),
     ("Methods – data", "Selection of data subsets, if applicable", f"{SM} (pre-diagnostic locations, overlap participants analysed separately)"),
     ("Methods – data", "De-identification methods and regulatory compliance", f"{SM}, sentence 1 (public de-identified data); Disclosure"),
     ("Methods – data", "Handling of missing data", f"{SM}; Fig. 1 (lesions not locatable or without reference standard excluded)"),
     ("Methods – data", "Image acquisition protocol", f"{SM} – NLST low-dose CT protocol (ref. NLST); native series used, resampled to 1 mm"),
     ("Methods – reference standard", "Definition of the reference standard in replicable detail", f"{SM}, paragraph 3"),
     ("Methods – reference standard", "Rationale for the reference standard and its limitations", f"{SM}; {DI} (fifth limitation)"),
     ("Methods – reference standard", "Source of annotations; number and qualifications of annotators", f"{SM}, paragraph 3 (NLST-Sybil, NLSTSeg, four radiologists per scan for LIDC-annot-NLST501)"),
     ("Methods – reference standard", "Annotation methods for the test set, tools and versions", f"{SM} (public DICOM SR/SEG annotations from IDC v25; NLST-Sybil, NLSTSeg and LIDC-annot-NLST501 dataset references)"),
     ("Methods – reference standard", "Inter- and intrarater variability and resolution of discrepancies", f"{SM} – LIDC-protocol reader marks grouped within 10 mm; duplicates across collections merged"),
     ("Methods – data partitions", "How data were assigned to training, validation and test partitions; proportions", TE),
     ("Methods – data partitions", "Level at which partitions are disjoint", f"{TE} (participant level); external cohort excludes LUNA25 participants"),
     ("Methods – testing data", "Size of the test set and how it was determined", f"{RP}; Fig. 1; {ST} (no a priori sample size)"),
     ("Methods – model", "Detailed model description or reference, with modifications", f"{IT}; ESM Methods S4–S6"),
     ("Methods – model", "Software libraries, frameworks, packages and hardware", f"{ST} (versions); {IT} (graphics processor)"),
     ("Methods – model", "Initialisation of model parameters, including transfer learning", f"{IT} (random initialisation; released FMCIB/CT-FM weights)"),
     ("Methods – training", "Training details: augmentation, hyperparameters, stopping criteria, objective function", f"{IT}; ESM Methods S4 (Eq. S3), S6 (Eq. S4)"),
     ("Methods – training", "Method to select the final model", f"{TE} (inner-validation AUC)"),
     ("Methods – training", "Ensembling techniques", f"{TE}; ESM Methods S7 (Eq. S5)"),
     ("Methods – evaluation", "Performance metrics relevant to the clinical problem; comparison with published models", f"{ST}; {IT} (Brock model); Table 4; {DI}, paragraph 2"),
     ("Methods – evaluation", "Statistical measures of significance and uncertainty; statistical software", ST),
     ("Methods – evaluation", "Robustness or sensitivity analysis", f"{ST} (three seeds; subgroups); Table 2"),
     ("Methods – evaluation", "Methods for explainability or interpretability, if used", "Not used; failure examples in ESM Fig. S1"),
     ("Methods – evaluation", "Internal evaluation and differences from the training data", f"{TE}; {RC}"),
     ("Methods – evaluation", "External testing data and differences, or justification of its absence", f"{SM}, paragraph 3; {DI} (first limitation)"),
     ("Methods – evaluation", "Clinical trial registration, if applicable", f"NLST NCT00047385 ({SM}); not applicable to this analysis"),
     ("Results – data", "Numbers of patients, examinations and images included and excluded; flow diagram", f"{RP}; Fig. 1"),
     ("Results – data", "Demographic and clinical characteristics of each partition", "Table 1"),
     ("Results – model performance", "Performance on all data partitions and subgroups with uncertainty", "Tables 2–4; Fig. 3; ESM Tables S1–S4"),
     ("Results – model performance", "Diagnostic accuracy estimates with confidence intervals; ROC analysis; class imbalance", "Tables 2–4; Fig. 2"),
     ("Results – model performance", "Failure analysis of incorrectly classified cases", "ESM Table S8; ESM Fig. S1"),
     ("Discussion", "Study limitations, including biases, statistical uncertainty and generalisability", f"{DI}, paragraph 3"),
     ("Discussion", "Implications for practice, intended use and possible clinical role", f"{DI}, paragraphs 1 and 4"),
     ("Other information", "Where the full protocol or additional technical details can be accessed", "ESM Methods S1–S10"),
     ("Other information", "Availability of software, trained models and data", "Disclosure – data are public (IDC, LUNA25); code and models from the corresponding author on reasonable request"),
     ("Other information", "Sources of funding and role of funders; independence of authors", "Disclosure – Funding (none)")]
d = new_doc(numbered=True, landscape=True)
para(d, "**CLAIM 2024 checklist** – Compact task-specific network versus CT foundation models for lung nodule malignancy at screening CT", single=True)
para(d, "Items abbreviated from Tejani AS et al (2024) Radiol Artif Intell 6:e240300 (Table 1); see the source for the full wording. Locations refer "
        "to section headings of the manuscript.", size=9, single=True)
table(d, ["Section", "No", "Item (abbreviated)", "Reported in"], [[s, str(i + 1), t, l] for i, (s, t, l) in enumerate(C)], [3.6, 1.0, 9.6, 9.5], "", "", size=8)
d.save(f"{OUT}/CLAIM_2024_checklist.docx"); print("CLAIM items", len(C))
