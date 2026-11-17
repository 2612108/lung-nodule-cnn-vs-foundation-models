# COMPLIANCE – European Radiology, Original Article (checked 27/10/2026)

Sources read: *Eur Radiol Manuscript Requirements, Edition 2.1 (April 2025)* (full PDF); journals.myesr.org/eur-radiol/for-authors/article-types (Original Article); journals.myesr.org/eur-radiol/for-authors/mandatory-files; Disclosure Paragraph template (docx, from the authors).

| # | Requirement | Status | Where / value |
|---|---|---|---|
| 1 | Word files only (no LaTeX/PDF) | ✅ | out/*.docx |
| 2 | Title ≤ 15 words, body part/disease/technique, no uncommon abbreviations | ✅ | 14 words; only "CT" |
| 3 | Title page: title, authors, affiliations, email + contact of corresponding author; no running title | ✅ | Title_page.docx (postal address, ORCID, emails) |
| 4 | Main document blinded (no author names) | ✅ | Manuscript.docx |
| 5 | Abstract ≤ 250 words, structured: Objectives / Materials and methods / Results / Conclusion | ✅ | 249 words (Word-style count; revised 29/10 after advisor comments) |
| 6 | Abstract Results first sentence: number, sex, mean age ± SD | ✅ | 2120 (62.3 ± 5.1, 1211 men); 646 (62.7 ± 5.3, 400 men) |
| 7 | Abstract: CIs and p values for comparisons; conclusion only from results | ✅ | |
| 8 | Key Points: Question (20–25 w), Findings (20–25 w), Clinical relevance (≤ 40 w); no uncommon abbreviations; no hedging | ✅ | 25 / 21 / 32 words; abbreviations spelled out |
| 9 | Keywords 3–5 (MeSH-like: body part, disease, modality, problem) | ✅ | 5 MeSH terms, each used in the text: Pulmonary nodules; Deep learning; Tomography, X-ray computed; Mass screening; Early detection of cancer |
| 10 | Abbreviation list after key points | ✅ | |
| 11 | Main text ≤ 3000 words (intro–discussion) | ✅ | 2991 (Word-style count, incl. headings, 2 equations and the new Conclusion section) |
| 12 | Introduction ≤ 400 words, short paragraphs, no general disease statements | ✅ | 354 words |
| 13 | Methods first sentence: IRB + informed consent | ✅ | "not required … public de-identified"; confirmed by advisor (guarantor) |
| 14 | Retrospective/prospective; date ranges; retrieval method; inclusion/exclusion; index test + reference standard; statistics | ✅ | Study design and data; Index tests; Statistical analysis |
| 15 | Instruments with trade name (manufacturer), no country | ✅ | "T400, 4 GB; NVIDIA" |
| 16 | Reporting guideline: STARD (diagnostic accuracy) + CLAIM (AI) | ✅ | STARD_2015_checklist.docx (item text from BMJ 2015 Table 1), CLAIM_2024_checklist.docx (items abbreviated from Tejani 2024) with locations |
| 17 | Results first sentence = final cohort; Fig. 1 = flowchart; demographics table | ✅ | Fig. 1, Table 1 |
| 18 | Report all analyses incl. non-significant | ✅ | overlap cohort (p = 0.34), Siamese vs late fusion (p = 0.50), clinical null |
| 19 | Discussion: 4 paragraphs (summary / literature / limitations / conclusion) | ✅ | |
| 20 | p-value format: italic p, spaces, leading zero, 2 decimals (3 near 0.05 / small) | ✅ | automatic formatter |
| 21 | Figures ≤ 6, tables ≤ 5 | ✅ | 3 figures (Fig. 2 has 4 panels), 4 tables |
| 22 | Figure files separate; no figure number in the file; captions in main document; panels a, b, c bold in captions | ✅ | Figure_1–3 (.tif 1200 dpi line art, .eps vector); width ≤ 17.4 cm |
| 23 | Captions explain all abbreviations and symbols | ✅ | |
| 24 | Tables: title, footnotes define abbreviations, no vertical lines, no colour | ✅ | also Tables.docx separately |
| 25 | References: published/accepted with DOI; numbered [n] in order; Eur Radiol style (≤ 6 authors all, else 3 + et al) | ⚠️ | 53 refs, all DOIs resolved via doi.org; CT-FM is only an arXiv preprint (checked 27/10/2026, no journal version); cited together with the peer-reviewed Lighter paper (J Open Source Softw 2025, DOI 10.21105/joss.08101) that releases it |
| 26 | References mostly recent | ✅ | 33/53 from 2022–2027 |
| 27 | Disclosure Paragraph (official template) | ✅ | Disclosure_paragraph.docx |
| 28 | Graphical abstract (editable PowerPoint) | ✅ | Graphical_abstract.pptx – **not visually rendered here (no LibreOffice); check in PowerPoint** |
| 29 | ESM for supplementary tables | ✅ | ESM.docx (Methods S1–S6, Tables S1–S6) |
| 30 | AI use disclosed (Springer Nature policy: in Methods) | ✅ | Methods (last sentence of Statistics) + Acknowledgements |
| 31 | One spelling variant (British) | ✅ | British ("randomised", "tumour", "centre") – re-check during proofreading |
| 32 | Cover letter with current title | ✅ | Cover_letter.docx (title pulled from source) |
| 33 | Overlap with own work | ✅ | ICISN paper under review, not accepted → not declared; **declare if accepted before/during review** |

Not verified here: visual rendering of the .docx/.pptx files (no LibreOffice on the server); journal section name "Imaging Informatics and Artificial Intelligence" in the cover letter (check in Editorial Manager); Clarivate JCR entry (ESR announcement: IF 2025 = 6.0, Q1).

## Data-quality correction (27/10/2026)
Failure analysis (CLAIM item 39) showed that 402 NLST-Sybil "cancer" boxes lie on screening examinations before the year of diagnosis
(Sybil marks where a future cancer arises; 34% had no solid lesion at the box centre). They are now excluded from the primary cohort and
analysed separately (ESM Table S3). Primary cohort: 646 participants, 2381 nodules, 509 malignant. Conclusions unchanged (CNN 0.949 vs FMCIB 0.903).

## Equations (27/10/2026)
Native Word equations (Office Math, editable with Word's equation tool, as required): main text Eq. 1 (threshold at 90% sensitivity) and Eq. 2
(paired bootstrap difference and p value); ESM Eqs. S1–S8 (intensity mapping, automatic size, losses, ensembling, growth rate, late fusion, Siamese model).
All .docx files pass OOXML schema validation (docx skill validate.py). Visual rendering in Word not checked on the server.

## Clinical comparator added (27/10/2026)
Brock (PanCan) model, full model with spiculation, computed for external nodules linked to the NLST radiologist record (nlst_ctab code 51) by
slice of greatest diameter (lung-side agreement 94%). Independent cohort, 477 nodules (308 malignant): CNN 0.924 vs Brock 0.887 (p = 0.003);
FMCIB frozen 0.886 = Brock (p = 0.99); radiologist diameter 0.873. Family history not public → set to 0 (stated as limitation). Table 4, Fig. 2d,
ESM Methods S9 and Table S9 (coefficients). Limitations rewritten: "internal–external validation" stated explicitly.

## Revision 29/10/2026 (advisor comments)
See Tra_loi_gop_y_thay.docx: objectives/novelty/external testing in abstract, keywords, 'Two such foundation models', LUNA25 references explained, reference-standard details moved to ESM Methods S1 (ESM renumbered, S8 gap fixed), separate Conclusion section, abbreviations written out in every caption, ESM Table S1 cited, review copy with inline figures/tables and image equations.
Advisor (29/10): figures and tables embedded in Manuscript.docx after first citation (tables scaled to 16 cm); separate figure files still uploaded. Tables.docx kept as an optional separate file.
