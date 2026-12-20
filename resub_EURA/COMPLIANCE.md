# COMPLIANCE – European Radiology, Original Article, RESUBMISSION as a new manuscript (checked 20/12/2026)

Previous manuscript: EURA-D-26-05973 (rejected 18/12/2026 with invitation to resubmit as new). Limits re-read on
journals.myesr.org/eur-radiol/for-authors (Original Article) on 20/12/2026. The first-submission checklist is kept in
`../manuscript/COMPLIANCE.md` (frozen).

| # | Requirement | Status | Where / value |
|---|---|---|---|
| 1 | Word files; figures as separate TIFF/EPS | ✅ | out/*.docx; out/Figure_1–6.{tif,eps} (Fig. 5 is a 300-dpi raster copied from the C4 output, see note) |
| 2 | Title ≤ 15 words | ✅ | 14 words |
| 3 | Title page separate, main document blinded | ✅ | out/Title_page.docx; out/Manuscript.docx |
| 4 | Abstract ≤ 250 words, Objectives / Materials and methods / Results / Conclusion | ✅ | 246 words (build_docx.py count) |
| 5 | Abstract Results first sentence: number, sex, mean age ± SD | ✅ | 646 participants, 400 men, 62.7 ± 5.3 |
| 6 | Key Points: Question 20–25, Findings 20–25, Clinical relevance ≤ 40 words; no hedging | ✅ | 23 / 24 / 37 words |
| 7 | Keywords 3–5 MeSH | ✅ | 5 (reviewer 4 minor 3) |
| 8 | Main text ≤ 3000 words (Introduction–Discussion) | ✅ | ~2940 incl. Conclusion, excluding pending [[...]] growth; recount after placeholders are filled |
| 9 | Introduction ≤ 400 words | ✅ | 263 |
| 10 | Discussion in 4 paragraphs | ✅ | summary / literature + architecture / limitations / implications |
| 11 | Figures ≤ 6, tables ≤ 5 | ✅ | 6 figures, 5 tables; ESM: 13 tables, 3 figures |
| 12 | Captions and table footnotes define all abbreviations | ✅ | |
| 13 | References with DOI, numbered [n] by first citation | ✅ | 42 refs, all DOIs checked on Crossref (35) or DataCite (7) 20/12/2026; no arXiv; ≥ 5 Eur Radiol refs (6) |
| 14 | Equations as native Word equations | ✅ | Manuscript Eqs. 1–4 (4 oMath), ESM Eqs. S1–S8 (8 oMath) |
| 15 | Headed Conclusion; AI-use declaration with tool version | ✅ | "Conclusion"; "Use of artificial intelligence tools" (Claude Opus 5.5, Anthropic); also Disclosure_paragraph.docx |
| 16 | Disclosure Paragraph (official template) | ✅ | out/Disclosure_paragraph.docx (template of the first submission, AI sentence updated) |
| 17 | Previous MS number + response file | ✅ | out/Response_to_reviewers.docx (cover note names EURA-D-26-05973) |
| 18 | Track-changes version + clean version | ❌ | clean = out/Manuscript.docx; tracked version NOT produced (text fully rewritten; make by Word Compare against ../manuscript/out/Manuscript.docx) |
| 19 | Graphical abstract (mandatory at revision) | ❌ | not updated for the resubmission (old ../manuscript/out/Graphical_abstract.pptx says "external") |
| 20 | One spelling variant | ✅ | US English throughout the new text (first submission was British) |
| 21 | STARD / CLAIM checklists | ⚠️ | old checklists in ../manuscript/out refer to old section names; regenerate before upload |

Pending results are marked [[...]] (yellow highlight) in Manuscript, ESM, and Response; build_docx.py prints the list.
