"""Cover letter for the resubmission (out/Cover_letter.docx). Title read from manuscript_src.md; every number read from the result files
(rev_primary.json), so the letter always matches the manuscript.   ~/paper_fm/venv/bin/python build_cover.py"""
from docx.shared import Pt
from build_docx import new_doc, para, blocks, OUT, Q, G10J

TITLE = blocks["TITLE"][0].strip()
N = Q["nlst_independent"]; L = Q["luna25"]; H10 = G10J["vs_CNN_same_fraction"]["10%"]["NLST_independent"]
a = lambda r, k: f"{r[k]['auc']:.3f}"
def d(r, k):
    x = r[k]["diff_vs_CNN"]; return f"{x['d']:.3f} (95% CI {x['ci'][0]:.3f}, {x['ci'][1]:.3f})".replace("-", "−")
FM, CT = "FMCIB fully fine-tuned", "CT-FM fully fine-tuned"
d0 = new_doc(numbered=False)
for t in ["Dear Editor,",
          f"We submit the manuscript entitled “{TITLE}” for consideration as an Original Article in European Radiology "
          "(section: Imaging Informatics and Artificial Intelligence).",
          "This is a resubmission of manuscript EURA-D-26-05973, which was declined on 18 December 2026 with an invitation to submit a revised "
          "version as a new manuscript. We thank the editor and the three reviewers. A point-by-point response and a version with tracked "
          "changes are included.",
          "The reviewers asked mainly for a fair comparison. The foundation models are now fully fine-tuned under the same protocol as the compact "
          "network: the same 32-mm input, augmentation, folds, number of epochs, and three seeds, with a learning-rate grid chosen on inner "
          "validation. We added ablations of augmentation, input size, training-set size, and adaptation strategy; an established supervised "
          "comparator (the public LUNA25 baseline); analyses by annotation source and nodule size; calibration and decision curves; and a "
          "Brock comparison restricted to baseline screens. The test cohort is now described as independent testing within the NLST, not as "
          "external validation, and the conclusions are tempered.",
          f"In independent testing, the compact network reached an AUROC of {a(N, 'CNN')}; fully fine-tuned FMCIB and CT-FM reached "
          f"{a(N, FM)} and {a(N, CT)} (differences {d(N, FM)} and {d(N, CT)}). After Holm adjustment, CT-FM did not differ significantly from the compact network "
          f"and FMCIB was slightly lower, so with all training data neither foundation model brought a gain. In LUNA25 cross-validation the values were {a(L, 'CNN')}, "
          f"{a(L, FM)}, and {a(L, CT)}. With 10% of the training participants, both foundation models were better than the compact network "
          f"trained on the same participants ({a(H10, 'FMCIB 10% training')} and {a(H10, 'CT-FM 10% training')} vs {a(H10, 'CNN')} in testing). Results by annotation source and size are reported in full, including those that do not favor the "
          "compact network.",
          "The study used only public, de-identified data. The code is public; the link is on the title page to keep the review blinded. The "
          "manuscript is not under consideration elsewhere. All authors approved the submission and declare no conflicts of interest. "
          "This research was funded by Ho Chi Minh City University of Technology and Engineering, Vietnam, in 2027. An AI assistant was used to help write analysis code and to draft and edit the text, as stated in the manuscript; the "
          "authors take full responsibility for its content.",
          "Sincerely,", "Thanh-Nghia Nguyen (corresponding author), on behalf of the authors",
          "Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCMUTE), "
          "1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam. Email: nghiant@hcmute.edu.vn"]:
    p = para(d0, t); p.paragraph_format.space_after = Pt(8)
d0.save(f"{OUT}/Cover_letter.docx"); print("cover letter written:", TITLE)
