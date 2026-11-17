"""Cover letter (out/Cover_letter.docx); title read from manuscript_src.md so it always matches the manuscript."""
from docx.shared import Pt
from build_docx import new_doc, para, blocks, OUT, R

TITLE = blocks["TITLE"][0].strip(); ni = R["nlst_independent_n"]
d = new_doc(numbered=False)
for t in ["Dear Editor,",
          f"We submit the manuscript entitled “{TITLE}” for consideration as an Original Article in European Radiology "
          "(section: Imaging Informatics and Artificial Intelligence).",
          "CT foundation models are increasingly proposed as general starting points for imaging tasks with limited labels. We compared a compact "
          "three-dimensional convolutional network (0.21 million parameters), trained from scratch, with two public CT foundation models, FMCIB "
          "and CT-FM, used frozen and partially fine-tuned, for malignancy estimation of screen-detected lung nodules. All models were developed "
          "with identical participant-level cross-validation and three training seeds on the LUNA25 dataset and then applied unchanged to "
          f"{ni['participants']} National Lung Screening Trial participants absent from LUNA25, whose {ni['n']} nodules were labelled by three "
          "independent expert annotation projects.",
          f"The compact network outperformed both foundation models in cross-validation and in external testing (AUC "
          f"{R['nlst_independent']['CNN']['auc']:.3f} versus {R['nlst_independent']['FMCIB frozen']['auc']:.3f} and "
          f"{R['nlst_independent']['CT-FM frozen']['auc']:.3f}), and the advantage held across nodule size strata and in nodules marked by the "
          f"same readers. In nodules recorded by NLST radiologists, the network also exceeded the Brock model (AUC {R['nlst_brock']['CNN']['auc']:.3f} "
          f"versus {R['nlst_brock']['Brock model']['auc']:.3f}). Fine-tuning did not improve the foundation models. These results are relevant to radiologists and screening programmes "
          "choosing between large general-purpose models and small task-specific models for nodule risk estimation.",
          "The study used only public, de-identified data. The manuscript has not been published and is not under consideration elsewhere. All "
          "authors approved the submission and declare no conflicts of interest and no funding. An AI assistant was used to help write analysis code "
          "and to draft and edit the text, as stated in the manuscript; the authors take full responsibility for its content.",
          "Sincerely,", "Thanh-Nghia Nguyen (corresponding author), on behalf of the authors",
          "Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCMUTE), "
          "1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam. Email: nghiant@hcmute.edu.vn"]:
    p = para(d, t); p.paragraph_format.space_after = Pt(8)
d.save(f"{OUT}/Cover_letter.docx"); print("cover letter written:", TITLE)
