"""Graphical abstract for the resubmission (editable PowerPoint 16:9): design | NLST AUROC chart (all nodules and same-reader subset) | key
message. Every number is read from the result files. Key-message text is in KEY below (edit after results change).
    ~/paper_fm/venv/bin/python build_ga.py chart && ~/paper_fm/pptvenv/bin/python build_ga.py slide"""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.expanduser("~/paper_fm/revision_EURA/results")
Q = json.load(open(f"{RES}/rev_primary.json")); F = json.load(open(f"{RES}/rev_gpu_G3G8.json"))
N, LP = Q["nlst_independent"], Q["lidc_protocol"]; G8 = F["NLST_ref_CNN"]["G8b LUNA25 baseline retrained"]
MODS = [("Compact CNN (0.21 M)", N["CNN"], LP["CNN"], "#2a78d6", "o"),
        ("FMCIB, full fine-tuning (184 M)", N["FMCIB fully fine-tuned"], LP["FMCIB fully fine-tuned"], "#d9622b", "s"),
        ("CT-FM, full fine-tuning (78 M)", N["CT-FM fully fine-tuned"], LP["CT-FM fully fine-tuned"], "#1a8a5f", "^"),
        ("LUNA25 baseline (12 M)", G8, None, "#7a4fa0", "D"),
        ("Nodule size only", N["Size (automatic)"], LP["Size (automatic)"], "#6b6b6b", "v")]

if sys.argv[1] == "chart":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 6.4), sharey=True)
    for j, (ax, title) in enumerate(zip(axs, ["All test nodules", "Same readers for both classes"])):
        for i, (lab, a, b, c, mk) in enumerate(MODS):
            r = a if j == 0 else b
            if r is None: continue
            yv = len(MODS) - 1 - i
            ax.plot(r["ci"], [yv, yv], color=c, lw=2.5, solid_capstyle="round")
            ax.plot(r["auc"], yv, mk, color=c, ms=13, mfc="white" if i else c, mew=2)
            ax.text(r["ci"][1] + 0.01, yv, f"{r['auc']:.2f}", va="center", fontsize=14, color="#222222")
        ax.set_xlim(0.5, 1.03); ax.set_title(title, fontsize=15); ax.set_xlabel("AUROC (95% CI)")
        ax.grid(axis="x", color="#e6e6e6"); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(MODS))); axs[0].set_yticklabels([m[0] for m in MODS][::-1])
    fig.tight_layout(); os.makedirs(f"{H}/figures", exist_ok=True); fig.savefig(f"{H}/figures/GA_chart.png", dpi=300, bbox_inches="tight"); print("chart ok")
else:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    INK, BLUE, GREY = RGBColor(0x22, 0x22, 0x22), RGBColor(0x1c, 0x5c, 0xab), RGBColor(0x55, 0x55, 0x55)

    def box(x, y, w, h, lines, size=15, bold_first=False, color=INK, fill=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        if fill is not None: tb.fill.solid(); tb.fill.fore_color.rgb = fill
        for i, l in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.LEFT
            r = p.add_run(); r.text = l; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Arial"; r.font.bold = bold_first and i == 0
            p.space_after = Pt(6)
        return tb
    ni = N; lpn = LP
    KEY = json.load(open(f"{H}/ga_text.json"))
    box(0.4, 0.25, 12.5, 0.9, [KEY["headline"]], size=24, bold_first=True, color=BLUE)
    box(0.4, 1.3, 3.2, 5.6, ["Design", "Train: LUNA25 (2120 screening participants), 5-fold cross-validation, 3 seeds",
                              "Test: NLST participants not in LUNA25 (independent, same trial)",
                              "Foundation models fully fine-tuned under the CNN protocol: same 32-mm input, augmentation, epochs and seeds"],
        size=14, bold_first=True, fill=RGBColor(0xf4, 0xf4, 0xf2))
    s.shapes.add_picture(f"{H}/figures/GA_chart.png", Inches(3.75), Inches(1.45), width=Inches(6.9))
    box(10.8, 1.3, 2.2, 5.6, ["Key result"] + KEY["points"], size=14, bold_first=True, fill=RGBColor(0xee, 0xf4, 0xfc))
    box(0.4, 6.95, 12.5, 0.45, ["AUROC, area under the receiver operating characteristic curve; CNN, convolutional neural network; "
                                "M, million parameters; NLST, National Lung Screening Trial"], size=11, color=GREY)
    prs.save(f"{H}/out/Graphical_abstract.pptx"); print("slide ok")
