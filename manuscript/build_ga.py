"""Graphical abstract (editable PowerPoint, 16:9): design | external-test AUC chart | key message.
Chart rendered with matplotlib (paper_fm venv) to figures/GA_chart.png, slide assembled with python-pptx (pptvenv).
    ~/paper_fm/venv/bin/python build_ga.py chart && ~/paper_fm/pptvenv/bin/python build_ga.py slide"""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)

if sys.argv[1] == "chart":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = json.load(open(f"{P}/paper_stats.json"))["nlst_independent"]
    mods = [("CNN (0.21 M parameters)", "CNN", "#2a78d6", "o"), ("FMCIB frozen (184 M)", "FMCIB frozen", "#eb6834", "o"),
            ("FMCIB fine-tuned", "FMCIB fine-tuned", "#eb6834", "s"), ("CT-FM frozen (78 M)", "CT-FM frozen", "#1baf7a", "o"),
            ("CT-FM fine-tuned", "CT-FM fine-tuned", "#1baf7a", "s"), ("Nodule size only", "Size (automatic)", "#6b6b6b", "D")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (lab, k, c, mk) in enumerate(mods):
        r = R[k]; yv = len(mods) - 1 - i
        ax.plot(r["ci"], [yv, yv], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r["auc"], yv, mk, color=c, ms=11, mfc=c if mk != "s" else "white", mew=2)
        ax.text(r["ci"][1] + 0.012, yv, f"{r['auc']:.2f}", va="center", fontsize=13, color="#222222", fontweight="bold" if k == "CNN" else "normal")
    ax.set_yticks(range(len(mods))); ax.set_yticklabels([m[0] for m in mods][::-1])
    ax.set_xlim(0.6, 1.0); ax.set_xlabel("AUC (95% CI), external test")
    ax.grid(axis="x", color="#e6e6e6"); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]; ax.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig(f"{H}/figures/GA_chart.png", dpi=300, bbox_inches="tight"); print("chart ok")
else:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    INK, BLUE, GREY = RGBColor(0x22, 0x22, 0x22), RGBColor(0x1c, 0x5c, 0xab), RGBColor(0x55, 0x55, 0x55)

    def box(x, y, w, h, lines, size=16, bold_first=False, color=INK, fill=None, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        if fill is not None:
            tb.fill.solid(); tb.fill.fore_color.rgb = fill
        for i, l in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
            r = p.add_run(); r.text = l; r.font.size = Pt(size); r.font.color.rgb = color; r.font.name = "Arial"
            r.font.bold = bold_first and i == 0
            p.space_after = Pt(6)
        return tb

    box(0.4, 0.25, 12.5, 0.9, ["Small task-specific network outperforms CT foundation models for lung nodule malignancy"], size=26,
        bold_first=True, color=BLUE)
    import json; R = json.load(open(f"{P}/paper_stats.json")); ni = R["nlst_independent_n"]; I = R["nlst_independent"]
    box(0.4, 1.35, 4.0, 5.6, ["Design", "Development: LUNA25, 2120 screening participants, 6163 nodules, five-fold cross-validation, 3 seeds",
                               f"External test: {ni['participants']} NLST participants not in LUNA25, {ni['n']} nodules labelled by three expert annotation projects",
                               "Compared: compact 3D CNN trained from scratch vs FMCIB and CT-FM foundation models (frozen and fine-tuned)"],
        size=16, bold_first=True, fill=RGBColor(0xf4, 0xf4, 0xf2))
    s.shapes.add_picture(f"{H}/figures/GA_chart.png", Inches(4.6), Inches(1.35), width=Inches(5.6))
    box(10.4, 1.35, 2.6, 5.6, ["Key result", f"CNN AUC {I['CNN']['auc']:.2f} vs {I['FMCIB frozen']['auc']:.2f} (FMCIB) and {I['CT-FM frozen']['auc']:.2f} (CT-FM); p < 0.001",
                                f"Also better than the Brock model: {R['nlst_brock']['CNN']['auc']:.2f} vs {R['nlst_brock']['Brock model']['auc']:.2f}",
                                "Advantage held across nodule sizes",
                                "Fine-tuning did not help the foundation models"], size=16, bold_first=True, fill=RGBColor(0xee, 0xf4, 0xfc))
    box(0.4, 6.95, 12.5, 0.45, ["AUC, area under the receiver operating characteristic curve; CNN, convolutional neural network; NLST, National Lung Screening Trial"],
        size=11, color=GREY)
    prs.save(f"{H}/out/Graphical_abstract.pptx"); print("slide ok")
