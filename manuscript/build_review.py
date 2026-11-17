"""Review copy for co-authors (out_review/Manuscript_REVIEW.docx): the manuscript text with each figure and table placed right after
the paragraph that first cites it, and equations as images as well as editable Word equations are not shown by every viewer
(Google Drive preview, some WPS versions). Not for submission: the journal receives out/Manuscript.docx and separate figures.
    python build_review.py"""
import os, re, copy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import build_docx as B

RV = f"{B.H}/out_review"; os.makedirs(RV, exist_ok=True)
TEX = {  # same equations as omml.EQ, for the image rendering
    "threshold": r"$t_m = Q_{0.10}\,\{\, s_{m,i} : y_i = 1 \,\}$",
    "bootstrap": r"$\Delta^{(b)} = \mathrm{AUC}^{(b)}_{\mathrm{CNN}} - \mathrm{AUC}^{(b)}_{m},\quad "
                 r"p = 2\,\min\left[\frac{1}{B}\sum_{b=1}^{B} \mathbf{1}\left(\Delta^{(b)} \leq 0\right),\ "
                 r"\frac{1}{B}\sum_{b=1}^{B} \mathbf{1}\left(\Delta^{(b)} \geq 0\right)\right]$",
}


def eq_image(d, name, label):
    f = f"{RV}/eq_{name}.png"
    fig = plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, TEX[name], fontsize=13, family="serif")
    plt.rcParams["mathtext.fontset"] = "stix"; fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    w, h = Image.open(f).size
    p = d.add_paragraph(); ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(8)); ts.add_tab_stop(Cm(16), 2)  # centre tab, right tab (WD_TAB_ALIGNMENT.RIGHT = 2)
    p.paragraph_format.tab_stops[0].alignment = 1
    p.add_run("\t").add_picture(f, width=Cm(min(14.0, w / 300 * 2.54)))
    p.add_run(f"\t({label})")


def table_blocks():
    """Each table as its list of body elements (caption paragraph, table, footnote)."""
    t = B.new_doc(); B.build_tables(t); els = [e for e in t.element.body if not e.tag.endswith("sectPr")]
    out, cur = {}, None
    for e in els:
        txt = "".join(e.itertext())
        m = re.match(r"Table (\d+)", txt) if e.tag.endswith("}p") else None
        if m: cur = int(m.group(1)); out[cur] = []
        if cur: out[cur].append(e)
    return out


def figure(d, n):
    png = f"{RV}/Figure_{n}.png"
    Image.open(f"{B.H}/figures/Figure_{n}.tif").convert("RGB").save(png, dpi=(300, 300))
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(png, width=Cm(15.5))
    B.para(d, B.CAPTIONS[n - 1], size=10, single=True).paragraph_format.space_after = Pt(12)


if __name__ == "__main__":
    d = B.new_doc(); TB = table_blocks(); placed_t, placed_f = set(), set()
    B.para(d, "Review copy: figures and tables are placed where they are first cited. The journal receives Manuscript.docx with "
              "separate figure files.", size=9, single=True)
    B.para(d, B.blocks["TITLE"][0], bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    B.heading(d, "Abstract", 1)
    for l in [l for l in B.blocks["ABSTRACT"] if l.strip()]: B.para(d, l)
    B.heading(d, "Key Points", 1)
    for l in [l for l in B.blocks["KEYPOINTS"] if l.strip()]: B.para(d, l)
    B.heading(d, "Keywords", 1); B.para(d, B.blocks["KEYWORDS"][0].strip())
    B.heading(d, "Abbreviations", 1); B.para(d, B.blocks["ABBREV"][0].strip())
    for l in B.body:
        if l.startswith("# "): B.heading(d, l[2:], 1); continue
        if l.startswith("## "): B.heading(d, l[3:], 2); continue
        if l.startswith("@EQ "): _, name, lab = l.split(); eq_image(d, name, lab); continue
        if not l.strip(): continue
        B.para(d, l, indent=not l.startswith("where "))
        # floats first cited in this paragraph ("Fig. 2b", "Figs. 2–3", "Table 3", "Tables 2–4"; not ESM tables)
        txt = re.sub(r"ESM Tables? S\d+", "", l)
        for m in re.finditer(r"\bFig\. (\d)", txt):
            n = int(m.group(1))
            if n not in placed_f: figure(d, n); placed_f.add(n)
        for m in re.finditer(r"\bTables? (\d)(?:[–-](\d))?", txt):
            for n in range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1):
                if n in TB and n not in placed_t:
                    for e in TB[n]: d.element.body.find(B.qn("w:sectPr")).addprevious(copy.deepcopy(e))
                    placed_t.add(n)
    B.heading(d, "References", 1)
    for i, r in enumerate(B.REFS, 1):
        p = B.para(d, f"{i}. {r}", size=11); p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.first_line_indent = Cm(-0.75); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    out = f"{RV}/Manuscript_REVIEW.docx"; d.save(out)
    print("saved", out, "| figures placed", sorted(placed_f), "| tables placed", sorted(placed_t))
