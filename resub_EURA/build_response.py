"""Response to reviewers (out/Response_to_reviewers.docx) in the group letter format:
Calibri 11, green bold concern titles, verbatim comment, Author response / Author action, rule between concerns.
Numbers are filled from the result files.   ~/paper_fm/venv/bin/python build_response.py"""
import re
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from build_docx import new_doc, runs, placeholder, OUT, H
src = re.sub(r"\{\{(.+?)\}\}", placeholder, open(f"{H}/response_to_reviewers.md").read())
d = new_doc(); st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
for a in ("w:eastAsia", "w:hAnsi", "w:cs"): st.element.rPr.rFonts.set(qn(a), "Calibri")
st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE; st.paragraph_format.space_after = Pt(8)
for s in d.sections: s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
GREEN = RGBColor(0, 0x80, 0)


def lab(label, text):
    p = d.add_paragraph(); p.add_run(label + " ").bold = True; return runs(p, text)


def rule(p):
    b = OxmlElement("w:pBdr"); e = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "8"), ("space", "6"), ("color", "auto")): e.set(qn("w:" + k), v)
    b.append(e); p._p.get_or_add_pPr().insert_element_before(b, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:jc", "w:rPr")


n = 0; first = True
for l in src.splitlines():
    if not l.strip(): continue
    if l == "@PAGE": d.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE); continue
    if l == "@GAP": d.add_paragraph(); continue
    if l.startswith("@INFO "): a, b = l[6:].split("|", 1); lab(a, b.strip()).alignment = WD_ALIGN_PARAGRAPH.LEFT; continue
    if l.startswith("@C "):
        p = d.add_paragraph(); r = p.add_run(l[3:]); r.bold = True; r.font.color.rgb = GREEN
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(0 if first else 22); first = False; n += 1; continue
    if l.startswith("> "): d.add_paragraph().add_run(l[2:]); continue
    if l.startswith("@R "): lab("Author response:", l[3:]); continue
    if l.startswith("@A "): lab("Author action:", l[3:]); continue
    if l.startswith("@L "): p = d.paragraphs[-1]; r = p.add_run(" Location: " + l[3:]); r.italic = True; rule(p); continue
    if l.startswith("- "):
        p = runs(d.add_paragraph(), "•\t" + l[2:]); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.5)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8)); p.paragraph_format.space_after = Pt(4); continue
    runs(d.add_paragraph(), l)
d.save(f"{OUT}/Response_to_reviewers.docx"); print("response written; concerns:", n, "pending:", len(re.findall(r"\[\[", src)))
