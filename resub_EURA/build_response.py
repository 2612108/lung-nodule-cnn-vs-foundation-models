"""Response to reviewers (out/Response_to_reviewers.docx) from response_to_reviewers.md; numbers filled from the same result files.
    ~/paper_fm/venv/bin/python build_response.py"""
import re
from docx.shared import Pt, Cm
from build_docx import new_doc, para, heading, placeholder, OUT, H
src = re.sub(r"\{\{(.+?)\}\}", placeholder, open(f"{H}/response_to_reviewers.md").read())
d = new_doc(); pending = re.findall(r"\[\[(.+?)\]\]", src)
for l in src.splitlines():
    if not l.strip(): continue
    if l.startswith("@TITLE "): para(d, l[7:], bold=True, size=14); continue
    if l.startswith("# "): heading(d, l[2:], 1); continue
    if l.startswith("> "):
        p = para(d, "*" + l[2:].replace("*", "") + "*"); p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.space_before = Pt(10); continue
    para(d, l)
d.save(f"{OUT}/Response_to_reviewers.docx"); print("response written; pending:", len(pending))
