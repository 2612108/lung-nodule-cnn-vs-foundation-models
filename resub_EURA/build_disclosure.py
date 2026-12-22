"""Disclosure paragraph for the resubmission: the filled official template of the first submission (manuscript/out) with the
AI-use sentence updated to name the tool version. Writes out/Disclosure_paragraph.docx only.
    ~/paper_fm/venv/bin/python build_disclosure.py"""
import docx
from build_docx import OUT, P, VERSION, FUND
d = docx.Document(f"{P}/manuscript/out/Disclosure_paragraph.docx")
old = "An AI assistant (Claude, Anthropic) was used to help write analysis code and to draft and edit the manuscript;"
new = f"{VERSION} was used to write and check analysis code, to draft and edit the manuscript, and to check references;"
n = 0
for p in d.paragraphs:
    if old in p.text:
        for r in p.runs:
            if old in r.text: r.text = r.text.replace(old, new); n += 1
        if n == 0:  # sentence split across runs: rewrite the paragraph text in the first run
            t = p.text.replace(old, new); [setattr(r, "text", "") for r in p.runs[1:]]; p.runs[0].text = t; n = 1
assert n, "AI sentence not found"
m = 0
for p in d.paragraphs:
    if "has not received any funding" in p.text: [setattr(r, "text", "") for r in p.runs[1:]]; p.runs[0].text = FUND; m = 1
assert m, "funding sentence not found"
d.save(f"{OUT}/Disclosure_paragraph.docx"); print("disclosure written")
