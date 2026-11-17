"""Build the European Radiology submission files from manuscript_src.md + paper_stats.json + refs.py:
  out/Manuscript.docx (blinded: title, abstract, key points, keywords, abbreviations, main text, references, tables, figure captions)
  out/Title_page.docx, out/Tables.docx, out/Figure_1..3.tif (copied), word counts printed.
    python build_docx.py"""
import os, re, json, shutil, copy
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import refs
from omml import eq_paragraph, EQ

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); OUT = f"{H}/out"; os.makedirs(OUT, exist_ok=True)
R = json.load(open(f"{P}/paper_stats.json"))
SRC = open(f"{H}/manuscript_src.md").read()


# ---------------- number formatting ----------------
def f3(x): return f"{x:.3f}".replace("-", "−")
def pfmt(p):
    if p < 0.001: return "*p* < 0.001"
    if p < 0.01: return f"*p* = {p:.3f}"
    if 0.045 <= p <= 0.055: return f"*p* = {p:.3f}"
    return f"*p* = {p:.2f}"
def ci(c): return f"95% CI: {f3(c[0])}, {f3(c[1])}"
def pct(x): return f"{100 * x:.1f}%"


def placeholder(m):
    kind, *a = m.group(1).split(":")
    if kind in ("v", "v1", "v0", "pc"):
        x = R
        for part in a[0].split("."): x = x[part]
        return {"v1": f"{x:.1f}" if kind == "v1" else "", "v0": f"{x:.0f}", "pc": f"{100 * x:.0f}%"}.get(kind) or str(x)
    if kind == "pv":
        return pfmt(R[a[0]][a[1]]["diff_vs_CNN"]["p"])
    if kind == "dB":
        d = R[a[0]][a[1]]["diff_vs_Brock model"]; return f"difference, {f3(d['d'])}; {ci(d['ci'])}; {pfmt(d['p'])}"
    if kind in ("seedmin", "seedmax"):
        return f3((min if kind == "seedmin" else max)(R["nlst_independent_cnn_seeds"]))
    if kind == "acid":
        r = R[a[0]][a[1]]; d = r["diff_vs_CNN"]
        return f"{f3(r['auc'])} ({ci(r['ci'])}; difference from CNN, {f3(d['d'])}; {ci(d['ci'])}; {pfmt(d['p'])})"
    if kind in ("a", "aci", "d"):
        r = R[a[0]][a[1]]
        if kind == "a": return f3(r["auc"])
        if kind == "aci": return f"{f3(r['auc'])} ({ci(r['ci'])})"
        d = r["diff_vs_CNN"]; return f"difference, {f3(d['d'])}; {ci(d['ci'])}; {pfmt(d['p'])}"
    if kind in ("sens", "spec"):
        r = R[a[0]][a[1]]; c = r[kind + "_ci"]; return f"{pct(r[kind])} (95% CI: {100 * c[0]:.1f}, {100 * c[1]:.1f})"
    if kind == "s":
        return f3(R["nlst_size_strata"][a[0]][a[1]]["auc"])
    raise KeyError(kind)


SRC = re.sub(r"\{\{(.+?)\}\}", placeholder, SRC)

# ---------------- citations: number by first appearance ----------------
order = []
def cite(m):
    keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
    for k in keys:
        if k not in order: order.append(k)
    nums = sorted(order.index(k) + 1 for k in keys)
    out, i = [], 0
    while i < len(nums):  # compress runs: 3, 4, 5 -> 3–5
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1])); i = j + 1
    return "[" + ", ".join(out) + "]"
SRC = re.sub(r"\[(@[^\]]+)\]", cite, SRC)
meta = refs.fetch(order)
REFS = [refs.fmt(meta[k], k) for k in order]

# ---------------- parse source ----------------
blocks = {}
cur = None
for line in SRC.splitlines():
    m = None if line.startswith("@EQ ") else re.match(r"@(\w+)\s*(.*)", line)
    if m: cur = m.group(1); blocks[cur] = [m.group(2)] if m.group(2) else []; continue
    if line.startswith("# ") and cur != "BODY": cur = "BODY"; blocks[cur] = []
    blocks.setdefault(cur, []).append(line)
body = blocks["BODY"]


# ---------------- docx helpers ----------------
def new_doc(numbered=True, landscape=False):
    d = Document(); st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    z = d.settings.element.find(qn("w:zoom"))
    if z is not None and z.get(qn("w:percent")) is None: z.set(qn("w:percent"), "100")  # required by the schema
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE; pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY  # text justified left and right; titles, figures and table cells set their own alignment
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
        if landscape:
            s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = s.page_height, s.page_width
        if numbered:  # page number field in the footer
            p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"
            f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end"); r._r.append(f1); r._r.append(it); r._r.append(f2)
    return d


def runs(p, text, size=None):
    """**bold**, *italic*, _{subscript}, ^{superscript}"""
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
        if not tok: continue
        if tok.startswith("**"): r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"): r = p.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("_{"): r = p.add_run(tok[2:-1]); r.font.subscript = True
        elif tok.startswith("^{"): r = p.add_run(tok[2:-1]); r.font.superscript = True
        else: r = p.add_run(tok)
        if size: r.font.size = Pt(size)
    return p


def para(d, text, bold=False, size=None, align=None, single=False, indent=False):
    p = d.add_paragraph(); runs(p, f"**{text}**" if bold and text else text, size)
    if align: p.alignment = align
    if single: p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    if indent: p.paragraph_format.first_line_indent = Cm(0.75)
    return p


def heading(d, text, level):
    p = d.add_paragraph(); r = p.add_run(text); r.bold = True
    if level == 2: r.italic = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 6); p.paragraph_format.keep_with_next = True
    return p


def table(d, header, rows, widths, caption, foot, size=9):
    para(d, caption, single=True).paragraph_format.space_after = Pt(4)
    t = d.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"
    for i, row in enumerate([header] + rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            r = p.add_run(str(v)); r.font.size = Pt(size); r.bold = i == 0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    # no vertical lines: keep only top/bottom borders of header and table
    tbl = t._tbl; pr = tbl.tblPr; b = OxmlElement("w:tblBorders")
    for e, v in (("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        el = OxmlElement(f"w:{e}"); el.set(qn("w:val"), v); el.set(qn("w:sz"), "6"); el.set(qn("w:color"), "000000"); b.append(el)
    for old in pr.findall(qn("w:tblBorders")): pr.remove(old)
    after = [pr.find(qn(f"w:{n}")) for n in ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")]
    after = [e for e in after if e is not None]
    if after: after[0].addprevious(b)  # schema order: tblBorders precedes shd/tblLayout/tblCellMar/tblLook
    else: pr.append(b)
    for c in t.rows[0].cells:  # rule under header
        tcPr = c._tc.get_or_add_tcPr(); bb = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
        bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:color"), "000000"); bb.append(bt); tcPr.append(bb)
    p = para(d, foot, size=9, single=True); p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(12)


def words(text): return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.,%–\-−/]*", re.sub(r"\*", "", text)))


# ---------------- tables ----------------
def build_tables(d):
    prsn = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); prsn["pid"] = prsn.pid.astype(str)
    m = np.load(os.path.expanduser("~/paper_pathology/exp/luna25_meta.npz"), allow_pickle=True)
    ly, lp = m["label"].astype(int), m["pid"].astype(str); ldia = np.cbrt(6 * np.load(f"{P}/feats/auto_vol.npy") / np.pi)
    M = pd.read_csv(f"{P}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{P}/feats/nlst_scores.npz"); M["dia"] = Z["Size (automatic)"]
    pre = pd.read_csv(f"{P}/feats/nlst_meta_time.csv").prediag.values  # pre-diagnostic NLST-Sybil locations (analysed separately)
    lab = (M.label >= 0) & ~pre; ind = lab & ~M.in_luna25; lidc = ind & (M.source == "lidc_annot_nlst501"); ovl = lab & M.in_luna25
    def col(pids, y, dia, cancer_pts):
        q = prsn[prsn.pid.isin(set(pids))]; n = len(set(pids)); npp = pd.Series(pids).value_counts()
        iq = lambda a: f"{np.median(a):.1f} ({np.percentile(a, 25):.1f}–{np.percentile(a, 75):.1f})"
        return [f"{n}", f"{q.age.mean():.1f} ± {q.age.std():.1f}", f"{(q.gender == 1).sum()} / {(q.gender == 2).sum()}",
                f"{cancer_pts} ({100 * cancer_pts / n:.0f})", f"{len(y)}", f"{int(y.sum())} ({100 * y.mean():.1f})",
                f"{int(np.median(npp))} ({int(np.percentile(npp, 25))}–{int(np.percentile(npp, 75))})",
                iq(dia[y == 0]), iq(dia[y == 1])]
    cols = [col(lp, ly, ldia, len(set(lp[ly == 1])))]
    for sel in (ind, lidc, ovl):
        s = M[sel]; cols.append(col(s.PatientID.values, s.label.values.astype(int), s.dia.values,
                                     int(prsn[prsn.pid.isin(set(s.PatientID))].can_scr.ne(0).sum())))
    names = ["Participants", "Age (years), mean ± SD", "Men / women", "Participants with lung cancer, n (%)", "Nodules",
             "Malignant nodules, n (%)", "Nodules per participant, median (IQR)", "Automatic diameter, benign (mm), median (IQR)",
             "Automatic diameter, malignant (mm), median (IQR)"]
    rows = [[nm] + [c[i] for c in cols] for i, nm in enumerate(names)]
    table(d, ["Characteristic", "LUNA25 development", "NLST independent (primary)", "LIDC-protocol subset", "NLST also in LUNA25"], rows,
          [5.2, 2.9, 2.9, 2.9, 2.9], "**Table 1** Characteristics of the development and external test cohorts",
          "In LUNA25, nodules seen at several screening rounds contribute one annotation per round. The LIDC-protocol subset is part of the "
          "independent cohort. Lung cancer refers to a diagnosis during NLST follow-up. Automatic diameter is the diameter of the largest sphere "
          "inscribed in voxels above −400 HU near the annotation centre. IQR, interquartile range; LIDC, Lung Image Database Consortium; "
          "NLST, National Lung Screening Trial; SD, standard deviation")
    L = R["luna25"]; op = R["luna25_op90"]
    params = {"CNN": "0.21 / 0.21", "FMCIB frozen": "184 / < 0.01", "FMCIB fine-tuned": "184 / 36.7", "CT-FM frozen": "77.8 / < 0.01",
              "CT-FM fine-tuned": "77.8 / 14.2", "Size (automatic)": "–"}
    rows = []
    for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Size (automatic)"):
        r = L[k]; d_ = r.get("diff_vs_CNN")
        rows.append([k, params[k], f"{f3(r['auc'])} ({f3(r['ci'][0])}, {f3(r['ci'][1])})",
                     ", ".join(f3(x) for x in r["per_seed"]) if "per_seed" in r else "–",
                     f"{r['fold_mean_sd'][0]:.3f} ± {r['fold_mean_sd'][1]:.3f}",
                     f"{f3(d_['d'])} ({f3(d_['ci'][0])}, {f3(d_['ci'][1])})" if d_ else "Reference",
                     pfmt(d_["p"]).replace("*", "").replace("p ", "").replace("p = ", "") if d_ else "–",
                     f"{pct(op[k]['spec'])}" if k in op else "–"])
    table(d, ["Model", "Parameters, total / trained (million)", "AUC (95% CI)", "AUC per seed", "AUC per fold, mean ± SD",
              "Difference from CNN (95% CI)", "p", "Specificity at 90% sensitivity"], rows, [3.0, 2.4, 2.5, 2.6, 2.0, 2.5, 1.4, 1.8],
          "**Table 2** Discrimination in five-fold participant-level cross-validation on LUNA25 (6163 nodule annotations, 555 malignant, 2120 participants)",
          "AUC of the pooled out-of-fold predictions; for models trained with three seeds, the seed-averaged prediction. Confidence intervals and "
          "p values from participant-level (paired) bootstrap with 2000 resamples. Frozen models train only a logistic regression on the extracted "
          "features. AUC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, convolutional neural network; "
          "CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; SD, standard deviation", size=8)
    I, Lp, O = R["nlst_independent"], R["nlst_lidc_protocol"], R["nlst_independent_op90"]
    rows = []
    for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Size (automatic)"):
        a, b = I[k], Lp[k]; da, db = a.get("diff_vs_CNN"), b.get("diff_vs_CNN")
        dd = lambda d_: f"{f3(d_['d'])} ({f3(d_['ci'][0])}, {f3(d_['ci'][1])}); {pfmt(d_['p']).replace('*', '')}" if d_ else "Reference"
        rows.append([k, f"{f3(a['auc'])} ({f3(a['ci'][0])}, {f3(a['ci'][1])})", dd(da),
                     f"{pct(O[k]['sens'])} / {pct(O[k]['spec'])}" if k in O else "–",
                     f"{f3(b['auc'])} ({f3(b['ci'][0])}, {f3(b['ci'][1])})", dd(db)])
    ni, nl = R["nlst_independent_n"], R["nlst_lidc_protocol_n"]
    table(d, ["Model", "AUC (95% CI), independent cohort", "Difference from CNN (95% CI); p", "Sensitivity / specificity at LUNA25 threshold",
              "AUC (95% CI), LIDC-protocol subset", "Difference from CNN (95% CI); p"], rows, [3.0, 2.9, 3.6, 2.9, 2.9, 3.6],
          f"**Table 3** External testing on NLST participants not included in LUNA25: independent cohort ({ni['participants']} participants, "
          f"{ni['n']} nodules, {ni['malig']} malignant) and its LIDC-protocol subset ({nl['participants']} participants, {nl['n']} nodules, {nl['malig']} malignant)",
          "All models were trained on LUNA25 only and applied without recalibration, retraining, or threshold adjustment; predictions of the five "
          "fold models (and three seeds) were averaged. The threshold was the one giving 90% sensitivity in LUNA25 cross-validation. In the "
          "LIDC-protocol subset, benign and malignant nodules were marked by the same readers. Confidence intervals and p values from paired "
          "participant-level bootstrap (2000 resamples). AUC, area under the receiver operating characteristic curve; CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; LIDC, Lung Image Database Consortium; NLST, National Lung Screening Trial", size=8)
    Bk, nb, BF = R["nlst_brock"], R["nlst_brock_n"], R["nlst_brock_features"]; BV = R["nlst_brock_vs"]
    rows = []
    for k in ("CNN", "FMCIB frozen", "FMCIB fine-tuned", "CT-FM frozen", "CT-FM fine-tuned", "Brock model", "Diameter (NLST radiologist)"):
        r = Bk[k]; d1 = r.get("diff_vs_CNN"); d2 = BV.get(k, {}).get("diff_vs_Brock model")
        dd = lambda d_: f"{f3(d_['d'])} ({f3(d_['ci'][0])}, {f3(d_['ci'][1])}); {pfmt(d_['p']).replace('*', '')}"
        rows.append([k, f"{f3(r['auc'])} ({f3(r['ci'][0])}, {f3(r['ci'][1])})", dd(d1) if d1 else "Reference",
                     "Reference" if k == "Brock model" else (dd(d2) if d2 else "–")])
    table(d, ["Model", "AUC (95% CI)", "CNN minus model (95% CI); p", "Brock minus model (95% CI); p"], rows, [5.0, 3.6, 4.4, 4.4],
          f"**Table 4** Comparison with the Brock model in nodules of the independent cohort recorded by NLST radiologists ({nb['participants']} participants, "
          f"{nb['n']} nodules, {nb['malig']} malignant)",
          "Nodules linked to the NLST record of a non-calcified nodule ≥ 4 mm at the same screening round. Brock model: full model with spiculation "
          "(McWilliams et al, 2013), using the radiologist-recorded diameter, attenuation, margins, lobe, nodule count and emphysema, with age and sex; family "
          f"history set to absent (not publicly available). Linkage: lung side agreed in {100 * BF['lobe_side_agreement']:.0f}% of {BF['linked']} linked nodules. "
          "Paired participant-level bootstrap (2000 resamples). AUC, area under the receiver operating characteristic curve; CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial", size=8)


CAPTIONS = [
    "**Fig. 1** Study flowchart. Development used all LUNA25 annotations. External testing used National Lung Screening Trial (NLST) "
    "participants with expert annotations in the Imaging Data Commons; participants also included in LUNA25 were analysed separately. "
    "The LIDC-protocol subset contains the nodules marked by the Lung Image Database Consortium (LIDC)-style readers, who marked benign and malignant nodules alike. "
    "CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers",
    "**Fig. 2** Receiver operating characteristic curves of all models. **a** Five-fold cross-validation on LUNA25 (pooled out-of-fold predictions). "
    f"**b** External testing on the {R['nlst_independent_n']['participants']} independent NLST participants. **c** LIDC-protocol subset of the independent cohort. **d** Independent-cohort nodules recorded by NLST radiologists, with the Brock model "
    "and the radiologist-measured diameter. "
    "Areas under the curves with 95% confidence intervals are given in Tables 2–4; the grey diagonal marks chance performance. Solid lines, frozen foundation models; "
    "dashed lines, fine-tuned; dotted line, automatic nodule diameter. CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model "
    "for cancer imaging biomarkers; LIDC, Lung Image Database Consortium; NLST, National Lung Screening Trial",
    "**Fig. 3** Area under the receiver operating characteristic curve (AUC) of each model in the independent NLST cohort, by automatic nodule "
    "diameter. Bars show 95% confidence intervals from participant-level bootstrap. Filled circles, CNN and frozen foundation models; open squares, "
    "fine-tuned foundation models. CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging "
    "biomarkers; NLST, National Lung Screening Trial",
]


def table_blocks():
    """Each table as its body elements (caption paragraph, table, footnote), for placing it in the text."""
    t = new_doc(); build_tables(t); out, cur = {}, None
    for e in t.element.body:
        if e.tag == qn("w:sectPr"): continue
        m = re.match(r"Table (\d+)", "".join(x.text or "" for x in e.iter(qn("w:t")))) if e.tag == qn("w:p") else None
        if m: cur = int(m.group(1)); out[cur] = []
        if cur: out[cur].append(e)
    for els in out.values():  # fit the portrait text width (16 cm = 9072 twips)
        for tb in [e for e in els if e.tag == qn("w:tbl")]:
            rows = tb.findall(qn("w:tr")); tot = sum(int(c.find(qn("w:tcPr")).find(qn("w:tcW")).get(qn("w:w"))) for c in rows[0].findall(qn("w:tc")))
            f = min(1.0, 9072 / tot)
            for w in tb.iter(qn("w:tcW")): w.set(qn("w:w"), str(int(int(w.get(qn("w:w"))) * f)))
            for w in tb.iter(qn("w:gridCol")): w.set(qn("w:w"), str(int(int(w.get(qn("w:w"))) * f)))
    return out


def inline_figure(d, n):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(f"{H}/figures/Figure_{n}.png", width=Cm(15.5))
    para(d, CAPTIONS[n - 1], size=10, single=True).paragraph_format.space_after = Pt(12)

if __name__ == "__main__":
    # ---------------- manuscript (blinded) ----------------
    d = new_doc()
    t = para(d, blocks["TITLE"][0], bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    heading(d, "Abstract", 1)
    abs_lines = [l for l in blocks["ABSTRACT"] if l.strip()]
    for l in abs_lines: para(d, l)
    heading(d, "Key Points", 1)
    for l in [l for l in blocks["KEYPOINTS"] if l.strip()]: para(d, l)
    heading(d, "Keywords", 1); para(d, blocks["KEYWORDS"][0].strip())
    heading(d, "Abbreviations", 1); para(d, blocks["ABBREV"][0].strip())
    # figures and tables are embedded right after the paragraph that first cites them, so reviewers read them in place
    # (the figure files are still uploaded separately, as the journal requires)
    TB = table_blocks(); placed_t, placed_f = set(), set()
    main_words = 0
    for l in body:
        if l.startswith("# "): d.add_page_break() if l[2:] == "Introduction" else None; heading(d, l[2:], 1)
        elif l.startswith("## "): heading(d, l[3:], 2)
        elif l.startswith("@EQ "): _, name, lab = l.split(); eq_paragraph(d, EQ[name], lab)
        elif l.strip():
            para(d, l, indent=not l.startswith("where ")); main_words += words(l)
            txt = re.sub(r"ESM Tables? S\d+", "", l)
            for m in re.finditer(r"\bFig\. (\d)", txt):
                n = int(m.group(1))
                if n not in placed_f: inline_figure(d, n); placed_f.add(n)
            for m in re.finditer(r"\bTables? (\d)(?:[–-](\d))?", txt):
                for n in range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1):
                    if n in TB and n not in placed_t:
                        for e in TB[n]: d.element.body.find(qn("w:sectPr")).addprevious(copy.deepcopy(e))
                        placed_t.add(n)
    assert placed_f == {1, 2, 3} and placed_t == {1, 2, 3, 4}, (placed_f, placed_t)
    d.add_page_break(); heading(d, "References", 1)
    for i, r in enumerate(REFS, 1):
        p = para(d, f"{i}. {r}", size=11); p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.first_line_indent = Cm(-0.75); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    d.save(f"{OUT}/Manuscript.docx")

    # ---------------- tables as a separate file ----------------
    dt = new_doc(landscape=True); build_tables(dt); dt.save(f"{OUT}/Tables.docx")

    # ---------------- title page ----------------
    tp = new_doc()
    para(tp, blocks["TITLE"][0], bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(tp, "")
    p = tp.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Quang-Tuyen Lai"); r = p.add_run("1"); r.font.superscript = True
    p.add_run(", Thanh-Nghia Nguyen"); r = p.add_run("1,*"); r.font.superscript = True
    para(tp, "")
    p = tp.add_paragraph(); r = p.add_run("1"); r.font.superscript = True
    p.add_run(" Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCMUTE), "
              "1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam")
    para(tp, "")
    para(tp, "**Corresponding author:** Thanh-Nghia Nguyen, Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of "
             "Technology and Engineering, 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam. Email: nghiant@hcmute.edu.vn. "
             "ORCID: 0000-0001-7366-2257")
    para(tp, "**Quang-Tuyen Lai:** Email: 2612108@student.hcmute.edu.vn. ORCID: 0009-0003-9898-9696")
    tp.save(f"{OUT}/Title_page.docx")

    for f in ("Figure_1", "Figure_2", "Figure_3"):
        for ext in ("tif", "eps"): shutil.copy(f"{H}/figures/{f}.{ext}", f"{OUT}/{f}.{ext}")
    abs_text = " ".join(abs_lines); kp = " ".join(l for l in blocks["KEYPOINTS"] if l.strip())
    print("references", len(REFS)); print("abstract words", words(abs_text)); print("main text words (intro-discussion)", main_words)
    for l in [l for l in blocks["KEYPOINTS"] if l.strip()]: print("key point words", words(re.sub(r"\*\*.*?\*\*", "", l)))
    print("title words", words(blocks["TITLE"][0]))
    json.dump(dict(order=order, refs=REFS), open(f"{H}/references.json", "w"), indent=1)
