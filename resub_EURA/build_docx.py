"""Build the European Radiology RESUBMISSION files (new manuscript after EURA-D-26-05973) from manuscript_src.md and the frozen
result files. Never writes outside ~/paper_fm/resub_EURA.
  inputs : ~/paper_fm/paper_stats.json (original analysis, R), revision_EURA/results/rev_cpu.json (C1-C11, C),
           revision_EURA/results/rev_gpu_G1G2G7.json (G1, G2, G7, G)
  outputs: out/Manuscript.docx (blinded; tables and legends after the references), out/Title_page.docx, out/Tables.docx,
           out/Figure_1..6.{tif,eps}; word counts and the list of pending [[...]] placeholders are printed.
Placeholder syntax in manuscript_src.md:  {{kind:SRC/path/to/dict[:Model]}} with SRC = R, C or G and '/' as path separator.
  a, a1  AUROC (3 decimals; a1 also reads 'auc_mean_over_reps')  aci  AUROC (95% CI)   d  difference from CNN; CI; p
  pv     p value of the difference from CNN    dBr  model minus Brock (sign flipped from 'diff_vs_Brock model'); CI; p
  sens, spec  value (95% CI)    v  raw value    f0-f3  fixed decimals    pc  derived percentage (see DERIVED)
[[...]] marks a result that is still pending (GPU runs G3/G5/G6/G8, human rating C11); it is printed highlighted.
    ~/paper_fm/venv/bin/python build_docx.py"""
import os, re, json, shutil
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import refs
from omml import eq_paragraph, EQ

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); OUT = f"{H}/out"; os.makedirs(OUT, exist_ok=True)
RES = f"{P}/revision_EURA/results"
R = json.load(open(f"{P}/paper_stats.json")); C = json.load(open(f"{RES}/rev_cpu.json")); G = json.load(open(f"{RES}/rev_gpu_G1G2G7.json"))
F = json.load(open(f"{RES}/rev_gpu_G3G8.json")); Q = json.load(open(f"{RES}/rev_primary.json"))
K = json.load(open(f"{RES}/rev_c11_center.json")); KS = json.load(open(f"{RES}/rev_c11_sensitivity.json")); SC = json.load(open(f"{RES}/rev_scanner.json")); G10J = json.load(open(f"{RES}/rev_gpu_G10.json"))
SRCS = {"R": R, "C": C, "G": G, "F": F, "Q": Q, "K": K, "KS": KS, "SC": SC, "H": G10J}
SRC = open(f"{H}/manuscript_src.md").read()
VERSION = "Claude Opus 5.5 (Anthropic)"


# ---------------- number formatting ----------------
def fx(x, k):
    t = f"{x:.{k}f}"
    if float(t) == 0: t = t.lstrip("-")
    return t.replace("-", "−")
def f3(x): return fx(x, 3)
def pfmt(p):
    if p < 0.001: return "*p* < 0.001"
    if p < 0.01: return f"*p* = {p:.3f}"
    if 0.045 <= p <= 0.055: return f"*p* = {p:.3f}"
    return f"*p* = {p:.2f}"
def ci(c): return f"95% CI: {f3(c[0])}, {f3(c[1])}"
def pct(x): return f"{100 * x:.1f}%"


def get(path):
    parts = path.split("/"); x = SRCS[parts[0]] if parts[0] in SRCS else R
    for q in (parts[1:] if parts[0] in SRCS else parts):
        x = x[int(q)] if isinstance(x, list) else x[q]
    return x


def auc_of(r): return r["auc"] if "auc" in r else r["auc_mean_over_reps"]


att = C["C11"]["linked_attenuation"]
DERIVED = {"prediag_overlap": str(R["flow"]["prediag_excluded"] - R["nlst_prediagnostic_n"]["malig"]),
           "C7frac": C["C7"]["luna25_malignant"]["prediagnostic"] / C["C7"]["luna25_malignant"]["total"],
           "brockprev": R["nlst_brock_n"]["malig"] / R["nlst_brock_n"]["n"],
           "c11subsolid": str(att.get("NS", 0) + att.get("PS", 0)), "c11att": str(sum(att.values())),
           # parameter ratios from the logged trainable-parameter counts (rev_ft_log.jsonl) and the CNN count (ESM Table S3)
           "sideagree": f"{100 * R['nlst_brock_features']['lobe_side_agreement']:.0f}%", "ratio_ctfm": str(round(77761505 / 213345)), "ratio_fmcib": str(round(184481921 / 213345))}


def placeholder(m):
    body = m.group(1)
    if body in DERIVED: return DERIVED[body]
    kind, rest = body.split(":", 1)
    path, _, model = rest.partition(":")
    if kind == "pc": return f"{100 * DERIVED[path]:.1f}%"
    if kind == "v":
        if "|" in path:  # source|label count in nlst_independent_sources
            base, lab = path.rsplit("|", 1); src = base.split("/")[-1]; return str(get("/".join(base.split("/")[:-1]))[f"{src}|{lab}"])
        return str(get(path))
    if kind in ("f0", "f1", "f2", "f3"): return fx(get(path), int(kind[1]))
    if kind == "p": return pfmt(get(path))
    if kind == "dd":  # absolute AUROC difference, three decimals
        return f3(abs(get(path)))
    r = get(path) if not model else get(path)[model]
    if kind in ("a", "a1"): return f3(auc_of(r))
    if kind == "aci": return f"{f3(auc_of(r))} ({ci(r['ci'])})"
    if kind == "d":
        d = r["diff_vs_CNN"]; return f"difference, {f3(d['d'])}; {ci(d['ci'])}; {pfmt(d['p'])}"
    if kind == "pv": return pfmt(r["diff_vs_CNN"]["p"])
    if kind == "dBr":
        d = r["diff_vs_Brock model"]; return f"difference from the Brock model, {f3(-d['d'])}; 95% CI: {f3(-d['ci'][1])}, {f3(-d['ci'][0])}; {pfmt(d['p'])}"
    if kind in ("sens", "spec"):
        c = r[kind + "_ci"]; return f"{pct(r[kind])} (95% CI: {100 * c[0]:.1f}, {100 * c[1]:.1f})"
    raise KeyError(body)


SRC = re.sub(r"\{\{(.+?)\}\}", placeholder, SRC)
PENDING = re.findall(r"\[\[(.+?)\]\]", SRC)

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
TABLE_CITES = ["brock"]  # cited first in a table footnote (Table 5)
for k in TABLE_CITES:
    if k not in order: order.append(k)
meta = refs.fetch(order)
REFS = [refs.fmt(meta[k], k) for k in order]
def ref_no(k): return order.index(k) + 1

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
def new_doc(numbered=True, landscape=False, lines=False):
    d = Document(); st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    z = d.settings.element.find(qn("w:zoom"))
    if z is not None and z.get(qn("w:percent")) is None: z.set(qn("w:percent"), "100")  # required by the schema
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE; pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
        if landscape:
            s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = s.page_height, s.page_width
        if lines:  # continuous line numbers help reviewers cite the text
            ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous")
            sp = s._sectPr; pg = sp.find(qn("w:pgNumType"))
            anchor = sp.find(qn("w:pgMar"))
            anchor.addnext(ln)
        if numbered:
            p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"
            f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end"); r._r.append(f1); r._r.append(it); r._r.append(f2)
    return d


def runs(p, text, size=None):
    """**bold**, *italic*, _{subscript}, ^{superscript}, [[pending result]] (highlighted)"""
    for tok in re.split(r"(\[\[[^\]]+\]\]|\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
        if not tok: continue
        if tok.startswith("[["): r = p.add_run(tok); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif tok.startswith("**"): r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"): r = p.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("_{"): r = p.add_run(tok[2:-1]); r.font.subscript = True
        elif tok.startswith("^{"): r = p.add_run(tok[2:-1]); r.font.superscript = True
        else: r = p.add_run(tok)
        if size: r.font.size = Pt(size)
    return p


def para(d, text, bold=False, size=None, align=None, single=False, indent=False):
    p = d.add_paragraph(); runs(p, f"**{text}**" if bold and text else text, size)
    if align is not None: p.alignment = align
    if single: p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    if indent: p.paragraph_format.first_line_indent = Cm(0.75)
    return p


def heading(d, text, level):
    p = d.add_paragraph(); r = p.add_run(text); r.bold = True
    if level == 2: r.italic = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 6); p.paragraph_format.keep_with_next = True
    return p


TABLE_CAPTIONS = []


def table(d, header, rows, widths, caption, foot, size=9, bold_rows=()):
    TABLE_CAPTIONS.append(caption)
    para(d, caption, single=True).paragraph_format.space_after = Pt(4)
    t = d.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"
    for i, row in enumerate([header] + rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            runs(p, str(v), size)
            for r in p.runs:
                if i == 0 or (i - 1) in bold_rows: r.bold = True
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    tbl = t._tbl; pr = tbl.tblPr; b = OxmlElement("w:tblBorders")
    for e, v in (("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        el = OxmlElement(f"w:{e}"); el.set(qn("w:val"), v); el.set(qn("w:sz"), "6"); el.set(qn("w:color"), "000000"); b.append(el)
    for old in pr.findall(qn("w:tblBorders")): pr.remove(old)
    after = [pr.find(qn(f"w:{n}")) for n in ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")]
    after = [e for e in after if e is not None]
    if after: after[0].addprevious(b)
    else: pr.append(b)
    for ri in [0] + [k + 1 for k in bold_rows if k > 0]:  # rule under the header and above each section row
        for c in t.rows[ri if ri == 0 else ri - 1].cells:
            tcPr = c._tc.get_or_add_tcPr(); bb = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
            bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:color"), "000000"); bb.append(bt); tcPr.append(bb)
    p = para(d, foot, size=9, single=True); p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(12)


def words(text): return len(re.findall(r"[A-Za-z0-9\[][A-Za-z0-9.,%–\-−/\]]*", re.sub(r"\*", "", text)))
def ac(r): return f"{f3(auc_of(r))} ({f3(r['ci'][0])}, {f3(r['ci'][1])})"
def dd(d_, flip=False):
    if not d_: return "–"
    a, lo, hi = (-d_["d"], -d_["ci"][1], -d_["ci"][0]) if flip else (d_["d"], d_["ci"][0], d_["ci"][1])
    return f"{f3(a)} ({f3(lo)}, {f3(hi)}); {pfmt(d_['p']).replace('*', '')}"
NAME = {"CNN": "Compact CNN"}
ABBR_T = ("AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, convolutional neural network; "
          "CT-FM, CT foundation model of the Lighter project; FMCIB, foundation model for cancer imaging biomarkers")


# ---------------- tables ----------------
def build_tables(d):
    prsn = pd.read_csv(os.path.expanduser("~/nlst/clinical/nlst_prsn.csv"), low_memory=False); prsn["pid"] = prsn.pid.astype(str)
    m = np.load(os.path.expanduser("~/paper_pathology/exp/luna25_meta.npz"), allow_pickle=True)
    ly, lp = m["label"].astype(int), m["pid"].astype(str); ldia = np.cbrt(6 * np.load(f"{P}/feats/auto_vol.npy") / np.pi)
    M = pd.read_csv(f"{P}/feats/nlst_meta.csv", dtype={"PatientID": str}); Z = np.load(f"{P}/feats/nlst_scores.npz"); M["dia"] = Z["Size (automatic)"]
    pre = pd.read_csv(f"{P}/feats/nlst_meta_time.csv").prediag.values
    lab = (M.label >= 0) & ~pre; ind = lab & ~M.in_luna25; lidc = ind & (M.source == "lidc_annot_nlst501"); ovl = lab & M.in_luna25
    def col(pids, y, dia, cancer_pts):
        q = prsn[prsn.pid.isin(set(pids))]; n = len(set(pids)); npp = pd.Series(pids).value_counts()
        iq = lambda a: f"{np.median(a):.1f} ({np.percentile(a, 25):.1f}–{np.percentile(a, 75):.1f})"
        return [f"{n}", f"{q.age.mean():.1f} ± {q.age.std():.1f}", f"{(q.gender == 1).sum()} / {(q.gender == 2).sum()}",
                f"{cancer_pts} ({100 * cancer_pts / n:.0f})", f"{len(y)}", f"{int(y.sum())} ({100 * y.mean():.1f})",
                f"{int(np.median(npp))} ({int(np.percentile(npp, 25))}–{int(np.percentile(npp, 75))})", iq(dia[y == 0]), iq(dia[y == 1])]
    cols = [col(lp, ly, ldia, len(set(lp[ly == 1])))]
    for sel in (ind, lidc, ovl):
        s = M[sel]; cols.append(col(s.PatientID.values, s.label.values.astype(int), s.dia.values,
                                     int(prsn[prsn.pid.isin(set(s.PatientID))].can_scr.ne(0).sum())))
    src = R["nlst_independent_sources"]; lu = R["luna25_n"]; bn = R["nlst_brock_n"]
    rows = [["A. Datasets", "", "", "", ""],
            ["LUNA25 public training set", "Development (cross-validation)", "Nodule centers on NLST low-dose CT",
             "Binary label from the challenge organizers§", f"{lu['participants']}; {lu['n']} annotations of 3762 nodules"],
            ["NLST-Sybil (IDC)", "Independent testing: malignant", "Boxes of screen-detected cancers", "Linked NLST cancer record",
             f"{src['nlst_sybil|1']} malignant (+{R['flow']['prediag_excluded']} pre-diagnostic set aside)"],
            ["NLSTSeg (IDC)", "Independent testing: malignant", "Volumetric segmentations", "Linked NLST cancer record", f"{src['nlstseg|1']} malignant"],
            ["LIDC-annot-NLST501 (IDC)", "Independent testing: benign and malignant", "Nodules marked by 4 radiologists (LIDC protocol)",
             "No cancer during the trial (benign) or co-located cancer", f"{src['lidc_annot_nlst501|0']} benign; {src['lidc_annot_nlst501|1']} malignant"],
            ["NLST abnormality and participant tables", "Brock model; demographics", "Radiologist nodule records; age, sex",
             "–", f"{bn['participants']}; {bn['n']} linked nodules"],
            ["B. Cohorts", "LUNA25 development", "NLST independent (primary)", "LIDC-protocol subset", "NLST also in LUNA25"]]
    names = ["Participants", "Age (years), mean ± SD", "Men / women", "Participants with lung cancer, n (%)", "Nodules or annotations†",
             "Malignant, n (%)", "Per participant, median (IQR)", "Automatic diameter, benign (mm), median (IQR)",
             "Automatic diameter, malignant (mm), median (IQR)"]
    rows += [[nm] + [c[i] for c in cols] for i, nm in enumerate(names)]
    table(d, ["Dataset", "Role", "Content", "Reference standard", "Used: participants; lesions"], rows, [4.0, 3.2, 3.4, 3.4, 3.4],
          "**Table 1** Datasets (all derived from the National Lung Screening Trial) and characteristics of the cohorts",
          "§LUNA25 also labels nodules as malignant on screens before the year of diagnosis (Results). †LUNA25 counts one annotation per "
          "nodule per screen; the NLST cohorts count nodules. In part B the columns are the cohorts. The LIDC-protocol subset is part of the "
          "independent cohort. Lung cancer refers to a diagnosis during NLST follow-up. Automatic diameter: largest sphere of voxels above "
          "−400 HU near the annotation center. IDC, Imaging Data Commons; IQR, interquartile range; LIDC, Lung Image Database Consortium; "
          "NLST, National Lung Screening Trial; SD, standard deviation", size=8, bold_rows=(0, 6))

    # Table 2: models compared
    rows = [["Compact CNN (CompactRes3D)", "32 mm; 32³", "−1000 to 400 HU, clipped", "0.21 / 0.21", "Shift ±4 voxels, flips, 90° rotations, noise, brightness and contrast",
             "60 epochs; batch 32; AdamW, LR 10⁻³", "None (inherited settings)"],
            ["FMCIB frozen, original configuration", "50 mm; 50³", "clip((HU + 1024)/4096, 0, 1)§", "184 / 0.004", "None", "Logistic regression", "C by inner 4-fold CV"],
            ["FMCIB last block, original configuration", "50 mm; 50³", "As above§", "184 / 36.7", "None (cached features)", "15 epochs; AdamW, LR 10⁻⁵ (block), 10⁻³ (head)", "None"],
            ["FMCIB full fine-tuning (G9; primary)", "32 mm; 32³", "Official†", "184 / 184", "As compact CNN", "60 epochs; batch 16; AdamW, LR 3·10⁻⁵; three seeds", "LR grid {10⁻⁶, 3·10⁻⁶, 10⁻⁵, 3·10⁻⁵, 10⁻⁴} on inner validation"],
            ["FMCIB full fine-tuning, native size (G5)", "50 mm; 50³", "Official†", "184 / 184", "As compact CNN", "15 epochs; batch 16; AdamW, LR 10⁻⁵; one seed", "LR grid {10⁻⁵, 3·10⁻⁵, 10⁻⁴} on inner validation"],
            ["CT-FM frozen, original configuration", "64 mm; 64³", "clip((HU + 1024)/3072, 0, 1)", "77.8 / 0.0005", "None", "Logistic regression", "C by inner 4-fold CV"],
            ["CT-FM last block, original configuration", "64 mm; 64³", "As above", "77.8 / 14.2", "None (cached features)", "15 epochs; AdamW, LR 10⁻⁵ (block), 10⁻³ (head)", "None"],
            ["CT-FM LoRA (G6)", "64 mm; 64³", "As above", "79.2 / 1.4", "As compact CNN", "Rank 8, last two stages; 15 epochs; batch 16; AdamW, LR 10⁻³", "LR grid {10⁻⁴, 3·10⁻⁴, 10⁻³} on inner validation"],
            ["CT-FM full fine-tuning (G9; primary)", "32 mm; 32³", "As above", "77.8 / 77.8", "As compact CNN", "60 epochs; batch 16; AdamW, LR 3·10⁻⁵; three seeds", "LR grid {10⁻⁵, 3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 10⁻³} on inner validation"],
            ["CT-FM full fine-tuning, native size (G5)", "64 mm; 64³", "As above", "77.8 / 77.8", "As compact CNN", "15 epochs; batch 16; AdamW, LR 10⁻⁴; one seed", "LR grid {10⁻⁵, 3·10⁻⁵, 10⁻⁴} on inner validation"],
            ["LUNA25 baseline (G8)", "50 mm; 64³", "−1000 to 400 HU, clipped", "12.3 / 12.3", "Rotation ±20°, translation", "10 epochs; batch 32; Adam, LR 10⁻⁴", "None (published recipe)"]]
    table(d, ["Model", "Input (field; voxels)", "Intensity scaling", "Parameters, total / trained (million)", "Augmentation", "Training", "Tuning"],
          rows, [3.1, 1.9, 2.6, 2.1, 2.8, 2.9, 2.4],
          "**Table 2** Models compared",
          "All inputs were resampled to 1-mm voxels and centered on the annotation; voxels outside the scan were set to −1024 HU. Trained models "
          "used five participant-level folds and the checkpoint with the highest inner-validation AUROC; the CNN, last-block, and G9 models used three seeds (per-fold seed = seed + fold) "
          "whose probabilities were averaged; G5 used one seed. In G9 the learning rate was chosen on fold-1 inner validation of the first seed and reused. Frozen models train only a "
          "logistic regression on 4096 (FMCIB) or 512 (CT-FM) features. §Original configuration, following an earlier release of the FMCIB package; frozen models were also re-extracted at 32–64 mm with the official scaling (G3a). "
          "†(max(HU, −1024) + 1024)/3072, used in ablation G3, G5, and G9. LR, learning rate; LoRA, low-rank adaptation; " + ABBR_T, size=7.5)

    # Table 3: discrimination (primary comparison first)
    QL, QN, QO, QP = Q["luna25"], Q["nlst_independent"], Q["luna25_op90"], Q["nlst_independent_op90"]
    def sc(r, k): c = r[k + "_ci"]; return f"{pct(r[k])} ({100 * c[0]:.1f}, {100 * c[1]:.1f})"
    sel = Q["selection_frozen_best"]
    LAB3 = {"CNN": "Compact CNN", "FMCIB fully fine-tuned": "FMCIB, full fine-tuning", "CT-FM fully fine-tuned": "CT-FM, full fine-tuning",
            "FMCIB frozen, best": f"FMCIB frozen, {sel['FMCIB']['chosen'].split(', ', 1)[1]}", "CT-FM frozen, best": f"CT-FM frozen, {sel['CT-FM']['chosen'].split(', ', 1)[1]}",
            "FMCIB frozen, original configuration": "FMCIB frozen", "FMCIB last block, original configuration": "FMCIB, last block",
            "CT-FM frozen, original configuration": "CT-FM frozen", "CT-FM last block, original configuration": "CT-FM, last block",
            "FMCIB fully fine-tuned, native size": "FMCIB, full fine-tuning, 50 mm, 15 epochs", "CT-FM fully fine-tuned, native size": "CT-FM, full fine-tuning, 64 mm, 15 epochs",
            "Size (automatic)": "Automatic size"}
    def r3(k):
        return [LAB3[k], ac(QL[k]), dd(QL[k].get("diff_vs_CNN")) if k != "CNN" else "Reference", sc(QO[k], "spec") if k in QO else "–",
                ac(QN[k]), dd(QN[k].get("diff_vs_CNN")) if k != "CNN" else "Reference", f"{sc(QP[k], 'sens')} / {sc(QP[k], 'spec')}" if k in QP else "–"]
    rows = [["A. Primary comparison", "", "", "", "", "", ""]] + [r3(k) for k in Q["primary"]]
    rows += [["B. Full fine-tuning at native input size (secondary)", "", "", "", "", "", ""]] + [r3(k) for k in Q["secondary_ft_native"]]
    rows += [["C. Best frozen configuration (secondary)", "", "", "", "", "", ""]] + [r3(k) for k in Q["secondary_best_frozen"]]
    rows += [["D. Original configuration (secondary)", "", "", "", "", "", ""]] + [r3(k) for k in Q["original"]]
    FL, FN = F["LUNA25_OOF_ref_CNN"], F["NLST_ref_CNN"]; k8 = "G8b LUNA25 baseline retrained"
    rows += [["E. Other comparators", "", "", "", "", "", ""], r3("Size (automatic)"),
             ["LUNA25 baseline, retrained in our folds", ac(FL[k8]), dd(FL[k8]["diff_vs_CNN"]), "–", ac(FN[k8]), dd(FN[k8]["diff_vs_CNN"]), "–"]]
    k = "G8a LUNA25 baseline released"
    rows.append(["LUNA25 baseline, released weights", "Not applicable‡", "–", "–", ac(FN[k]), dd(FN[k]["diff_vs_CNN"]), "–"])
    lu, ni = R["luna25_n"], R["nlst_independent_n"]
    hq = Q["holm_primary_nlst"]
    table(d, ["Model", "LUNA25 AUROC (95% CI)", "CNN minus model (95% CI); p", "Specificity at 90% sensitivity (95% CI)",
              "NLST AUROC (95% CI)", "CNN minus model (95% CI); p", "Sensitivity / specificity at LUNA25 threshold (95% CI)"],
          rows, [3.4, 2.3, 2.9, 2.2, 2.3, 2.9, 3.4],
          f"**Table 3** Discrimination in LUNA25 cross-validation ({lu['participants']} participants, {lu['n']} annotations, {lu['malig']} malignant) "
          f"and in independent testing within the NLST ({ni['participants']} participants, {ni['n']} nodules, {ni['malig']} malignant)",
          "The primary comparison is the compact CNN versus each foundation model fully fine-tuned under the CNN protocol (32 mm, CNN augmentation, "
          "60 epochs, three seeds averaged), in the NLST cohort; "
          f"Holm-adjusted p values: FMCIB {pfmt(hq['FMCIB fully fine-tuned']).replace('*', '')}, CT-FM {pfmt(hq['CT-FM fully fine-tuned']).replace('*', '')}. "
          "Other rows are secondary. The best frozen configuration of each foundation model was chosen by LUNA25 out-of-fold AUROC among input sizes "
          "and augmented features. The original configuration used FMCIB at 50 mm with clip((HU + 1024)/4096, 0, 1) and CT-FM at 64 mm. "
          "LUNA25: pooled out-of-fold predictions (CNN and primary foundation models, mean over three seeds). NLST: mean of the fold (and seed) models, applied without recalibration "
          "or threshold change. CIs and p values from paired participant-level bootstrap (2000 resamples); positive differences favor the CNN. "
          "‡The released weights were trained on all of LUNA25. NLST, National Lung Screening Trial; " + ABBR_T, size=7.0,
          bold_rows=tuple(i for i, r in enumerate(rows) if r[1] == "" and r[0][:3] in ("A. ", "B. ", "C. ", "D. ", "E. ")))

    # Table 4: ablation
    GL, GN = G["LUNA25_5fold_OOF"], G["NLST_independent"]; C10 = C["C10"]
    def arm(k, lab, factor):
        a, b = GL[k], GN[k]
        return [lab, factor, ac(a), dd(a.get("diff_vs_CNN"), flip=True) if k != "CNN" else "Reference", ac(b), dd(b.get("diff_vs_CNN"), flip=True) if k != "CNN" else "Reference"]
    rows = [["A. Compact CNN (three seeds each)", "", "", "", "", ""], arm("CNN", "Reference", "32 mm, full augmentation"),
            arm("G1 jitter only", "G1a", "Shift ±4 voxels only"), arm("G1 no augmentation", "G1b", "No augmentation"),
            arm("G2 crop 50 mm", "G2a", "50-mm cube"), arm("G2 crop 64 mm", "G2b", "64-mm cube (no shift possible)"),
            arm("G7 50% training", "G7", "50% of training participants"), arm("G7 25% training", "G7", "25% of training participants"),
            arm("G7 10% training", "G7", "10% of training participants"),
            ["B. Frozen foundation models", "", "", "", "", ""]]
    for mdl in ("FMCIB frozen", "CT-FM frozen"):
        for fr in ("1", "0.5", "0.25", "0.1"):
            r = C10[mdl][fr]
            rows.append([mdl + ", original configuration" if fr == "1" else mdl, "All training participants" if fr == "1" else f"{float(fr) * 100:.0f}% of training participants (3 draws)",
                         ac(r), "–", ac(R["nlst_independent"][mdl]) if fr == "1" else "–", dd(R["nlst_independent"][mdl]["diff_vs_CNN"], flip=True) if fr == "1" else "–"])
    FL, FN = F["LUNA25_OOF_ref_CNN"], F["NLST_ref_CNN"]
    def farm(k, lab, factor):
        return [lab, factor, ac(FL[k]), dd(FL[k]["diff_vs_CNN"], flip=True), ac(FN[k]), dd(FN[k]["diff_vs_CNN"], flip=True)]
    rows += [farm("G3a FMCIB official 32 mm", "G3a FMCIB frozen", "32 mm, official scaling"),
             farm("G3a FMCIB official 50 mm", "G3a FMCIB frozen", "50 mm, official scaling"),
             farm("G3a FMCIB official 64 mm", "G3a FMCIB frozen", "64 mm, official scaling"),
             farm("G3a CT-FM 32 mm", "G3a CT-FM frozen", "32 mm"), farm("G3a CT-FM 48 mm", "G3a CT-FM frozen", "48 mm"),
             farm("G3b FMCIB augmented probe", "G3b FMCIB frozen", "8 augmented views per training annotation"),
             farm("G3b CT-FM augmented probe", "G3b CT-FM frozen", "8 augmented views per training annotation"),
             ["C. Other adaptations and comparator", "", "", "", "", ""],
             farm("G5 FMCIB full fine-tuning", "G5 FMCIB", "Full fine-tuning with augmentation, 50 mm, 15 epochs, one seed"),
             farm("G5 CT-FM full fine-tuning", "G5 CT-FM", "Full fine-tuning with augmentation, 64 mm, 15 epochs, one seed"),
             farm("G6 CT-FM LoRA", "G6 CT-FM", "LoRA (rank 8) with augmentation"),
             farm("G8b LUNA25 baseline retrained", "G8b LUNA25 baseline", "Published recipe, retrained in our folds"),
             ["D. Fully fine-tuned foundation models with less data (G10, three seeds each)", "", "", "", "", ""]]
    for mdl in ("FMCIB", "CT-FM"):
        for fp in ("50%", "25%", "10%"):
            k = f"{mdl} {fp} training"; hl, hn = G10J["vs_CNN_same_fraction"][fp]["LUNA25_5fold_OOF"], G10J["vs_CNN_same_fraction"][fp]["NLST_independent"]
            rows.append([f"G10 {mdl}", f"{fp} of training participants (vs CNN G7 at {fp})", ac(hl[k]), dd(hl[k]["diff_vs_CNN"], flip=True), ac(hn[k]), dd(hn[k]["diff_vs_CNN"], flip=True)])
    table(d, ["Arm", "Factor changed", "LUNA25 AUROC (95% CI)", "Arm minus reference CNN (95% CI); p", "NLST AUROC (95% CI)",
              "Arm minus reference CNN (95% CI); p"], rows, [3.2, 3.6, 2.5, 3.0, 2.5, 3.0],
          "**Table 4** Ablation: one factor changed at a time",
          "Each arm kept the folds, inner validation set, and checkpoint rule of the reference. LUNA25: pooled out-of-fold AUROC; for frozen "
          "models at reduced fractions, mean over three random draws of participants with a bootstrap CI. Differences are paired participant-level "
          "bootstrap (2000 resamples); negative values mean the arm is worse than the reference CNN. NLST, independent cohort "
          f"({ni['participants']} participants, {ni['n']} nodules). In section D, the reference is the CNN trained on the same participants (G7, three seeds); "
          "the foundation models were fully fine-tuned under the primary protocol (32 mm, 60 epochs, learning rate of the primary runs). "
          "LoRA, low-rank adaptation; NLST, National Lung Screening Trial; " + ABBR_T,
          size=7.5, bold_rows=tuple(i for i, r in enumerate(rows) if r[1] == "" and r[0][:3] in ("A. ", "B. ", "C. ", "D. ")))

    # Table 5: Brock comparison and calibration (primary comparison)
    A, T0, VA, VT = Q["linked"], Q["linked_T0"], Q["linked_vs_brock"], Q["linked_T0_vs_brock"]
    CL = Q["calibration"]["nlst_linked_raw"]
    LAB5 = dict(LAB3, **{"Diameter (NLST radiologist)": "Diameter (NLST radiologist)", "Brock model": "Brock model"})
    rows = []
    for k in Q["primary"] + Q["secondary_best_frozen"] + ["Diameter (NLST radiologist)", "Brock model"]:
        cal = CL.get(k)
        rows.append([LAB5[k], ac(A[k]), "Reference" if k == "Brock model" else (dd(VA[k]["diff_vs_Brock model"], flip=True) if k in VA else "–"),
                     ac(T0[k]), "Reference" if k == "Brock model" else (dd(VT[k]["diff_vs_Brock model"], flip=True) if k in VT else "–"),
                     f"{cal['slope']:.2f} / {fx(cal['citl'], 2)} / {cal['brier']:.3f}" if cal else "–"])
    table(d, ["Model", f"AUROC, all linked ({A['n']}) (95% CI)", "Model minus Brock (95% CI); p", f"AUROC, baseline screens ({T0['n']}) (95% CI)",
              "Model minus Brock (95% CI); p", "Calibration slope / calibration-in-the-large / Brier"], rows, [3.4, 2.6, 3.1, 2.6, 3.1, 2.9],
          f"**Table 5** Comparison with the Brock model in independent-cohort nodules linked to NLST radiologist records ({A['participants']} participants, "
          f"{A['n']} nodules, {A['malig']} malignant; baseline screens: {T0['participants']} participants, {T0['n']} nodules, {T0['malig']} malignant)",
          f"Brock model: full model with spiculation [{ref_no('brock')}], computed per nodule with the radiologist-recorded diameter, attenuation, "
          "margins, lobe, emphysema, and the participant's nodule count at that screen, with age and sex; family history set to absent. "
          f"Malignant prevalence was {100 * DERIVED['brockprev']:.1f}% (all linked), so calibration-in-the-large is not transferable to screening. "
          "CNN versus the radiologist diameter: "
          f"{dd(A['Diameter (NLST radiologist)']['diff_vs_CNN'])} (CNN minus diameter). "
          "Calibration on the raw probabilities; positive calibration-in-the-large means underestimated risk. Differences are paired "
          "participant-level bootstrap (2000 resamples); – , not computed. NLST, National Lung Screening Trial; " + ABBR_T, size=7.5)


CAPTIONS = [
    "**Fig. 1** Study workflow. **a** All data come from the National Lung Screening Trial (NLST): the LUNA25 public set for development and "
    "NLST participants not in LUNA25 for independent testing. **b** Preprocessing: each model receives a cube at 1-mm voxels centered on the "
    "annotation, with its own field of view and intensity scaling (CT images of one malignant test nodule; dashed square, 64-mm field). "
    "**c** Architectures. Orange, trained in the primary arm; hatched, initialized from pretrained weights. The compact CNN is trained from scratch; the foundation models are used "
    "frozen with logistic regression, with the last block fine-tuned, or fully fine-tuned with the CNN augmentation (primary comparison). **d** Five-fold participant-level cross-validation on LUNA25 with an "
    "inner validation set and ablations G1–G10 (G4 was not run; G9 is the primary comparison; see ESM Methods S7). **e** Independent testing: the averaged fold and seed models are applied unchanged. Images are "
    "public NLST CT crops, windowed for display. AUROC, area under the receiver operating characteristic curve; CNN, convolutional neural network; "
    "CT-FM, CT foundation model; CV, cross-validation; FMCIB, foundation model for cancer imaging biomarkers; GAP, global average pooling; "
    "FC, fully connected; LoRA, low-rank adaptation",
    "**Fig. 2** Study flowchart. Development used all LUNA25 annotations. Independent testing used NLST participants with expert annotations "
    "in the Imaging Data Commons; participants also in LUNA25 were analyzed separately. Of the 402 NLST-Sybil cancer locations on screens "
    "before the diagnosis year, 236 were in independent participants and 166 in participants also in LUNA25. The LIDC-protocol subset contains "
    "the nodules marked by LIDC-protocol readers, who marked benign and malignant nodules alike. CNN, convolutional neural network; CT-FM, CT "
    "foundation model; ESM, Electronic Supplementary Material; FMCIB, foundation model for cancer imaging biomarkers; LIDC, Lung Image Database "
    "Consortium; NLST, National Lung Screening Trial",
    "**Fig. 3** Receiver operating characteristic curves of the compact CNN, the fully fine-tuned foundation models (primary comparison), the "
    "best frozen configuration of each foundation model, and automatic size. **a** LUNA25 cross-validation (pooled out-of-fold predictions). "
    f"**b** Independent NLST cohort ({R['nlst_independent_n']['participants']} participants). **c** LIDC-protocol subset, in which the same "
    "readers marked benign and malignant nodules. **d** Nodules linked to NLST radiologist records, with the Brock model and the "
    "radiologist-measured diameter. Each model has its own color, dash pattern, and marker (open markers, frozen models and size); the light "
    "dotted diagonal marks chance. AUROCs with 95% CIs are in Tables 3 and 5 and ESM Table S11. "
    "AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, convolutional neural network; CT-FM, CT "
    "foundation model; FMCIB, foundation model for cancer imaging biomarkers; LIDC, Lung Image Database Consortium; NLST, National Lung Screening Trial",
    "**Fig. 4** Ablation. **a** AUROC (95% CI error bars) in LUNA25 cross-validation (filled circles) and in the independent NLST cohort (open "
    "squares) for the reference compact CNN, its ablation arms (G1, no or reduced augmentation; G2, larger cube), and the original foundation "
    "model configurations, followed by the added foundation model arms (G3a, matched input size; G3b, augmented features; G5, full fine-tuning; G6, "
    "low-rank adaptation (LoRA)) and the LUNA25 baseline (G8). Dotted vertical lines mark the reference CNN. **b** Learning curve: LUNA25 out-of-fold AUROC (95% CI error bars) when each "
    "training fold keeps 10%, 25%, 50%, or 100% of its participants; compact CNN (G7, three seeds), frozen foundation models (three random "
    "draws), and fully fine-tuned foundation models (G10, three seeds; the 100% point is the primary run). Filled markers, trained networks; open markers, frozen features. AUROC, area under the receiver operating characteristic curve; CI, confidence "
    "interval; CNN, convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; NLST, "
    "National Lung Screening Trial",
    "**Fig. 5** Calibration curves (deciles of predicted probability) of the compact CNN, the fully fine-tuned foundation models, and the best "
    "frozen configurations. **a** LUNA25 cross-validation, raw probabilities. **b** Independent NLST cohort, raw probabilities. **c** Independent "
    "cohort after logistic recalibration fitted on LUNA25 out-of-fold predictions. **d** Nodules linked to NLST radiologist records, raw "
    "probabilities, with the Brock model. Malignant prevalence is printed in each panel. The dotted diagonal marks perfect calibration. Each "
    "model has its own color, line style, and marker (open markers, frozen). Data in ESM Table S8. CNN, compact convolutional neural network; CT-FM, CT "
    "foundation model; FMCIB, foundation model for cancer imaging biomarkers; NLST, National Lung Screening Trial",
    "**Fig. 6** Robustness of the primary comparison. AUROC (95% CI error bars) of the compact CNN, fully fine-tuned FMCIB and CT-FM, and "
    "automatic size in each subset; numbers in brackets are nodules (or annotations) and malignant lesions. Matched pairs were formed 1:1 on "
    "the stated diameter (caliper 1 mm). Data in ESM Tables S10 and S11. Source rows compare the malignant lesions of one annotation source with all benign nodules. Automatic "
    "size is not shown within diameter strata. Dashed horizontal lines separate LUNA25, independent cohort and size, size matching, "
    "annotation source, and screening round. AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CNN, "
    "convolutional neural network; CT-FM, CT foundation model; FMCIB, foundation model for cancer imaging biomarkers; LIDC, Lung Image "
    "Database Consortium; NLST, National Lung Screening Trial",
]

DECL = [
    ("Use of artificial intelligence tools",
     f"{VERSION} was used to write and check analysis code, to draft and edit the text, and to check references against Crossref. "
     "The authors reviewed every analysis, number, and sentence and take full responsibility for the content."),
    ("Data and code availability",
     "All data are public (NLST, LUNA25, and the IDC collections cited above). The code for all analyses, figures, and tables is public on "
     "GitHub; the link is on the title page to keep the review blinded."),
    ("Acknowledgements", "Funding information is on the title page to keep the review blinded."),
]
FUND = "This research was funded by Ho Chi Minh City University of Technology and Engineering, Vietnam, in 2027."  # added by the advisor, 22/12/2026

if __name__ == "__main__":
    d = new_doc(lines=True)
    para(d, blocks["TITLE"][0], bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    heading(d, "Abstract", 1)
    abs_lines = [l for l in blocks["ABSTRACT"] if l.strip()]
    for l in abs_lines: para(d, l)
    heading(d, "Key Points", 1)
    for l in [l for l in blocks["KEYPOINTS"] if l.strip()]: para(d, l)
    heading(d, "Keywords", 1); para(d, blocks["KEYWORDS"][0].strip())
    heading(d, "Abbreviations", 1); para(d, blocks["ABBREV"][0].strip())
    main_words, sec, sec_words = 0, None, {}
    for l in body:
        if l.startswith("# "):
            h_ = heading(d, l[2:], 1); h_.paragraph_format.page_break_before = l[2:] == "Introduction"; sec = l[2:]
        elif l.startswith("## "): heading(d, l[3:], 2)
        elif l.startswith("@EQ "): _, name, lab = l.split(); eq_paragraph(d, EQ[name], lab)
        elif l.strip():
            para(d, l, indent=not l.startswith("where ")); w = words(l); main_words += w; sec_words[sec] = sec_words.get(sec, 0) + w
    for h, t in DECL: heading(d, h, 1); para(d, t)
    heading(d, "References", 1).paragraph_format.page_break_before = True
    for i, r in enumerate(REFS, 1):
        p = para(d, f"{i}. {r}", size=11); p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.first_line_indent = Cm(-0.75); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    heading(d, "Tables", 1).paragraph_format.page_break_before = True
    build_tables(d)
    heading(d, "Figure legends", 1).paragraph_format.page_break_before = True
    for c in CAPTIONS: para(d, c)
    d.save(f"{OUT}/Manuscript.docx")

    dt = new_doc(landscape=True); build_tables(dt); dt.save(f"{OUT}/Tables.docx")

    tp = new_doc()
    para(tp, blocks["TITLE"][0], bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER); para(tp, "")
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
    para(tp, "")
    para(tp, "**Data and code availability:** All data are public (NLST, LUNA25, and the IDC collections cited in the manuscript). The code "
             "for all analyses, figures, and tables is at https://github.com/2612108/lung-nodule-cnn-vs-foundation-models")
    para(tp, "")
    para(tp, f"**Acknowledgements and funding:** {FUND}")
    tp.save(f"{OUT}/Title_page.docx")

    for i in range(1, 7):
        for ext in ("tif", "eps"):
            f = f"{H}/figures/Figure_{i}.{ext}"
            if os.path.exists(f): shutil.copy(f, f"{OUT}/Figure_{i}.{ext}")
    kp = [l for l in blocks["KEYPOINTS"] if l.strip()]
    print("references", len(REFS), "| Eur Radiol:", sum("Eur Radiol" in r for r in REFS))
    print("abstract words (with section labels, as Word counts)", sum(len(re.sub(r"\*", "", l).split()) for l in abs_lines))
    print("main text words (Introduction to Conclusion)", main_words, sec_words)
    for l in kp: print("key point words", words(re.sub(r"\*\*.*?\*\*", "", l)))
    print("title words", words(blocks["TITLE"][0]))
    long = [s_ for l in body if not l.startswith(("#", "@")) for s_ in re.split(r"(?<=[.?!])\s+(?=[A-Z])", l) if words(s_) > 30]
    print("sentences > 30 words:", len(long)); [print("   ", words(x), x[:140]) for x in long]
    print("pending placeholders:", len(PENDING)); [print("   [[" + x + "]]") for x in PENDING]
    json.dump(dict(order=order, refs=REFS), open(f"{H}/references.json", "w"), indent=1)
