"""Minimal builder for native Word equations (Office Math, OMML), so equations are editable with Word's equation tool
as European Radiology requires. Each helper returns an OMML XML fragment; eq_paragraph() adds a centred, numbered equation."""
from docx.oxml import parse_xml
from docx.shared import Cm
from docx.enum.text import WD_TAB_ALIGNMENT

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
FONT = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def _esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def v(s):  # italic variable(s)
    return f'<m:r>{FONT}<m:t xml:space="preserve">{_esc(s)}</m:t></m:r>'
def t(s):  # upright text: numbers, operators, function names
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>{FONT}<m:t xml:space="preserve">{_esc(s)}</m:t></m:r>'
def cat(*xs): return "".join(xs)
def sub(b, s): return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"
def sup(b, s): return f"<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>"
def subsup(b, s, p): return f"<m:sSubSup><m:e>{b}</m:e><m:sub>{s}</m:sub><m:sup>{p}</m:sup></m:sSubSup>"
def frac(n, d): return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"
def par(x, l="(", r=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{l}"/><m:endChr m:val="{r}"/></m:dPr><m:e>{x}</m:e></m:d>'
def nary(ch, lo, hi, body):
    return (f'<m:nary><m:naryPr><m:chr m:val="{ch}"/><m:limLoc m:val="undOvr"/></m:naryPr>'
            f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")
def func_lim(name, lim, body):  # e.g. max over a set, written below the operator
    return (f"<m:func><m:fName><m:limLow><m:e>{t(name)}</m:e><m:lim>{lim}</m:lim></m:limLow></m:fName>"
            f"<m:e>{body}</m:e></m:func>")
def func(name, body): return f"<m:func><m:fName>{t(name)}</m:fName><m:e>{body}</m:e></m:func>"
def tilde(x): return f'<m:acc><m:accPr><m:chr m:val="&#771;"/></m:accPr><m:e>{x}</m:e></m:acc>'
def hat(x): return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{x}</m:e></m:acc>'
def norm(x): return par(x, "‖", "‖")


def eq_paragraph(doc, xml, label, width_cm=16.0):
    """Centred equation with its number right-aligned: <tab> equation <tab> (label)."""
    p = doc.add_paragraph()
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(width_cm / 2), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Cm(width_cm), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    p._p.append(parse_xml(f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{xml}</m:oMath>'))
    p.add_run(f"\t({label})")
    return p


# ---------------- the study's equations ----------------
AUC = lambda m, b=None: subsup(t("AUROC"), t(m), par(v("b"))) if b else sub(t("AUROC"), t(m))
_iB = cat(v("i"), t("∈"), v("B"))
_wy = sub(v("w"), sub(v("y"), v("i")))
_logp = func("log", sub(v("p"), cat(v("i"), t(","), sub(v("y"), v("i")))))
_CE = cat(sub(v("w"), v("c")), t(" = "), frac(v("N"), cat(t("2"), sub(v("N"), v("c")))), t(",   "), v("L"), t(" = − "),
          frac(nary("∑", _iB, "", cat(_wy, t(" "), _logp)), nary("∑", _iB, "", _wy)))
_sz = cat(v("σ"), par(sub(v("z"), v("i"))))
_term = cat(v("π"), sub(v("y"), v("i")), t(" "), func("log", _sz), t(" + "), par(cat(t("1 − "), sub(v("y"), v("i")))), t(" "),
            func("log", par(cat(t("1 − "), _sz))))
_BCE = cat(v("L"), t(" = − "), frac(t("1"), par(v("B"), "|", "|")), nary("∑", _iB, "", par(_term, "[", "]")),
           t(",   "), v("π"), t(" = "), frac(sub(v("N"), t("0")), sub(v("N"), t("1"))))
EQ = {
    # main text
    "threshold": cat(sub(v("t"), v("m")), t(" = "), sub(v("Q"), t("0.10")),
                     par(cat(sub(v("s"), cat(v("m"), t(","), v("i"))), t(" : "), sub(v("y"), v("i")), t(" = 1")), "{", "}")),
    "bootstrap": cat(sup(t("Δ"), par(v("b"))), t(" = "), AUC("CNN", 1), t(" − "), AUC("m", 1), t(",   "),
                     v("p"), t(" = 2 "), func("min", par(cat(frac(t("1"), v("B")), nary("∑", cat(v("b"), t("=1")), v("B"), cat(t("1"), par(cat(sup(t("Δ"), par(v("b"))), t(" ≤ 0"))))),
                                                          t(", "), frac(t("1"), v("B")), nary("∑", cat(v("b"), t("=1")), v("B"), cat(t("1"), par(cat(sup(t("Δ"), par(v("b"))), t(" ≥ 0")))))), "[", "]"))),
    # ESM
    "window": cat(sup(v("x"), t("′")), t(" = "), func("clip", par(cat(frac(cat(v("x"), t(" − "), v("L")), cat(v("U"), t(" − "), v("L"))), t(", 0, 1"))))),
    "ensemble": cat(hat(v("p")), par(v("x")), t(" = "), frac(t("1"), t("5") + v("S")), nary("∑", cat(v("k"), t("=1")), t("5"), nary("∑", cat(v("s"), t("=1")), v("S"), cat(sub(v("p"), cat(v("k"), t(","), v("s"))), par(v("x")))))),
    "ce": _CE,
    "bce": _BCE,
    "diameter": cat(v("d"), t(" = 2 "), func_lim("max", cat(norm(cat(v("v"), t(" − "), v("c"))), t(" ≤ 5 mm")), cat(v("D"), par(v("v")))),
                    t(",   "), v("V"), t(" = "), frac(cat(t("4"), v("π")), t("3")), sup(par(frac(v("d"), t("2"))), t("3"))),
    "growth": cat(v("g"), t(" = "), frac(cat(func("ln", par(cat(sub(v("V"), t("last")), t(" + 1")))), t(" − "), func("ln", par(cat(sub(v("V"), t("first")), t(" + 1"))))), t("Δ") + v("t"))),
    "latefusion": cat(func("logit", cat(v("P"), par(cat(v("y"), t(" = 1"))))), t(" = "), sub(v("β"), t("0")), t(" + "), sub(v("β"), t("1")), sub(v("ℓ"), t("last")),
                      t(" + "), sub(v("β"), t("2")), par(cat(sub(v("ℓ"), t("last")), t(" − "), sub(v("ℓ"), t("first")))), t(" + "), sub(v("β"), t("3")), v("g")),
    "siamese": cat(v("z"), t(" = "), v("ℓ"), par(sub(v("x"), t("cur"))), t(" + "), v("h"),
                   par(cat(v("f"), par(sub(v("x"), t("cur"))), t(", "), v("f"), par(sub(v("x"), t("cur"))), t(" − "), v("f"), par(sub(v("x"), t("prev"))), t(", "),
                           tilde(t("Δ") + v("t")), t(", "), tilde(v("g"))), "[", "]")),
}

# calibration (logistic recalibration framework) and net benefit (decision curve analysis)
EQ["calib"] = cat(func("logit", cat(v("P"), par(cat(sub(v("y"), v("i")), t(" = 1"))))), t(" = "), v("α"), t(" + "), v("β"), t(" "),
                  func("logit", par(sub(v("p"), v("i")))), t(",   "), func("logit", par(v("p"))), t(" = "), func("ln", frac(v("p"), cat(t("1 − "), v("p")))))
EQ["netbenefit"] = cat(t("NB"), par(sub(v("p"), v("t"))), t(" = "), frac(t("TP"), v("n")), t(" − "), frac(t("FP"), v("n")), t(" "),
                       frac(sub(v("p"), v("t")), cat(t("1 − "), sub(v("p"), v("t")))))
EQ["nearest"] = cat(v("j"), t("*"), par(v("i")), t(" = arg "), func_lim("min", cat(v("j"), t(" ∈ "), sub(v("𝒩"), t("0"))), cat(par(cat(sub(v("d"), v("i")), t(" − "), sub(v("d"), v("j"))), "|", "|"))),
                    t(",   "), par(cat(sub(v("d"), v("i")), t(" − "), sub(v("d"), sup(v("j"), t("*")))), "|", "|"), t(" ≤ 1 mm"))
