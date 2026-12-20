"""Figure 1: study flowchart (numbers from fetch_ct.py / nlst_prep.py logs and paper_stats.json).
Boxes are text bounding boxes, so they always fit their text; arrows are drawn between the measured box edges."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figcommon import save, P as H

R = json.load(open(f"{H}/paper_stats.json"))
ni, nl, no, lu = R["nlst_independent_n"], R["nlst_lidc_protocol_n"], R["nlst_overlap_n"], R["luna25_n"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.8, 7.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
INK, EDGE = "#222222", "#555555"
B = {}


def box(key, x, y, text, fc="white", dashed=False, ha="center", fs=7.5):
    B[key] = ax.text(x, y, text, ha=ha, va="center", color=INK, fontsize=fs, linespacing=1.35, multialignment="center" if ha == "center" else "left",
                     bbox=dict(boxstyle="square,pad=0.55", fc=fc, ec=EDGE, lw=0.6 if dashed else 0.8, ls="--" if dashed else "-"))


def ext(key):
    fig.canvas.draw(); bb = B[key].get_bbox_patch().get_window_extent().transformed(ax.transData.inverted()); return bb


def down(a, b, x=None):
    ea, eb = ext(a), ext(b); x = (ea.x0 + ea.x1) / 2 if x is None else x
    ax.annotate("", xy=(x, eb.y1), xytext=(x, ea.y0), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.8, shrinkA=0, shrinkB=0))


def aside(a, b, y=None):
    ea, eb = ext(a), ext(b); y = (eb.y0 + eb.y1) / 2 if y is None else y; x = (ea.x0 + ea.x1) / 2
    ax.annotate("", xy=(eb.x0, y), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.6, shrinkA=0, shrinkB=0))


ax.text(14, 99, "Development", ha="center", va="top", fontweight="bold", color=INK)
ax.text(54, 99, "Independent testing within the NLST", ha="center", va="top", fontweight="bold", color=INK)
L = 14
box("l1", L, 87, f"LUNA25 public\ntraining set\n{lu['participants']} participants\n{lu["n"]} annotations (one per\nnodule per screen)\n({lu['malig']} malignant)", fs=6.8)
box("l2", L, 65, "Five-fold participant-level\ncross-validation\n(CNN 3 seeds; full\nfine-tuning 1 per fold)\n\nCompact CNN (CompactRes3D)\nFMCIB frozen / fine-tuned\nCT-FM frozen / fine-tuned", fs=6.8)
box("l3", L, 43, "Fold models applied\nunchanged to the\nNLST test cohorts\n(no retraining,\nrecalibration or\nthreshold adjustment)", fs=6.8)
down("l1", "l2"); down("l2", "l3")

X = 54
box("r1", X, 89, "990 participants with ≥ 1 expert annotation\nNLST-Sybil (581), NLSTSeg (601),\nLIDC-annot-NLST501 (501)")
box("r2", X, 73, "974 participants\n5007 annotated lesions (1522 CT series)")
fl = R["flow"]
box("r3", X, 57, f"{fl['labelled_participants']} participants\n{fl['labelled_nodules']} nodules with reference standard")
box("r3b", X, 43, f"{fl['after_prediag_participants']} participants\n{fl['after_prediag_nodules']} nodules: benign, or cancer on the\nscreening examination of the diagnosis year")
box("x1", 80, 81, "Excluded: 16 participants\nwhose annotations could not\nbe located in the referenced\nCT series", fc="#f4f4f2", dashed=True, ha="left", fs=6.8)
box("x2", 80, 65, "Excluded lesions:\n488 duplicate cancer annotations\n1051 without reference standard\n(not co-localized with the cancer\nin cancer participants; non-tumor)",
    fc="#f4f4f2", dashed=True, ha="left", fs=6.8)
pq = R["nlst_prediagnostic_n"]["malig"]
box("x3", 80, 48, f"Set aside from the primary analysis:\n{fl['prediag_excluded']} NLST-Sybil cancer locations on\nscreens before the diagnosis year\n({fl['prediag_participants']} participants): {pq} in independent\nparticipants (ESM Table S2), {fl['prediag_excluded'] - pq} in\nparticipants also in LUNA25", fc="#f4f4f2", dashed=True, ha="left", fs=6.8)
down("r1", "r2"); down("r2", "r3"); down("r3", "r3b")
aside("r1", "x1"); aside("r2", "x2"); aside("r3", "x3", y=51)
box("r4", 42, 25, f"Independent of LUNA25\n(primary cohort)\n{ni['participants']} participants\n{ni['n']} nodules\n({ni['malig']} malignant)", fc="#eef4fc")
box("r5", 68, 25, f"Also in LUNA25\n(secondary analysis)\n{no['participants']} participants\n{no['n']} nodules\n({no['malig']} malignant)")
box("r6", 42, 5, f"LIDC-protocol subset: {nl['participants']} participants,\n{nl['n']} nodules ({nl['malig']} malignant), benign and\nmalignant nodules marked by the same readers")
down("r3b", "r4", x=42); down("r3b", "r5", x=68); down("r4", "r6")
save(fig, "Figure_2")
