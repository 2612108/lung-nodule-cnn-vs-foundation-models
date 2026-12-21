"""Figure 1 (workflow schematic) of the European Radiology resubmission. Drawn by code from public NLST CT crops
(National Lung Screening Trial, Imaging Data Commons) and study facts read from paper_stats.json; no model output is shown.
174 mm wide (1 drawing unit = 1 mm), DejaVu Sans, body text 6.6-7 pt. Colour plus hatching, so the frozen/trainable coding
survives grayscale printing.
    ~/paper_fm/venv/bin/python figsrc/fig_workflow.py -> figures/Figure_1.{pdf,png,tif,eps}"""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.dirname(H)
R = json.load(open(f"{P}/paper_stats.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
W, Ht = 174, 150; INK, MUT = "#1f2933", "#4a5561"; B = 6.8
COL = dict(a="#2a78d6", b="#b8610a", c="#1a8a5f", d="#6b4fc4", e="#c23b6a")
TRAIN, FROZ = "#f6c28b", "#d9dde2"   # trainable = orange fill; frozen = grey fill with hatching

M = pd.read_csv(f"{P}/feats/nlst_meta.csv", dtype={"PatientID": str})
RAW = np.load(f"{P}/feats/nlst_raw64.npy", mmap_mode="r")            # 1-mm HU crops, 64 mm, centred on the annotation
EX_M, EX_B = "108543_4058240444_1", "200871_9983464095_7"           # malignant (NLSTSeg) and benign (LIDC-protocol) examples
iM, iB = (int(np.where(M.aid.values == a)[0][0]) for a in (EX_M, EX_B))
blk = np.load(os.path.expanduser(f"~/nlst/blocks/image/{EX_M}.npy"))   # native block, 64 x 128 x 128 voxels
meta = np.load(os.path.expanduser(f"~/nlst/blocks/metadata/{EX_M}.npy"), allow_pickle=True).item()

fig = plt.figure(figsize=(W / 25.4, Ht / 25.4)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, Ht); bg.axis("off")


def T(x, y, s, **k):
    k.setdefault("color", INK); k.setdefault("va", "center"); k.setdefault("ha", "center"); k.setdefault("fontsize", B); return bg.text(x, y, s, zorder=6, **k)
def panel(k, x, y, w, h, title):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2", fc=COL[k] + "0d", ec=COL[k], lw=0.9))
    bg.add_patch(Circle((x + 4.2, y + h - 4.2), 2.7, fc=COL[k], ec="none", zorder=5)); T(x + 4.2, y + h - 4.35, k, color="w", weight="bold", fontsize=9.5)
    T(x + 8.4, y + h - 4.2, title, ha="left", weight="bold", fontsize=8)
def im(x, y, w, h, a, lo=-1000, hi=400, ec=INK, lw=0.8, z=3):
    ax = fig.add_axes([x / W, y / Ht, w / W, h / Ht], zorder=z); ax.imshow(a, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([]); [s.set(color=ec, lw=lw) for s in ax.spines.values()]; return ax
def box(x, y, w, h, s, c, fill="#ffffff", hatch=None, **k):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fill, ec=c, lw=0.8, zorder=4, hatch=hatch))
    if s: T(x + w / 2, y + h / 2, s, **k)
def arr(p, q, c=INK, lw=1.1, st="-|>"): bg.add_patch(FancyArrowPatch(p, q, arrowstyle=st, mutation_scale=8, color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=7))
def ctr(a, c):  # central c-mm cube of a 64-mm 1-mm crop, axial mid-slice
    s = (64 - c) // 2; return a[32, s:s + c, s:s + c]


lu, ni = R["luna25_n"], R["nlst_independent_n"]
# a data -----------------------------------------------------------------------------------------------------------------------
panel("a", 1, 99, 56, 50, "Data (all from the NLST)")
ax = im(3.5, 105, 24, 24, blk[32], ec=COL["a"]); hp = 16 / meta["spacing"][1]
ax.add_patch(Rectangle((64 - hp, 64 - hp), 2 * hp, 2 * hp, fill=False, ec="#ffb000", lw=1.1))
T(15.5, 102.2, "LUNA25-format block\n(native spacing)", color=MUT, fontsize=5.8)
T(43, 138, "Development", weight="bold", fontsize=6.6); T(43, 130, f"LUNA25 public set\n{lu['participants']} participants\n{lu['n']} annotations*\n({lu['malig']} malignant)", linespacing=1.2, fontsize=6.3)
T(43, 120.5, "Independent testing", weight="bold", fontsize=6.6); T(43, 112.5, f"NLST, not in LUNA25\n{ni['participants']} participants\n{ni['n']} nodules\n({ni['malig']} malignant)", linespacing=1.2, fontsize=6.3)
T(43, 102.3, "*one per nodule\nper screen", color=MUT, fontsize=5.6, linespacing=1.1)

# b preprocessing --------------------------------------------------------------------------------------------------------------
panel("b", 60, 99, 113, 50, "Preprocessing: 1-mm voxels, cube size and intensity scaling")
raw = np.asarray(RAW[iM]).astype(float)
items = (("Compact CNN", 32, (-1000, 400), "32 mm = 32³ voxels\nclip to −1000…400 HU", COL["b"]),
         ("FMCIB", 50, (-1024, 2048), "native: 50 mm = 50³ voxels\nofficial scaling*", "#7a4b12"),
         ("CT-FM", 64, (-1024, 2048), "native: 64 mm = 64³ voxels\n−1024…2048 HU", "#7a4b12"))
for k, (nm, c, (lo, hi), txt, ec) in enumerate(items):
    x = 64 + k * 36; sz = 22 * c / 64
    im(x + (22 - sz) / 2 + 3, 113 + (22 - sz) / 2, sz, sz, ctr(raw, c), lo, hi, ec=ec, lw=1.0)
    bg.add_patch(Rectangle((x + 3, 113), 22, 22, fill=False, ec=MUT, lw=0.5, ls=(0, (2, 1.5)), zorder=5))
    T(x + 14, 139.5, nm, weight="bold"); T(x + 14, 108.2, txt, linespacing=1.25, fontsize=6.3)
T(116.5, 102.6, "Dashed square = 64-mm field; G9 used the 32-mm cube. *(max(HU, −1024) + 1024) / 3072 for G3, G5, G9;\noriginal configuration clip((HU + 1024) / 4096, 0, 1). Frozen models also tested at 32–64 mm (G3a)", color=MUT, fontsize=5.6, linespacing=1.15)

# c architectures ---------------------------------------------------------------------------------------------------------------
panel("c", 1, 45, 172, 50, "Models compared: orange = trained in the primary arm; hatched = pretrained weights")
# compact CNN
T(31, 85, "Compact CNN (CompactRes3D): 0.21 M\nparameters, all trained from scratch", fontsize=6.4, weight="bold", linespacing=1.15)
lay = (("conv\n16", 6), ("pool", 3.6), ("res\n32", 6.5), ("pool", 3.6), ("res\n64", 6.5), ("pool", 3.6), ("GAP", 3.6), ("FC\n32", 5.2), ("head", 5.6))
x = 4
for i, (t, w) in enumerate(lay):
    nt = t in ("pool", "GAP")
    box(x, 66, w, 12, t, COL["b"], fill="#ffffff" if nt else TRAIN, fontsize=5.6, linespacing=1.1, rotation=90 if nt else 0)
    if i < len(lay) - 1: arr((x + w, 72), (x + w + 1.0, 72), lw=0.6)
    x += w + 1.0
T(31, 56.5, "3×3×3 convolutions, 2 residual blocks,\n3 max-pools (stride 8); batch norm, ReLU,\ndropout 0.4; flip, rot90, shift and intensity\naugmentation in the reference arm", fontsize=5.9, color=MUT, linespacing=1.2)
bg.plot([61, 61], [48, 88], color=COL["c"], lw=0.5, ls=(0, (3, 2)))
for k, (nm, tot, blk_, dim) in enumerate((("FMCIB: ResNet-50×2, 184 M", "50-mm cube", "last block 36.7 M", "4096"),
                                          ("CT-FM: SegResEncoder, 77.8 M", "64-mm cube", "last block 14.2 M", "512"))):
    x0 = 64 + k * 55
    T(x0 + 26, 83.5, nm, fontsize=6.4, weight="bold")
    box(x0, 70, 26, 8, "pretrained trunk", COL["b"], fill=TRAIN, hatch="////", fontsize=6.0)
    box(x0 + 27.5, 70, 11, 8, "last\nblock", COL["b"], fill=TRAIN, hatch="////", fontsize=5.8, linespacing=1.05)
    box(x0 + 40, 70, 11, 8, "linear\nhead", COL["b"], fill=TRAIN, fontsize=5.6, linespacing=1.05)
    arr((x0 + 26, 74), (x0 + 27.5, 74), lw=0.7); arr((x0 + 38.5, 74), (x0 + 40, 74), lw=0.7)
    T(x0 + 25.5, 62.5, ("Primary (G9): full fine-tuning, all 184 M\ntrained; 32 mm, 60 epochs, 3 seeds", "Primary (G9): full fine-tuning, all 77.8 M\ntrained; 32 mm, 60 epochs, 3 seeds")[k], fontsize=5.9, color=COL["e"], weight="bold", linespacing=1.2)
    T(x0 + 25.5, 54.8, f"Secondary: frozen (logistic regression on\n{dim}-d features), or {blk_} only\n(no augmentation)", fontsize=5.9, color=MUT, linespacing=1.15)
    T(x0 + 25.5, 48.3, ("Original configuration: old intensity scaling", "Also LoRA, rank 8 (G6)")[k], fontsize=5.6, color=MUT, style="italic")

# d training ----------------------------------------------------------------------------------------------------------------------
panel("d", 1, 1, 84, 40, "Development on LUNA25")
for f in range(5):
    for j in range(5):
        bg.add_patch(Rectangle((5 + j * 6.2, 25 - f * 3.6), 6, 3.2, fc=COL["d"] if j == f else "#e9e4f8", ec="w", lw=0.4, hatch="xxxx" if j == f else None, zorder=4))
T(20.5, 30.8, "5 participant-level folds", fontsize=6.3)
T(20.5, 4.8, "held-out fold (hatched)\nscored once", fontsize=6.0, color=MUT, linespacing=1.15)
T(59, 26.5, "Inner validation: 15% of\ntraining participants picks\nthe checkpoint (best AUROC)\nor the C of the logistic model", fontsize=6.2, linespacing=1.2)
T(59, 10.5, "3 seeds for the CNN and G9;\nablations G1 (augmentation),\nG2 (cube size), G7 and G10\n(training fraction), G3, G5, G6, G8", fontsize=6.2, linespacing=1.2)

# e testing -------------------------------------------------------------------------------------------------------------------------
panel("e", 88, 1, 85, 40, "Independent testing within the NLST")
im(92, 15, 14, 14, ctr(raw, 32), ec=COL["e"]); T(99, 12.4, "malignant", fontsize=6.0, color=MUT)
im(108, 15, 14, 14, ctr(np.asarray(RAW[iB]).astype(float), 32), ec=COL["e"]); T(115, 12.4, "benign", fontsize=6.0, color=MUT)
T(107, 6.3, "32-mm crops of two test nodules", fontsize=5.8, color=MUT)
T(148, 30, "Mean of the fold (and seed) models,\napplied unchanged (no retraining,\nrecalibration or new threshold)", fontsize=6.2, linespacing=1.2)
T(148, 15.5, "Endpoints: AUROC (paired participant\nbootstrap), sensitivity/specificity at the\nLUNA25 threshold, calibration, decision\ncurves; Brock model on linked nodules", fontsize=6.0, linespacing=1.2)

# links
arr((57.2, 124), (59.8, 124), lw=1.6); arr((116.5, 98.8), (116.5, 95.2), lw=1.6); arr((43, 44.8), (43, 41.2), lw=1.6)
arr((85.2, 21), (87.8, 21), lw=1.6)
out = f"{H}/figures/Figure_1"
for e in ("pdf", "eps"): fig.savefig(f"{out}.{e}")
fig.savefig(f"{out}.png", dpi=400); fig.savefig(f"{out}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
print("saved", out, "spacing of example block", meta["spacing"])
