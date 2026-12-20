"""Shared helpers for the resubmission figures: output folder and saving (never writes into ~/paper_fm/manuscript)."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.dirname(H); OUT = f"{H}/figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name, **k):
    for ext in ("pdf", "eps"): fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", **k)
    fig.savefig(f"{OUT}/{name}.tif", dpi=1200, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"}, **k)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight", **k); plt.close(fig)
