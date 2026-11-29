"""Shared plot style and data paths for the evaluation figures.

Black only, hairline strokes, inward ticks on all four sides, serif type, no grid. Series differ by marker and line
style so that every distinction survives a grayscale print.
"""
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parent / "data"     # the run summaries the plots read
LOAD = RES / "load_runs"
OUT = Path(__file__).resolve().parent / "out"      # plots, and their points under out/src/
(OUT / "src").mkdir(parents=True, exist_ok=True)

COLUMN_IN = 3.5                                     # IEEEtran \columnwidth, 252 pt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIX Two Text"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "lines.linewidth": 0.7,
    "lines.markersize": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "legend.frameon": True,
    "legend.edgecolor": "black",
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "pdf.fonttype": 42,
    "axes.grid": False,
})


def legend(ax, **kw):
    lg = ax.legend(**kw)
    lg.get_frame().set_linewidth(0.4)
    return lg
