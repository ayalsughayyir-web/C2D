"""One plot style for every figure (brief §10): vector PDF, IEEE column widths."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL_W = 3.5
DBL_W = 7.16
PALETTE = ["#1b6ca8", "#d1495b", "#3c9a5f", "#edae49", "#6c4f9c", "#5a5a5a"]


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.0,
        "axes.grid": True, "grid.linewidth": 0.3, "grid.alpha": 0.5, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def fig(width: float = COL_W, height: float = 2.2, **kw):
    apply()
    return plt.subplots(figsize=(width, height), **kw)


def save(f, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(path, format="pdf")
    plt.close(f)
