"""R-3 figures (REPLIES 2026-11-25 C, 2026-11-27 C.5): IEEE single column (3.5 in), 8-pt text, vector PDF, one shared legend below the panels.

 * fig_e6_detection_S.pdf  (redrawn from results/E6/confirmatory/table_e6_detection_S.csv)
 * fig_e5_pareto.pdf       (redrawn from results/E5/confirmatory/episodes_all.csv; the two overload scenarios, E on top and E_induced below)
 * fig_e5v3_pareto.pdf    (stage v3: E at psi = 0.4 against E_induced at psi = 1.2, all methods, both overload scenarios)

The redrawn v2 figures are written to results/figures_r3/ (the v2 record under results/E5 and results/E6 is never overwritten); the v3 figure is
written next to the E5-v3 tables.  Regenerate with `python -m c2d.eval.figures_r3`.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from c2d.config import RESULTS_DIR
from c2d.eval import plotstyle
from c2d.eval.stats import boot_ci

OUT = RESULTS_DIR / "figures_r3"
SCEN = ("ramadan_like_surge", "all_near_capacity")
SCEN_TITLE = {"ramadan_like_surge": "Ramadan-like surge", "all_near_capacity": "all near capacity"}
COL = {"none": "#5a5a5a", "threshold": "#edae49", "deterministic": "#3c9a5f", "c2d_no_integrity": "#6c4f9c", "c2d": "#1b6ca8",
       "oracle": "#000000", "c2d_v2": "#d1495b", "c2d_v3": "#1b6ca8"}
LAB = {"none": "no action", "threshold": "threshold", "deterministic": "deterministic", "c2d_no_integrity": "C2D no coupling", "c2d": "C2D (v2)",
       "oracle": "oracle", "c2d_v2": "C2D-v2", "c2d_v3": "C2D-v3"}
MARK = {"none": "s", "threshold": "^", "deterministic": "v", "oracle": "D", "c2d_v2": "o", "c2d_v3": "*"}


def fig_e6_detection() -> None:
    t = pd.read_csv(RESULTS_DIR / "E6" / "confirmatory" / "table_e6_detection_S.csv")
    fams = ["step", "drift", "replay", "consistent_falsification", "surge_time_dropout"]
    fc = dict(zip(fams, plotstyle.PALETTE))
    f, axes = plotstyle.fig(plotstyle.COL_W, 2.9, ncols=2, sharey=True)
    for ax, split in zip(axes, ("tuning", "held_out")):
        for (fam, det), g in t[t.split == split].groupby(["family", "detector"]):
            g = g.sort_values("magnitude")
            ax.plot(g.magnitude * 100, g.detection_rate, color=fc[fam], ls="-" if det == "integrity" else "--", marker="o", ms=2.2)
        ax.set_title("tuning families" if split == "tuning" else "held-out families")
        ax.set_xlabel("magnitude (% of capacity)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([5, 10, 20, 40])
    axes[0].set_ylabel("detection rate")
    h = [Line2D([], [], color=fc[x], lw=1.2) for x in fams] + [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
    lab = [x.replace("_", " ") for x in fams] + ["integrity (CUSUM)", "threshold"]
    f.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    f.subplots_adjust(bottom=0.36, wspace=0.08)
    plotstyle.save(f, OUT / "fig_e6_detection_S.pdf")


def fig_e5_pareto() -> None:
    df = pd.read_csv(RESULTS_DIR / "E5" / "confirmatory" / "episodes_all.csv")
    f, axes = plotstyle.fig(plotstyle.COL_W, 3.9, nrows=2, ncols=2, sharex=True)
    for j, sc in enumerate(SCEN):
        g = df[df.scenario == sc]
        for i, (metric, yl) in enumerate((("E", "E (person-h)"), ("E_induced", "induced E (person-h)"))):
            ax = axes[i, j]
            if i == 0:
                ax.axhline(g[g.method == "none"]["E"].mean(), color=COL["none"], ls=":", lw=0.9)
                ax.set_title(SCEN_TITLE[sc])
            for m in ("threshold", "deterministic", "c2d_no_integrity", "c2d"):
                d = g[g.method == m]
                rows = []
                for v, gg in d.groupby("v"):
                    lo, hi = boot_ci(gg[metric].to_numpy(), B=2000)
                    rows.append((v, gg[metric].mean(), lo, hi))
                a = np.array(rows)
                ax.plot(a[:, 0], a[:, 1], color=COL[m], marker="o", ms=1.8, lw=0.9)
                ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=COL[m], alpha=0.10 if i == 0 else 0.18, lw=0)
            if i == 1:
                ax.set_yscale("symlog", linthresh=10)
            else:
                ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(yl)
            if i == 1:
                ax.set_xlabel("true compliance")
    h = [Line2D([], [], color=COL["none"], ls=":")] + [Line2D([], [], color=COL[m], marker="o", ms=2.5) for m in ("threshold", "deterministic", "c2d_no_integrity", "c2d")]
    f.legend(h, [LAB[m] for m in ("none", "threshold", "deterministic", "c2d_no_integrity", "c2d")], loc="lower center", ncol=3, frameon=False, fontsize=6.5,
             bbox_to_anchor=(0.5, -0.02))
    f.subplots_adjust(bottom=0.2, hspace=0.12, wspace=0.28)
    plotstyle.save(f, OUT / "fig_e5_pareto.pdf")


def fig_e5v3() -> None:
    p = RESULTS_DIR / "E5_v3" / "confirmatory_v3" / "table_e5v3_by_scenario.csv"
    t = pd.read_csv(p)
    f, axes = plotstyle.fig(plotstyle.COL_W, 2.7, ncols=2, sharey=False)
    for ax, sc in zip(axes, SCEN):
        g = t[t.scenario == sc]
        for m in ("none", "threshold", "deterministic", "c2d_v2", "c2d_v3", "oracle"):
            if m == "none":
                e = g[g.method == "none"].iloc[0]
                x, xl, xh, y, yl, yh = e.E, e.E_lo, e.E_hi, 0.0, 0.0, 0.0
            elif m == "oracle":
                e = g[g.method == "oracle"].iloc[0]
                x, xl, xh, y, yl, yh = e.E, e.E_lo, e.E_hi, e.E_induced, e.E_induced_lo, e.E_induced_hi
            else:
                a = g[(g.method == m) & np.isclose(g.v, 0.4)].iloc[0]
                b = g[(g.method == m) & np.isclose(g.v, 1.2)].iloc[0]
                x, xl, xh, y, yl, yh = a.E, a.E_lo, a.E_hi, b.E_induced, b.E_induced_lo, b.E_induced_hi
            ax.errorbar([x], [y], xerr=[[x - xl], [xh - x]], yerr=[[max(y - yl, 0)], [max(yh - y, 0)]], color=COL[m], marker=MARK[m], ms=5 if m != "c2d_v3" else 7,
                        lw=0.7, capsize=1.2)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(SCEN_TITLE[sc])
        ax.set_xlabel("E at compliance 0.4 (person-h)")
    axes[0].set_ylabel("induced E at compliance 1.2 (person-h)")
    h = [Line2D([], [], color=COL[m], marker=MARK[m], ls="", ms=5) for m in ("none", "threshold", "deterministic", "c2d_v2", "c2d_v3", "oracle")]
    f.legend(h, [LAB[m] + (" (comp. 1.0)" if m == "oracle" else "") for m in ("none", "threshold", "deterministic", "c2d_v2", "c2d_v3", "oracle")],
             loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    f.subplots_adjust(bottom=0.33, wspace=0.32)
    plotstyle.save(f, p.parent / "fig_e5v3_pareto.pdf")


def main() -> None:
    fig_e6_detection()
    fig_e5_pareto()
    if (RESULTS_DIR / "E5_v3" / "confirmatory_v3" / "table_e5v3_by_scenario.csv").exists():
        fig_e5v3()


if __name__ == "__main__":
    main()
