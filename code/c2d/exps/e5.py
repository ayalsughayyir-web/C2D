"""E5: closed-loop planning (brief s.6.7). Scenarios x seeds x methods x true compliance (the planner never sees it).

Methods: none, threshold (DHDE-style), deterministic (sigma = 0), c2d_no_integrity (gamma = 0), c2d, oracle (true future,
perfect compliance). Stats: paired Wilcoxon over seeds, Holm per (scenario, metric, compliance) family, bootstrap CIs.
Dev runs use 5 seeds and a coarse compliance grid; the confirmatory run (after the v2 freeze) uses 30 seeds and the
13-point prereg grid.
"""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci, holm

DEV_SEEDS = list(range(100, 110))
V_DEV = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
METHODS = ("threshold", "deterministic", "c2d_no_integrity", "c2d")
METRICS = ("E", "VHR", "visitor_cost_min", "viol_rate_slot", "viol_day", "fairness_gini", "stability_l1", "moved", "E_induced",
           "n_new_viol_slots")


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, vs, cert_dir = args
    from c2d.closedloop import loop
    from c2d.planner import certificate as cert
    ctx = loop.prepare(seed, scenario)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    rows = [{"seed": seed, "scenario": scenario, "method": "none", "v": float("nan"), **loop.metrics(ctx, none, base)}]
    ev = loop.run_episode(ctx, "oracle", 1.0)
    rows.append({"seed": seed, "scenario": scenario, "method": "oracle", "v": 1.0, **loop.metrics(ctx, ev, base)})
    for method in METHODS:
        for v in vs:
            ev = loop.run_episode(ctx, method, v)
            rows.append({"seed": seed, "scenario": scenario, "method": method, "v": v, **loop.metrics(ctx, ev, base)})
    return rows


ABL_SCENARIOS = ("ramadan_like_surge", "all_near_capacity")
ABL_V = [0.2, 0.4, 0.6, 1.0, 1.2]
ABL_VARIANTS = ("no_schedule_conditioning", "no_integrity_coupling", "no_caps_or_staggering", "weighted_sum_instead_of_lexicographic")
ABL_METRICS = ("E", "E_induced", "VHR", "visitor_cost_min", "viol_rate_slot", "moved")


def _abl_task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, vs = args
    from c2d.closedloop import loop
    ctx = loop.prepare(seed, scenario)
    base = loop.run_episode(ctx, "none", 0.4)["n_true"]
    ctx_ns = loop.prepare(seed, scenario, schedule=False)
    rows = []
    for v in vs:
        runs = [("c2d", ctx, "c2d", None), ("no_integrity_coupling", ctx, "c2d_no_integrity", None),
                ("no_caps_or_staggering", ctx, "c2d", {"caps": False}),
                ("weighted_sum_instead_of_lexicographic", ctx, "c2d", {"lexicographic": False}),
                ("no_schedule_conditioning", ctx_ns, "c2d", None)]
        for name, cx, method, over in runs:
            ev = loop.run_episode(cx, method, v, cfg_over=over)
            rows.append({"seed": seed, "scenario": scenario, "variant": name, "v": v, **loop.metrics(cx, ev, base)})
    return rows


def ablations(seeds: list[int] | None = None, workers: int = 8) -> dict:
    """E5 ablations (prereg `ablations`, stage v2a): the full C2D planner against four single-component removals."""
    from scipy.stats import wilcoxon
    lab = run_label()
    out_dir = RESULTS_DIR / "E5_ablations" / lab
    seeds = seeds if seeds is not None else (DEV_SEEDS[:5] if lab == "dev" else list(range(int(get("planner.seeds", 30)))))
    tasks = [(s, sc, ABL_V) for sc in ABL_SCENARIOS for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_abl_task, tasks):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "episodes_all.csv", index=False)
    agg = []
    for (sc, var, v), g in df.groupby(["scenario", "variant", "v"]):
        row = {"scenario": sc, "variant": var, "v": v, "n_seeds": len(g)}
        for k in ABL_METRICS:
            lo, hi = boot_ci(g[k].to_numpy(), B=2000)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        agg.append(row)
    write_table(pd.DataFrame(agg), out_dir / "table_e5_ablations", 3, f"E5 ablations {lab}: mean over seeds")
    pairs = []
    for (sc, v), g in df.groupby(["scenario", "v"]):
        full = g[g.variant == "c2d"].set_index("seed")
        for var in ABL_VARIANTS:
            o = g[g.variant == var].set_index("seed")
            for k in ("E", "E_induced"):
                d = (o[k] - full[k]).dropna()
                lo, hi = boot_ci(d.to_numpy(), B=2000)
                try:
                    p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
                except ValueError:
                    p = 1.0
                pairs.append({"scenario": sc, "v": v, "variant": var, "metric": k, "n": len(d), "mean_diff": float(d.mean()),
                              "ci_lo": lo, "ci_hi": hi, "p": p})
    pr = pd.DataFrame(pairs)
    pr["p_holm"] = np.nan
    for _, idx in pr.groupby(["scenario", "metric", "v"]).groups.items():
        pr.loc[idx, "p_holm"] = holm(pr.loc[idx, "p"].to_numpy())
    write_table(pr, out_dir / "table_e5_ablations_vs_full", 4,
                f"E5 ablations {lab}: variant minus full C2D (positive = removing the component is worse); Wilcoxon, Holm per (scenario, metric, v)")
    return {"run_label": lab, "seeds": seeds, "scenarios": list(ABL_SCENARIOS), "compliance": ABL_V, "n_episodes": int(len(df))}


def certificates(seed: int, scenarios, lab: str, v: float = 0.4) -> list[str]:
    """One decision certificate per scenario (the middle committed decision of a C2D day), validated against the schema."""
    from c2d.closedloop import loop
    from c2d.planner import certificate as cert
    done = []
    for sc in scenarios:
        ctx = loop.prepare(seed, sc)
        ev = loop.run_episode(ctx, "c2d", v, want_cert=True)
        if not ev["certs"]:
            continue
        c = ev["certs"][len(ev["certs"]) // 2]
        pl = ctx.planners[loop.planner_cfg("c2d")]
        vr = pl.verify(c["res"], c["mu0"], c["sig0"], c["I"])
        js = cert.build(pl, c["res"], c["mu0"], c["sig0"], c["I"], c["t"], vr)
        js["context"] = {"seed": seed, "scenario": sc, "true_compliance": v, "run_label": lab}
        write_json(js, RESULTS_DIR / "E5" / lab / f"certificate_example_{sc}.json")
        done.append(sc)
    return done


def run(seeds: list[int] | None = None, vs: list[float] | None = None, workers: int = 8, scenarios: tuple | None = None) -> dict:
    from c2d.planner import certificate as cert
    lab = run_label()
    out_dir = RESULTS_DIR / "E5" / lab
    seeds = seeds if seeds is not None else (DEV_SEEDS if lab == "dev" else list(range(int(get("planner.seeds", 30)))))
    vs = vs if vs is not None else (V_DEV if lab == "dev" else list(get("planner.compliance.sweep")))
    scenarios = scenarios or tuple(get("planner.scenarios"))
    cert.write_schema(RESULTS_DIR / "E5" / "certificate_schema.json")
    tasks = [(s, sc, vs, lab) for sc in scenarios for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_task, tasks):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "episodes_all.csv", index=False)
    summary = summarise(df, out_dir)
    summary.update({"run_label": lab, "seeds": seeds, "compliance_grid": vs, "scenarios": list(scenarios),
                    "certificates": certificates(seeds[0], [s for s in scenarios if s in ("all_near_capacity", "ramadan_like_surge", "friday")], lab)})
    return summary


def summarise(df: pd.DataFrame, out_dir) -> dict:
    from scipy.stats import wilcoxon
    lab = run_label()
    agg = []
    for (sc, m, v), g in df.groupby(["scenario", "method", "v"], dropna=False):
        row = {"scenario": sc, "method": m, "v": v, "n_seeds": len(g)}
        for k in METRICS:
            lo, hi = boot_ci(g[k].to_numpy(), B=2000)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        agg.append(row)
    agg = pd.DataFrame(agg)
    write_table(agg[["scenario", "method", "v", "n_seeds", "E", "E_lo", "E_hi", "E_induced", "n_new_viol_slots", "VHR", "visitor_cost_min",
                     "viol_rate_slot", "viol_day", "fairness_gini", "stability_l1", "moved"]], out_dir / "table_e5_by_scenario", 3,
                f"E5 {lab}: mean over seeds per scenario, method and true compliance v")
    pooled = df.groupby(["method", "v", "seed"], dropna=False)[list(METRICS)].mean().reset_index()
    prow = []
    for (m, v), g in pooled.groupby(["method", "v"], dropna=False):
        row = {"method": m, "v": v, "n": len(g)}
        for k in METRICS:
            lo, hi = boot_ci(g[k].to_numpy(), B=2000)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        prow.append(row)
    prow = pd.DataFrame(prow)
    write_table(prow[["method", "v", "n", "E", "E_lo", "E_hi", "E_induced", "n_new_viol_slots", "VHR", "visitor_cost_min", "viol_rate_slot",
                      "viol_day", "moved"]],
                out_dir / "table_e5_pooled", 3, f"E5 {lab}: mean over scenarios and seeds")
    pairs = []
    for sc, g in df.groupby("scenario"):
        for v in sorted(g["v"].dropna().unique()):
            c = g[(g.method == "c2d") & (g.v == v)].set_index("seed")
            for other in ("none", "threshold", "deterministic", "c2d_no_integrity", "oracle"):
                o = g[(g.method == other) & ((g.v == v) | (other in ("none", "oracle")))].set_index("seed")
                for k in ("E", "E_induced", "VHR", "visitor_cost_min", "viol_rate_slot"):
                    d = (c[k] - o[k]).dropna()
                    if len(d) < 2:
                        continue
                    lo, hi = boot_ci(d.to_numpy(), B=2000)
                    try:
                        p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
                    except ValueError:
                        p = 1.0
                    pairs.append({"scenario": sc, "v": v, "reference": other, "metric": k, "n": len(d), "mean_diff": float(d.mean()),
                                  "ci_lo": lo, "ci_hi": hi, "p": p})
    pr = pd.DataFrame(pairs)
    if len(pr):
        pr["p_holm"] = np.nan
        for _, idx in pr.groupby(["scenario", "metric", "v"]).groups.items():
            pr.loc[idx, "p_holm"] = holm(pr.loc[idx, "p"].to_numpy())
        write_table(pr, out_dir / "table_e5_paired_c2d_vs", 4, f"E5 {lab}: C2D minus reference (negative = C2D lower); Wilcoxon over seeds, Holm per (scenario, metric, v)")
    _figure(df, out_dir)
    return {"n_episodes": int(len(df)), "episodes_per_method": df.groupby("method").size().to_dict()}


def _figure(df: pd.DataFrame, out_dir) -> None:
    import matplotlib.pyplot as plt
    scs = list(df["scenario"].unique())
    f, axes = plotstyle.fig(plotstyle.DBL_W, 4.2, nrows=2, ncols=3, sharex=True)
    cols = {"none": "#5a5a5a", "threshold": "#edae49", "deterministic": "#3c9a5f", "c2d_no_integrity": "#6c4f9c", "c2d": "#1b6ca8"}
    for ax, sc in zip(axes.ravel(), scs):
        g = df[df.scenario == sc]
        for m, c in cols.items():
            if m == "none":
                ax.axhline(g[g.method == "none"]["E"].mean(), color=c, ls=":", lw=0.8, label="no action")
                continue
            a = g[g.method == m].groupby("v")["E"].agg(["mean", "std", "count"]).reset_index()
            ax.plot(a["v"], a["mean"], color=c, marker="o", ms=2.5, label=m.replace("_", " "))
            ax.fill_between(a["v"], a["mean"] - 1.96 * a["std"] / np.sqrt(a["count"]), a["mean"] + 1.96 * a["std"] / np.sqrt(a["count"]),
                            color=c, alpha=0.15, lw=0)
        orc = g[g.method == "oracle"]["E"].mean()
        ax.axhline(orc, color="k", ls="--", lw=0.8, label="oracle")
        ax.set_title(sc.replace("_", " "))
        ax.set_yscale("symlog", linthresh=10)
    for ax in axes[1]:
        ax.set_xlabel("true mean compliance v")
    for ax in axes[:, 0]:
        ax.set_ylabel("E (person-hours over capacity)")
    h, l = axes[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", ncol=7, frameon=False)
    plotstyle.save(f, out_dir / "fig_e5_pareto.pdf")
