"""E5 integrity-inflation sweep (prereg v2a, `planner.gamma_integrity_inflation.sweep: [0.0, 0.5, 1.0, 2.0]`; request R-2).

The frozen v2a lists four values of gamma; the first confirmatory runs used 0 (`no_integrity_coupling`) and 1 (the primary value).
This module runs the whole sweep on the two overload scenarios, the five compliance values of the planner ablations, 30 seeds and the
test window, with the v2a planner unchanged, and reports it as part of v2 whatever it shows. gamma = 0 and gamma = 1 are repeated so
that the table is self-contained; the summary records that they reproduce the earlier ablation runs episode by episode.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval.export import write_table
from c2d.eval.stats import boot_ci, holm
from c2d.exps.e5 import ABL_SCENARIOS, ABL_V, DEV_SEEDS

GAMMAS = tuple(float(g) for g in get("planner.gamma_integrity_inflation.sweep", [0.0, 0.5, 1.0, 2.0]))
PRIMARY = float(get("planner.gamma_integrity_inflation.primary", 1.0))
METRICS = ("E", "E_induced", "VHR", "visitor_cost_min", "viol_rate_slot", "moved")


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, vs = args
    from c2d.closedloop import loop
    ctx = loop.prepare(seed, scenario)
    base = loop.run_episode(ctx, "none", 0.4)["n_true"]
    rows = []
    for v in vs:
        for g in GAMMAS:
            ev = loop.run_episode(ctx, "c2d", v, cfg_over={"gamma": g})
            rows.append({"seed": seed, "scenario": scenario, "gamma": g, "v": v, **loop.metrics(ctx, ev, base)})
    return rows


def _reproduces_ablation_runs(df: pd.DataFrame) -> dict:
    """gamma = 1 must equal `c2d` and gamma = 0 must equal `no_integrity_coupling` of the E5 ablations, seed by seed."""
    p = RESULTS_DIR / "E5_ablations" / run_label() / "episodes_all.csv"
    if not p.exists():
        return {"checked": False}
    ab = pd.read_csv(p)
    out = {"checked": True}
    for g, var in ((1.0, "c2d"), (0.0, "no_integrity_coupling")):
        a = df[df.gamma == g].set_index(["scenario", "seed", "v"])["E"]
        b = ab[ab.variant == var].set_index(["scenario", "seed", "v"])["E"]
        j = a.to_frame("new").join(b.to_frame("old"), how="inner")
        out[f"gamma_{g}_vs_{var}"] = {"n": int(len(j)), "max_abs_diff_E": float((j.new - j.old).abs().max()) if len(j) else None}
    return out


def run(seeds: list[int] | None = None, workers: int = 8) -> dict:
    from scipy.stats import wilcoxon
    lab = run_label()
    out_dir = RESULTS_DIR / "E5_gamma_sweep" / lab
    seeds = seeds if seeds is not None else (DEV_SEEDS[:5] if lab == "dev" else list(range(int(get("planner.seeds", 30)))))
    tasks = [(s, sc, ABL_V) for sc in ABL_SCENARIOS for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_task, tasks):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "episodes_all.csv", index=False)
    agg = []
    for (sc, g, v), grp in df.groupby(["scenario", "gamma", "v"]):
        row = {"scenario": sc, "gamma": g, "v": v, "n_seeds": len(grp)}
        for k in METRICS:
            lo, hi = boot_ci(grp[k].to_numpy(), B=2000)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(grp[k].mean()), lo, hi
        agg.append(row)
    write_table(pd.DataFrame(agg), out_dir / "table_e5_gamma_sweep", 3,
                f"E5 gamma sweep {lab}: mean over seeds (gamma = integrity inflation of sigma; 1.0 is the primary value, 0.0 is no integrity coupling)")
    pairs = []
    for (sc, v), grp in df.groupby(["scenario", "v"]):
        ref = grp[grp.gamma == PRIMARY].set_index("seed")
        for g in GAMMAS:
            if g == PRIMARY:
                continue
            o = grp[grp.gamma == g].set_index("seed")
            for k in ("E", "E_induced"):
                d = (o[k] - ref[k]).dropna()
                lo, hi = boot_ci(d.to_numpy(), B=2000)
                try:
                    p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
                except ValueError:
                    p = 1.0
                pairs.append({"scenario": sc, "v": v, "gamma": g, "metric": k, "n": len(d), "mean_diff": float(d.mean()),
                              "ci_lo": lo, "ci_hi": hi, "p": p})
    pr = pd.DataFrame(pairs)
    pr["p_holm"] = np.nan
    for _, idx in pr.groupby(["scenario", "metric", "v"]).groups.items():
        pr.loc[idx, "p_holm"] = holm(pr.loc[idx, "p"].to_numpy())
    write_table(pr, out_dir / "table_e5_gamma_sweep_vs_primary", 4,
                f"E5 gamma sweep {lab}: gamma minus the primary gamma = {PRIMARY} (positive = larger exceedance than the primary value); "
                "Wilcoxon over seeds, Holm per (scenario, metric, v) over the three other gamma values")
    return {"run_label": lab, "seeds": seeds, "scenarios": list(ABL_SCENARIOS), "compliance": ABL_V, "gammas": list(GAMMAS),
            "n_episodes": int(len(df)), "reproduces_v2_ablation_runs": _reproduces_ablation_runs(df)}
