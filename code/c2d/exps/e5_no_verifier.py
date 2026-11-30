"""Ablation `no_verifier` in the closed loop (prereg v2b, X-G4-7): full C2D against C2D with the deterministic verifier switched off.

The verifier re-checks the first-slot moves of every solve against the chance constraints, the caps, the blind-destination rule and
the staggering limit; a failed check withholds the moves. With the verifier off the planner's candidate moves are executed as solved.
Same seeds, scenarios, compliance values and statistics as the v2a planner ablations (c2d.exps.e5.ablations). A null result (the
verifier never rejects a plan in the closed loop, so switching it off changes nothing) is a possible and reportable outcome; the
number of rejected moves is reported.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval.export import write_table
from c2d.eval.stats import boot_ci, holm
from c2d.exps.e5 import ABL_METRICS, ABL_SCENARIOS, ABL_V, DEV_SEEDS


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, vs = args
    from c2d.closedloop import loop
    ctx = loop.prepare(seed, scenario)
    base = loop.run_episode(ctx, "none", 0.4)["n_true"]
    rows = []
    for v in vs:
        for name, ver in (("c2d", True), ("no_verifier", False)):
            ev = loop.run_episode(ctx, "c2d", v, verifier=ver)
            rows.append({"seed": seed, "scenario": scenario, "variant": name, "v": v, **loop.metrics(ctx, ev, base)})
    return rows


def run(seeds: list[int] | None = None, workers: int = 8) -> dict:
    from scipy.stats import wilcoxon
    lab = run_label()
    out_dir = RESULTS_DIR / "E5_no_verifier" / lab
    seeds = seeds if seeds is not None else (DEV_SEEDS[:5] if lab == "dev" else list(range(int(get("planner.seeds", 30)))))
    tasks = [(s, sc, ABL_V) for sc in ABL_SCENARIOS for s in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_task, tasks):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "episodes_all.csv", index=False)
    cols = list(ABL_METRICS) + ["rejected"]
    agg = []
    for (sc, var, v), g in df.groupby(["scenario", "variant", "v"]):
        row = {"scenario": sc, "variant": var, "v": v, "n_seeds": len(g)}
        for k in cols:
            lo, hi = boot_ci(g[k].to_numpy(), B=2000)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        agg.append(row)
    write_table(pd.DataFrame(agg), out_dir / "table_e5_no_verifier", 3, f"E5 no_verifier {lab}: mean over seeds")
    pairs = []
    for (sc, v), g in df.groupby(["scenario", "v"]):
        full = g[g.variant == "c2d"].set_index("seed")
        o = g[g.variant == "no_verifier"].set_index("seed")
        for k in ("E", "E_induced"):
            d = (o[k] - full[k]).dropna()
            lo, hi = boot_ci(d.to_numpy(), B=2000)
            try:
                p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            pairs.append({"scenario": sc, "v": v, "variant": "no_verifier", "metric": k, "n": len(d), "mean_diff": float(d.mean()),
                          "ci_lo": lo, "ci_hi": hi, "p": p, "moves_rejected_by_verifier_full": float(full["rejected"].sum())})
    pr = pd.DataFrame(pairs)
    pr["p_holm"] = np.nan
    for _, idx in pr.groupby(["scenario", "metric", "v"]).groups.items():
        pr.loc[idx, "p_holm"] = holm(pr.loc[idx, "p"].to_numpy())
    write_table(pr, out_dir / "table_e5_no_verifier_vs_full", 4,
                f"E5 no_verifier {lab}: variant minus full C2D (positive = removing the verifier is worse); Wilcoxon, Holm per (scenario, metric, v)")
    return {"run_label": lab, "seeds": seeds, "scenarios": list(ABL_SCENARIOS), "compliance": ABL_V, "n_episodes": int(len(df)),
            "rejected_total_full": int(df[df.variant == "c2d"]["rejected"].sum())}
