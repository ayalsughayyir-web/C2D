"""E5-v3 (stage v3, prereg `planner_v3` and `hypotheses_v3`): closed-loop planning with the redesigned planner HC_PF.

Methods on the same seeds, days and true-compliance values (paired): no action, threshold rule, deterministic planner, oracle, the frozen v2a
C2D (gamma = 1, v2 blind rule) and C2D-v3 (the v2a planner with gamma = 0 and the no-data-only exclusion). Window W2, test split, the six v2a
scenarios, the 13-point compliance sweep. Confirmatory seeds 200-229 (label confirmatory_v3); dev_v3 smoke runs use seeds 0-1 and are never
results.  Hypotheses H7a, H7b, H7c exactly as frozen: one-sided Wilcoxon signed-rank (zero_method zsplit), Holm within each family.
"""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci, holm

CONF_SEEDS = list(range(200, 230))
DEV_SEEDS = [0, 1]
CLAIM_SCEN = ("ramadan_like_surge", "all_near_capacity")
METRICS = ("E", "VHR", "visitor_cost_min", "viol_rate_slot", "viol_day", "fairness_gini", "stability_l1", "moved", "E_induced", "n_new_viol_slots")
V3_OVER = {"gamma": 0.0}
B = 10000
MARGIN_FRAC = 0.05
PROT_FRAC = 0.2


def seeds_for(lab: str) -> list[int]:
    return CONF_SEEDS if lab == "confirmatory_v3" else DEV_SEEDS


def out_dir(lab: str):
    return RESULTS_DIR / "E5_v3" / lab


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, vs = args
    from c2d.closedloop import loop
    ctx = loop.prepare(seed, scenario)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    ref = {"seed": seed, "scenario": scenario, "day": ctx.day}
    rows = [{**ref, "method": "none", "v": float("nan"), **loop.metrics(ctx, none, base, extra=True)}]
    ev = loop.run_episode(ctx, "oracle", 1.0)
    rows.append({**ref, "method": "oracle", "v": 1.0, **loop.metrics(ctx, ev, base, extra=True)})
    for v in vs:
        for name, method, kw in (("threshold", "threshold", {}), ("deterministic", "deterministic", {}), ("c2d_v2", "c2d", {}),
                                 ("c2d_v3", "c2d", {"cfg_over": V3_OVER, "blind_rule": "nodata"})):
            ev = loop.run_episode(ctx, method, v, **kw)
            rows.append({**ref, "method": name, "v": v, **loop.metrics(ctx, ev, base, extra=True)})
    return rows


def run(seeds: list[int] | None = None, vs: list[float] | None = None, workers: int = 12, scenarios: tuple | None = None) -> dict:
    lab = run_label()
    od = out_dir(lab)
    od.mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds is not None else seeds_for(lab)
    vs = vs if vs is not None else (list(get("planner_v3.compliance_sweep")) if lab == "confirmatory_v3" else [0.2, 0.4, 0.6, 1.0, 1.2])
    scenarios = scenarios or (tuple(get("planner_v3.scenarios")) if lab == "confirmatory_v3" else CLAIM_SCEN)
    part = od / "episodes_partial.csv"
    done, rows = set(), []
    if part.exists():
        prev = pd.read_csv(part)
        done = set(zip(prev.seed, prev.scenario))
        rows = prev.to_dict("records")
    todo = [(s, sc, vs) for sc in scenarios for s in seeds if (s, sc) not in done]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, t): t for t in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.extend(r)
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"E5_v3 task {i}/{len(todo)} done (seed {futs[f][0]}, {futs[f][1]})", flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "method", "v", "seed"], na_position="first").reset_index(drop=True)
    df.to_csv(od / "episodes_all.csv", index=False)
    summary = analyse(df, od)
    summary.update({"run_label": lab, "seeds": seeds, "compliance_grid": vs, "scenarios": list(scenarios), "n_episodes": int(len(df))})
    part.unlink(missing_ok=True)
    return summary


def _wide(df: pd.DataFrame, sc: str, metric: str) -> dict:
    """{(method, v): Series indexed by seed} for one scenario."""
    g = df[df.scenario == sc]
    out = {}
    for (m, v), gg in g.groupby(["method", "v"], dropna=False):
        out[(m, None if pd.isna(v) else round(float(v), 4))] = gg.set_index("seed")[metric]
    return out


def _wilcoxon_less(x: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    x = np.asarray(x, float)
    if not np.any(x != 0):
        return 1.0
    try:
        return float(wilcoxon(x, zero_method="zsplit", alternative="less").pvalue)
    except ValueError:
        return 1.0


def _cell(d: pd.Series, shift: float = 0.0) -> dict:
    d = d.dropna()
    lo, hi = boot_ci(d.to_numpy(), seed=0, B=B)
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "shift": float(shift),
            "mean_diff_minus_shift": float(d.mean() - shift), "p": _wilcoxon_less((d - shift).to_numpy())}


def hypotheses(df: pd.DataFrame) -> pd.DataFrame:
    """H7a, H7b, H7c (two parts): one row per frozen cell with the paired mean difference, its 95% bootstrap CI, the margin (shift), the one-sided
    Wilcoxon p-value and the Holm-adjusted p-value within the family."""
    rows = []
    for sc in CLAIM_SCEN:
        E, EI = _wide(df, sc, "E"), _wide(df, sc, "E_induced")
        m_s = MARGIN_FRAC * float(E[("none", None)].mean())
        for v in (0.2, 0.4, 0.6):
            rows.append({"family": "H7a", "scenario": sc, "v": v, "comparison": "E(v3) - E(deterministic) < m_s", "metric": "E", "margin": m_s,
                         **_cell(E[("c2d_v3", v)] - E[("deterministic", v)], shift=m_s)})
            rows.append({"family": "H7c_part1", "scenario": sc, "v": v, "comparison": "E(v3) - E(v2) < 0", "metric": "E", "margin": 0.0,
                         **_cell(E[("c2d_v3", v)] - E[("c2d_v2", v)])})
        for v in (1.0, 1.2):
            for ref in ("deterministic", "threshold"):
                rows.append({"family": "H7b", "scenario": sc, "v": v, "comparison": f"E_induced(v3) - E_induced({ref}) < 0", "metric": "E_induced", "margin": 0.0,
                             **_cell(EI[("c2d_v3", v)] - EI[(ref, v)])})
            marg = PROT_FRAC * float(EI[("deterministic", v)].mean() - EI[("c2d_v2", v)].mean())
            rows.append({"family": "H7c_part2", "scenario": sc, "v": v, "comparison": "E_induced(v3) - E_induced(v2) < 0.2 x [E_induced(det) - E_induced(v2)]",
                         "metric": "E_induced", "margin": marg, **_cell(EI[("c2d_v3", v)] - EI[("c2d_v2", v)], shift=marg)})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for fam, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    t["reject"] = t["p_holm"] < float(get("statistics_v3.alpha", 0.05))
    return t


def verdicts(t: pd.DataFrame) -> dict:
    out = {}
    for fam, g in t.groupby("family"):
        out[fam] = {"supported": bool(g["reject"].all()), "cells_rejecting": int(g["reject"].sum()), "cells": int(len(g)),
                    "cells_passing": [f"{r.scenario}, v={r.v}" + (f", vs {r.comparison.split('(')[2].split(')')[0]}" if fam == "H7b" else "")
                                      for r in g[g["reject"]].itertuples()],
                    "cells_failing": [f"{r.scenario}, v={r.v}" + (f", vs {r.comparison.split('(')[2].split(')')[0]}" if fam == "H7b" else "")
                                      for r in g[~g["reject"]].itertuples()]}
    return out


def analyse(df: pd.DataFrame, od) -> dict:
    lab = run_label()
    agg = []
    for (sc, m, v), g in df.groupby(["scenario", "method", "v"], dropna=False):
        row = {"scenario": sc, "method": m, "v": v, "n_seeds": len(g)}
        for k in METRICS:
            lo, hi = boot_ci(g[k].to_numpy(), B=B)
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        agg.append(row)
    agg = pd.DataFrame(agg)
    write_table(agg[["scenario", "method", "v", "n_seeds", "E", "E_lo", "E_hi", "E_induced", "E_induced_lo", "E_induced_hi", "n_new_viol_slots", "VHR", "visitor_cost_min",
                     "viol_rate_slot", "viol_day", "fairness_gini", "stability_l1", "moved"]], od / "table_e5v3_by_scenario", 3,
                f"E5-v3 {lab}: mean over seeds per scenario, method and true compliance v (95% bootstrap CI over seeds for E and E_induced)")
    t = hypotheses(df)
    write_table(t[["family", "scenario", "v", "comparison", "n", "mean_diff", "ci_lo", "ci_hi", "margin", "mean_diff_minus_shift", "p", "p_holm", "reject"]],
                od / "table_e5v3_hypotheses", 4,
                f"E5-v3 {lab}: frozen cells of H7a, H7b, H7c; paired differences (v3 minus reference), one-sided Wilcoxon on difference minus margin, Holm within family")
    v = verdicts(t)
    write_json(v, od / "verdicts_e5v3.json")
    return {"verdicts": v}


def reanalyse(lab: str = "confirmatory_v3") -> dict:
    import os
    os.environ["C2D_RUN_LABEL"] = lab
    od = out_dir(lab)
    return analyse(pd.read_csv(od / "episodes_all.csv"), od)
