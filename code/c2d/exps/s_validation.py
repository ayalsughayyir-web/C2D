"""Simulator validation (brief §4.10). Outputs go to LatexFiles/results/S_validation/.

1. conservation residual on the truth (must be exactly 0)
2. prayer bumps in the mean profile vs tau (figure)
3. Friday and Ramadan multipliers recovered by a Poisson GLM on simulated arrivals
4. seed reproducibility (same seed -> same hash; distinct seeds -> distinct hashes)
5. counter noise statistics vs configured rates
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm

from c2d.config import RESULTS_DIR, run_label
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.sim import counters
from c2d.sim.params import layouts_cfg, sim_cfg
from c2d.sim.simulate import SITES, simulate
from c2d.sim.weather import heat_excess

OUT = RESULTS_DIR / "S_validation" / ("" if run_label() == "dev" else run_label())
TAU_EDGES = np.arange(-150, 151, 10)


def _design(sl: pd.DataFrame, sp: dict, heat: np.ndarray) -> pd.DataFrame:
    h = sl["hour"].to_numpy()
    X = pd.get_dummies(sl["slot_of_day"], prefix="sod", drop_first=True, dtype=float)
    X["thu"] = (sl["weekday"] == 3).astype(float)
    X["sat"] = (sl["weekday"] == 5).astype(float)
    X["fri"] = sl["is_friday"].astype(float)
    ram = sl["is_ramadan"].to_numpy()
    day = (h >= 6) & (h < 17)
    night = (h >= 18) | (h < 2)
    X["ram_day"] = (ram & day).astype(float)
    X["ram_night"] = (ram & night).astype(float)
    X["ram_other"] = (ram & ~day & ~night).astype(float)
    tau = sl["tau_min"].to_numpy()
    jum = sl["tau_is_jumuah"].to_numpy()
    b = np.digitize(tau, TAU_EDGES)
    for k in range(1, len(TAU_EDGES)):
        inb = b == k
        X[f"tau{k}"] = (inb & ~jum).astype(float)
        X[f"jtau{k}"] = (inb & jum).astype(float)
    midday = (h >= 10) & (h < 17)
    X["heat"] = heat_excess(heat, sp["heat"]["threshold"]) * midday
    X = X.loc[:, X.std() > 0]
    return sm.add_constant(X, has_constant="add")


def _one_seed(seed: int) -> dict:
    r = simulate(seed)
    sl = r.slots
    cons = int(np.abs(np.diff(r.n, axis=1) - (r.a - r.d)).max())
    rec = []
    for i, sp in enumerate(r.site_params):
        open_ = ~r.closed[i]
        X = _design(sl[open_].reset_index(drop=True), sp, r.heat[open_])
        y = r.a[i][open_]
        fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
        b = fit.params
        ap = sp["arrivals"]
        est = {"friday_mult": np.exp(b.get("fri", np.nan)), "ramadan_mult": np.exp(b.get("ram_other", np.nan)),
               "ramadan_day_factor": np.exp(b.get("ram_day", np.nan) - b.get("ram_other", np.nan)),
               "ramadan_night_factor": np.exp(b.get("ram_night", np.nan) - b.get("ram_other", np.nan)),
               "thursday_mult": np.exp(b.get("thu", np.nan)), "saturday_mult": np.exp(b.get("sat", np.nan))}
        true = {"friday_mult": ap["friday_mult"], "ramadan_mult": ap["ramadan"]["mult"],
                "ramadan_day_factor": ap["ramadan"]["day_factor"], "ramadan_night_factor": ap["ramadan"]["night_factor"],
                "thursday_mult": ap["weekday_mult"]["thursday"], "saturday_mult": ap["weekday_mult"]["saturday"]}
        for k in est:
            rec.append({"seed": seed, "site": SITES[i], "parameter": k, "true": true[k], "estimate": float(est[k])})
    prof = []
    edges = np.arange(-180, 181, 15)
    tau = sl["tau_min"].to_numpy()
    normal = sl["season_flag"].eq("normal").to_numpy()
    for i in range(4):
        m = normal & ~r.closed[i]
        bi = np.digitize(tau[m], edges)
        df = pd.DataFrame({"b": bi, "a": r.a[i][m] / r.a[i][m].mean(), "n": r.n[i, :-1][m] / r.capacity[i]})
        g = df[(df.b > 0) & (df.b < len(edges))].groupby("b").mean()
        prof.append(pd.DataFrame({"seed": seed, "site": SITES[i], "tau": edges[g.index - 1] + 7.5,
                                  "arr_rel": g["a"].values, "occ_rel": g["n"].values}))
    o = counters.observe(r, "mixed", seed)
    p = o.params
    ok_i, ok_o, ok_s = ~np.isnan(o.y_in), ~np.isnan(o.y_out), ~np.isnan(o.y_snap)
    nT = r.n[:, :-1]
    kap = p["snapshot"]["kappa"]
    sd = np.sqrt(kap * (1 - kap) * nT + (p["snapshot"]["noise_frac_capacity"] * r.capacity[:, None]) ** 2)
    z = ((o.y_snap - kap * nT) / sd)[ok_s & (nT > 50)]
    cstats = {"seed": seed,
              "in_ratio": o.y_in[ok_i].sum() / r.a[ok_i].sum(), "out_ratio": o.y_out[ok_o].sum() / r.d[ok_o].sum(),
              "snap_ratio": o.y_snap[ok_s].sum() / nT[ok_s].sum(), "snap_z_sd": float(np.std(z)),
              "missing_share_flow": float(np.isnan(o.y_in).mean()), "missing_share_snap": float(np.isnan(o.y_snap).mean())}
    return {"seed": seed, "hash": r.hash(), "conservation_max_abs": cons, "recovery": rec,
            "profile": pd.concat(prof), "counters": cstats}


def run(seeds=range(30), workers: int = 8) -> dict:
    seeds = list(seeds)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one_seed, seeds))
    rerun = _one_seed(seeds[0])["hash"]
    rec = pd.DataFrame([x for r in res for x in r["recovery"]])
    rec["rel_err"] = (rec["estimate"] - rec["true"]) / rec["true"]
    summ = rec.groupby("parameter").agg(n=("rel_err", "size"), mean_rel_err=("rel_err", "mean"),
                                        mean_abs_rel_err=("rel_err", lambda x: np.mean(np.abs(x))),
                                        max_abs_rel_err=("rel_err", lambda x: np.max(np.abs(x)))).reset_index()
    write_table(summ, OUT / "table_multiplier_recovery", 4, "Poisson-GLM recovery of swept multipliers, 30 seeds x 4 sites")
    rec.to_csv(OUT / "multiplier_recovery_all.csv", index=False)
    cs = pd.DataFrame([r["counters"] for r in res])
    lc = layouts_cfg()["nominal"]
    fl = lc["flow"]
    exp_ratio = (1 - fl["miss_in"]) * (1 + fl["overcount"] / (1 - fl["miss_in"]))
    mcfg = lc["missing"]
    exp_missing = 1 - (1 - mcfg["dropout_p"]) * np.exp(-mcfg["burst_rate_per_day"] * np.mean(mcfg["burst_hours"]) / 24)
    ctab = pd.DataFrame([
        {"statistic": "y_in / a", "configured": 1 - fl["miss_in"] + fl["overcount"], "mean_over_seeds": cs.in_ratio.mean(), "min": cs.in_ratio.min(), "max": cs.in_ratio.max()},
        {"statistic": "y_out / d", "configured": 1 - fl["miss_out"] + fl["overcount"], "mean_over_seeds": cs.out_ratio.mean(), "min": cs.out_ratio.min(), "max": cs.out_ratio.max()},
        {"statistic": "y_snap / n (kappa)", "configured": lc["snapshot"]["kappa"], "mean_over_seeds": cs.snap_ratio.mean(), "min": cs.snap_ratio.min(), "max": cs.snap_ratio.max()},
        {"statistic": "sd of standardised snapshot residual", "configured": 1.0, "mean_over_seeds": cs.snap_z_sd.mean(), "min": cs.snap_z_sd.min(), "max": cs.snap_z_sd.max()},
        {"statistic": "missing share (flow)", "configured": exp_missing, "mean_over_seeds": cs.missing_share_flow.mean(), "min": cs.missing_share_flow.min(), "max": cs.missing_share_flow.max()},
        {"statistic": "missing share (snapshot)", "configured": exp_missing, "mean_over_seeds": cs.missing_share_snap.mean(), "min": cs.missing_share_snap.min(), "max": cs.missing_share_snap.max()},
    ])
    write_table(ctab, OUT / "table_counter_stats", 4, "Counter noise statistics vs configuration (layout mixed, nominal values)")
    prof = pd.concat([r["profile"] for r in res]).groupby(["site", "tau"]).mean(numeric_only=True).reset_index()
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.2, ncols=2)
    for s in SITES:
        p = prof[prof.site == s]
        ax[0].plot(p.tau, p.arr_rel, label=f"Site {s}")
        ax[1].plot(p.tau, p.occ_rel, label=f"Site {s}")
    for a_, yl in zip(ax, ("arrivals / site mean", "occupancy / capacity")):
        a_.axvline(0, color="k", lw=0.6, ls="--")
        a_.set_xlabel(r"$\tau$ (min relative to nearest prayer)")
        a_.set_ylabel(yl)
    ax[0].legend(ncol=2)
    ax[0].set_title("(a) mean arrivals vs $\\tau$ (normal-season days, 30 seeds)")
    ax[1].set_title("(b) mean occupancy vs $\\tau$")
    plotstyle.save(f, OUT / "fig_profile_vs_tau.pdf")
    r0 = simulate(0)
    d0 = int(r0.slots.index[r0.slots["is_friday"] & r0.slots["split"].eq("train")][0] // 96) - 3
    sl = slice(d0 * 96, (d0 + 7) * 96)
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.0)
    for i, s in enumerate(SITES):
        ax.plot(r0.slots["ts"].iloc[sl].dt.tz_localize(None), r0.n[i, sl] / r0.capacity[i], label=f"Site {s}")
    ax.axhline(1.0, color="k", lw=0.6, ls="--")
    ax.set_ylabel("occupancy / capacity")
    ax.legend(ncol=4)
    ax.set_title("Example week, seed 0 (synthetic; includes a Friday)")
    plotstyle.save(f, OUT / "fig_example_week.pdf")
    cfg = sim_cfg()
    rows = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + [k])
        elif isinstance(node, list) and len(node) == 2 and all(isinstance(x, (int, float)) for x in node) \
                and path[0] in ("capacity", "arrivals", "dwell", "weather") and "closure" not in path[-1]:
            rows.append({"parameter": ".".join(path), "low": node[0], "high": node[1]})
    walk(cfg, [])
    write_table(pd.DataFrame(rows), OUT / "table_sim_params", 3, "Swept simulator parameter ranges (uniform per seed and site)")
    hashes = [r["hash"] for r in res]
    summary = {
        "run_label": run_label(), "seeds": seeds, "window_start": cfg["window"]["start"], "n_days": cfg["window"]["n_days"],
        "conservation_max_abs_residual_over_seeds": max(r["conservation_max_abs"] for r in res),
        "seed_hash_rerun_matches": rerun == hashes[0], "n_unique_hashes": len(set(hashes)),
        "hashes": {r["seed"]: r["hash"][:16] for r in res},
        "multiplier_recovery": summ.to_dict(orient="records"),
        "counter_stats": ctab.to_dict(orient="records"),
    }
    write_json(summary, OUT / "validation_summary.json")
    return summary
