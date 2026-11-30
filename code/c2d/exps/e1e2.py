"""E1 (observability, identifiability, error vs layout) and E2 (estimation on S) - dev runs.

Outputs: LatexFiles/results/E1/dev/, LatexFiles/results/E2/dev/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from c2d.config import RESULTS_DIR, run_label
from c2d.estimation import calibrate as cal
from c2d.estimation import identifiability as idf
from c2d.estimation import observability as obsv
from c2d.estimation.features import pre_prayer_class, schedule_features_S
from c2d.estimation.kf import Z90, interval_metrics
from c2d.estimation.pf import bootstrap_pf
from c2d.estimation.pipeline import T0, estimate_site, site_metrics
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.leakage import SplitGuard
from c2d.eval.stats import boot_ci, holm
from c2d.rng import rng
from c2d.sim import counters
from c2d.sim.params import layouts_cfg
from c2d.sim.simulate import SITES, simulate

E1 = RESULTS_DIR / "E1" / run_label()
E2 = RESULTS_DIR / "E2" / run_label()
LAYOUTS = ("snapshot", "snapshot_anchor", "flow", "flow_anchor", "mixed")


def _test_idx(sim):
    return np.flatnonzero(sim.slots["split"].eq("test").to_numpy())


def seed_job(seed: int) -> list[dict]:
    r = simulate(seed)
    X = schedule_features_S(r.slots, r.heat)
    test = _test_idx(r)
    rows = []
    for lay in LAYOUTS:
        o = counters.observe(r, lay, seed)
        for s in range(4):
            for sch in (True, False):
                e = estimate_site(r, o, s, sch, X)
                m = site_metrics(r, e, s, test)
                rows.append({"seed": seed, "layout": lay, "site": SITES[s], "method": "KF" if sch else "KF-nosched",
                             "has_closure": bool(r.closed[s].any()), **m["kf"],
                             "median_sd_over_cap": float(np.median(np.sqrt(e["filter"].var[test])) / r.capacity[s])})
                if sch:
                    rows.append({"seed": seed, "layout": lay, "site": SITES[s], "method": "naive",
                                 "has_closure": bool(r.closed[s].any()), **m["naive"]})
            if "snapshot" in o.sensors:
                e = estimate_site(r, o, s, True, X, calibrate_q=True)
                m = site_metrics(r, e, s, test)
                rows.append({"seed": seed, "layout": lay, "site": SITES[s], "method": "KF-cal",
                             "has_closure": bool(r.closed[s].any()), **m["kf"], "q_scale": e["info"]["q_scale"],
                             "val_mean_nis": e["info"]["val_mean_nis"],
                             "median_sd_over_cap": float(np.median(np.sqrt(e["filter"].var[test])) / r.capacity[s])})
    return rows


def sweep_job(seed: int) -> list[dict]:
    r = simulate(seed)
    X = schedule_features_S(r.slots, r.heat)
    test = _test_idx(r)
    sw = layouts_cfg()["sweeps"]
    rows = []
    for miss in sw["flow_miss"]:
        for lay in ("flow_anchor", "mixed"):
            o = counters.observe(r, lay, seed, overrides={"flow": {"miss_in": miss, "miss_out": miss}})
            for s in range(4):
                if lay == "flow_anchor" and not r.closed[s].any():
                    continue
                m = site_metrics(r, estimate_site(r, o, s, True, X), s, test)
                rows.append({"seed": seed, "sweep": "flow_miss", "value": miss, "layout": lay, "site": SITES[s], **m["kf"]})
    for kap in sw["snapshot_kappa"]:
        o = counters.observe(r, "snapshot", seed, overrides={"snapshot": {"kappa": kap}})
        for s in range(4):
            m = site_metrics(r, estimate_site(r, o, s, True, X), s, test)
            rows.append({"seed": seed, "sweep": "snapshot_kappa", "value": kap, "layout": "snapshot", "site": SITES[s], **m["kf"]})
    return rows


def pf_job(seed: int) -> list[dict]:
    """PF vs KF on the test window, layout mixed (PF initialised from the KF posterior at test start)."""
    r = simulate(seed)
    X = schedule_features_S(r.slots, r.heat)
    test = _test_idx(r)
    o = counters.observe(r, "mixed", seed)
    rows = []
    for s in range(4):
        e = estimate_site(r, o, s, True, X)
        f = e["filter"]
        t0 = int(test[0])
        from c2d.estimation.kf import ObsModel
        p = o.params
        fp = p["flow"]
        om = ObsModel(y_snap=o.y_snap[s], y_in=o.y_in[s], y_out=o.y_out[s], kappa=p["snapshot"]["kappa"],
                      snap_sd=p["snapshot"]["noise_frac_capacity"] * r.capacity[s],
                      g_in=cal.flow_gain(fp["miss_in"], fp["overcount"]), g_out=cal.flow_gain(fp["miss_out"], fp["overcount"]),
                      flow_var_coef=fp["miss_in"] * (1 - fp["miss_in"]) + fp["overcount"] + 2 * fp["jitter"])
        guard = SplitGuard(r.slots["split"].to_numpy())
        fit_idx = np.flatnonzero(guard.mask(("train",)))
        fit_idx = fit_idx[fit_idx >= T0]
        mu, phi = cal.fit_arrival_mean(X, o.y_in[s] / om.g_in, fit_idx, guard, True)
        closed = np.asarray(r.closed[s], bool)
        mu = np.where(closed, 1e-3, mu)
        cls = pre_prayer_class(r.slots)
        pmf, _ = cal.fit_kernel(o.y_in[s] / om.g_in, o.y_out[s] / om.g_out, cls, 20, fit_idx, guard, 2, exclude=closed)
        pf = bootstrap_pf(om, mu, phi, pmf, cls, t0, len(r.slots), f.mean[t0 - 1], np.sqrt(f.var[t0 - 1]),
                          rng(seed, "pf", s), N=2000, guided=True, closed=closed)
        truth = r.n[s, :-1].astype(float)
        for name, out in (("KF", f), ("PF", pf)):
            rows.append({"seed": seed, "site": SITES[s], "method": name,
                         **interval_metrics(truth, out.mean, out.var, test, float(r.capacity[s]))})
    return rows


def observability_table() -> pd.DataFrame:
    r = simulate(0, n_days=3)
    rows = []
    for s in (0, 2):
        day = slice(96, 192)
        cls = pre_prayer_class(r.slots)[day]
        pm = r.pmf[s, day]
        pmf = np.stack([pm[cls == c].mean(0) if (cls == c).any() else pm.mean(0) for c in (0, 1)])
        anchor = r.anchor[s, day]
        for lay in obsv.LAYOUT_ROWS:
            O = obsv.obs_matrix(lay, pmf, cls, anchor)
            a = obsv.analyse(O, pmf.shape[1] + 2)
            rows.append({"site": SITES[s], "site_has_closure": bool(anchor.any()), "layout": lay, "window_slots": 96, **a})
    return pd.DataFrame(rows)


def identifiability_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    r = simulate(0)
    o = counters.observe(r, "mixed", 0)
    K = 20
    sl = r.slots
    train = np.flatnonzero(sl["split"].eq("train").to_numpy())
    rows, est = [], []
    fp = o.params["flow"]
    g_in, g_out = cal.flow_gain(fp["miss_in"], fp["overcount"]), cal.flow_gain(fp["miss_out"], fp["overcount"])
    for s in (0, 2):
        a = r.a[s, train].astype(float)
        anchor_idx = np.flatnonzero(r.anchor[s, train])
        D = idf.designs(a, K, anchor_idx)
        for name, J in D.items():
            rows.append({"site": SITES[s], "design": f"entries + {name}", **idf.rank_cond(J)})
        rows.append({"site": SITES[s], "design": "snapshots only (entries unknown), 1-day window",
                     **idf.snapshot_only_joint_rank(r.a[s, 96:192], r.pmf[s, 96:192].mean(0))})
        w = r.a[s, train][:, None]
        p_true = (r.pmf[s, train] * w).sum(0) / w.sum()
        ai = np.nan_to_num(o.y_in[s, train] / g_in)
        Do = idf.designs(ai, K, anchor_idx)
        ok_out = ~np.isnan(o.y_out[s, train])[K:]
        p_exit = idf.nnls_estimate(Do["exits"][ok_out], (o.y_out[s, train] / g_out)[K:][ok_out], False)
        cum_in = np.concatenate([[0.0], np.cumsum(ai)[:-1]])
        ok_s = ~np.isnan(o.y_snap[s, train])
        y_snap = o.y_snap[s, train] / o.params["snapshot"]["kappa"] - cum_in
        p_snap = idf.nnls_estimate(Do["snapshots"][ok_s], y_snap[ok_s], True)
        res = {"site": SITES[s], "L1_error_exits": float(np.abs(p_exit - p_true).sum()),
               "L1_error_snapshots": float(np.abs(p_snap - p_true).sum()),
               "true_mean_dwell_slots": float((np.arange(1, K + 1) * p_true).sum()),
               "est_mean_dwell_exits": float((np.arange(1, K + 1) * p_exit).sum()),
               "est_mean_dwell_snapshots": float((np.arange(1, K + 1) * p_snap).sum())}
        if len(anchor_idx):
            y_anc = -cum_in[anchor_idx]
            p_anc = idf.nnls_estimate(Do["anchors"], y_anc, True)
            res.update({"L1_error_anchors": float(np.abs(p_anc - p_true).sum()),
                        "est_mean_dwell_anchors": float((np.arange(1, K + 1) * p_anc).sum())})
        est.append(res)
    return pd.DataFrame(rows), pd.DataFrame(est)


def _summarise(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    out = []
    for k, g in df.groupby(keys):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in metrics:
            if m in g and g[m].notna().any():
                v = g[m].dropna().to_numpy()
                lo, hi = boot_ci(v, seed=0)
                row[m] = float(v.mean())
                row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = lo, hi
        out.append(row)
    return pd.DataFrame(out)


def run(seeds=range(30), workers: int = 8, pf_seeds=range(5), sweep_seeds=range(10)) -> dict:
    seeds = list(seeds)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        main = [x for rows in ex.map(seed_job, seeds) for x in rows]
        sweep = [x for rows in ex.map(sweep_job, list(sweep_seeds)) for x in rows]
        pfr = [x for rows in ex.map(pf_job, list(pf_seeds)) for x in rows]
    df = pd.DataFrame(main)
    E1.mkdir(parents=True, exist_ok=True)
    E2.mkdir(parents=True, exist_ok=True)
    df.to_csv(E2 / "estimation_all_runs.csv", index=False)
    mets = ["MAE_over_cap", "RMSE", "MAE", "cov80", "cov90", "width80_over_cap", "width90_over_cap", "median_sd_over_cap"]
    by_site = _summarise(df, ["layout", "site", "method"], mets)
    write_table(by_site[["layout", "site", "method", "n_seeds", "MAE_over_cap", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi",
                         "cov80", "cov90", "width90_over_cap"]], E2 / "table_estimation_by_site", 4,
                f"E2 {run_label()}: occupancy estimation on S, test window, mean over seeds with 95% bootstrap CI")
    pooled = df.groupby(["seed", "layout", "method"]).mean(numeric_only=True).reset_index()
    by_layout = _summarise(pooled, ["layout", "method"], mets)
    write_table(by_layout[["layout", "method", "n_seeds", "MAE_over_cap", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi",
                           "cov80", "cov90", "width90_over_cap"]], E1 / "table_error_vs_layout", 4,
                f"E1 {run_label()}: estimation error vs layout (site-averaged, test window)")
    tests = []
    for (lay, site), g in df.groupby(["layout", "site"]):
        piv = g.pivot(index="seed", columns="method", values="MAE_over_cap")
        for other in ("KF-nosched", "naive"):
            if other in piv:
                dlt = (piv["KF"] - piv[other]).dropna()
                p = float(wilcoxon(dlt).pvalue) if (dlt != 0).any() else 1.0
                lo, hi = boot_ci(dlt.to_numpy(), seed=1)
                tests.append({"layout": lay, "site": site, "comparison": f"KF - {other}", "mean_diff_MAE_over_cap": float(dlt.mean()),
                              "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": p})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests["p_wilcoxon"].to_numpy())
    write_table(tests, E2 / "table_tests_kf_vs_baselines", 4, f"E2 {run_label()}: paired Wilcoxon over seeds, Holm within the MAE family")
    sw = pd.DataFrame(sweep)
    sw.to_csv(E1 / "sweeps_all_runs.csv", index=False)
    pfdf = pd.DataFrame(pfr)
    pf_sum = _summarise(pfdf, ["site", "method"], ["MAE_over_cap", "cov80", "cov90", "width90_over_cap"])
    write_table(pf_sum, E2 / "table_pf_vs_kf", 4, f"E2 {run_label()}: guided PF (N=2000, arrivals proposed from observed entries) vs KF, layout mixed, test window")
    ob = observability_table()
    write_table(ob, E1 / "table_observability", 4, "E1: observability of the kernel state-space model (1-day window)")
    idr, ide = identifiability_table()
    write_table(idr, E1 / "table_identifiability_rank", 4, "E1: kernel identifiability, rank and condition of designs")
    write_table(ide, E1 / "table_identifiability_nnls", 4, "E1: NNLS kernel recovery from noisy observed counts, seed 0")
    _figures(df, by_layout, sw)
    summary = {"run_label": run_label(), "seeds": seeds, "sweep_seeds": list(sweep_seeds), "pf_seeds": list(pf_seeds),
               "by_layout": by_layout.to_dict(orient="records"), "pf_vs_kf": pf_sum.to_dict(orient="records"),
               "observability": ob.to_dict(orient="records"), "identifiability_rank": idr.to_dict(orient="records"),
               "identifiability_nnls": ide.to_dict(orient="records"),
               "n_tests": int(len(tests)), "n_tests_holm_significant": int((tests["p_holm"] < 0.05).sum())}
    write_json(summary, E2 / "summary.json")
    return summary


def _figures(df, by_layout, sw):
    f, ax = plotstyle.fig(plotstyle.COL_W, 2.3)
    order = list(LAYOUTS)
    for i, meth in enumerate(("KF", "KF-nosched", "naive")):
        g = by_layout[by_layout.method == meth].set_index("layout").reindex(order)
        x = np.arange(len(order)) + (i - 1) * 0.22
        ax.errorbar(x, g["MAE_over_cap"], yerr=[g["MAE_over_cap"] - g["MAE_over_cap_ci_lo"], g["MAE_over_cap_ci_hi"] - g["MAE_over_cap"]],
                    fmt="o", ms=3, capsize=2, label=meth)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace("_", "\n") for o in order])
    ax.set_ylabel("MAE / capacity (test)")
    ax.legend()
    plotstyle.save(f, E1 / "fig_error_vs_layout.pdf")
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.2, ncols=2)
    for lay in ("flow_anchor", "mixed"):
        g = sw[(sw.sweep == "flow_miss") & (sw.layout == lay)].groupby(["seed", "value"]).MAE_over_cap.mean().groupby("value").mean()
        ax[0].plot(g.index, g.values, marker="o", ms=3, label=lay + (" (sites C, D)" if lay == "flow_anchor" else ""))
    ax[0].set_xlabel("flow miss rate (in and out)")
    ax[0].set_ylabel("MAE / capacity")
    ax[0].legend()
    g = sw[sw.sweep == "snapshot_kappa"].groupby(["seed", "value"]).MAE_over_cap.mean().groupby("value").mean()
    ax[1].plot(g.index, g.values, marker="o", ms=3, label="snapshot")
    ax[1].set_xlabel(r"snapshot coverage $\kappa$")
    ax[1].legend()
    plotstyle.save(f, E1 / "fig_error_sweeps.pdf")
    r = simulate(0)
    X = schedule_features_S(r.slots, r.heat)
    test = _test_idx(r)
    w = slice(int(test[0]) + 96 * 5, int(test[0]) + 96 * 8)
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.2, ncols=2)
    for k, (lay, s) in enumerate((("mixed", 0), ("flow_anchor", 2))):
        o = counters.observe(r, lay, 0)
        e = estimate_site(r, o, s, True, X)
        t = r.slots["ts"].iloc[w].dt.tz_localize(None)
        m, sd = e["filter"].mean[w], np.sqrt(e["filter"].var[w])
        c = r.capacity[s]
        ax[k].fill_between(t, np.maximum(m - Z90 * sd, 0) / c, (m + Z90 * sd) / c, alpha=0.3, label="KF 90% interval")
        ax[k].plot(t, r.n[s, w] / c, "k", lw=0.8, label="truth")
        ax[k].plot(t, m / c, lw=0.8, label="KF mean")
        ax[k].set_title(f"Site {SITES[s]}, layout {lay}")
        ax[k].set_ylabel("occupancy / capacity")
        ax[k].tick_params(axis="x", labelrotation=30)
    ax[0].legend()
    plotstyle.save(f, E2 / "fig_example_traces.pdf")
