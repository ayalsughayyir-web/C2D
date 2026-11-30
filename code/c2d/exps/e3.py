"""E3: forecasting on D1, D2, D3 and S (dev). Outputs: LatexFiles/results/E3/dev/.

Origins: every slot of the validation and test windows. Validation origins whose target
also lies in validation calibrate split conformal; test origins are evaluated.
TSFM forecasts are produced by c2d.forecast.tsfm (cached per model and series) and read here.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import DATA_PROCESSED, RESULTS_DIR, run_label
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.leakage import SplitGuard
from c2d.eval.stats import block_boot_test, dm_hln, holm
from c2d.forecast import conformal, metrics
from c2d.forecast import models as fm
from c2d.forecast.series import QUANTILES, ForecastSeries, all_series, series_by_name

OUT = RESULTS_DIR / "E3" / run_label()
CACHE = DATA_PROCESSED / "forecasts" / run_label()
TSFMS = ("chronos2", "timesfm25", "moirai2")
REFERENCES = ("dhde_ols", "seasonal_naive")


def origins(fs: ForecastSeries) -> np.ndarray:
    T = len(fs.y_hist)
    t = np.arange(T)
    return t[np.isin(fs.split, ("val", "test")) & (t + max(fs.horizons) < T)]


def trained_job(name: str) -> str:
    fs = series_by_name(name)
    o = origins(fs)
    CACHE.mkdir(parents=True, exist_ok=True)
    for m in fm.MODELS:
        path = CACHE / f"{fs.name}__{m}.npz"
        if path.exists():
            continue
        q = fm.run(m, fs, o)
        np.savez_compressed(path, q=q.astype(np.float32), origins=o)
    return name


def load_preds(fs: ForecastSeries) -> dict[str, np.ndarray]:
    o = origins(fs)
    out = {}
    for m in (*fm.MODELS, *TSFMS):
        p = CACHE / f"{fs.name}__{m}.npz"
        if p.exists():
            z = np.load(p)
            assert np.array_equal(z["origins"], o), (fs.name, m)
            out[m] = z["q"].astype(float)
    return out


def evaluate(fs: ForecastSeries) -> tuple[list[dict], list[dict]]:
    o = origins(fs)
    preds = load_preds(fs)
    rows, tests = [], []
    trm = fs.split == "train"
    scale = metrics.mase_scale(fs.y_true[trm], fs.season)
    guard = SplitGuard(fs.split, fs.name)
    for j, h in enumerate(fs.horizons):
        tgt = o + h
        cal = (fs.split[o] == "val") & (fs.split[tgt] == "val")
        tst = fs.split[o] == "test"
        guard.check(tgt[cal], "conformal calibration", allowed=("val",))
        y_cal, y_tst = fs.y_true[tgt[cal]], fs.y_true[tgt[tst]]
        masks = metrics.peak_masks(fs.y_true, fs.split, tgt[tst])
        losses = {}
        i50, i95 = list(QUANTILES).index(0.5), list(QUANTILES).index(0.95)
        for m, q in preds.items():
            qt = q[tst, j, :]
            med_c = q[cal, j, i50]
            med_t = qt[:, i50]
            scores = np.abs(y_cal - med_c)
            sgn = y_cal - med_c
            fh = med_t > np.nanquantile(med_c, 0.9)
            mk_all = dict(masks, forecast_high=fh)
            ci = {"ucov95_model": y_tst <= qt[:, i95]}
            w95 = conformal.split_q(sgn, 0.95)
            ci["ucov95_split"] = y_tst <= med_t + w95
            ci["ucov95_aci"] = y_tst <= conformal.aci(med_t, y_tst, sgn, 0.95, h, side="upper")[1]
            ci["ucov95_mondrian"] = y_tst <= conformal.mondrian_aci(med_t, y_tst, med_c, sgn, 0.95, h, side="upper")[1]
            for lev in (0.8, 0.9):
                w = conformal.split_q(scores, lev)
                ci[f"cov{int(lev*100)}_split"] = np.abs(y_tst - med_t) <= w
                ci[f"width{int(lev*100)}_split"] = np.full(len(y_tst), 2 * w)
                lo, hi = conformal.aci(med_t, y_tst, scores, lev, h)
                ci[f"cov{int(lev*100)}_aci"] = (y_tst >= lo) & (y_tst <= hi)
                ci[f"width{int(lev*100)}_aci"] = hi - lo
                lo, hi, _ = conformal.mondrian_aci(med_t, y_tst, med_c, scores, lev, h)
                ci[f"cov{int(lev*100)}_mondrian"] = (y_tst >= lo) & (y_tst <= hi)
                ci[f"width{int(lev*100)}_mondrian"] = hi - lo
            for sub, mk in mk_all.items():
                r = {"series": fs.name, "dataset": fs.dataset, "model": m, "h": h,
                     "h_minutes": h * fs.step_min, "subset": sub,
                     **metrics.point_and_prob(y_tst[mk], qt[mk], scale)}
                ok = mk & ~np.isnan(y_tst)
                for k, v in ci.items():
                    r[k] = float(np.mean(v[ok])) if ok.any() else np.nan
                if fs.dataset == "S":
                    r["MAE_over_cap"] = r.get("MAE", np.nan) / fs.meta["capacity"]
                rows.append(r)
            losses[m] = (np.abs(med_t - y_tst), metrics.pinball(y_tst, qt).mean(1))
        day = fs.day[tgt[tst]]
        for ref in REFERENCES:
            if ref not in losses:
                continue
            for m in losses:
                if m == ref:
                    continue
                for li, lname in enumerate(("abs", "pinball")):
                    a, b = losses[m][li], losses[ref][li]
                    res = dm_hln(a, b, h, hac_bandwidth=fs.spd)
                    bt = block_boot_test(a - b, day, seed=j)
                    tests.append({"series": fs.name, "dataset": fs.dataset, "h": h, "model": m, "reference": ref,
                                  "loss": lname, **res, **{k: v for k, v in bt.items() if k != "mean_diff"}})
    return rows, tests


def series_names() -> list[str]:
    from c2d.forecast.series import D3_SITES, s_seeds
    from c2d.sim.simulate import SITES
    return ["D1", "D2", *[f"D3-{s.split('-')[0]}" for s in D3_SITES],
            *[f"S-s{seed}-{site}" for seed in s_seeds() for site in SITES]]


def run(workers: int = 8, stage: str = "all") -> dict:
    """stage: trained (CPU forecasters -> cache), tsfm (GPU foundation models -> cache), eval, or all.

    The stages only fill / read the per-label forecast cache, so ``trained`` and ``tsfm`` can run concurrently
    in two processes; the final ``all`` run then finds everything cached and evaluates (same numbers either way).
    """
    if stage in ("all", "trained"):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(trained_job, series_names()))
    if stage in ("all", "tsfm"):
        from c2d.forecast import tsfm
        series = list(all_series())
        for m in TSFMS:
            tsfm.run(series, origins, m)
        tsfm.provenance()
    if stage in ("trained", "tsfm"):
        return {"stage": stage, "run_label": run_label()}
    series = all_series()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(evaluate, series))
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    tests = pd.DataFrame([t for _, ts in res for t in ts])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "metrics_all.csv", index=False)
    for (ds, loss), idx in tests.groupby(["dataset", "loss"]).groups.items():
        for col in ("p", "p_hac_wide", "p_boot"):
            tests.loc[idx, f"{col}_holm"] = holm(tests.loc[idx, col].fillna(1.0).to_numpy())
    tests.to_csv(OUT / "dm_tests_all.csv", index=False)
    return summarise(df, tests)


def summarise(df: pd.DataFrame, tests: pd.DataFrame) -> dict:
    keep = ["MAE", "MASE", "WQL", "cov80_model", "cov90_model", "cov80_split", "cov90_split",
            "cov80_aci", "cov90_aci", "cov80_mondrian", "cov90_mondrian", "width90_split", "width90_aci", "width90_mondrian",
            "ucov95_model", "ucov95_split", "ucov95_aci", "ucov95_mondrian"]
    pub = df[df.dataset != "S"]
    s = df[df.dataset == "S"]
    s_agg = s.groupby(["model", "h", "subset"])[keep + ["MAE_over_cap"]].mean().reset_index().assign(
        series=f"S ({s.series.nunique()} series mean)")
    tab = pd.concat([pub[["series", "model", "h", "subset"] + keep], s_agg], ignore_index=True)
    lab = run_label()
    for sub in ("overall", "peak_primary", "peak_secondary", "forecast_high"):
        t = tab[tab.subset == sub].drop(columns="subset").sort_values(["series", "h", "MASE"])
        write_table(t, OUT / f"table_e3_{sub}", 3, f"E3 {lab}, test window, subset={sub}")
    mk = lambda c: (tests[f"{c}_holm"] < 0.05)
    sig = tests.assign(better_boot=mk("p_boot") & (tests.mean_diff < 0), worse_boot=mk("p_boot") & (tests.mean_diff > 0),
                       better_dm=mk("p") & (tests.mean_diff < 0), worse_dm=mk("p") & (tests.mean_diff > 0),
                       better_hac=mk("p_hac_wide") & (tests.mean_diff < 0), worse_hac=mk("p_hac_wide") & (tests.mean_diff > 0))
    dm = sig.groupby(["reference", "loss", "model"]).agg(
        n=("p", "size"), better_boot=("better_boot", "sum"), worse_boot=("worse_boot", "sum"),
        better_dm_hln=("better_dm", "sum"), worse_dm_hln=("worse_dm", "sum"),
        better_dm_hac1d=("better_hac", "sum"), worse_dm_hac1d=("worse_hac", "sum")).reset_index()
    write_table(dm, OUT / "table_dm_summary", 0,
                f"E3 {lab}: cells (series x horizon) where the model is significantly better/worse than the reference after Holm over the "
                "(experiment, dataset, loss) family. Primary: day-block bootstrap; sensitivity: DM-HLN (lag h-1) and DM with 1-day Bartlett HAC")
    rank = df[df.subset == "overall"].groupby(["dataset", "model"])[["MASE", "WQL", "cov90_split", "cov90_aci"]].mean().reset_index()
    write_table(rank.sort_values(["dataset", "MASE"]), OUT / "table_e3_by_dataset", 3, f"E3 {run_label()}: mean over series and horizons, overall test subset")
    _figure(df)
    summ = {"run_label": run_label(), "n_series": int(df.series.nunique()), "models": sorted(df.model.unique()),
            "by_dataset": rank.to_dict(orient="records"), "dm_summary": dm.to_dict(orient="records")}
    write_json(summ, OUT / "summary.json")
    return summ


def _figure(df: pd.DataFrame):
    order = ["seasonal_naive", "dhde_ols", "dhde_rf", "dhde_ols_daily", "dhde_rf_daily", "ssm", "lgbm_q", *TSFMS]
    d = df[df.subset == "overall"].groupby(["dataset", "model"]).MASE.mean().unstack(0)
    d = d.reindex([m for m in order if m in d.index])
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.4)
    x = np.arange(len(d))
    w = 0.8 / max(1, d.shape[1])
    for i, ds in enumerate(d.columns):
        ax.bar(x + (i - (d.shape[1] - 1) / 2) * w, d[ds].values, w, label=ds)
    ax.set_xticks(x)
    ax.set_xticklabels(d.index, rotation=30, ha="right")
    ax.set_ylabel("MASE (test, mean over series and horizons)")
    ax.legend(ncol=4)
    plotstyle.save(f, OUT / "fig_e3_mase.pdf")
