"""E4: zero-shot transfer of a global forecaster (dev). Outputs: LatexFiles/results/E4/dev/.

Common grid: 30 min; horizons 1, 2, 6 steps (30 min, 1 h, 3 h). Occupancy-type series only:
- D1 gym occupancy (10-min last observations averaged to 30 min)
- D2 *derived* occupancy = night-anchored KF main-door net-flow state (review B7)
- S true occupancy (history = KF estimate, layout mixed), dev seeds x 4 sites
Each series is divided by the mean of its own TRAIN-window history (scale from train only).
Model: one global LightGBM-quantile per horizon and quantile on generic features (normalised lags,
time of day, weekend). Transfer = trained on source series' train windows; in-domain = trained on
the target series' own train window. Gap = metric(transfer) - metric(in-domain).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, run_label
from c2d.eval.export import write_json, write_table
from c2d.eval.leakage import SplitGuard
from c2d.eval.stats import block_boot_test, dm_hln, holm
from c2d.forecast import metrics
from c2d.forecast.series import QUANTILES, S_DEV_SEEDS

OUT = RESULTS_DIR / "E4" / run_label()
H = (1, 2, 6)
SPD = 48


@dataclass
class S30:
    name: str
    group: str
    site: str
    ts: pd.DatetimeIndex
    hist: np.ndarray
    true: np.ndarray
    split: np.ndarray
    scale: float


def _to30(ts: pd.DatetimeIndex, *arrays, split=None):
    df = pd.DataFrame({f"a{i}": a for i, a in enumerate(arrays)}, index=ts)
    r = df.resample("30min").mean()
    sp = pd.Series(split, index=ts).resample("30min").first().to_numpy() if split is not None else None
    return r.index, [r[f"a{i}"].to_numpy() for i in range(len(arrays))], sp


def build() -> list[S30]:
    from c2d.estimation import calibrate as cal, kf
    from c2d.estimation.features import schedule_features_hourly_weekday
    from c2d.exps import e2_d2
    from c2d.forecast.series import load_d1, load_s
    out = []
    d1 = load_d1()
    ts, (y,), sp = _to30(d1.ts, d1.y_hist, split=d1.split)
    out.append(("D1", "D1", "gym", ts, y, y, sp))
    df = e2_d2.load()
    T = len(df)
    g = SplitGuard(df["split"].to_numpy(), "D2")
    start = e2_d2.choose_window(df, g)
    fit_idx = np.flatnonzero(g.mask(("train",)))
    X = schedule_features_hourly_weekday(df["ts"])
    mu, phi = cal.fit_arrival_mean(X, df["in"].to_numpy(), fit_idx, g, True)
    pmf, disp = cal.fit_kernel(df["in"].to_numpy(), df["out"].to_numpy(), np.zeros(T, int), e2_d2.K_D2, fit_idx, g, 1)
    om = kf.ObsModel(y_in=df["in"].to_numpy(), y_out=df["out"].to_numpy(), anchor=(df["slot_of_day"] == start).to_numpy(),
                     g_in=1.0, g_out=1.0, flow_var_coef=0.1, anchor_states=(0,))
    occ = np.maximum(kf.kernel_kf(om, mu, phi, pmf, np.zeros(T, int), 0, T, 0.0, 20.0, dep_disp=disp).mean, 0.0)
    out.append(("D2", "D2", "calit2", pd.DatetimeIndex(df["ts"]), occ, occ, df["split"].to_numpy()))
    for fs in load_s():
        ts, (h, t), sp = _to30(fs.ts, fs.y_hist, fs.y_true, split=fs.split)
        out.append((fs.name, "S", fs.meta["site"], ts, h, t, sp))
    res = []
    for name, grp, site, ts, h, t, sp in out:
        sc = float(np.nanmean(h[sp == "train"]))
        res.append(S30(name, grp, site, ts, h / sc, t / sc, sp, sc))
    return res


def feats(s: S30, t: np.ndarray, h: int) -> np.ndarray:
    y = s.hist
    T = len(y)

    def at(i):
        v = np.full(len(i), np.nan)
        ok = (i >= 0) & (i < T)
        v[ok] = y[i[ok]]
        return v
    with np.errstate(all="ignore"):
        cols = [at(t), at(t - 1), at(t - 2), at(t - 3), np.nanmean(np.stack([at(t - k) for k in range(4)]), 0),
                np.nanmean(np.stack([at(t - k) for k in range(12)]), 0)]
    tgt = t + h
    for back in (SPD, 7 * SPD):
        src = tgt - back
        cols.append(np.where(src <= t, at(src), np.nan))
    tt = s.ts[np.minimum(tgt, T - 1)]
    hr = tt.hour + tt.minute / 60
    cols += [np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), (tt.dayofweek >= 5).astype(float)]
    return np.column_stack(cols)


def _rows(s: S30, h: int, which: str) -> np.ndarray:
    t = np.arange(len(s.hist) - h)
    if which == "train":
        ok = (s.split[t] == "train") & (s.split[t + h] == "train") & ~np.isnan(s.hist[t + h])
    else:
        ok = s.split[t] == "test"
    return t[ok]


def fit_predict(train: list[S30], target: S30) -> np.ndarray:
    import lightgbm as lgb
    q_out = {}
    for h in H:
        A, b = [], []
        for s in train:
            r = _rows(s, h, "train")
            SplitGuard(s.split, s.name).check(np.unique(np.concatenate([r, r + h])), "E4 fit")
            A.append(feats(s, r, h))
            b.append(s.hist[r + h])
        A, b = np.vstack(A), np.concatenate(b)
        te = _rows(target, h, "test")
        B = feats(target, te, h)
        Q = np.zeros((len(te), len(QUANTILES)))
        for k, q in enumerate(QUANTILES):
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=200, learning_rate=0.05,
                                  num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=0, n_jobs=1, verbose=-1)
            m.fit(A, b)
            Q[:, k] = m.predict(B)
        Q.sort(axis=1)
        q_out[h] = (te, np.maximum(Q, 0.0))
    return q_out


def _job(args):
    exp, target_name, train_names, cond = args
    allS = {s.name: s for s in _SERIES}
    preds = fit_predict([allS[n] for n in train_names], allS[target_name])
    return exp, target_name, cond, preds


def _init(series):
    global _SERIES
    _SERIES = series


def run(workers: int = 8) -> dict:
    series = build()
    by = {s.name: s for s in series}
    S = [s for s in series if s.group == "S"]
    jobs = []
    pub = ["D1", "D2"]
    for s in S:
        jobs.append(("public_to_S", s.name, pub, "transfer"))
        jobs.append(("public_to_S", s.name, [s.name], "in_domain"))
        seed = s.name.split("-")[1]
        others = [o.name for o in S if o.name.split("-")[1] == seed and o.name != s.name]
        jobs.append(("loso_S", s.name, others, "transfer"))
    jobs.append(("D1_D2", "D2", ["D1"], "transfer"))
    jobs.append(("D1_D2", "D2", ["D2"], "in_domain"))
    jobs.append(("D1_D2", "D1", ["D2"], "transfer"))
    jobs.append(("D1_D2", "D1", ["D1"], "in_domain"))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(series,)) as ex:
        res = list(ex.map(_job, jobs))
    preds = {(e, t, c): p for e, t, c, p in res}
    rows, tests = [], []
    for (e, tname, cond), p in preds.items():
        tgt = by[tname]
        scale = metrics.mase_scale(tgt.true[tgt.split == "train"], 7 * SPD)
        for h, (te, Q) in p.items():
            y = tgt.true[te + h]
            rows.append({"experiment": e, "target": tname, "group": tgt.group, "condition": cond, "h": h,
                         "h_minutes": 30 * h, **metrics.point_and_prob(y, Q, scale)})
    for (e, tname, cond), p in preds.items():
        if cond != "transfer":
            continue
        ref = preds.get((e, tname, "in_domain")) or preds.get(("public_to_S", tname, "in_domain"))
        tgt = by[tname]
        day = ((tgt.ts.normalize() - tgt.ts[0].normalize()).days).to_numpy()
        for h in H:
            te, Qt = p[h]
            _, Qi = ref[h]
            y = tgt.true[te + h]
            med = list(QUANTILES).index(0.5)
            a, b = np.abs(Qt[:, med] - y), np.abs(Qi[:, med] - y)
            r = dm_hln(a, b, h, hac_bandwidth=SPD)
            bt = block_boot_test(a - b, day[te + h], seed=h)
            tests.append({"experiment": e, "group": tgt.group, "target": tname, "h": h, "loss": "abs", **r,
                          **{k: v for k, v in bt.items() if k != "mean_diff"}})
    df = pd.DataFrame(rows)
    ref = df[(df.experiment == "public_to_S") & (df.condition == "in_domain")].assign(experiment="loso_S")
    df = pd.concat([df, ref], ignore_index=True)
    tests = pd.DataFrame(tests)
    for _, idx in tests.groupby(["experiment", "group", "loss"]).groups.items():
        for col in ("p", "p_hac_wide", "p_boot"):
            tests.loc[idx, f"{col}_holm"] = holm(tests.loc[idx, col].fillna(1.0).to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "metrics_all.csv", index=False)
    tests.to_csv(OUT / "dm_transfer_vs_indomain.csv", index=False)
    piv = df.pivot_table(index=["experiment", "group", "target", "h"], columns="condition", values=["MASE", "WQL"]).reset_index()
    piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
    piv["gap_MASE"] = piv["MASE_transfer"] - piv["MASE_in_domain"]
    piv["gap_WQL"] = piv["WQL_transfer"] - piv["WQL_in_domain"]
    agg = piv.groupby(["experiment", "h"]).agg(n=("gap_MASE", "size"), MASE_in_domain=("MASE_in_domain", "mean"),
                                               MASE_transfer=("MASE_transfer", "mean"), gap_MASE=("gap_MASE", "mean"),
                                               WQL_in_domain=("WQL_in_domain", "mean"), WQL_transfer=("WQL_transfer", "mean"),
                                               gap_WQL=("gap_WQL", "mean")).reset_index()
    write_table(piv, OUT / "table_e4_by_target", 3, f"E4 {run_label()}: transfer vs in-domain per target series")
    write_table(agg, OUT / "table_e4_summary", 3, f"E4 {run_label()}: mean generalisation gap (transfer - in-domain)")
    sig = tests.assign(**{f"{k}_{s}": (tests[f"{c}_holm"] < 0.05) & (tests.mean_diff * sg > 0)
                          for k, c in (("boot", "p_boot"), ("dm_hln", "p"), ("dm_hac1d", "p_hac_wide"))
                          for s, sg in (("worse", 1), ("better", -1))})
    cols = {f"{k}_{s}": (f"{k}_{s}", "sum") for k in ("boot", "dm_hln", "dm_hac1d") for s in ("worse", "better")}
    dm = sig.groupby("experiment").agg(n=("p", "size"), **cols).reset_index()
    write_table(dm, OUT / "table_e4_dm", 0,
                f"E4 {run_label()}: tests where transfer is significantly worse/better than in-domain (abs loss), Holm over the "
                "(experiment, dataset group, loss) family; primary = day-block bootstrap, sensitivity = DM-HLN and 1-day-HAC DM")
    summ = {"run_label": run_label(), "summary": agg.to_dict(orient="records"), "dm": dm.to_dict(orient="records"),
            "scales": {s.name: s.scale for s in series}}
    write_json(summ, OUT / "summary.json")
    return summ
