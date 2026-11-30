"""Trainable / statistical forecasters for E3 (brief §5.3). All fitted on the TRAIN window only.

Every model returns quantile forecasts Q[o, j, k] for origin o, horizon horizons[j] and
quantile level QUANTILES[k]. The median (q = 0.5) is the point forecast.

- seasonal_naive: y[t+h-W] (one week; falls back to two weeks, then one day); residual quantiles from train
- dhde_ols / dhde_rf: "DHDE-style" OLS / random forest on calendar + weather features at the target
  time only (no lags), sub-daily resolution; residual quantiles from train
- dhde_ols_daily / dhde_rf_daily: same on DAILY means, spread over the day with the train intraday
  profile (weekday vs weekend); residual quantiles from train
- lgbm_q: LightGBM quantile regression, direct per horizon, lags at the origin + calendar/weather at target
- ssm: state-space model = schedule regression (OLS on calendar/weather) + AR(1) state on the residual;
  Gaussian predictive quantiles
Names "DHDE-style" are deliberate: these are not DHDE (review B6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from c2d.eval.leakage import SplitGuard
from c2d.forecast.series import QUANTILES, ForecastSeries

MODELS = ("seasonal_naive", "dhde_ols", "dhde_rf", "dhde_ols_daily", "dhde_rf_daily", "lgbm_q", "ssm")


def _train_rows(fs: ForecastSeries, h: int) -> np.ndarray:
    """Origins t with t and t+h both in train (and y_hist[t] known)."""
    T = len(fs.y_hist)
    t = np.arange(T - h)
    ok = (fs.split[t] == "train") & (fs.split[t + h] == "train")
    return t[ok]


def _guard(fs, idx, purpose):
    SplitGuard(fs.split, fs.name).check(np.unique(idx), purpose)


def _resid_quantiles(point: np.ndarray, resid: np.ndarray) -> np.ndarray:
    r = resid[~np.isnan(resid)]
    qs = np.quantile(r, QUANTILES) if len(r) else np.zeros(len(QUANTILES))
    return point[..., None] + qs


def _target(fs: ForecastSeries, idx: np.ndarray) -> np.ndarray:
    """Training targets: observed history (never y_true on S)."""
    return fs.y_hist[idx]


def _exog(fs: ForecastSeries) -> np.ndarray:
    f = fs.feats.drop(columns=[c for c in ("hour", "dow", "month") if c in fs.feats])
    X = pd.concat([f, pd.get_dummies(fs.feats["dow"], prefix="dow", dtype=float),
                   pd.get_dummies(fs.feats["hour"], prefix="hr", dtype=float)], axis=1)
    return X.to_numpy(float)


def seasonal_naive(fs: ForecastSeries, origins: np.ndarray) -> np.ndarray:
    W, D = fs.season, fs.spd
    y = fs.y_hist
    out = np.full((len(origins), len(fs.horizons), len(QUANTILES)), np.nan)
    for j, h in enumerate(fs.horizons):
        def pred(t):
            tgt = t + h
            cands = [tgt - W, tgt - 2 * W, tgt - D]
            v = np.full(len(t), np.nan)
            for c in cands:
                cc = np.where(c >= 0, c, 0)
                fill = np.isnan(v) & (c >= 0) & (c <= t)
                v[fill] = y[cc[fill]]
            return v
        tr = _train_rows(fs, h)
        _guard(fs, tr + h, "seasonal-naive residuals")
        res = fs.y_hist[tr + h] - pred(tr)
        out[:, j, :] = _resid_quantiles(pred(origins), res)
    return out


def _dhde(fs, origins, kind: str):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    X = _exog(fs)
    tr = np.flatnonzero((fs.split == "train") & ~np.isnan(fs.y_hist))
    _guard(fs, tr, f"dhde-{kind} fit")
    m = LinearRegression() if kind == "ols" else RandomForestRegressor(200, min_samples_leaf=5, n_jobs=1, random_state=0)
    m.fit(np.nan_to_num(X[tr]), fs.y_hist[tr])
    res = fs.y_hist[tr] - m.predict(np.nan_to_num(X[tr]))
    out = np.full((len(origins), len(fs.horizons), len(QUANTILES)), np.nan)
    for j, h in enumerate(fs.horizons):
        tgt = np.minimum(origins + h, len(X) - 1)
        out[:, j, :] = _resid_quantiles(m.predict(np.nan_to_num(X[tgt])), res)
    return out


def dhde_ols(fs, origins):
    return _dhde(fs, origins, "ols")


def dhde_rf(fs, origins):
    return _dhde(fs, origins, "rf")


def _dhde_daily(fs, origins, kind: str):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    day = fs.day
    f = fs.feats.copy()
    f["y"], f["day"], f["split"] = fs.y_hist, day, fs.split
    num = [c for c in f.columns if c not in ("y", "day", "split", "hour", "sin_h", "cos_h", "sin_h2", "cos_h2", "tau", "tau_jumuah")]
    g = f.groupby("day").agg({**{c: "mean" for c in num}, "y": "mean", "split": "first"})
    dX = pd.concat([g[num].drop(columns=["dow", "month"], errors="ignore"),
                    pd.get_dummies(g["dow"].round().astype(int), prefix="dow", dtype=float)], axis=1).to_numpy(float)
    all_train = f.groupby("day")["split"].agg(lambda x: bool((x == "train").all())).to_numpy()
    trd = np.flatnonzero(all_train & ~np.isnan(g["y"].to_numpy()))
    tr_slots = np.flatnonzero(np.isin(day, g.index[trd]))
    _guard(fs, tr_slots, f"dhde-daily-{kind} fit")
    m = LinearRegression() if kind == "ols" else RandomForestRegressor(200, min_samples_leaf=3, n_jobs=1, random_state=0)
    m.fit(np.nan_to_num(dX[trd]), g["y"].to_numpy()[trd])
    dpred = pd.Series(m.predict(np.nan_to_num(dX)), index=g.index)
    sod = np.arange(len(fs.y_hist)) % fs.spd if fs.ts[0].hour == 0 and fs.ts[0].minute == 0 else \
        ((fs.ts.hour * 60 + fs.ts.minute) // fs.step_min).to_numpy()
    we = fs.feats["weekend"].to_numpy()
    trm = (fs.split == "train") & ~np.isnan(fs.y_hist)
    prof = pd.DataFrame({"sod": sod[trm], "we": we[trm], "y": fs.y_hist[trm],
                         "dm": g["y"].reindex(day[trm]).to_numpy()})
    prof = prof[prof.dm > 0].assign(r=lambda d: d.y / d.dm).groupby(["we", "sod"]).r.mean()
    shape = prof.reindex(pd.MultiIndex.from_arrays([we, sod])).fillna(1.0).to_numpy()
    full = dpred.reindex(day).to_numpy() * shape
    res = fs.y_hist[trm] - full[trm]
    out = np.full((len(origins), len(fs.horizons), len(QUANTILES)), np.nan)
    for j, h in enumerate(fs.horizons):
        tgt = np.minimum(origins + h, len(full) - 1)
        out[:, j, :] = _resid_quantiles(full[tgt], res)
    return out


def dhde_ols_daily(fs, origins):
    return _dhde_daily(fs, origins, "ols")


def dhde_rf_daily(fs, origins):
    return _dhde_daily(fs, origins, "rf")


def lag_features(fs: ForecastSeries, t: np.ndarray, h: int) -> np.ndarray:
    y = fs.y_hist
    T = len(y)

    def at(i):
        i = np.asarray(i)
        v = np.full(len(i), np.nan)
        ok = (i >= 0) & (i < T)
        v[ok] = y[i[ok]]
        return v
    cols = [at(t), at(t - 1), at(t - 2), at(t - 3)]
    with np.errstate(all="ignore"):
        cols.append(np.nanmean(np.stack([at(t - k) for k in range(4)]), axis=0))
        cols.append(np.nanmean(np.stack([at(t - k) for k in range(12)]), axis=0))
    tgt = t + h
    for back in (fs.spd, fs.season):
        src = tgt - back
        cols.append(np.where(src <= t, at(src), np.nan))
    return np.column_stack(cols)


def lgbm_q(fs: ForecastSeries, origins: np.ndarray, n_estimators: int = 250) -> np.ndarray:
    import lightgbm as lgb
    X = _exog(fs)
    out = np.full((len(origins), len(fs.horizons), len(QUANTILES)), np.nan)
    for j, h in enumerate(fs.horizons):
        tr = _train_rows(fs, h)
        tr = tr[~np.isnan(fs.y_hist[tr + h])]
        _guard(fs, np.concatenate([tr, tr + h]), "lgbm fit")
        A = np.column_stack([lag_features(fs, tr, h), X[tr + h]])
        B = np.column_stack([lag_features(fs, origins, h), X[np.minimum(origins + h, len(X) - 1)]])
        for k, q in enumerate(QUANTILES):
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=n_estimators, learning_rate=0.05,
                                  num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=0, n_jobs=1, verbose=-1)
            m.fit(A, fs.y_hist[tr + h])
            out[:, j, k] = m.predict(B)
    out.sort(axis=2)
    return out


def ssm(fs: ForecastSeries, origins: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import Ridge
    X = _exog(fs)
    tr = np.flatnonzero((fs.split == "train") & ~np.isnan(fs.y_hist))
    _guard(fs, tr, "ssm fit")
    reg = Ridge(alpha=1.0).fit(np.nan_to_num(X[tr]), fs.y_hist[tr])
    mu = reg.predict(np.nan_to_num(X))
    r = fs.y_hist - mu
    trm = np.zeros(len(r), bool)
    trm[tr] = True
    pair = trm[:-1] & trm[1:]
    phi = float(np.clip(np.corrcoef(r[:-1][pair], r[1:][pair])[0, 1], -0.999, 0.999))
    s2 = float(np.var(r[tr]))
    T = len(r)
    last_idx = np.full(T, -1)
    cur = -1
    for t in range(T):
        if not np.isnan(r[t]):
            cur = t
        last_idx[t] = cur
    out = np.full((len(origins), len(fs.horizons), len(QUANTILES)), np.nan)
    z = norm.ppf(QUANTILES)
    for j, h in enumerate(fs.horizons):
        li = last_idx[origins]
        k = np.where(li >= 0, origins + h - li, 10 ** 6)
        mean = mu[np.minimum(origins + h, T - 1)] + np.where(li >= 0, phi ** k * r[np.maximum(li, 0)], 0.0)
        sd = np.sqrt(s2 * (1 - phi ** (2 * np.minimum(k, 10 ** 4))))
        out[:, j, :] = mean[:, None] + sd[:, None] * z[None, :]
    return out


def run(name: str, fs: ForecastSeries, origins: np.ndarray) -> np.ndarray:
    q = globals()[name](fs, origins)
    if fs.dataset in ("D1", "D2", "D3", "S"):
        q = np.maximum(q, 0.0)
    return q
