"""Statistics helpers (prereg ``statistics``): percentile bootstrap CIs, day-block bootstrap test, DM, Holm."""
from __future__ import annotations

import numpy as np

from c2d.config import get


def boot_ci(x: np.ndarray, seed: int = 0, B: int | None = None, ci: float | None = None) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over independent units (seeds or days)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    B = B or int(get("statistics.bootstrap.resamples", 10000))
    ci = ci or float(get("statistics.bootstrap.ci", 0.95))
    g = np.random.default_rng(seed)
    means = x[g.integers(0, len(x), size=(B, len(x)))].mean(1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def dm_hln(loss_a: np.ndarray, loss_b: np.ndarray, h: int, hac_bandwidth: int | None = None) -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    d_t = loss_a - loss_b (negative mean = model a better). Long-run variance with a
    rectangular kernel over lags 0..h-1 (DM 1995); t distribution with n-1 df; two-sided.
    """
    from scipy.stats import t as tdist
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return {"n": n, "mean_diff": float("nan"), "stat": float("nan"), "p": float("nan")}
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(h)]
    lrv = gamma[0] + 2 * sum(gamma[1:])
    if lrv <= 0:
        lrv = gamma[0]
    dm = d.mean() / np.sqrt(lrv / n) if lrv > 0 else 0.0
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    p = 2 * tdist.sf(abs(stat), n - 1)
    out = {"n": n, "mean_diff": float(d.mean()), "stat": float(stat), "p": float(p)}
    if hac_bandwidth:
        L = int(min(hac_bandwidth, n - 1))
        lrv_nw = np.dot(dc, dc) / n + 2 * sum((1 - k_ / (L + 1)) * np.dot(dc[k_:], dc[: n - k_]) / n for k_ in range(1, L + 1))
        s_nw = d.mean() / np.sqrt(lrv_nw / n) if lrv_nw > 0 else 0.0
        out["stat_hac_wide"] = float(s_nw)
        out["p_hac_wide"] = float(2 * tdist.sf(abs(s_nw), n - 1))
    return out


def block_boot_ci(d: np.ndarray, day: np.ndarray, seed: int = 0, B: int | None = None) -> tuple[float, float]:
    """Percentile CI of mean(d) with a day-block bootstrap (prereg: block = 1 day)."""
    d = np.asarray(d, float)
    ok = ~np.isnan(d)
    d, day = d[ok], np.asarray(day)[ok]
    if len(d) == 0:
        return float("nan"), float("nan")
    B = B or int(get("statistics.bootstrap.resamples", 10000))
    days, inv = np.unique(day, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    cnts = np.bincount(inv)
    g = np.random.default_rng(seed)
    pick = g.integers(0, len(days), size=(B, len(days)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    a = (1 - float(get("statistics.bootstrap.ci", 0.95))) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def block_boot_test(d: np.ndarray, day: np.ndarray, seed: int = 0, B: int | None = None) -> dict:
    """Day-block bootstrap of mean(d) (prereg v1 primary forecast comparison).

    Returns the mean, the percentile CI, and two two-sided p-values: ``p_boot`` from the bootstrap distribution
    treated as normal (z = mean / bootstrap SD; not limited by the resolution 1/B, which matters for Holm over
    thousands of tests) and ``p_boot_pct`` = 2 min(P*(mean* <= 0), P*(mean* >= 0)) with the +1 correction.
    """
    from scipy.stats import norm
    d = np.asarray(d, float)
    ok = ~np.isnan(d)
    d, day = d[ok], np.asarray(day)[ok]
    nan = {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_boot": float("nan"),
           "p_boot_pct": float("nan"), "n_days": 0}
    if len(d) == 0:
        return nan
    B = B or int(get("statistics.bootstrap.resamples", 10000))
    days, inv = np.unique(day, return_inverse=True)
    sums, cnts = np.bincount(inv, weights=d), np.bincount(inv)
    g = np.random.default_rng(seed)
    pick = g.integers(0, len(days), size=(B, len(days)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    a = (1 - float(get("statistics.bootstrap.ci", 0.95))) / 2
    sd = float(means.std(ddof=1))
    m = float(d.mean())
    p_norm = float(2 * norm.sf(abs(m) / sd)) if sd > 0 else (1.0 if m == 0 else 0.0)
    p_pct = float(min(1.0, 2 * min((np.sum(means <= 0) + 1) / (B + 1), (np.sum(means >= 0) + 1) / (B + 1))))
    return {"mean_diff": m, "ci_lo": float(np.quantile(means, a)), "ci_hi": float(np.quantile(means, 1 - a)),
            "p_boot": p_norm, "p_boot_pct": p_pct, "n_days": int(len(days))}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj
