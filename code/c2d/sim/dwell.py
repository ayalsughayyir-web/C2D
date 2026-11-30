"""Dwell kernel (brief §4.4): discretised 2-component lognormal mixture.

For an arrival in slot t the departure slot is t + k, k = ceil(D / slot_min) in 1..K,
with mass beyond K lumped at K. Arrivals shortly before a prayer (tau in the
pre-prayer window) put more weight on the long component (they stay through it).
Heat above the threshold shortens both medians.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from c2d.sim.weather import heat_excess


def _lognorm_cdf(x: np.ndarray, median: np.ndarray, sigma: float) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return norm.cdf((np.log(np.maximum(x, 1e-9)) - np.log(median)) / sigma)


def kernel_pmf(tau: np.ndarray, heat: np.ndarray, sp: dict, slot_min: int = 15) -> np.ndarray:
    """(T, K) matrix: row t = P(departure at t + k | arrival in slot t), k = 1..K."""
    dp = sp["dwell"]
    K = int(dp["K_slots"])
    lo, hi = dp["pre_prayer_window_min"]
    pre = (tau >= lo) & (tau <= hi)
    w_long = np.where(pre, dp["pre_prayer_long_weight"], dp["long_weight"])
    ex = heat_excess(heat, sp["heat"]["threshold"])
    shrink = np.maximum(0.5, 1.0 - sp["heat"]["dwell_shrink_per_deg"] * sp["heat_sensitivity"] * ex)
    edges = slot_min * np.arange(0, K + 1, dtype=float)
    ms = (dp["short_median_min"] * shrink)[:, None]
    ml = (dp["long_median_min"] * shrink)[:, None]
    cdf = ((1 - w_long)[:, None] * _lognorm_cdf(edges[None, :], ms, dp["sigma_log"])
           + w_long[:, None] * _lognorm_cdf(edges[None, :], ml, dp["sigma_log"]))
    pmf = np.diff(cdf, axis=1)
    pmf[:, -1] += 1.0 - cdf[:, -1]
    pmf = np.clip(pmf, 0.0, None)
    return pmf / pmf.sum(axis=1, keepdims=True)


def expected_occupancy(lam: np.ndarray, pmf: np.ndarray) -> np.ndarray:
    """E[n_{t}] for n_{t+1} = n_t + a_t - d_t, n_0 = 0, without closures (used for scaling)."""
    T, K = pmf.shape
    surv = 1.0 - np.cumsum(pmf, axis=1)
    en = np.zeros(T + 1)
    for j in range(K):
        s = np.ones(T) if j == 0 else surv[:, j - 1]
        contrib = lam * s
        en[1 + j:] += contrib[: T - j] if j > 0 else contrib
    return en[:T]
