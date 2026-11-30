"""Split conformal (calibrated on the VALIDATION window only), adaptive conformal (ACI) and Mondrian-ACI online in test.

Scores: |y - median| per (model, series, horizon) for two-sided intervals, y - median (signed) for the one-sided
upper bound the planner uses. Split conformal at nominal level 1 - a uses the ceil((n+1)(1-a))/n empirical
quantile of validation scores. ACI (Gibbs & Candes 2021): a_{t+1} = a_t + eta * (a - err_t), where err_t is known
only once the target y[t+h] has been observed, so updates for horizon h are applied with an h-step delay (no
test-window look-ahead).

Mondrian-ACI (prereg v1, forecasting.intervals): ACI is run separately inside forecast-level bins. Bin edges are
the tertiles of the VALIDATION point forecasts (fixed on validation); the top bin is the ``forecast_high`` regime.
Each bin has its own calibration scores and its own ACI state, updated only by outcomes of origins in that bin.
"""
from __future__ import annotations

import numpy as np

from c2d.config import get


def eta() -> float:
    v = get("splits.conformal.aci_eta")
    return float(v) if v is not None else 0.005


def split_q(scores: np.ndarray, level: float) -> float:
    s = np.sort(scores[~np.isnan(scores)])
    n = len(s)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * level)) - 1
    return float(s[min(k, n - 1)])


def aci(point: np.ndarray, y: np.ndarray, cal_scores: np.ndarray, level: float, h: int, step: float | None = None,
        times: np.ndarray | None = None, side: str = "both"):
    """Online ACI over origins in time order. Returns (lower, upper) arrays.

    times: time index of each origin (default 0..n-1); an outcome becomes known h steps after its origin.
    side: "both" (scores = |y - point|, interval point +- w) or "upper" (scores = y - point, bound point + w, lower = -inf).
    """
    step = eta() if step is None else step
    a_target = 1.0 - level
    s = np.sort(cal_scores[~np.isnan(cal_scores)])
    n = len(s)
    times = np.arange(len(point)) if times is None else np.asarray(times)
    a = a_target
    lo, hi = np.full(len(point), np.nan), np.full(len(point), np.nan)
    pending: list[tuple[int, float]] = []
    for i in range(len(point)):
        while pending and times[pending[0][0]] <= times[i] - h:
            j, w = pending.pop(0)
            if not np.isnan(y[j]):
                miss = (abs(y[j] - point[j]) > w) if side == "both" else (y[j] - point[j] > w)
                a = a + step * (a_target - float(miss))
        if n == 0:
            w = np.nan
        elif a <= 0:
            w = s[-1] + (s[-1] - s[0]) + 1e-9
        elif a >= 1:
            w = 0.0 if side == "both" else s[0]
        else:
            k = int(np.ceil((n + 1) * (1 - a))) - 1
            w = float(s[min(max(k, 0), n - 1)])
        lo[i] = point[i] - w if side == "both" else -np.inf
        hi[i] = point[i] + w
        pending.append((i, w))
    return lo, hi


def level_edges(cal_point: np.ndarray, n_bins: int = 3) -> np.ndarray:
    """Tertile edges of the validation point forecasts."""
    return np.nanquantile(cal_point, np.arange(1, n_bins) / n_bins)


def mondrian_aci(point: np.ndarray, y: np.ndarray, cal_point: np.ndarray, cal_scores: np.ndarray, level: float, h: int,
                 step: float | None = None, side: str = "both", n_bins: int = 3, min_cal: int = 30):
    """ACI inside forecast-level bins (edges from the validation forecasts). Returns (lower, upper, bin per origin)."""
    edges = level_edges(cal_point, n_bins)
    b_test = np.searchsorted(edges, point, side="right")
    b_cal = np.searchsorted(edges, cal_point, side="right")
    lo, hi = np.full(len(point), np.nan), np.full(len(point), np.nan)
    for b in range(n_bins):
        idx = np.flatnonzero(b_test == b)
        if len(idx) == 0:
            continue
        sc = cal_scores[b_cal == b]
        if len(sc) < min_cal:
            sc = cal_scores
        lo[idx], hi[idx] = aci(point[idx], y[idx], sc, level, h, step, times=idx, side=side)
    return lo, hi, b_test
