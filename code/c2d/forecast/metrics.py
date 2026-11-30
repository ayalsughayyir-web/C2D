"""Forecast metrics (prereg ``metrics.forecasting``) and peak-slot subsets (prereg ``peak_slots``)."""
from __future__ import annotations

import numpy as np

from c2d.forecast.series import QUANTILES


def pinball(y: np.ndarray, q: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    """(n, K) pinball losses."""
    d = y[:, None] - q
    return np.maximum(levels * d, (levels - 1) * d)


def mase_scale(y_train: np.ndarray, m: int) -> float:
    d = np.abs(y_train[m:] - y_train[:-m])
    return float(np.nanmean(d))


def interval(q: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - level) / 2
    lo = np.array([np.interp(a, QUANTILES, row) for row in q])
    hi = np.array([np.interp(1 - a, QUANTILES, row) for row in q])
    return lo, hi


def point_and_prob(y: np.ndarray, q: np.ndarray, scale: float) -> dict:
    """y: (n,), q: (n, K). Point forecast = median."""
    ok = ~np.isnan(y) & ~np.isnan(q).any(1)
    y, q = y[ok], q[ok]
    if len(y) == 0:
        return {"n": 0}
    med = q[:, list(QUANTILES).index(0.5)]
    e = med - y
    pl = pinball(y, q)
    out = {"n": int(len(y)), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
           "MASE": float(np.mean(np.abs(e)) / scale) if scale > 0 else np.nan,
           "WQL": float(2 * pl.sum(0).sum() / (len(QUANTILES) * max(np.abs(y).sum(), 1e-9))),
           "CRPS_q": float(2 * pl.mean())}
    for lev in (0.8, 0.9):
        lo, hi = interval(q, lev)
        out[f"cov{int(lev * 100)}_model"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"width{int(lev * 100)}_model"] = float(np.mean(hi - lo))
    return out


def peak_masks(y_true: np.ndarray, split: np.ndarray, test_targets: np.ndarray) -> dict[str, np.ndarray]:
    """primary: top decile of test-window truth; secondary: above train 90th percentile (prereg)."""
    yt = y_true[test_targets]
    p90_test = np.nanquantile(yt, 0.9)
    p90_train = np.nanquantile(y_true[split == "train"], 0.9)
    return {"overall": np.ones(len(yt), bool), "peak_primary": yt >= p90_test, "peak_secondary": yt > p90_train}
