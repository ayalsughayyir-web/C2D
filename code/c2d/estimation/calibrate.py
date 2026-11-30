"""Estimator calibration from OBSERVED counts on the training window only.

Every function takes the indices it is allowed to use and checks them with the
SplitGuard (leakage guard). Counter gains (coverage kappa, miss and over-count
rates) are treated as known from sensor calibration (D-G1-4).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import PoissonRegressor, Ridge

from c2d.eval.leakage import SplitGuard


def flow_gain(miss: float, over: float) -> float:
    return 1.0 - miss + over


def fit_arrival_mean(X: np.ndarray, a_hat: np.ndarray, fit_idx: np.ndarray, guard: SplitGuard,
                     schedule: bool = True) -> tuple[np.ndarray, float]:
    """mu_t for all t (Poisson GLM on schedule features, or train mean), and dispersion phi."""
    ok = fit_idx[~np.isnan(a_hat[fit_idx])]
    guard.check(ok, "arrival-mean fit")
    y = np.maximum(a_hat[ok], 0)
    if schedule:
        m = PoissonRegressor(alpha=1e-4, max_iter=5000, tol=1e-6).fit(X[ok][:, 1:], y)
        mu = np.minimum(m.predict(X[:, 1:]), 2.0 * float(y.max()))
    else:
        mu = np.full(len(a_hat), y.mean())
    resid = (y - mu[ok]) ** 2 / np.maximum(mu[ok], 1.0)
    phi = float(np.clip(np.mean(resid), 1.0, 1e4))
    return np.maximum(mu, 1e-3), phi


def fit_kernel(a_hat: np.ndarray, d_hat: np.ndarray, cls: np.ndarray, K: int, fit_idx: np.ndarray,
               guard: SplitGuard, n_classes: int = 2, exclude: np.ndarray | None = None) -> np.ndarray:
    """Dwell pmf per arrival class by NNLS of observed exits on lagged observed entries.

    Returns ((n_classes, K) pmf with rows normalised to sum 1 (long-run conservation),
    departure dispersion = mean squared NNLS residual / predicted exits, used as process noise).
    """
    T = len(a_hat)
    rows = []
    for t in fit_idx:
        if t < K or np.isnan(d_hat[t]) or (exclude is not None and exclude[t]):
            continue
        lags = a_hat[t - K:t][::-1]
        if np.isnan(lags).any():
            continue
        rows.append(t)
    rows = np.array(rows, dtype=int)
    guard.check(np.unique(np.concatenate([rows, rows - K])), "kernel fit")
    A = np.zeros((len(rows), n_classes * K))
    for i, t in enumerate(rows):
        lags = a_hat[t - K:t][::-1]
        c = cls[t - K:t][::-1] if n_classes > 1 else np.zeros(K, int)
        for k in range(K):
            A[i, c[k] * K + k] = lags[k]
    coef, _ = nnls(A, d_hat[rows], maxiter=50 * A.shape[1])
    pred = A @ coef
    disp = float(np.clip(np.mean((d_hat[rows] - pred) ** 2 / np.maximum(pred, 1.0)), 1.0, 1e4))
    p = coef.reshape(n_classes, K)
    for j in range(n_classes):
        s = p[j].sum()
        p[j] = p[j] / s if s > 0 else np.full(K, 1.0 / K)
    return p, disp


def fit_level_drift(X: np.ndarray, n_hat: np.ndarray, fit_idx: np.ndarray, guard: SplitGuard,
                    schedule: bool = True, meas_var: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Local-level model for snapshot-only layouts: n_{t+1} = n_t + delta_t + w_t.

    Returns (delta_t for all t, process variance q_t) fitted on consecutive observed pairs.
    """
    t = fit_idx[np.isin(fit_idx + 1, fit_idx)]
    t = t[~np.isnan(n_hat[t]) & ~np.isnan(n_hat[t + 1])]
    guard.check(np.unique(np.concatenate([t, t + 1])), "level-drift fit")
    dn = n_hat[t + 1] - n_hat[t]
    if schedule:
        m = Ridge(alpha=1.0).fit(X[t][:, 1:], dn)
        delta = m.predict(X[:, 1:])
    else:
        delta = np.zeros(len(n_hat))
    resid = dn - delta[t]
    mv = np.broadcast_to(meas_var, n_hat.shape)
    q = max(1.0, float(np.var(resid) - 2 * np.mean(mv[t])))
    return delta, np.full(len(n_hat), q)
