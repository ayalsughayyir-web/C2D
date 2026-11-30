"""Bootstrap particle filter (brief §5.1, robustness check of the Kalman filter).

Integer state per particle: cohorts c[j] = people who arrived j+1 slots ago and are
still present (j = 0..K-1). Each slot: departures from cohort j ~ Binomial(c[j], h_{j+1}),
with hazard h_k = p_k / P(k' >= k) from the estimated kernel; new arrivals ~ Poisson(mu_t)
(negative-binomial with dispersion phi if phi > 1). Weights: Gaussian likelihoods with the
same observation variances as the KF. Systematic resampling when ESS < N/2.
"""
from __future__ import annotations

import numpy as np

from c2d.estimation.kf import FilterOut, ObsModel


def _hazard(pmf: np.ndarray) -> np.ndarray:
    surv_before = 1.0 - np.concatenate([np.zeros((pmf.shape[0], 1)), np.cumsum(pmf, axis=1)[:, :-1]], axis=1)
    return np.clip(pmf / np.maximum(surv_before, 1e-12), 0.0, 1.0)


def bootstrap_pf(obs: ObsModel, mu: np.ndarray, phi: float, pmf: np.ndarray, cls: np.ndarray, t0: int, T: int,
                 n0_mean: float, n0_sd: float, g: np.random.Generator, N: int = 500, guided: bool = False,
                 closed: np.ndarray | None = None) -> FilterOut:
    """guided=True: when entries are observed, arrivals are proposed from Poisson(y_in / g_in + 0.5)
    and the weights carry the prior/proposal ratio (guided PF, Q-G1-4). Otherwise bootstrap."""
    from scipy.stats import nbinom, poisson
    K = pmf.shape[1]
    haz = _hazard(pmf)
    c = np.zeros((N, K), dtype=np.int64)
    n_init = np.maximum(0, np.round(g.normal(n0_mean, n0_sd, N))).astype(np.int64)
    w0 = np.maximum(1.0 - np.concatenate([[0.0], np.cumsum(pmf[0])[:-1]]), 0.0)
    for i in range(N):
        c[i] = g.multinomial(n_init[i], w0 / w0.sum())
    hist_cls = np.zeros(K, dtype=int)
    out = FilterOut(*(np.full(T, np.nan) for _ in range(4)))
    logw = np.zeros(N)
    for t in range(t0, T):
        lam = max(mu[t], 1e-6)
        is_closed = closed is not None and bool(closed[t])
        closing = is_closed and not (t > 0 and bool(closed[t - 1]))
        use_guide = guided and not is_closed and obs.y_in is not None and not np.isnan(obs.y_in[t])
        if use_guide:
            lq = max(obs.y_in[t], 0.0) / obs.g_in + 0.5
            a = g.poisson(lq, N)
            if phi > 1.0:
                r = lam / (phi - 1.0)
                logw += nbinom.logpmf(a, r, r / (r + lam)) - poisson.logpmf(a, lq)
            else:
                logw += poisson.logpmf(a, lam) - poisson.logpmf(a, lq)
        elif is_closed:
            a = np.zeros(N, dtype=np.int64)
        elif phi > 1.0:
            r = lam / (phi - 1.0)
            a = g.poisson(g.gamma(r, lam / r, N))
        else:
            a = g.poisson(lam, N)
        dep = g.binomial(c, haz[hist_cls, np.arange(K)][None, :])
        if closing:
            dep = c.copy()
        d = dep.sum(1)
        n_t = c.sum(1)
        out.prior_mean[t] = n_t.mean()
        out.prior_var[t] = n_t.var()
        if obs.anchor is not None and obs.anchor[t]:
            logw += -0.5 * (n_t ** 2 + a ** 2 + d ** 2) / 0.25
        if obs.y_snap is not None and not np.isnan(obs.y_snap[t]):
            R = obs.kappa * (1 - obs.kappa) * np.maximum(n_t, 0) + obs.snap_sd ** 2 + 1.0
            logw += -0.5 * (obs.y_snap[t] - obs.kappa * n_t) ** 2 / R - 0.5 * np.log(R)
        if obs.y_in is not None and not np.isnan(obs.y_in[t]):
            R = obs.flow_var_coef * a + 1.0
            logw += -0.5 * (obs.y_in[t] - obs.g_in * a) ** 2 / R - 0.5 * np.log(R)
        if obs.y_out is not None and not np.isnan(obs.y_out[t]):
            R = obs.flow_var_coef * d + 1.0
            logw += -0.5 * (obs.y_out[t] - obs.g_out * d) ** 2 / R - 0.5 * np.log(R)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        m = float(np.sum(w * n_t))
        out.mean[t], out.var[t] = m, float(np.sum(w * (n_t - m) ** 2)) + 1e-9
        if 1.0 / np.sum(w ** 2) < N / 2:
            pos = (g.random() + np.arange(N)) / N
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
            c, a, dep = c[idx], a[idx], dep[idx]
            logw = np.zeros(N)
        else:
            logw = np.log(w)
        c = c - dep
        c[:, 1:] = c[:, :-1].copy()
        c[:, 0] = a
        hist_cls = np.concatenate([[cls[t]], hist_cls[:-1]])
    return out
