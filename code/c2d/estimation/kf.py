"""Kalman filters for site occupancy (brief §5.1). Linear-Gaussian, one site at a time.

KernelKF (flow / mixed layouts): state x_t = [n_t, d_t, a_t, a_{t-1}, ..., a_{t-K+1}]
    n_{t+1} = n_t + a_t - d_t                         (conservation, exact in the mean)
    d_{t+1} = sum_{j=0}^{K-1} p_{j+1}(c_{t-j}) a_{t-j} + eps   (dwell-kernel departures)
    a_{t+1} = mu_{t+1} + eta,  Var(eta) = phi * mu_{t+1}
    Var(eps) = sum_j p_{j+1}(1 - p_{j+1}) E[a_{t-j}]  (multinomial departure noise)
  observations: snapshot kappa*n_t; entries g_in*a_t; exits g_out*d_t; anchor n_t = a_t = d_t = 0.
LevelKF (snapshot-only layouts): n_{t+1} = n_t + delta_t + w_t; observation kappa*n_t (+ anchors).
Observations are processed as sequential scalar updates; missing values are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z80, Z90 = 1.2815515655446004, 1.6448536269514722


@dataclass
class ObsModel:
    y_snap: np.ndarray | None = None
    y_in: np.ndarray | None = None
    y_out: np.ndarray | None = None
    anchor: np.ndarray | None = None
    kappa: float = 1.0
    snap_sd: float = 0.0
    g_in: float = 1.0
    g_out: float = 1.0
    flow_var_coef: float = 0.0
    anchor_states: tuple = (0, 1, 2)


@dataclass
class FilterOut:
    mean: np.ndarray
    var: np.ndarray
    prior_mean: np.ndarray
    prior_var: np.ndarray


def _upd(x, P, h_idx: int, coef: float, y: float, R: float, nis: list | None = None):
    ph = P[:, h_idx] * coef
    S = coef * ph[h_idx] + R
    if S <= 0:
        return x, P
    if nis is not None:
        nis.append((y - coef * x[h_idx]) ** 2 / S)
    k = ph / S
    x = x + k * (y - coef * x[h_idx])
    P = P - np.outer(k, ph)
    return x, P


def _upd_vec(x, P, h: np.ndarray, y: float, R: float):
    """Scalar update with a general observation row h (used for the known-closure constraint)."""
    ph = P @ h
    S = float(h @ ph) + R
    if S <= 0:
        return x, P
    k = ph / S
    return x + k * (y - float(h @ x)), P - np.outer(k, ph)


def _closure_events(closed: np.ndarray | None, t: int) -> tuple[bool, bool]:
    """(closing_slot, known_empty) for slot t from the PUBLIC opening hours (no truth involved)."""
    if closed is None or not closed[t]:
        return False, False
    prev = bool(closed[t - 1]) if t > 0 else False
    return (not prev), prev


def kernel_kf(obs: ObsModel, mu: np.ndarray, phi: float, pmf: np.ndarray, cls: np.ndarray, t0: int, T: int,
              n0_mean: float, n0_sd: float, dep_disp: float = 1.0, q_scale: float = 1.0,
              nis: list | None = None, nis_window: tuple[int, int] | None = None,
              closed: np.ndarray | None = None) -> FilterOut:
    """pmf: (n_classes, K); cls: arrival class per slot (index into pmf).

    dep_disp: departure dispersion from the kernel fit; Var(eps) = max(multinomial, dep_disp * E[d]).
    closed: known opening hours (prereg v1, estimation.schedule_knowledge). In the closing slot everyone leaves
    (d = n, a = 0); while closed, n = 0. Public schedule information only; no truth is used.
    """
    K = pmf.shape[1]
    dim = K + 2
    x = np.zeros(dim)
    P = np.zeros((dim, dim))
    x[0], P[0, 0] = n0_mean, n0_sd ** 2
    x[1], P[1, 1] = 0.0, max(1.0, mu[t0])
    x[2:], P[2:, 2:] = mu[t0], np.diag(np.full(K, phi * max(mu[t0], 1.0)))
    out = FilterOut(*(np.full(T, np.nan) for _ in range(4)))
    F = np.zeros((dim, dim))
    F[0, 0], F[0, 2], F[0, 1] = 1.0, 1.0, -1.0
    for j in range(K - 1):
        F[3 + j, 2 + j] = 1.0
    for t in range(t0, T):
        if t > t0:
            lag_cls = cls[np.clip(np.arange(t - 1, t - 1 - K, -1), 0, None)]
            prow = pmf[lag_cls, np.arange(K)]
            F[1, 2:] = prow
            Q = np.zeros(dim)
            Q[0] = 1.0
            apos = mu[np.clip(np.arange(t - 1, t - 1 - K, -1), 0, None)]
            Q[1] = max(float(np.sum(prow * (1 - prow) * apos)), dep_disp * float(np.sum(prow * apos))) + 1.0
            Q[2] = phi * max(mu[t], 1e-3)
            x = F @ x
            x[2] = mu[t]
            P = F @ P @ F.T
            P[np.diag_indices(dim)] += q_scale * Q
        out.prior_mean[t], out.prior_var[t] = x[0], P[0, 0]
        closing, known_empty = _closure_events(closed, t)
        if (obs.anchor is not None and obs.anchor[t]) or known_empty:
            for i in obs.anchor_states:
                x, P = _upd(x, P, i, 1.0, 0.0, 0.25)
        if closing:
            x, P = _upd(x, P, 2, 1.0, 0.0, 0.25)
            h = np.zeros(dim)
            h[1], h[0] = 1.0, -1.0
            x, P = _upd_vec(x, P, h, 0.0, 0.25)
        col = nis if (nis is not None and nis_window and nis_window[0] <= t < nis_window[1]) else None
        if obs.y_snap is not None and not np.isnan(obs.y_snap[t]):
            R = (1 - obs.kappa) * max(obs.y_snap[t], 0.0) + obs.snap_sd ** 2 + 1.0
            x, P = _upd(x, P, 0, obs.kappa, obs.y_snap[t], R, col)
        if obs.y_in is not None and not np.isnan(obs.y_in[t]):
            x, P = _upd(x, P, 2, obs.g_in, obs.y_in[t], obs.flow_var_coef * max(obs.y_in[t], 0.0) / obs.g_in + 1.0)
        if obs.y_out is not None and not np.isnan(obs.y_out[t]):
            x, P = _upd(x, P, 1, obs.g_out, obs.y_out[t], obs.flow_var_coef * max(obs.y_out[t], 0.0) / obs.g_out + 1.0)
        P = 0.5 * (P + P.T)
        out.mean[t], out.var[t] = x[0], max(P[0, 0], 1e-9)
    return out


def level_kf(obs: ObsModel, delta: np.ndarray, q: np.ndarray, t0: int, T: int, n0_mean: float, n0_sd: float,
             q_scale: float = 1.0, nis: list | None = None, nis_window: tuple[int, int] | None = None,
             closed: np.ndarray | None = None) -> FilterOut:
    x, P = n0_mean, n0_sd ** 2
    out = FilterOut(*(np.full(T, np.nan) for _ in range(4)))
    for t in range(t0, T):
        if t > t0:
            x, P = x + delta[t - 1], P + q_scale * q[t - 1]
        out.prior_mean[t], out.prior_var[t] = x, P
        _, known_empty = _closure_events(closed, t)
        if (obs.anchor is not None and obs.anchor[t]) or known_empty:
            k = P / (P + 0.25)
            x, P = x + k * (0.0 - x), (1 - k) * P
        if obs.y_snap is not None and not np.isnan(obs.y_snap[t]):
            R = (1 - obs.kappa) * max(obs.y_snap[t], 0.0) + obs.snap_sd ** 2 + 1.0
            S = obs.kappa ** 2 * P + R
            if nis is not None and nis_window and nis_window[0] <= t < nis_window[1]:
                nis.append((obs.y_snap[t] - obs.kappa * x) ** 2 / S)
            k = P * obs.kappa / S
            x, P = x + k * (obs.y_snap[t] - obs.kappa * x), (1 - k * obs.kappa) * P
        out.mean[t], out.var[t] = x, max(P, 1e-9)
    return out


def naive_flow(y_in: np.ndarray, y_out: np.ndarray, g_in: float, g_out: float, t0: int,
               anchor: np.ndarray | None = None) -> np.ndarray:
    """Cumulative (in - out) from 0 at t0; missing counts treated as 0; optional reset at anchors."""
    T = len(y_in)
    n = np.full(T, np.nan)
    cur = 0.0
    for t in range(t0, T):
        if anchor is not None and anchor[t]:
            cur = 0.0
        n[t] = cur
        cur += np.nan_to_num(y_in[t]) / g_in - np.nan_to_num(y_out[t]) / g_out
    return n


def naive_snapshot(y_snap: np.ndarray, kappa: float, t0: int) -> np.ndarray:
    """y / kappa, last observation carried forward over missing slots."""
    T = len(y_snap)
    n = np.full(T, np.nan)
    last = 0.0
    for t in range(t0, T):
        if not np.isnan(y_snap[t]):
            last = y_snap[t] / kappa
        n[t] = last
    return n


def interval_metrics(truth: np.ndarray, mean: np.ndarray, var: np.ndarray | None, idx: np.ndarray, cap: float) -> dict:
    m = np.maximum(mean[idx], 0.0)
    e = m - truth[idx]
    out = {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
           "MAE_over_cap": float(np.mean(np.abs(e)) / cap), "bias": float(np.mean(e))}
    if var is not None:
        sd = np.sqrt(var[idx])
        for name, z in (("80", Z80), ("90", Z90)):
            lo, hi = np.maximum(mean[idx] - z * sd, 0.0), np.maximum(mean[idx] + z * sd, 0.0)
            out[f"cov{name}"] = float(np.mean((truth[idx] >= lo) & (truth[idx] <= hi)))
            out[f"width{name}_over_cap"] = float(np.mean(hi - lo) / cap)
    return out
