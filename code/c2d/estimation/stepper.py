"""Slot-by-slot kernel Kalman filter for the closed loop (G3).

Same model, noise terms and known-opening-hours rule as ``kf.kernel_kf`` (a test checks that stepping through a window
gives the batch filter's means to 1e-9), but the state is kept between calls so a planner can ask for h-step
predictive moments at every slot and the integrity score can read the innovations. Only observed counters and the
public opening hours enter; no truth is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from c2d.estimation import calibrate as cal
from c2d.estimation import kf
from c2d.estimation.features import pre_prayer_class, schedule_features_S
from c2d.estimation.pipeline import K_EST, T0, _calibrated
from c2d.eval.leakage import SplitGuard


@dataclass
class SiteModel:
    s: int
    cap: float
    mu: np.ndarray
    phi: float
    pmf: np.ndarray
    cls: np.ndarray
    disp: float
    q_scale: float
    closed: np.ndarray
    kappa: float
    snap_sd: float
    g_in: float
    g_out: float
    flow_var_coef: float
    val_z_scale: dict | None = None


def fit_site_model(sim, obs, s: int, schedule: bool = True, val_end: int | None = None) -> SiteModel:
    """Calibrate on the TRAIN window and the process-noise scale on VALIDATION (observed counters only).

    schedule=False is the ablation no_schedule_conditioning: the arrival mean uses hour-of-day x weekday only (no prayer
    time, Friday, Ramadan, Hajj or heat features) and the departure kernel has a single class. Known opening hours stay."""
    from c2d.estimation.features import schedule_features_hourly_weekday
    sl = sim.slots
    T = len(sl)
    guard = SplitGuard(sl["split"].to_numpy(), name=f"loop-site{s}")
    fit_idx = np.flatnonzero(guard.mask(("train",)))
    fit_idx = fit_idx[fit_idx >= T0]
    X = schedule_features_S(sl, sim.heat) if schedule else schedule_features_hourly_weekday(sl["ts"])
    p = obs.params
    cap = float(sim.capacity[s])
    closed = np.asarray(sim.closed[s], bool)
    fp = p["flow"]
    g_in, g_out = cal.flow_gain(fp["miss_in"], fp["overcount"]), cal.flow_gain(fp["miss_out"], fp["overcount"])
    om = kf.ObsModel(y_snap=obs.y_snap[s], y_in=obs.y_in[s], y_out=obs.y_out[s], kappa=p["snapshot"]["kappa"],
                     snap_sd=p["snapshot"]["noise_frac_capacity"] * cap, g_in=g_in, g_out=g_out,
                     flow_var_coef=fp["miss_in"] * (1 - fp["miss_in"]) + fp["overcount"] + 2 * fp["jitter"])
    a_hat, d_hat = obs.y_in[s] / g_in, obs.y_out[s] / g_out
    mu, phi = cal.fit_arrival_mean(X, a_hat, fit_idx, guard, True)
    mu = np.where(closed, 1e-3, mu)
    cls = pre_prayer_class(sl) if schedule else np.zeros(T, dtype=int)
    pmf, disp = cal.fit_kernel(a_hat, d_hat, cls, K_EST, fit_idx, guard, n_classes=2 if schedule else 1, exclude=closed.copy())
    vi = np.flatnonzero(guard.mask(("val",)))
    val = (int(vi[0]), int(vi[-1]) + 1)
    if val_end is not None:
        val = (val[0], min(val[1], int(val_end)))
    run = lambda qs, nis=None, w=None: kf.kernel_kf(om, mu, phi, pmf, cls, T0, T, 0.0, 0.5 * cap, dep_disp=disp, q_scale=qs,
                                                   nis=nis, nis_window=w, closed=closed)
    _, ci = _calibrated(run, val)
    return SiteModel(s=s, cap=cap, mu=mu, phi=phi, pmf=pmf, cls=cls, disp=disp, q_scale=ci["q_scale"], closed=closed,
                     kappa=om.kappa, snap_sd=om.snap_sd, g_in=g_in, g_out=g_out, flow_var_coef=om.flow_var_coef)


def _upd_z(x, P, i: int, coef: float, y: float, R: float):
    ph = P[:, i] * coef
    S = coef * ph[i] + R
    if S <= 0:
        return x, P, 0.0
    z = (y - coef * x[i]) / np.sqrt(S)
    k = ph / S
    return x + k * (y - coef * x[i]), P - np.outer(k, ph), float(z)


class KernelStepper:
    def __init__(self, m: SiteModel, t_start: int = T0):
        """t_start: first slot to assimilate (default T0 = the batch filter's start; later starts are used by the
        detection experiments, which burn in the filter on the days before an attack)."""
        self.m = m
        self.t_start = t_start
        K = m.pmf.shape[1]
        self.K, self.dim = K, K + 2
        dim = self.dim
        self.x = np.zeros(dim)
        self.P = np.zeros((dim, dim))
        self.x[0], self.P[0, 0] = 0.0, (0.5 * m.cap) ** 2
        self.x[1], self.P[1, 1] = 0.0, max(1.0, m.mu[t_start])
        self.x[2:] = m.mu[t_start]
        self.P[2:, 2:] = np.diag(np.full(K, m.phi * max(m.mu[t_start], 1.0)))
        self.F = np.zeros((dim, dim))
        self.F[0, 0], self.F[0, 2], self.F[0, 1] = 1.0, 1.0, -1.0
        for j in range(K - 1):
            self.F[3 + j, 2 + j] = 1.0
        self.t = t_start - 1
        self.lam, self.num, self.den = 0.85, 0.0, 0.0
        self.k0 = 2.0 * float(np.mean(m.mu[m.mu > 0.1]))
        self.sd_ratio = 0.15

    def ratio(self) -> float:
        return float(np.clip((self.num + self.k0) / (self.den + self.k0), 0.3, 4.0))

    def _predict(self, x, P, t: int, r: float = 1.0):
        """Predict slot t-1 -> t (identical to the batch filter when r = 1)."""
        m, K = self.m, self.K
        lag = np.clip(np.arange(t - 1, t - 1 - K, -1), 0, None)
        prow = m.pmf[m.cls[lag], np.arange(K)]
        F = self.F
        F[1, 2:] = prow
        Q = np.zeros(self.dim)
        Q[0] = 1.0
        apos = m.mu[lag] * r
        Q[1] = max(float(np.sum(prow * (1 - prow) * apos)), m.disp * float(np.sum(prow * apos))) + 1.0
        Q[2] = m.phi * max(m.mu[t] * r, 1e-3)
        x = F @ x
        x[2] = m.mu[t] * r if not m.closed[t] else m.mu[t]
        P = F @ P @ F.T
        P[np.diag_indices(self.dim)] += m.q_scale * Q
        return x, P

    def step(self, t: int, y_snap: float, y_in: float, y_out: float) -> dict:
        """Assimilate the counters of slot t (NaN = missing). Returns innovations and the filtered occupancy."""
        assert t == self.t + 1, (t, self.t)
        m = self.m
        x, P = self.x, self.P
        if t > self.t_start:
            x, P = self._predict(x, P, t)
        prior = (x[0], P[0, 0])
        closing, known_empty = kf._closure_events(m.closed, t)
        if known_empty:
            for i in (0, 1, 2):
                x, P = kf._upd(x, P, i, 1.0, 0.0, 0.25)
        if closing:
            x, P = kf._upd(x, P, 2, 1.0, 0.0, 0.25)
            h = np.zeros(self.dim)
            h[1], h[0] = 1.0, -1.0
            x, P = kf._upd_vec(x, P, h, 0.0, 0.25)
        zs = zi = zo = np.nan
        zia = np.nan
        if not np.isnan(y_in) and not m.closed[t]:
            r_pre = self.ratio()
            var_a = m.phi * m.mu[t] * r_pre + (m.flow_var_coef * max(y_in, 0.0) / m.g_in + 1.0) / m.g_in ** 2 + (self.sd_ratio * m.mu[t]) ** 2
            zia = float((y_in / m.g_in - m.mu[t] * r_pre) / np.sqrt(max(var_a, 1e-6)))
        if not np.isnan(y_snap):
            R = (1 - m.kappa) * max(y_snap, 0.0) + m.snap_sd ** 2 + 1.0
            x, P, zs = _upd_z(x, P, 0, m.kappa, y_snap, R)
        if not np.isnan(y_in):
            x, P, zi = _upd_z(x, P, 2, m.g_in, y_in, m.flow_var_coef * max(y_in, 0.0) / m.g_in + 1.0)
        if not np.isnan(y_out):
            x, P, zo = _upd_z(x, P, 1, m.g_out, y_out, m.flow_var_coef * max(y_out, 0.0) / m.g_out + 1.0)
        P = 0.5 * (P + P.T)
        if not m.closed[t] and not np.isnan(y_in):
            self.num = self.lam * self.num + y_in / m.g_in
            self.den = self.lam * self.den + m.mu[t]
        self.x, self.P, self.t = x, P, t
        return {"prior_mean": prior[0], "prior_var": prior[1], "mean": float(x[0]), "var": float(max(P[0, 0], 1e-9)),
                "z_snap": zs, "z_in": zi, "z_out": zo, "z_in_adapt": zia}

    def forecast_parts(self, H: int, level_correction: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predictive mean, filter variance and the accumulated expected arrivals ``acc`` of the level-uncertainty term, so that the
        forecast variance is ``var + (sd_ratio * acc) ** 2`` (acc = 0 without level correction). Index 0 is slot t+1."""
        x, P = self.x.copy(), self.P.copy()
        mean, var = np.empty(H + 1), np.empty(H + 1)
        acc = np.zeros(H + 1)
        T = len(self.m.mu)
        r = self.ratio() if level_correction else 1.0
        mus = np.empty(H + 1)
        for i in range(H + 1):
            tt = min(self.t + 1 + i, T - 1)
            x, P = self._predict(x, P, tt, r)
            mean[i], var[i] = x[0], max(P[0, 0], 1e-9)
            mus[i] = self.m.mu[tt] * r if not self.m.closed[tt] else self.m.mu[tt]
        if level_correction:
            p0 = self.m.pmf[0]
            W = 1.0 - np.concatenate([[0.0], np.cumsum(p0)[:-1]])
            for i in range(H + 1):
                acc[i] = sum(mus[q] * W[min(i - q, len(W) - 1)] for q in range(1, i + 1))
        return mean, var, acc

    def forecast(self, H: int, level_correction: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and variance of n at the START of slots t+1 ... t+1+H (no further observations;
        t = last assimilated slot). Index 0 is slot t+1, whose occupancy is n_t + a_t - d_t."""
        mean, var, acc = self.forecast_parts(H, level_correction)
        if level_correction:
            var = var + (self.sd_ratio * acc) ** 2
        return mean, var

    def clone(self) -> "KernelStepper":
        c = KernelStepper.__new__(KernelStepper)
        c.__dict__.update(self.__dict__)
        c.x, c.P, c.F = self.x.copy(), self.P.copy(), self.F.copy()
        return c
