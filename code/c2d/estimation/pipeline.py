"""Calibrate (train window, observed data only) and filter one simulated site."""
from __future__ import annotations

import numpy as np

from c2d.estimation import calibrate as cal
from c2d.estimation import kf
from c2d.estimation.features import pre_prayer_class, schedule_features_S
from c2d.eval.leakage import SplitGuard

K_EST = 20
T0 = 96
Q_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def _calibrated(run, val: tuple[int, int]):
    """Process-noise scale chosen on the VALIDATION window so that the mean normalised innovation
    squared (NIS) of the observed counts is closest to 1 (Q-G1-2; observations only, no truth)."""
    best = None
    for qs in Q_GRID:
        nis: list = []
        out = run(qs, nis, val)
        m = float(np.mean(nis)) if nis else 1.0
        d = abs(np.log(max(m, 1e-12)))
        if best is None or d < best[0]:
            best = (d, qs, m, out)
        if m <= 1.0:
            break
    return best[3], {"q_scale": best[1], "val_mean_nis": best[2]}


def estimate_site(sim, obs, s: int, schedule: bool = True, X: np.ndarray | None = None,
                  calibrate_q: bool = False, known_hours: bool = True) -> dict:
    sl = sim.slots
    T = len(sl)
    guard = SplitGuard(sl["split"].to_numpy(), name=f"site{s}-{obs.layout}")
    fit_idx = np.flatnonzero(guard.mask(("train",)))
    fit_idx = fit_idx[fit_idx >= T0]
    Xs = X if X is not None else schedule_features_S(sl, sim.heat)
    Xf = Xs if schedule else Xs[:, :1]
    p = obs.params
    cap = float(sim.capacity[s])
    anchor = obs.anchor[s] if obs.anchor is not None else None
    sensors = obs.sensors
    om = kf.ObsModel(anchor=anchor, kappa=p["snapshot"]["kappa"],
                     snap_sd=p["snapshot"]["noise_frac_capacity"] * cap)
    closed = np.asarray(sim.closed[s], bool) if known_hours else None
    info: dict = {"schedule": schedule, "known_hours": known_hours}
    vi = np.flatnonzero(guard.mask(("val",)))
    val = (int(vi[0]), int(vi[-1]) + 1)
    if "flow" in sensors:
        fp = p["flow"]
        g_in, g_out = cal.flow_gain(fp["miss_in"], fp["overcount"]), cal.flow_gain(fp["miss_out"], fp["overcount"])
        om.y_in, om.y_out, om.g_in, om.g_out = obs.y_in[s], obs.y_out[s], g_in, g_out
        om.flow_var_coef = fp["miss_in"] * (1 - fp["miss_in"]) + fp["overcount"] + 2 * fp["jitter"]
        if "snapshot" in sensors:
            om.y_snap = obs.y_snap[s]
        a_hat, d_hat = obs.y_in[s] / g_in, obs.y_out[s] / g_out
        mu, phi = cal.fit_arrival_mean(Xf, a_hat, fit_idx, guard, schedule)
        if closed is not None:
            mu = np.where(closed, 1e-3, mu)
        cls = pre_prayer_class(sl) if schedule else np.zeros(T, int)
        excl = None
        if anchor is not None:
            nxt = np.concatenate([anchor[1:], [False]])
            excl = anchor | nxt
            mu = np.where(anchor, 1e-3, mu)
        if closed is not None:
            excl = closed.copy() if excl is None else (excl | closed)
        pmf, disp = cal.fit_kernel(a_hat, d_hat, cls, K_EST, fit_idx, guard, n_classes=2 if schedule else 1, exclude=excl)
        run = lambda qs, nis=None, w=None: kf.kernel_kf(om, mu, phi, pmf, cls, T0, T, 0.0, 0.5 * cap, dep_disp=disp,
                                                       q_scale=qs, nis=nis, nis_window=w, closed=closed)
        if calibrate_q:
            out, ci = _calibrated(run, val)
            info.update(ci)
        else:
            out = run(1.0)
        info.update({"phi": phi, "dep_disp": disp, "pmf": pmf,
                     "kernel_mean_slots": [float((np.arange(1, K_EST + 1) * r).sum()) for r in pmf]})
        naive = kf.naive_flow(obs.y_in[s], obs.y_out[s], g_in, g_out, T0, anchor)
        if "snapshot" in sensors:
            naive = kf.naive_snapshot(obs.y_snap[s], om.kappa, T0)
    elif "snapshot" in sensors:
        om.y_snap = obs.y_snap[s]
        n_hat = obs.y_snap[s] / om.kappa
        mv = (om.snap_sd / om.kappa) ** 2
        delta, q = cal.fit_level_drift(Xf, n_hat, fit_idx, guard, schedule, meas_var=mv)
        run = lambda qs, nis=None, w=None: kf.level_kf(om, delta, q, T0, T, 0.0, 0.5 * cap, q_scale=qs, nis=nis, nis_window=w,
                                                       closed=closed)
        if calibrate_q:
            out, ci = _calibrated(run, val)
            info.update(ci)
        else:
            out = run(1.0)
        naive = kf.naive_snapshot(obs.y_snap[s], om.kappa, T0)
    else:
        raise ValueError("layout without counters has no estimator")
    info["guard_log"] = guard.log
    return {"filter": out, "naive": naive, "info": info}


def site_metrics(sim, est: dict, s: int, idx: np.ndarray) -> dict:
    truth = sim.n[s, :-1].astype(float)
    cap = float(sim.capacity[s])
    f = est["filter"]
    return {"kf": kf.interval_metrics(truth, f.mean, f.var, idx, cap),
            "naive": kf.interval_metrics(truth, est["naive"], None, idx, cap)}
