"""Integrity score I[s,t] in [0, 1] (brief s.5.2). DESIGN CHOICE, documented in reports/2026-11-22_G3_dev_planner_attacks.md.

Per site, from the Kalman filter's normalised innovations and the raw counters (observed data only):
  e_snap = CUSUM(z_snap)       two-sided CUSUM of the snapshot innovation
  e_flow = max(CUSUM(z_in), CUSUM(z_out))
  e_cons = CUSUM(z_cons)       conservation residual over a W-slot window: (snapshot_t - snapshot_{t-W}) / kappa
                               minus the sum of (entries / g_in - exits / g_out) over the window, normalised by its sd
                               (cross-source consistency of the snapshot and flow counters)
  e_miss = consecutive slots with no data at all
Evidence e = max(C_snap / 2h, C_flow / 2h, C_cons / 2h, miss / (2 * miss_alarm)),  I = clip(1 - e, 0, 1).
So I < 0.5 (= the blind-site floor of prereg planner.integrity_floor) exactly when a CUSUM reaches its alarm level h or
the site has had no data for `miss_alarm` slots. Innovations are rescaled by a robust sd taken on the validation window.
CUSUMs use slack k and are two-sided; z-values are winsorised at +-8 so one wild count cannot dominate for hours.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from c2d.estimation.stepper import SiteModel

W_CONS = 4


@dataclass
class IntegrityParams:
    k: float = 1.0
    h: float = 7.0
    miss_alarm: int = 4
    z_clip: float = 8.0
    floor: float = 0.5


def tuned_params(default_h: float = 7.0) -> IntegrityParams:
    """Alarm level chosen by E6 on the tuning families (results/E6/dev/tuned_params.json); the default is used until
    E6 has been run. E5 and E6 therefore use the same detector."""
    import json

    from c2d.config import RESULTS_DIR, run_label
    path = RESULTS_DIR / "E6" / "dev" / "tuned_params.json"
    if path.exists():
        return IntegrityParams(h=float(json.loads(path.read_text(encoding="utf-8"))["selected"]["integrity"]))
    if run_label().startswith("confirmatory"):
        raise FileNotFoundError(f"{path} is missing: confirmatory runs need the frozen alarm level of the integrity detector "
                                f"(selected on the tuning families, X-G3-6); without it the default {default_h} would silently change the results")
    return IntegrityParams(h=default_h)


def _cusum(c: tuple[float, float], z: float, k: float) -> tuple[float, float]:
    if np.isnan(z):
        return c
    return max(0.0, c[0] + z - k), max(0.0, c[1] - z - k)


class IntegrityTracker:
    def __init__(self, m: SiteModel, params: IntegrityParams | None = None, val_window: tuple[int, int] | None = None):
        self.m, self.p = m, params or IntegrityParams()
        self.c = {"snap": (0.0, 0.0), "in": (0.0, 0.0), "out": (0.0, 0.0), "cons": (0.0, 0.0)}
        self.scale = {"snap": 1.0, "in": 1.0, "out": 1.0, "cons": 1.0}
        self.val_window = val_window
        self._val: dict[str, list] = {k: [] for k in self.scale}
        self.hist: deque = deque(maxlen=W_CONS + 1)
        self.miss_run = 0
        self.last = {"I": 1.0, "e": 0.0}

    def _z_cons(self) -> float:
        if len(self.hist) < W_CONS + 1:
            return np.nan
        h = list(self.hist)
        ys_now, ys_old = h[-1][0], h[0][0]
        if np.isnan(ys_now) or np.isnan(ys_old):
            return np.nan
        m = self.m
        flow = 0.0
        var = (h[-1][3] + h[0][3]) / m.kappa ** 2
        for rec in h[:-1]:
            if np.isnan(rec[1]) or np.isnan(rec[2]):
                return np.nan
            flow += rec[1] / m.g_in - rec[2] / m.g_out
            var += rec[4] / m.g_in ** 2 + rec[5] / m.g_out ** 2
        return ((ys_now - ys_old) / m.kappa - flow) / np.sqrt(max(var, 1.0))

    def raw_z(self, t: int, step_out: dict, y_snap: float, y_in: float, y_out: float) -> dict:
        """Normalised innovations of this slot (before the per-channel scale); appends the counters to the conservation history."""
        m = self.m
        vs = (1 - m.kappa) * max(y_snap, 0.0) + m.snap_sd ** 2 + 1.0 if not np.isnan(y_snap) else np.nan
        vi = m.flow_var_coef * max(y_in, 0.0) + 1.0 if not np.isnan(y_in) else np.nan
        vo = m.flow_var_coef * max(y_out, 0.0) + 1.0 if not np.isnan(y_out) else np.nan
        self.hist.append((y_snap, y_in, y_out, vs, vi, vo))
        zs = {"snap": step_out["z_snap"], "in": np.nan, "out": step_out["z_out"], "cons": self._z_cons()}
        if m.closed[t]:
            zs = {key: np.nan for key in zs}
        return zs

    def update(self, t: int, step_out: dict, y_snap: float, y_in: float, y_out: float) -> float:
        return self.ingest(t, self.raw_z(t, step_out, y_snap, y_in, y_out), y_snap, y_in, y_out)

    def ingest(self, t: int, zs: dict, y_snap: float, y_in: float, y_out: float) -> float:
        m, p = self.m, self.p
        in_val = self.val_window is not None and self.val_window[0] <= t < self.val_window[1]
        if in_val:
            for key, z in zs.items():
                if not np.isnan(z):
                    self._val[key].append(z)
        if self.val_window is not None and t == self.val_window[1]:
            for key, v in self._val.items():
                if len(v) > 100:
                    mad = 1.4826 * float(np.median(np.abs(np.asarray(v) - np.median(v))))
                    self.scale[key] = float(np.clip(mad, 0.5, 3.0))
        zmax = 0.0
        for key, z in zs.items():
            if np.isnan(z):
                continue
            zz = float(np.clip(z / self.scale[key], -p.z_clip, p.z_clip))
            zmax = max(zmax, abs(zz))
            self.c[key] = _cusum(self.c[key], zz, p.k)
        none = np.isnan(y_snap) and np.isnan(y_in) and np.isnan(y_out)
        self.miss_run = self.miss_run + 1 if none else 0
        ev = {"snap": max(self.c["snap"]) / (2 * p.h),
              "flow": max(max(self.c["in"]), max(self.c["out"])) / (2 * p.h),
              "cons": max(self.c["cons"]) / (2 * p.h),
              "miss": self.miss_run / (2 * p.miss_alarm)}
        e = max(ev.values())
        I = float(np.clip(1.0 - e, 0.0, 1.0))
        cmax = max(max(self.c[k]) for k in self.c)
        self.last = {"I": I, "e": e, **ev, "cmax": cmax, "zmax": zmax, "miss_run": self.miss_run}
        return I

    @property
    def blind(self) -> bool:
        return self.last["I"] < self.p.floor


class NetworkIntegrity:
    """B3' (planner redesign, Phase B): network-relative integrity. The innovations and the conservation residual of every site are
    taken minus the cross-site median of the same channel at the same slot (common-mode removal: a real demand surge lifts all sites,
    tampering usually lifts one), then the same CUSUM, evidence and score as the per-site tracker run on the relative values.
    With fewer than ``min_sites`` valid sites at a slot, or when the median of a channel is undefined, the raw value is used."""

    def __init__(self, models: list, params: IntegrityParams | None = None, val_window: tuple[int, int] | None = None, min_sites: int = 3):
        self.trackers = [IntegrityTracker(m, params, val_window) for m in models]
        self.min_sites = min_sites

    def update_all(self, t: int, step_outs: list, ys: list) -> None:
        zs = [tr.raw_z(t, o, *y) for tr, o, y in zip(self.trackers, step_outs, ys)]
        for key in ("snap", "out", "cons"):
            v = np.array([z[key] for z in zs], float)
            ok = ~np.isnan(v)
            if ok.sum() >= self.min_sites:
                med = float(np.median(v[ok]))
                for z, good in zip(zs, ok):
                    if good:
                        z[key] = z[key] - med
        for tr, z, y in zip(self.trackers, zs, ys):
            tr.ingest(t, z, *y)
