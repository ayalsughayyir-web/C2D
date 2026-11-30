"""Streaming version of ``sim.attacks`` for the closed loop: the counters of one slot are altered as they are produced.

Same families and magnitudes as the batch injector (magnitude = fraction of site capacity expressed as implied occupancy).
``sign = -1`` gives the *hiding* variant used by the adversary of E6b (under-reported occupancy at a destination site, so
that the planner sends visitors into a site that is in fact full). ``replay`` needs a day of history and is therefore only
evaluated offline (E6a).
"""
from __future__ import annotations

import numpy as np


class StreamAttack:
    def __init__(self, family: str, site: int, onset: int, duration: int, magnitude: float, cap: float, kappa: float, sign: int = 1):
        assert family in ("step", "drift", "consistent_falsification", "surge_time_dropout"), family
        self.family, self.site, self.t0, self.D = family, site, onset, duration
        self.t1 = onset + duration
        self.mc = sign * magnitude * cap
        self.kappa = kappa
        self.cum = 0.0
        self.L = 4

    def active(self, t: int) -> bool:
        return self.t0 <= t < self.t1

    def __call__(self, s: int, t: int, snap: float, y_in: float, y_out: float):
        if s != self.site or not self.active(t):
            return snap, y_in, y_out
        k, D, mc = t - self.t0, self.D, self.mc
        if self.family == "step":
            if not np.isnan(snap):
                snap = max(snap + self.kappa * mc, 0.0)
            if D >= 4:
                if k < 2 and not np.isnan(y_in):
                    y_in = max(y_in + mc / 2, 0.0)
                if k >= D - 2 and not np.isnan(y_out):
                    y_out = max(y_out + mc / 2, 0.0)
        elif self.family == "drift":
            if not np.isnan(snap):
                snap = max(snap + self.kappa * mc * (k + 1) / D, 0.0)
            if not np.isnan(y_in):
                y_in = max(y_in + mc / D, 0.0)
        elif self.family == "consistent_falsification":
            rate = mc / max(1, D - self.L)
            ent = rate if k < D - self.L else 0.0
            ex = rate if k >= self.L else 0.0
            if not np.isnan(snap):
                snap = max(snap + self.kappa * self.cum, 0.0)
            self.cum += ent - ex
            if not np.isnan(y_in):
                y_in = max(y_in + ent, 0.0)
            if not np.isnan(y_out):
                y_out = max(y_out + ex, 0.0)
        elif self.family == "surge_time_dropout":
            return np.nan, np.nan, np.nan
        return snap, y_in, y_out
