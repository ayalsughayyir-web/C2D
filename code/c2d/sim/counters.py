"""Counter observation model (brief §4.6). Only these observed series reach estimators.

- snapshot: y = Binomial(n, kappa) + round(N(0, (noise_frac * c)^2)), clipped at 0
- flow: y_in = Binomial(a, 1 - miss_in) + Poisson(overcount * a), then clock jitter
        (each counted event moves to the next slot with prob. jitter); same for y_out with d
- missing: per-sensor random dropouts plus burst outages (NaN)
- anchor: known-empty slots (site closures), only for layouts that include "anchor"
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from c2d.rng import array_hash, rng
from c2d.sim.params import layouts_cfg


@dataclass
class Observed:
    layout: str
    sensors: tuple[str, ...]
    y_snap: np.ndarray | None
    y_in: np.ndarray | None
    y_out: np.ndarray | None
    anchor: np.ndarray | None
    params: dict
    capacity: np.ndarray
    meta: dict = field(default_factory=dict)

    def hash(self) -> str:
        parts = [x for x in (self.y_snap, self.y_in, self.y_out) if x is not None]
        return array_hash(*[np.nan_to_num(p, nan=-1.0) for p in parts])


def _missing_mask(g: np.random.Generator, T: int, mcfg: dict, slots_per_day: int = 96) -> np.ndarray:
    m = g.random(T) < mcfg["dropout_p"]
    n_days = T / slots_per_day
    nb = g.poisson(mcfg["burst_rate_per_day"] * n_days)
    lo, hi = mcfg["burst_hours"]
    for _ in range(nb):
        s = int(g.integers(0, T))
        L = int(round(g.uniform(lo, hi) * slots_per_day / 24))
        m[s:s + L] = True
    return m


def _flow(g: np.random.Generator, true: np.ndarray, miss: float, over: float, jitter: float) -> np.ndarray:
    y = g.binomial(true, 1.0 - miss) + g.poisson(over * true)
    if jitter > 0:
        mv = g.binomial(y, jitter)
        y = y - mv
        y[1:] += mv[:-1]
    return y.astype(float)


def observe(sim, layout: str, seed: int, overrides: dict | None = None) -> Observed:
    lc = layouts_cfg()
    sensors = tuple(lc["layouts"][layout])
    nom = {k: dict(v) for k, v in lc["nominal"].items()}
    for k, v in (overrides or {}).items():
        nom[k].update(v)
    S, T = sim.a.shape
    y_snap = y_in = y_out = None
    if "snapshot" in sensors:
        p = nom["snapshot"]
        y_snap = np.zeros((S, T))
        for s in range(S):
            g = rng(seed, "counter", layout, "snapshot", s)
            v = g.binomial(sim.n[s, :T], p["kappa"]) + np.round(g.normal(0, p["noise_frac_capacity"] * sim.capacity[s], T))
            v = np.maximum(v, 0).astype(float)
            v[_missing_mask(g, T, nom["missing"])] = np.nan
            y_snap[s] = v
    if "flow" in sensors:
        p = nom["flow"]
        y_in, y_out = np.zeros((S, T)), np.zeros((S, T))
        for s in range(S):
            g = rng(seed, "counter", layout, "flow", s)
            yi = _flow(g, sim.a[s], p["miss_in"], p["overcount"], p["jitter"])
            yo = _flow(g, sim.d[s], p["miss_out"], p["overcount"], p["jitter"])
            mask = _missing_mask(g, T, nom["missing"])
            yi[mask] = np.nan
            yo[mask] = np.nan
            y_in[s], y_out[s] = yi, yo
    anchor = sim.anchor.copy() if "anchor" in sensors else None
    return Observed(layout=layout, sensors=sensors, y_snap=y_snap, y_in=y_in, y_out=y_out, anchor=anchor,
                    params=nom, capacity=sim.capacity.copy())
