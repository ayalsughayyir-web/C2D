"""Slot-by-slot truth engine and counter observer for the closed loop (G3, E5/E6).

``Engine`` is ``sim.simulate`` unrolled one slot at a time with the same random streams and the same order of draws, so
with no moves it reproduces ``simulate(seed)`` exactly (a test checks this) and with moves it reproduces
``simulate(seed, moves)``. It can be cloned (generators included), which gives the oracle its true future and lets every
method of a scenario share the same warm-up.

``Observer`` generates the counters of one slot from the truth of that slot with a generator keyed by
(seed, site, slot), so two methods that see the same truth see the same noise (common random numbers) and a change of
truth in one slot cannot shift the noise of later slots.
"""
from __future__ import annotations

import copy
import zlib

import numpy as np

from c2d.rng import rng
from c2d.sim.counters import _missing_mask
from c2d.sim.params import layouts_cfg
from c2d.sim.simulate import SITES, build


class Engine:
    def __init__(self, seed: int, built: dict | None = None, **build_kw):
        self.seed = seed
        b = built if built is not None else build(seed, **build_kw)
        self.b = b
        self.lam, self.pmf, self.closed = b["lam"], b["pmf"], b["closed"]
        self.capacity, self.travel_slots = b["capacity"], b["travel_slots"]
        S, T = self.lam.shape
        K = self.pmf.shape[2]
        self.S, self.T, self.K = S, T, K
        self.a_base = np.zeros((S, T), dtype=np.int64)
        for i, sp in enumerate(b["site_params"]):
            g = rng(seed, "arrivals", SITES[i])
            if sp["arrivals"]["distribution"] == "negbin":
                r = sp["arrivals"]["negbin_r"]
                self.a_base[i] = g.poisson(g.gamma(r, self.lam[i] / r))
            else:
                self.a_base[i] = g.poisson(self.lam[i])
        self.gd = [rng(seed, "dwell", s) for s in SITES]
        self.gm = rng(seed, "moves")
        self.fut = np.zeros((S, T + K + 1), dtype=np.int64)
        self.a = np.zeros((S, T), dtype=np.int64)
        self.d = np.zeros((S, T), dtype=np.int64)
        self.n = np.zeros((S, T + 1), dtype=np.int64)
        self.moved_out = np.zeros((S, T), dtype=np.int64)
        self.moved_in = np.zeros((S, T + 64), dtype=np.int64)
        self.closure_start = self.closed & ~np.concatenate([np.zeros((S, 1), bool), self.closed[:, :-1]], axis=1)
        self.t = 0
        self.log: list[dict] = []

    def step(self, moves: list[dict] | None = None) -> None:
        t, S, K = self.t, self.S, self.K
        fut, a, d, n = self.fut, self.a, self.d, self.n
        for m in moves or []:
            o, j = int(m["origin"]), int(m["dest"])
            want = int(round(max(0.0, m.get("psi", 1.0)) * m["u"]))
            avail = int(fut[o, t + 1:].sum())
            k = min(want, avail)
            if k > 0:
                take = self.gm.multivariate_hypergeometric(fut[o, t + 1:], k)
                fut[o, t + 1:] -= take
                self.moved_out[o, t] += k
                self.moved_in[j, t + self.travel_slots[o, j]] += k
            self.log.append({"t": t, "origin": o, "dest": j, "u": float(m["u"]), "k": k})
        for s in range(S):
            forced = 0
            if self.closure_start[s, t]:
                forced = int(fut[s, t + 1:].sum())
                fut[s, t + 1:] = 0
            a[s, t] = self.a_base[s, t] + self.moved_in[s, t]
            d[s, t] = fut[s, t] + forced + self.moved_out[s, t]
            if a[s, t] > 0:
                fut[s, t + 1:t + K + 1] += self.gd[s].multinomial(a[s, t], self.pmf[s, t])
            n[s, t + 1] = n[s, t] + a[s, t] - d[s, t]
        self.t = t + 1

    def clone(self) -> "Engine":
        return copy.deepcopy(self)


_CRC_OBS = zlib.crc32(b"loop-obs")
_CRC_MISS = zlib.crc32(b"loop-missing")


class Observer:
    """Counters of the 'mixed' layout (snapshot + entry + exit counters), one slot at a time."""

    def __init__(self, seed: int, capacity: np.ndarray, T: int, layout: str = "mixed"):
        lc = layouts_cfg()
        self.nom = {k: dict(v) for k, v in lc["nominal"].items()}
        self.seed, self.cap, self.T = seed, capacity, T
        self.carry = np.zeros((len(capacity), 2))
        S = len(capacity)
        self.miss_snap = np.zeros((S, T), bool)
        self.miss_flow = np.zeros((S, T), bool)
        for s in range(S):
            g = np.random.default_rng(np.random.SeedSequence([seed, _CRC_MISS, s]))
            self.miss_snap[s] = _missing_mask(g, T, self.nom["missing"])
            self.miss_flow[s] = _missing_mask(g, T, self.nom["missing"])
        self.faults: list[dict] = []

    def observe(self, s: int, t: int, n_t: int, a_t: int, d_t: int) -> tuple[float, float, float]:
        g = np.random.default_rng(np.random.SeedSequence([self.seed, _CRC_OBS, s, t]))
        ps, pf = self.nom["snapshot"], self.nom["flow"]
        snap = float(max(g.binomial(n_t, ps["kappa"]) + round(g.normal(0, ps["noise_frac_capacity"] * self.cap[s])), 0))
        outs = []
        for k, (true, miss) in enumerate(((a_t, pf["miss_in"]), (d_t, pf["miss_out"]))):
            y = int(g.binomial(true, 1.0 - miss) + g.poisson(pf["overcount"] * true))
            mv = int(g.binomial(y, pf["jitter"])) if pf["jitter"] > 0 else 0
            outs.append(float(y - mv + self.carry[s, k]))
            self.carry[s, k] = mv
        y_in, y_out = outs
        if self.miss_snap[s, t]:
            snap = np.nan
        if self.miss_flow[s, t]:
            y_in = y_out = np.nan
        for f in self.faults:
            if f["site"] == s and f["start"] <= t < f["start"] + f["slots"]:
                snap = y_in = y_out = np.nan
        return snap, y_in, y_out
