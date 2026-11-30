"""Ground-truth simulation of the four sites (brief §4.3-4.5, 4.8).

Truth is integer-valued and conserves people exactly:
    n[s, t+1] = n[s, t] + a[s, t] - d[s, t]
Each arrival cohort is split multinomially over departure offsets k = 1..K with
the slot's dwell pmf (a stochastic convolution with the kernel). People at a site
with a nightly closure all leave in the first closed slot (forced departures),
so the site is truly empty afterwards (this is what an "anchor" observes).

Inter-site moves (from interventions, brief §4.4/4.8) are extra departures at the
origin in slot t and extra arrivals at the destination in slot t + travel_slots.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from c2d.rng import array_hash, rng
from c2d.sim import arrivals, dwell, sites, weather
from c2d.sim.params import draw_site_params, draw_weather_params, sim_cfg
from c2d.sim.slots import slot_table

SITES = ("A", "B", "C", "D")


@dataclass
class SimResult:
    seed: int
    slots: pd.DataFrame
    site_names: tuple[str, ...]
    site_params: list[dict]
    capacity: np.ndarray
    rho_max: float
    travel_slots: np.ndarray
    heat: np.ndarray
    lam: np.ndarray
    pmf: np.ndarray
    a: np.ndarray
    d: np.ndarray
    n: np.ndarray
    closed: np.ndarray
    moved_out: np.ndarray
    moved_in: np.ndarray
    in_transit_end: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def anchor(self) -> np.ndarray:
        """Known-empty slots: closure slots whose previous slot is also closed (n = 0 at their start)."""
        prev = np.concatenate([np.zeros((len(self.site_names), 1), bool), self.closed[:, :-1]], axis=1)
        return self.closed & prev

    def hash(self) -> str:
        return array_hash(self.a, self.d, self.n)


def build(seed: int, start: date | None = None, n_days: int | None = None, rho_max: float | None = None,
          overrides: dict | None = None, heat_offset: np.ndarray | float = 0.0,
          lam_mult: np.ndarray | None = None) -> dict:
    """lam_mult: optional (S, T) multiplier applied to the scaled intensity (scenarios)."""
    """Deterministic pieces (calendar, parameters, intensities, kernels)."""
    cfg = sim_cfg()
    w = cfg["window"]
    start = start or date.fromisoformat(w["start"])
    n_days = n_days or w["n_days"]
    slot_min = w["slot_min"]
    rho = rho_max if rho_max is not None else cfg["capacity"]["rho_max_default"]
    sl = slot_table(start, n_days, slot_min)
    wp = draw_weather_params(seed, cfg)
    heat = weather.heat_index(sl, wp, seed, offset=heat_offset)
    sps = [draw_site_params(seed, s, cfg) for s in SITES]
    for sp in sps:
        for path, val in (overrides or {}).get(sp["site"], {}).items() if overrides else []:
            node = sp
            keys = path.split(".")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = val
    cap = np.array([sites.capacity(sp["area_m2"], rho) for sp in sps])
    tmin = sites.travel_minutes([sp["position_km"] for sp in sps], cfg["capacity"]["travel_speed_kmh"],
                                cfg["capacity"]["travel_min_floor"])
    tau = sl["tau_min"].to_numpy()
    shapes, pmfs, closed = [], [], []
    ref = (sl["season_flag"].eq("normal") & ~sl["weekday"].isin([3, 4, 5])).to_numpy()
    lam = np.zeros((len(SITES), len(sl)))
    for i, sp in enumerate(sps):
        shp = arrivals.shape(sl, sp, heat)
        pmf = dwell.kernel_pmf(tau, heat, sp, slot_min)
        en = dwell.expected_occupancy(shp, pmf)
        day = sl["day_idx"].to_numpy()
        peaks = pd.Series(en[ref]).groupby(day[ref]).max()
        base = sp["arrivals"]["peak_load"] * cap[i] / float(peaks.median())
        sp["base_arrivals_per_slot"] = base
        lam[i] = base * shp
        pmfs.append(pmf)
        closed.append(arrivals.closure_mask(sl["hour"].to_numpy(), sp.get("closure_h")))
    if lam_mult is not None:
        lam = lam * lam_mult
    return {"cfg": cfg, "slots": sl, "heat": heat, "site_params": sps, "capacity": cap, "rho_max": rho,
            "travel_slots": sites.travel_slots(tmin, slot_min), "lam": lam, "pmf": np.stack(pmfs),
            "closed": np.stack(closed), "slot_min": slot_min}


def simulate(seed: int, moves: list[dict] | None = None, **kw) -> SimResult:
    """moves: [{"t": slot, "origin": i, "dest": j, "u": planned volume, "psi": compliance}]."""
    b = build(seed, **kw)
    S, T = b["lam"].shape
    K = b["pmf"].shape[2]
    lam, pmf, closed = b["lam"], b["pmf"], b["closed"]
    a_base = np.zeros((S, T), dtype=np.int64)
    for i, sp in enumerate(b["site_params"]):
        g = rng(seed, "arrivals", SITES[i])
        if sp["arrivals"]["distribution"] == "negbin":
            r = sp["arrivals"]["negbin_r"]
            a_base[i] = g.poisson(g.gamma(r, lam[i] / r))
        else:
            a_base[i] = g.poisson(lam[i])
    gd = [rng(seed, "dwell", s) for s in SITES]
    gm = rng(seed, "moves")
    fut = np.zeros((S, T + K + 1), dtype=np.int64)
    a = np.zeros((S, T), dtype=np.int64)
    d = np.zeros((S, T), dtype=np.int64)
    n = np.zeros((S, T + 1), dtype=np.int64)
    moved_out = np.zeros((S, T), dtype=np.int64)
    moved_in = np.zeros((S, T + 64), dtype=np.int64)
    closure_start = closed & ~np.concatenate([np.zeros((S, 1), bool), closed[:, :-1]], axis=1)
    by_t: dict[int, list[dict]] = {}
    for m in moves or []:
        by_t.setdefault(int(m["t"]), []).append(m)
    for t in range(T):
        for m in by_t.get(t, []):
            o, j = int(m["origin"]), int(m["dest"])
            want = int(round(max(0.0, m.get("psi", 1.0)) * m["u"]))
            avail = int(fut[o, t + 1:].sum())
            k = min(want, avail)
            if k > 0:
                take = gm.multivariate_hypergeometric(fut[o, t + 1:], k)
                fut[o, t + 1:] -= take
                moved_out[o, t] += k
                moved_in[j, t + b["travel_slots"][o, j]] += k
        for s in range(S):
            forced = 0
            if closure_start[s, t]:
                forced = int(fut[s, t + 1:].sum())
                fut[s, t + 1:] = 0
            a[s, t] = a_base[s, t] + moved_in[s, t]
            d[s, t] = fut[s, t] + forced + moved_out[s, t]
            if a[s, t] > 0:
                fut[s, t + 1:t + K + 1] += gd[s].multinomial(a[s, t], pmf[s, t])
            n[s, t + 1] = n[s, t] + a[s, t] - d[s, t]
    return SimResult(seed=seed, slots=b["slots"], site_names=SITES, site_params=b["site_params"],
                     capacity=b["capacity"], rho_max=b["rho_max"], travel_slots=b["travel_slots"], heat=b["heat"],
                     lam=lam, pmf=pmf, a=a, d=d, n=n, closed=closed, moved_out=moved_out,
                     moved_in=moved_in[:, :T], in_transit_end=int(moved_in[:, T:].sum()),
                     meta={"window_start": str(b["slots"]["date"].iloc[0]), "n_days": int(T // 96)})
