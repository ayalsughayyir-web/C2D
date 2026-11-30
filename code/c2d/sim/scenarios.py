"""E5 scenarios (brief §4.9): each is a target day plus intensity multipliers and counter faults.

The scenario day is chosen in the test split (days 80-119). Values are synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from c2d.rng import rng

SCENARIOS = ("normal_day", "friday", "ramadan_like_surge", "heat", "all_near_capacity", "sensor_dropout")


@dataclass
class Scenario:
    name: str
    day_idx: int
    lam_mult: np.ndarray | None = None
    heat_offset: np.ndarray | float = 0.0
    faults: list[dict] = field(default_factory=list)

    def sim_kwargs(self) -> dict:
        return {"lam_mult": self.lam_mult, "heat_offset": self.heat_offset}


DEV_WARMUP_DAYS = 6


def make(name: str, seed: int, slots, site_params: list[dict], S: int = 4, split: str = "test") -> Scenario:
    """split = "test" is the v2 definition. split = "val" (label dev_v3, planner redesign) puts the target day in the validation window:
    that window is entirely Ramadan in window W2, so the `normal` restriction cannot hold; the day is drawn among the non-Friday
    validation days that leave at least DEV_WARMUP_DAYS validation days before them (for the integrity and process-noise scales)."""
    g = rng(seed, "scenario", name)
    T = len(slots)
    test = slots["split"].eq(split).to_numpy()
    normal = slots["season_flag"].eq("normal").to_numpy()
    fri = slots["is_friday"].to_numpy()
    day = slots["day_idx"].to_numpy()

    def pick(mask):
        if split != "test":
            first = int(day[test].min())
            days = np.unique(day[test & ~fri & (day >= first + DEV_WARMUP_DAYS)])
            return int(g.choice(days))
        days = np.unique(day[mask & test])
        if len(days) == 0:
            days = np.unique(day[test])
        return int(g.choice(days))

    on_day = lambda d: (day == d)
    if name == "normal_day":
        return Scenario(name, pick(normal & ~fri))
    if name == "friday":
        return Scenario(name, pick(fri))
    if name == "ramadan_like_surge":
        d = pick(normal & ~fri)
        h = slots["hour"].to_numpy()
        prof = np.where((h >= 18) | (h < 2), g.uniform(1.6, 2.2), g.uniform(1.0, 1.3))
        m = np.ones((S, T))
        m[:, on_day(d)] = prof[on_day(d)]
        return Scenario(name, d, lam_mult=m)
    if name == "heat":
        d = pick(normal & ~fri)
        off = np.where(on_day(d), g.uniform(8.0, 12.0), 0.0)
        return Scenario(name, d, heat_offset=off)
    if name == "all_near_capacity":
        d = pick(normal & ~fri)
        m = np.ones((S, T))
        for s, sp in enumerate(site_params):
            m[s, on_day(d)] = g.uniform(0.95, 1.10) / sp["arrivals"]["peak_load"]
        return Scenario(name, d, lam_mult=m)
    if name == "sensor_dropout":
        d = pick(normal & ~fri)
        sites = g.choice(S, size=2, replace=False)
        faults = [{"site": int(s), "start": d * 96 + int(g.integers(40, 72)), "slots": 16} for s in sites]
        return Scenario(name, d, faults=faults)
    raise ValueError(name)
