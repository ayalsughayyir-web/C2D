"""Arrival intensity (brief §4.3).

lambda_s(t) = base_s x daily_profile_s(t) x weekday_mult(t) x friday_mult(t) x season_mult(t)
              x prayer_bump_s(tau) x heat_factor(t), and 0 during a site's closure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from c2d.sim.weather import heat_excess


def closure_mask(hour: np.ndarray, closure_h) -> np.ndarray:
    if not closure_h:
        return np.zeros(len(hour), dtype=bool)
    lo, hi = closure_h
    return (hour >= lo) | (hour < hi) if lo > hi else (hour >= lo) & (hour < hi)


def components(slots: pd.DataFrame, sp: dict, heat: np.ndarray) -> dict[str, np.ndarray]:
    """Each multiplicative factor separately (unit base), for validation and plots."""
    ap = sp["arrivals"]
    h = slots["hour"].to_numpy()
    dp = ap["daily_profile"]
    w = dp["width_h"]
    daily = (np.exp(-0.5 * ((h - dp["morning_peak_h"]) / w) ** 2)
             + dp["evening_weight"] * np.exp(-0.5 * ((h - dp["evening_peak_h"]) / w) ** 2) + dp["night_floor"])
    wd = slots["weekday"].to_numpy()
    weekday = np.ones(len(h))
    weekday[wd == 3] = ap["weekday_mult"]["thursday"]
    weekday[wd == 5] = ap["weekday_mult"]["saturday"]
    friday = np.where(slots["is_friday"].to_numpy(), ap["friday_mult"], 1.0)
    rm = ap["ramadan"]
    ram = slots["is_ramadan"].to_numpy()
    prof = np.where((h >= 6) & (h < 17), rm["day_factor"], np.where((h >= 18) | (h < 2), rm["night_factor"], 1.0))
    season = np.where(ram, rm["mult"] * prof, 1.0)
    season = np.where(slots["is_dhu_al_hijjah"].to_numpy(), ap["hajj_season_mult"], season)
    pb = ap["prayer_bump"]
    tau = slots["tau_min"].to_numpy()
    amp = pb["amp"] * sp["prayer_affinity"] * np.where(slots["tau_is_jumuah"].to_numpy(), pb["jumuah_amp_mult"], 1.0)
    bump = 1.0 + amp * np.exp(-0.5 * ((tau - pb["offset_min"]) / pb["sigma_min"]) ** 2)
    ex = heat_excess(heat, sp["heat"]["threshold"])
    midday = (h >= 10) & (h < 17)
    heatf = np.where(midday, np.exp(-sp["heat"]["arrival_beta"] * sp["heat_sensitivity"] * ex), 1.0)
    closed = closure_mask(h, sp.get("closure_h"))
    return {"daily": daily, "weekday": weekday, "friday": friday, "season": season, "bump": bump,
            "heat": heatf, "open": (~closed).astype(float)}


def shape(slots: pd.DataFrame, sp: dict, heat: np.ndarray) -> np.ndarray:
    c = components(slots, sp, heat)
    out = np.ones(len(slots))
    for v in c.values():
        out = out * v
    return out
