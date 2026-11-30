"""Per-slot calendar table for the simulator (brief §4.1).

One row per 15-min slot (``data.S.slot_min``) over the simulation window. tau is
measured at the slot *midpoint*, in minutes relative to the nearest of the five
daily prayers (previous, same or next day), signed: negative = before the prayer.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from c2d.sim import calendar as cal
from c2d.sim.prayer import PRAYERS, TZ, prayer_times

SPLIT_DAYS = {"train": (0, 59), "val": (60, 79), "test": (80, 119)}


@lru_cache(maxsize=4096)
def _day_prayers(d: date) -> tuple[tuple[str, datetime], ...]:
    pt = prayer_times(d)
    return tuple((p, pt[p]) for p in PRAYERS)


def slot_table(start: date, n_days: int = 120, slot_min: int = 15) -> pd.DataFrame:
    spd = 24 * 60 // slot_min
    n = n_days * spd
    t0 = datetime(start.year, start.month, start.day, tzinfo=TZ)
    ts = pd.date_range(t0, periods=n, freq=f"{slot_min}min")
    mid = ts + pd.Timedelta(minutes=slot_min / 2)
    rows_tau = np.empty(n)
    rows_name = np.empty(n, dtype=object)
    rows_is_jumuah = np.zeros(n, dtype=bool)
    for di in range(n_days):
        d = start + timedelta(days=di)
        events = [ev for dd in (d - timedelta(days=1), d, d + timedelta(days=1)) for ev in _day_prayers(dd)]
        times = np.array([e[1].timestamp() for e in events])
        names = [e[0] for e in events]
        fri = [(dd.weekday() == 4) for dd in (d - timedelta(days=1), d, d + timedelta(days=1)) for _ in PRAYERS]
        sl = slice(di * spd, (di + 1) * spd)
        m = np.array([x.timestamp() for x in mid[sl]])
        diff = (m[:, None] - times[None, :]) / 60.0
        j = np.abs(diff).argmin(axis=1)
        rows_tau[sl] = diff[np.arange(len(m)), j]
        rows_name[sl] = [names[k] for k in j]
        rows_is_jumuah[sl] = [fri[k] and names[k] == "dhuhr" for k in j]
    dates = [start + timedelta(days=i // spd) for i in range(n)]
    uniq = {d: cal.hijri(d) for d in set(dates)}
    df = pd.DataFrame({
        "ts": ts,
        "day_idx": np.repeat(np.arange(n_days), spd),
        "slot_of_day": np.tile(np.arange(spd), n_days),
        "date": dates,
        "hijri_y": [uniq[d][0] for d in dates],
        "hijri_m": [uniq[d][1] for d in dates],
        "hijri_d": [uniq[d][2] for d in dates],
        "weekday": [d.weekday() for d in dates],
        "tau_min": rows_tau,
        "tau_prayer": rows_name,
        "tau_is_jumuah": rows_is_jumuah,
    })
    df["is_friday"] = df["weekday"] == 4
    df["is_ramadan"] = df["hijri_m"] == cal.RAMADAN
    df["is_dhu_al_hijjah"] = df["hijri_m"] == cal.DHU_AL_HIJJAH
    df["season_flag"] = np.where(df["is_ramadan"], "ramadan", np.where(df["is_dhu_al_hijjah"], "hajj", "normal"))
    df["hour"] = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
    df["split"] = pd.cut(df["day_idx"], [-1, 59, 79, 10**9], labels=["train", "val", "test"]).astype(str)
    return df


def prayer_table(start: date, n_days: int = 120) -> pd.DataFrame:
    """Prayer times per day (for plots and documentation)."""
    rows = []
    for di in range(n_days):
        d = start + timedelta(days=di)
        rows.append({"date": d, **{p: t for p, t in _day_prayers(d)}})
    return pd.DataFrame(rows)
