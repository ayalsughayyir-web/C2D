"""Hijri calendar flags for the simulator (brief §4.1).

Library: ``hijridate`` (MIT), the maintained successor of ``hijri-converter``.
It implements the official Umm al-Qura calendar for 1343-1500 AH (about 1924-2077 CE).
Per-slot fields (tau etc.) are added at G1; G0 needs only day-level flags.
"""
from __future__ import annotations

from datetime import date, timedelta

from hijridate import Gregorian

RAMADAN = 9
DHU_AL_HIJJAH = 12
SPLITS_S = {"train": (0, 59), "val": (60, 79), "test": (80, 119)}


def hijri(d: date) -> tuple[int, int, int]:
    h = Gregorian(d.year, d.month, d.day).to_hijri()
    return h.year, h.month, h.day


def is_ramadan(d: date) -> bool:
    return hijri(d)[1] == RAMADAN


def is_dhu_al_hijjah(d: date) -> bool:
    return hijri(d)[1] == DHU_AL_HIJJAH


def is_friday(d: date) -> bool:
    return d.weekday() == 4


def season_flag(d: date) -> str:
    """'ramadan' | 'hajj' (whole of Dhu al-Hijjah) | 'normal'."""
    m = hijri(d)[1]
    return "ramadan" if m == RAMADAN else "hajj" if m == DHU_AL_HIJJAH else "normal"


def window_summary(start: date, n_days: int = 120) -> dict:
    """Ramadan / Dhu al-Hijjah / Friday day counts per prereg split for a candidate window."""
    out = {"start": start.isoformat(), "end": (start + timedelta(days=n_days - 1)).isoformat()}
    for name, (lo, hi) in SPLITS_S.items():
        days = [start + timedelta(days=i) for i in range(lo, hi + 1)]
        out[name] = {
            "ramadan_days": sum(is_ramadan(d) for d in days),
            "dhu_al_hijjah_days": sum(is_dhu_al_hijjah(d) for d in days),
            "fridays": sum(is_friday(d) for d in days),
        }
    return out
