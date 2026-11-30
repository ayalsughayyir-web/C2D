"""Prayer times for the simulator (brief §4.1).

Primary library: ``adhanpy`` (MIT; Python port of the Adhan family) with
``CalculationMethod.UMM_AL_QURA`` (Fajr 18.5 deg, Isha = Maghrib + 90 min).
The Umm al-Qura rule of Isha = Maghrib + 120 min during Ramadan is not built
into adhanpy, so we apply it here using the Umm al-Qura Hijri date from
``hijridate`` (see ``c2d.sim.calendar``).

Cross-check library: ``islamic_times`` (MIT; independent astronomical engine;
its Umm al-Qura profile already applies the Ramadan 120-min rule). It is run at
elevation 0 m so that both libraries use the sea-level horizon.

Location: Madinah city coordinates from Wikidata item Q35484 (property P625),
retrieved 2026-11-20: 24.47 N, 39.61 E. Time zone Asia/Riyadh (UTC+3, no DST).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from c2d.sim.calendar import is_ramadan

MADINAH_LAT = 24.47
MADINAH_LON = 39.61
COORD_SOURCE = "Wikidata Q35484 P625 (Medina), retrieved 2026-11-20"
TZ = ZoneInfo("Asia/Riyadh")
PRAYERS = ("fajr", "dhuhr", "asr", "maghrib", "isha")
EVENTS = ("fajr", "sunrise", "dhuhr", "asr", "maghrib", "isha")


def prayer_times(d: date, lat: float = MADINAH_LAT, lon: float = MADINAH_LON, round_minute: bool = True) -> dict[str, datetime]:
    """Umm al-Qura times (tz-aware, Asia/Riyadh) for one Gregorian date, primary library.

    ``round_minute=False`` is a diagnostic only: it disables adhanpy's built-in
    rounding to the nearest minute so the raw astronomy can be compared.
    """
    import adhanpy.PrayerTimes as _apt
    from adhanpy.calculation.CalculationMethod import CalculationMethod

    orig = _apt.rounded_minute
    if not round_minute:
        _apt.rounded_minute = lambda when: when
    try:
        pt = _apt.PrayerTimes((lat, lon), datetime(d.year, d.month, d.day), CalculationMethod.UMM_AL_QURA, time_zone=TZ)
    finally:
        _apt.rounded_minute = orig
    out = {k: getattr(pt, k).astimezone(TZ) for k in EVENTS}
    if is_ramadan(d):
        out["isha"] = out["maghrib"] + timedelta(minutes=120)
    return out


def prayer_times_islamic_times(d: date, lat: float = MADINAH_LAT, lon: float = MADINAH_LON) -> dict[str, datetime]:
    """Cross-check: same method computed by the independent ``islamic_times`` engine."""
    from islamic_times.islamic_times import ITLocation

    loc = ITLocation(latitude=lat, longitude=lon, elevation=0,
                     date=datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone(timedelta(hours=3))),
                     method="UMM AL-QURA", asr_type=0)
    p = loc.prayer_times()
    m = {"fajr": p.fajr, "sunrise": p.sunrise, "dhuhr": p.zuhr, "asr": p.asr, "maghrib": p.maghrib, "isha": p.isha}
    return {k: v.time.astimezone(TZ) for k, v in m.items()}


@dataclass
class CrossCheck:
    dates: list[date]
    max_abs_diff_min: dict[str, float]
    overall_max_min: float
    worst: tuple[str, str, float]
    unrounded_max_abs_diff_min: dict[str, float]
    unrounded_overall_max_min: float
    pass_2min: bool


def crosscheck(n_dates: int = 30, seed: int = 0, start: date = date(2024, 1, 1), end: date = date(2028, 12, 31)) -> CrossCheck:
    """Compare libraries on ``n_dates`` random dates (seeded). Brief: must agree within 2 min.

    ``praytimes`` 2.3.2 (PyPI) was evaluated and excluded: ``PrayTimes("Makkah")`` runs
    with Jafari settings (Fajr 16 deg, Maghrib 4 deg), and minute-based Isha is computed as
    Maghrib minus the interval (praytimes.py line 318). See the G0 report.
    """
    rng = random.Random(seed)
    span = (end - start).days
    dates = sorted(start + timedelta(days=rng.randrange(span + 1)) for _ in range(n_dates))
    maxd = {k: 0.0 for k in EVENTS}
    maxu = {k: 0.0 for k in EVENTS}
    worst = ("", "", -1.0)
    for d in dates:
        a, u, b = prayer_times(d), prayer_times(d, round_minute=False), prayer_times_islamic_times(d)
        for k in EVENTS:
            diff = abs((a[k] - b[k]).total_seconds()) / 60.0
            maxd[k] = max(maxd[k], diff)
            maxu[k] = max(maxu[k], abs((u[k] - b[k]).total_seconds()) / 60.0)
            if diff > worst[2]:
                worst = (d.isoformat(), k, diff)
    overall = max(maxd.values())
    return CrossCheck(dates, maxd, overall, worst, maxu, max(maxu.values()), overall <= 2.0)
