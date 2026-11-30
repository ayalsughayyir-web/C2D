"""Generic Sites A-D (brief §4.2): capacity c_s = rho_max * A_s and travel times.

No real capacity or area is claimed. Positions are random points in a square;
travel time = max(floor, distance / speed), in slots rounded up.
"""
from __future__ import annotations

import math

import numpy as np


def capacity(area_m2: float, rho_max: float) -> float:
    return rho_max * area_m2


def travel_minutes(positions_km: list[list[float]], speed_kmh: float, floor_min: float) -> np.ndarray:
    p = np.asarray(positions_km)
    dist = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    m = np.maximum(floor_min, 60.0 * dist / speed_kmh)
    np.fill_diagonal(m, 0.0)
    return m


def travel_slots(minutes: np.ndarray, slot_min: int = 15) -> np.ndarray:
    s = np.ceil(minutes / slot_min).astype(int)
    np.fill_diagonal(s, 0)
    return s
