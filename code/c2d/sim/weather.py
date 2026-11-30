"""SYNTHETIC heat-index series (brief §4.5): seasonal curve + diurnal cycle + AR(1) noise.

Clearly synthetic: no real Madinah weather data is used anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from c2d.rng import rng


def heat_index(slots: pd.DataFrame, wp: dict, seed: int, offset: np.ndarray | float = 0.0) -> np.ndarray:
    ts = slots["ts"]
    doy = ts.dt.day_of_year.to_numpy()
    hour = slots["hour"].to_numpy()
    seasonal = wp["annual_mean"] + wp["annual_amp"] * np.cos(2 * np.pi * (doy - wp["annual_peak_doy"]) / 365.25)
    diurnal = wp["diurnal_amp"] * np.cos(2 * np.pi * (hour - wp["diurnal_peak_h"]) / 24.0)
    g = rng(seed, "weather_noise")
    e = g.normal(0.0, wp["ar1_sd"], size=len(ts))
    ar = np.empty(len(ts))
    phi = wp["ar1_phi"]
    ar[0] = e[0] / np.sqrt(1 - phi**2)
    for i in range(1, len(ts)):
        ar[i] = phi * ar[i - 1] + e[i]
    return seasonal + diurnal + ar + offset


def heat_excess(h: np.ndarray, threshold: float) -> np.ndarray:
    return np.maximum(0.0, h - threshold)
