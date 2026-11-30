"""Schedule (calendar / prayer) features used by the estimator's arrival model.

"Schedule conditioning" = these features. The no-schedule baseline uses an
intercept only. The estimator never sees simulator parameters: it learns the
feature weights from observed counts on the training window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAU_EDGES = np.arange(-150, 151, 15)
PRE_PRAYER_CLASS = (-60.0, 0.0)


def schedule_features_S(slots: pd.DataFrame, heat: np.ndarray | None = None) -> np.ndarray:
    h = slots["hour"].to_numpy()
    cols = [np.ones(len(h))]
    hr = np.floor(h).astype(int)
    for k in range(1, 24):
        cols.append((hr == k).astype(float))
    wd = slots["weekday"].to_numpy()
    cols += [(wd == 3).astype(float), (wd == 5).astype(float), slots["is_friday"].to_numpy().astype(float)]
    ram = slots["is_ramadan"].to_numpy()
    day, night = (h >= 6) & (h < 17), (h >= 18) | (h < 2)
    cols += [(ram & day).astype(float), (ram & night).astype(float), (ram & ~day & ~night).astype(float),
             slots["is_dhu_al_hijjah"].to_numpy().astype(float)]
    tau = slots["tau_min"].to_numpy()
    jum = slots["tau_is_jumuah"].to_numpy()
    b = np.digitize(tau, TAU_EDGES)
    for k in range(1, len(TAU_EDGES)):
        cols.append(((b == k) & ~jum).astype(float))
        cols.append(((b == k) & jum).astype(float))
    if heat is not None:
        mid = (h >= 10) & (h < 17)
        cols += [np.maximum(0, heat - 36) * mid / 5.0, np.maximum(0, heat - 40) * mid / 5.0]
    return np.column_stack(cols)


def schedule_features_hourly_weekday(ts: pd.Series) -> np.ndarray:
    """Generic calendar features for public data (D2): hour-of-day x {weekday, weekend}, plus weekday."""
    h = ts.dt.hour.to_numpy()
    wd = ts.dt.weekday.to_numpy()
    we = wd >= 5
    cols = [np.ones(len(h))]
    for k in range(1, 24):
        cols.append(((h == k) & ~we).astype(float))
        cols.append(((h == k) & we).astype(float))
    for k in range(1, 7):
        cols.append((wd == k).astype(float))
    return np.column_stack(cols)


def pre_prayer_class(slots: pd.DataFrame) -> np.ndarray:
    tau = slots["tau_min"].to_numpy()
    return ((tau >= PRE_PRAYER_CLASS[0]) & (tau <= PRE_PRAYER_CLASS[1])).astype(int)
