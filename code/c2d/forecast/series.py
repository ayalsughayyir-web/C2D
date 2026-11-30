"""Forecasting series for E3/E4: D1, D2, D3 and S, with splits, horizons and exogenous features.

Each ForecastSeries carries
- y_hist: what forecasters may see as history (observed data only, brief §4.6)
- y_true: evaluation target (equal to y_hist for public data; true occupancy on S)
- feats: calendar (+ weather where the dataset has it) known for the target time
Splits are chronological (prereg ``splits``). Provisional choices are D-G2-* in the G2 report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from c2d.config import get

QUANTILES = np.array(get("metrics.forecasting.quantile_levels"), dtype=float)
D1_TRUNCATE_LOCAL = pd.Timestamp("2017-01-06 00:00")
D3_SITES = ("fukui-station-east-entrance", "tojinbo-shotaro")
S_DEV_SEEDS = (0, 1, 2, 3, 4)


@dataclass
class ForecastSeries:
    name: str
    dataset: str
    step_min: int
    ts: pd.DatetimeIndex
    y_hist: np.ndarray
    y_true: np.ndarray
    split: np.ndarray
    feats: pd.DataFrame
    horizons: list[int]
    season: int
    meta: dict = field(default_factory=dict)

    @property
    def spd(self) -> int:
        return 24 * 60 // self.step_min

    @property
    def day(self) -> np.ndarray:
        return (self.ts.normalize() - self.ts[0].normalize()).days.to_numpy()


def _calendar(ts: pd.DatetimeIndex, holidays_country: str | None = None) -> pd.DataFrame:
    h = ts.hour + ts.minute / 60.0
    f = pd.DataFrame(index=range(len(ts)))
    f["sin_h"], f["cos_h"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["sin_h2"], f["cos_h2"] = np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)
    f["hour"] = ts.hour
    f["dow"] = ts.dayofweek
    f["weekend"] = (ts.dayofweek >= 5).astype(int)
    f["month"] = ts.month
    if holidays_country:
        import holidays
        hol = holidays.country_holidays(holidays_country, years=sorted(set(ts.year)))
        f["holiday"] = np.array([d in hol for d in ts.date]).astype(int)
    return f


def _split_by_span(ts: pd.DatetimeIndex, fr=(0.6, 0.2)) -> np.ndarray:
    t0, t1 = ts[0], ts[-1]
    a, b = t0 + fr[0] * (t1 - t0), t0 + (fr[0] + fr[1]) * (t1 - t0)
    return np.where(ts < a, "train", np.where(ts < b, "val", "test"))


def load_d1() -> ForecastSeries:
    from c2d.data import d1_gym
    d1_gym.fetch()
    df = d1_gym.load()
    df["local"] = df["ts_utc"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    df = df[df["local"] < D1_TRUNCATE_LOCAL]
    grid = pd.date_range(df["local"].min().floor("10min"), D1_TRUNCATE_LOCAL - pd.Timedelta("10min"), freq="10min")
    slot = df["local"].dt.floor("10min")
    last = df.groupby(slot).last()
    y = last["number_people"].reindex(grid).to_numpy(float)
    f = _calendar(grid)
    temp = last["temperature"].reindex(grid).interpolate(limit_direction="both").to_numpy()
    f["temperature"] = temp
    for c in ("is_holiday", "is_start_of_semester", "is_during_semester"):
        daily = last[c].groupby(last.index.normalize()).max()
        f[c] = daily.reindex(grid.normalize()).ffill().bfill().to_numpy()
    return ForecastSeries("D1", "D1", 10, grid, y, y.copy(), _split_by_span(grid), f,
                          list(get("horizons.D1.steps")), int(get("metrics.forecasting.mase_seasonal_period.D1")),
                          {"target": "number_people (occupancy snapshot)", "truncated_before": str(D1_TRUNCATE_LOCAL)})


def load_d2() -> ForecastSeries:
    from c2d.exps.e2_d2 import load as load_d2_frame
    df = load_d2_frame()
    ts = pd.DatetimeIndex(df["ts"])
    y = df["in"].to_numpy(float)
    f = _calendar(ts, "US")
    return ForecastSeries("D2", "D2", 30, ts, y, y.copy(), df["split"].to_numpy(), f,
                          list(get("horizons.D2.steps")), int(get("metrics.forecasting.mase_seasonal_period.D2")),
                          {"target": "main-door in-flow per 30 min"})


def load_d3() -> list[ForecastSeries]:
    from c2d.data import d3_fukui
    out = []
    for site in D3_SITES:
        raw = d3_fukui.load_5min(site, "Person")
        s = raw.drop_duplicates("from").set_index("from")["total count"].astype(float).sort_index()
        full = pd.date_range(s.index.min(), s.index.max(), freq="5min")
        s = s.reindex(full)
        day = s.groupby(s.index.normalize()).transform(lambda x: np.nansum(x))
        s[(day == 0).to_numpy()] = np.nan
        q = s.resample("15min").sum(min_count=3)
        ts = q.index
        y = q.to_numpy(float)
        out.append(ForecastSeries(f"D3-{site.split('-')[0]}", "D3", 15, ts, y, y.copy(), _split_by_span(ts),
                                  _calendar(ts, "JP"), [1, 4, 12], 672,
                                  {"target": "Person detections per 15 min (sum of 5-min rows)", "site": site,
                                   "commit": d3_fukui.PINNED_COMMIT}))
    return out


def s_seeds() -> tuple[int, ...]:
    """dev runs use the five dev seeds (D-G2-4); confirmatory runs use all prereg seeds (statistics.seeds = 30)."""
    from c2d.config import run_label
    return S_DEV_SEEDS if run_label() == "dev" else tuple(range(int(get("statistics.seeds"))))


def load_s(seeds=None) -> list[ForecastSeries]:
    seeds = s_seeds() if seeds is None else seeds
    from c2d.estimation.features import schedule_features_S
    from c2d.estimation.pipeline import estimate_site
    from c2d.sim import counters
    from c2d.sim.simulate import SITES, simulate
    out = []
    for seed in seeds:
        r = simulate(seed)
        X = schedule_features_S(r.slots, r.heat)
        o = counters.observe(r, "mixed", seed)
        ts = pd.DatetimeIndex(r.slots["ts"].dt.tz_localize(None))
        cal = _calendar(ts)
        cal["is_friday"] = r.slots["is_friday"].astype(int).to_numpy()
        cal["is_ramadan"] = r.slots["is_ramadan"].astype(int).to_numpy()
        cal["tau"] = r.slots["tau_min"].to_numpy()
        cal["tau_jumuah"] = r.slots["tau_is_jumuah"].astype(int).to_numpy()
        cal["heat"] = r.heat
        for s in range(4):
            e = estimate_site(r, o, s, True, X)
            hist = np.maximum(e["filter"].mean, 0.0)
            out.append(ForecastSeries(f"S-s{seed}-{SITES[s]}", "S", 15, ts, hist, r.n[s, :-1].astype(float),
                                      r.slots["split"].to_numpy(), cal.copy(), list(get("horizons.S.steps")),
                                      int(get("metrics.forecasting.mase_seasonal_period.S")),
                                      {"seed": seed, "site": SITES[s], "capacity": float(r.capacity[s]),
                                       "target": "true occupancy; history = KF filtered occupancy (layout mixed)"}))
    return out


@lru_cache(maxsize=4)
def _s_seed(seed: int) -> dict[str, ForecastSeries]:
    return {fs.name: fs for fs in load_s((seed,))}


def series_by_name(name: str) -> ForecastSeries:
    """One series without building the other 120 (worker processes call this)."""
    if name.startswith("S-s"):
        return _s_seed(int(name.split("-")[1][1:]))[name]
    return {fs.name: fs for fs in _public()}[name]


@lru_cache(maxsize=1)
def _public() -> tuple[ForecastSeries, ...]:
    return tuple([load_d1(), load_d2(), *load_d3()])


@lru_cache(maxsize=1)
def all_series() -> tuple[ForecastSeries, ...]:
    return tuple([load_d1(), load_d2(), *load_d3(), *load_s()])
