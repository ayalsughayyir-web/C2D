"""D1: Crowdedness at the Campus Gym (occupancy snapshots, ~10 min).

Source used: OpenML data id 43752 (ARFF, file id 22102577), a mirror of Kaggle
``nsrose7224/crowdedness-at-the-campus-gym``. Kaggle needs a login to download,
so we use the OpenML file and verify its MD5 against OpenML's metadata.
"""
from __future__ import annotations

import io
from datetime import timezone
from zoneinfo import ZoneInfo

import pandas as pd

from c2d.config import DATA_RAW
from c2d.data.common import download, interval_stats

URL = "https://openml.org/data/v1/download/22102577/Crowdedness-at-the-Campus-Gym.arff"
MD5 = "0419bb319481db6bdb11ce211212cb9f"
PATH = DATA_RAW / "D1" / "openml_43752.arff"
DOCUMENTED_FIELDS = ["date", "timestamp", "dayofweek", "is_weekend", "is_holiday", "temperature",
                     "isstartof_semester", "month", "hour"]


def fetch() -> dict:
    return download(URL, PATH, MD5)


def load() -> pd.DataFrame:
    text = PATH.read_text(encoding="utf-8")
    header, data = text.split("@DATA", 1)
    cols = [ln.split()[1] for ln in header.splitlines() if ln.upper().startswith("@ATTRIBUTE")]
    df = pd.read_csv(io.StringIO(data.strip()), header=None, names=cols, quotechar="'")
    df["ts_utc"] = pd.to_datetime(df["date"], utc=True)
    df["utc_offset"] = df["date"].str[-6:]
    return df.sort_values("ts_utc").reset_index(drop=True)


def audit() -> dict:
    prov = fetch()
    df = load()
    la = ZoneInfo("America/Los_Angeles")
    la_offsets = df["ts_utc"].dt.tz_convert(la).map(lambda t: t.strftime("%z"))
    stated = df["utc_offset"].str.replace(":", "", regex=False)
    y = df["number_people"]
    st = interval_stats(df["ts_utc"], nominal_min=10, gap_min=30)
    local = df["ts_utc"].dt.tz_convert(la)
    t0, t1 = df["ts_utc"].iloc[0], df["ts_utc"].iloc[-1]
    span = t1 - t0
    bounds = {"train": (t0, t0 + 0.6 * span), "val": (t0 + 0.6 * span, t0 + 0.8 * span), "test": (t0 + 0.8 * span, t1)}
    slots = df["ts_utc"].dt.floor("10min").drop_duplicates()
    split_cov = {}
    for name, (lo, hi) in bounds.items():
        n_exp = int((hi - lo) / pd.Timedelta("10min"))
        n_obs = int(((slots >= lo) & (slots < hi if name != "test" else slots <= hi)).sum())
        split_cov[name] = {"from_local": str(lo.tz_convert(la)), "to_local": str(hi.tz_convert(la)),
                           "rows": int(((df["ts_utc"] >= lo) & (df["ts_utc"] < hi if name != "test" else df["ts_utc"] <= hi)).sum()),
                           "share_of_10min_slots_observed": round(n_obs / n_exp, 4)}
    return {
        "dataset": "D1",
        "provenance": prov,
        "rows": int(len(df)),
        "rows_stated_in_source_description": "26,000 (OpenML/Kaggle text)",
        "fields": list(df.columns[:-2]),
        "fields_not_in_source_description": ["is_during_semester"] if "is_during_semester" in df.columns else [],
        "missing_values": int(df.isna().sum().sum()),
        "timezone": {
            "stated_in_data": "each 'date' string carries a UTC offset",
            "offset_counts": df["utc_offset"].value_counts().to_dict(),
            "share_matching_America_Los_Angeles": round(float((la_offsets == stated).mean()), 6),
        },
        "time": st,
        "prereg_split_coverage (60/20/20 of time span)": split_cov,
        "local_hours_present": sorted(local.dt.hour.unique().tolist()),
        "rows_per_local_hour": local.dt.hour.value_counts().sort_index().to_dict(),
        "rows_per_year": local.dt.year.value_counts().sort_index().to_dict(),
        "target_number_people": {
            "min": int(y.min()), "max": int(y.max()), "mean": round(float(y.mean()), 3),
            "median": float(y.median()), "share_zero": round(float((y == 0).mean()), 4),
        },
        "consistency": {
            "timestamp_col_equals_seconds_since_local_midnight": round(float(
                (df["timestamp"] == (local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second)).mean()), 6),
            "hour_col_equals_local_hour": round(float((df["hour"] == local.dt.hour).mean()), 6),
        },
        "counter_type": "occupancy snapshot (people present), per source description",
    }
