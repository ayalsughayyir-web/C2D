"""D3: code4fukui AI-camera counts at Fukui tourism sites.

Source: github.com/code4fukui/fukui-kanko-people-flow-data (MIT). The repository
is updated daily, so every use pins a commit (``PINNED_COMMIT``). We take a
sparse, blob-filtered clone of ``full/`` (daily totals) and the ``hourly/``
folders (5-min rows) for the Person and LicensePlate classes. The Face class
(with estimated age and gender attributes) is not used.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

from c2d.config import DATA_RAW
from c2d.data.common import interval_stats

REPO_URL = "https://github.com/code4fukui/fukui-kanko-people-flow-data.git"
PINNED_COMMIT = "2490d0b03bc5a187ac1bbf8ab3e5e17a43dbac87"
ROOT = DATA_RAW / "D3" / "fukui-kanko-people-flow-data"
SERIES = {
    "fukui-station-east-entrance": "Person",
    "tojinbo-shotaro": "Person",
    "rainbow-line-parking-lot-1-gate": "LicensePlate",
    "rainbow-line-parking-lot-2-gate": "LicensePlate",
}
SPARSE = ["full"] + [f"hourly/{s}/{c}" for s, c in SERIES.items()]
KNOWN_OUTAGE = ("2025-09-26", "2025-09-28")


def git(*args: str) -> str:
    exe = shutil.which("git") or "git"
    for cand in (r"C:\Program Files\Git\cmd\git.exe",):
        if Path(cand).exists():
            exe = cand
    return subprocess.run([exe, *args], check=True, capture_output=True, text=True).stdout.strip()


def fetch() -> dict:
    if not ROOT.exists():
        ROOT.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--sparse", "--no-checkout", REPO_URL, str(ROOT))
    git("-C", str(ROOT), "sparse-checkout", "set", *SPARSE)
    head = git("-C", str(ROOT), "rev-parse", "HEAD")
    if head != PINNED_COMMIT:
        git("-C", str(ROOT), "fetch", "--filter=blob:none", "origin", PINNED_COMMIT)
        git("-C", str(ROOT), "checkout", PINNED_COMMIT)
    return {"repo": REPO_URL, "commit": git("-C", str(ROOT), "rev-parse", "HEAD"),
            "commit_date": git("-C", str(ROOT), "log", "-1", "--format=%cI"), "sparse_paths": SPARSE}


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["placement", "object class", "aggregate from", "aggregate to", "total count"])
    return df


def load_daily(site: str, cls: str) -> pd.DataFrame:
    df = _read(ROOT / "full" / site / f"{cls}.csv")
    df["from"] = pd.to_datetime(df["aggregate from"])
    return df.set_index("from")["total count"].rename("count").to_frame()


def load_5min(site: str, cls: str) -> pd.DataFrame:
    files = sorted((ROOT / "hourly" / site / cls).rglob("*.csv"))
    df = pd.concat((_read(f) for f in files), ignore_index=True)
    df["from"] = pd.to_datetime(df["aggregate from"])
    df["to"] = pd.to_datetime(df["aggregate to"])
    df.attrs["n_files"] = len(files)
    return df


def audit_series(site: str, cls: str) -> dict:
    df = load_5min(site, cls)
    width = (df["to"] - df["from"]).dt.total_seconds() / 60
    raw = df.set_index("from")["total count"].sort_index()
    dup_mask = raw.index.duplicated(keep=False)
    dup_groups = raw[dup_mask].groupby(level=0).nunique()
    s = raw[~raw.index.duplicated(keep="first")]
    full_index = pd.date_range(s.index.min(), s.index.max(), freq="5min")
    missing = full_index.difference(s.index)
    hourly_mean = s.groupby(s.index.hour).mean().round(2)
    daily_from_5min = s.groupby(s.index.normalize()).sum()
    daily_raw = load_daily(site, cls)["count"]
    daily = daily_raw[~daily_raw.index.duplicated(keep="first")]
    common = daily_from_5min.index.intersection(daily.index)
    diff = (daily_from_5min.loc[common] - daily.loc[common])
    out_lo, out_hi = pd.Timestamp(KNOWN_OUTAGE[0]), pd.Timestamp(KNOWN_OUTAGE[1]) + pd.Timedelta(days=1)
    outage = s[(s.index >= out_lo) & (s.index < out_hi)]
    daily_zero = daily_from_5min[daily_from_5min == 0]
    return {
        "site": site, "class": cls,
        "n_hourly_files": df.attrs["n_files"],
        "rows_5min": int(len(df)),
        "duplicate_5min_timestamps": {"rows_involved": int(dup_mask.sum()), "timestamps": int(len(dup_groups)),
                                      "timestamps_with_conflicting_counts": int((dup_groups > 1).sum()),
                                      "examples": [str(t) for t in dup_groups.index[:5]]},
        "aggregate_width_min_counts": width.value_counts().to_dict(),
        "time": interval_stats(pd.Series(s.index), nominal_min=5, gap_min=5),
        "expected_5min_slots_first_to_last": int(len(full_index)),
        "missing_5min_slots": int(len(missing)),
        "missing_share": round(len(missing) / len(full_index), 5),
        "known_outage_2025-09-26_to_28": {"rows_present": int(len(outage)),
                                          "share_zero": round(float((outage == 0).mean()), 4) if len(outage) else None,
                                          "sum": int(outage.sum())},
        "days_with_all_zero_5min_counts": {"n": int(len(daily_zero)), "examples": [str(d.date()) for d in daily_zero.index[:10]]},
        "count": {"min": int(s.min()), "max": int(s.max()), "mean": round(float(s.mean()), 3),
                  "share_zero": round(float((s == 0).mean()), 4)},
        "mean_count_by_clock_hour": hourly_mean.to_dict(),
        "daily_file": {"rows": int(len(daily_raw)), "unique_days": int(len(daily)),
                       "first": str(daily.index.min().date()), "last": str(daily.index.max().date())},
        "daily_vs_sum_of_5min": {"days_compared": int(len(common)), "days_equal": int((diff == 0).sum()),
                                 "days_different": int((diff != 0).sum()),
                                 "max_abs_diff": int(diff.abs().max()) if len(diff) else None},
    }


def audit() -> dict:
    prov = fetch()
    return {
        "dataset": "D3",
        "provenance": prov,
        "licence_at_source": "MIT (LICENSE file, 'Copyright (c) 2024 Code for FUKUI'; README 'License' section; GitHub API spdx_id=MIT)",
        "sites_and_classes_in_repo": {
            "fukui-station-east-entrance": ["Face", "Person"],
            "tojinbo-shotaro": ["Face", "Person"],
            "rainbow-line-parking-lot-1-gate": ["Face", "LicensePlate"],
            "rainbow-line-parking-lot-2-gate": ["Face", "LicensePlate"],
        },
        "fields_5min_and_daily": ["placement", "object class", "aggregate from", "aggregate to", "total count",
                                  "+ attribute breakdowns: Face = sex x age band; LicensePlate = prefecture x vehicle type"],
        "timezone": "UNKNOWN: timestamps are naive; README states no zone (local JST is likely; see diurnal profile)",
        "counter_semantics": ("detections per 5-min interval by an AI camera ('total count'); README: 0 means no objects "
                              "detected in the field of view. Not stated whether objects are tracked and counted once "
                              "(passages) or per frame (presence): UNKNOWN. No direction (in/out) is given."),
        "series": [audit_series(s, c) for s, c in SERIES.items()],
    }
