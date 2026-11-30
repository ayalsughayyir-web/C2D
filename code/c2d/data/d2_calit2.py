"""D2: CalIt2 Building People Counts (UCI, DOI 10.24432/C5NG78).

Door counts at the main door of the CalIt2 building at UC Irvine, 30-min
aggregates, in-flow (ID 9) and out-flow (ID 7), plus an event list. The UCI zip
also contains the unrelated "Dodgers" loop-sensor dataset, which we do not use.
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from c2d.config import DATA_RAW
from c2d.data.common import download, interval_stats

URL = "https://archive.ics.uci.edu/static/public/156/calit2+building+people+counts.zip"
PATH = DATA_RAW / "D2" / "calit2.zip"
FLOW = {9: "in", 7: "out"}


def fetch() -> dict:
    return download(URL, PATH)


def _read(name: str) -> str:
    with zipfile.ZipFile(PATH) as z:
        return z.read(name).decode("latin-1")


def load_long() -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_read("CalIt2.data")), header=None, names=["flow_id", "date", "time", "count"])
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], format="%m/%d/%y %H:%M:%S")
    return df


def load() -> pd.DataFrame:
    """Wide table indexed by slot *end* time (counts refer to the previous half hour)."""
    df = load_long()
    wide = df.pivot_table(index="ts", columns="flow_id", values="count", aggfunc="sum").rename(columns=FLOW)
    return wide[["in", "out"]].sort_index()


def load_events() -> pd.DataFrame:
    rows = []
    for ln in _read("CalIt2.events").splitlines():
        if not ln.strip():
            continue
        d, b, e, name = ln.split(",", 3)
        rows.append({"date": d, "begin": b, "end": e, "name_field": name.strip()})
    ev = pd.DataFrame(rows)
    ev["begin_ts"] = pd.to_datetime(ev["date"] + " " + ev["begin"], format="%m/%d/%y %H:%M:%S")
    ev["end_ts"] = pd.to_datetime(ev["date"] + " " + ev["end"], format="%m/%d/%y %H:%M:%S")
    ev["duration_h"] = (ev["end_ts"] - ev["begin_ts"]).dt.total_seconds() / 3600
    return ev


def week_index(ts: pd.Series, start: pd.Timestamp) -> pd.Series:
    """1-based week number from the first day of the data (prereg splits.D2)."""
    return ((ts.dt.normalize() - start.normalize()).dt.days // 7 + 1).astype(int)


def audit() -> dict:
    prov = fetch()
    lng = load_long()
    w = load()
    ev = load_events()
    start = w.index[0]
    days = pd.Series(w.index).dt.normalize()
    daily = w.groupby(w.index.normalize()).sum()
    daily["in_minus_out"] = daily["in"] - daily["out"]
    hour = w.index.hour + w.index.minute / 60
    night = w[(hour >= 1) & (hour <= 5)]
    wk = week_index(pd.Series(w.index), start)
    ev_wk = week_index(ev["begin_ts"], start)
    split = lambda k: "train" if k <= 9 else "val" if k <= 11 else "test" if k <= 15 else "beyond"
    overlaps = []
    for d, g in ev.groupby("date"):
        g = g.sort_values("begin_ts")
        for (i, a), (j, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if b["begin_ts"] < a["end_ts"]:
                overlaps.append(f"{d}: {a['begin']}-{a['end']} overlaps {b['begin']}-{b['end']}")
    return {
        "dataset": "D2",
        "provenance": prov,
        "zip_members": [n for n in zipfile.ZipFile(PATH).namelist()],
        "rows_long": int(len(lng)),
        "rows_per_flow_id": lng["flow_id"].value_counts().to_dict(),
        "fields": ["flow_id (7=out, 9=in)", "date MM/DD/YY", "time HH:MM:SS", "count (previous half hour)"],
        "n_slots": int(len(w)),
        "n_days": int(days.nunique()),
        "n_weeks_full": int(days.nunique() // 7),
        "timezone": "UNKNOWN: not stated at source; naive local clock time (building at UC Irvine, California)",
        "dst_check": {
            "us_dst_end_2005": "2005-10-30 02:00 local",
            "slots_on_2005-10-30": int((days == pd.Timestamp("2005-10-30")).sum()),
            "duplicate_timestamps": int(pd.Series(w.index).duplicated().sum()),
        },
        "time": interval_stats(pd.Series(w.index), nominal_min=30, gap_min=30),
        "slot_semantics": "timestamp = end of the half-hour slot ('counts reported for the previous half hour')",
        "counts": {
            "in_total": int(w["in"].sum()), "out_total": int(w["out"].sum()),
            "in_max_per_slot": int(w["in"].max()), "out_max_per_slot": int(w["out"].max()),
            "daily_in_minus_out": {"mean": round(float(daily["in_minus_out"].mean()), 2),
                                   "min": int(daily["in_minus_out"].min()), "max": int(daily["in_minus_out"].max())},
            "cumulative_in_minus_out_at_end": int(daily["in_minus_out"].sum()),
            "night_01_05_mean_in": round(float(night["in"].mean()), 3),
            "night_01_05_mean_out": round(float(night["out"].mean()), 3),
            "night_01_05_share_slots_both_zero": round(float(((night["in"] == 0) & (night["out"] == 0)).mean()), 4),
        },
        "source_caveats": [
            "CalIt2.names: main door only; 'seven other entrances' exist and the main door gets 'approximately half of the traffic'",
            "CalIt2.names: the event list is 'an incomplete set, other unscheduled events likely occured'",
        ],
        "weeks_per_prereg_split": {s: int(sum(split(k) == s for k in range(1, int(wk.max()) + 1))) for s in ("train", "val", "test", "beyond")},
        "events": {
            "n_events": int(len(ev)),
            "first": str(ev["begin_ts"].min()), "last": str(ev["end_ts"].max()),
            "name_field_values": ev["name_field"].value_counts().to_dict(),
            "name_field_note": "documented as 'Event name (anonymized)'; the leading number (10/20/30) is undocumented: UNKNOWN meaning",
            "duration_h": {"min": float(ev["duration_h"].min()), "median": float(ev["duration_h"].median()), "max": float(ev["duration_h"].max())},
            "events_per_split": pd.Series([split(k) for k in ev_wk]).value_counts().to_dict(),
            "same_day_overlaps": overlaps,
            "list": ev[["date", "begin", "end", "name_field"]].to_dict(orient="records"),
        },
    }
