"""Shared helpers for dataset download and audit. Raw data stays in ``data/raw`` (git-ignored)."""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from c2d.config import DATA_RAW

USER_AGENT = "c2d-research/0.1"


def download(url: str, dest: Path, expected_md5: str | None = None) -> dict:
    """Download once (skip if present). Returns provenance: url, path, bytes, md5, sha256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                payload = r.read()
        except urllib.error.URLError as e:
            # a plain error (the HTTP one holds an open stream and cannot cross a process pool)
            raise RuntimeError(f"Download failed for {url}: {e}. If the source is down, place the file at {dest} by hand.") from None
        dest.write_bytes(payload)
    data = dest.read_bytes()
    md5, sha = hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()
    if expected_md5 and md5 != expected_md5:
        raise ValueError(f"MD5 mismatch for {dest}: {md5} != {expected_md5}")
    return {"url": url, "path": str(dest.relative_to(DATA_RAW.parent.parent)), "bytes": len(data), "md5": md5, "sha256": sha}


def interval_stats(ts: pd.Series, nominal_min: float, gap_min: float) -> dict:
    """Sampling-interval summary for a sorted timestamp series."""
    ts = pd.Series(pd.to_datetime(ts)).sort_values().reset_index(drop=True)
    d = ts.diff().dropna().dt.total_seconds() / 60.0
    gaps = d[d > gap_min]
    q = d.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(3)
    return {
        "n_timestamps": int(len(ts)),
        "n_duplicate_timestamps": int(ts.duplicated().sum()),
        "first": str(ts.iloc[0]),
        "last": str(ts.iloc[-1]),
        "span_days": round((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 86400.0, 3),
        "interval_min_quantiles": {str(k): float(v) for k, v in q.items()},
        "interval_min_mode": float(d.round(1).mode().iloc[0]) if len(d) else None,
        "share_within_1min_of_nominal": round(float(((d - nominal_min).abs() <= 1.0).mean()), 4),
        f"n_gaps_gt_{gap_min:g}min": int(len(gaps)),
        "total_gap_days": round(float(gaps.sum()) / 1440.0, 3),
        "largest_gaps": [
            {"after": str(ts.iloc[i]), "minutes": round(float(m), 1)}
            for i, m in sorted(((int(i) - 1, m) for i, m in gaps.items()), key=lambda x: -x[1])[:10]
        ],
    }


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default), encoding="utf-8")
