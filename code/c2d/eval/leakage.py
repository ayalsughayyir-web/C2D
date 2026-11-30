"""Leakage guard (brief §1 rule 6, §11).

Every fitting, tuning, calibration or scaling step declares which time indices
it used. The guard raises if any of them lies outside the allowed splits.
"""
from __future__ import annotations

import numpy as np


class LeakageError(RuntimeError):
    pass


class SplitGuard:
    def __init__(self, split_labels, name: str = ""):
        self.labels = np.asarray(split_labels).astype(str)
        self.name = name
        self.log: list[dict] = []

    def mask(self, allowed: tuple[str, ...] = ("train",)) -> np.ndarray:
        return np.isin(self.labels, allowed)

    def check(self, used, purpose: str, allowed: tuple[str, ...] = ("train",)) -> None:
        used = np.asarray(used)
        idx = np.flatnonzero(used) if used.dtype == bool else used.astype(int)
        bad = idx[~np.isin(self.labels[idx], allowed)]
        self.log.append({"purpose": purpose, "allowed": allowed, "n_used": int(len(idx)), "n_bad": int(len(bad))})
        if len(bad):
            raise LeakageError(f"[{self.name}] {purpose}: {len(bad)} indices outside {allowed} "
                               f"(first {int(bad[0])}, split {self.labels[bad[0]]})")
