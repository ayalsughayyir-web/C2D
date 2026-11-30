"""H-Q (planner redesign, Phase B, label dev_v3): calibrated headroom multiplier k(level, horizon).

k is the empirical 95% quantile of z = (n - mu) / sigma over the no-action days of the validation window that precede the target day, in
each cell of forecast level (mu + sigma <= 0.7 of capacity, or above) x horizon band (1-4, 5-8, 9-12 slots), pooled over sites. sigma is
the filter's sd WITHOUT the extra 15% level-uncertainty term (the quantile absorbs bias and spread). A cell needs at least ``min_n`` points;
if a cell has fewer, the three horizon bands of its level are pooled, and if the pooled level has fewer than ``min_n`` points, all points
of both levels are pooled (this last step is not in the specification; it is counted and reported).
"""
from __future__ import annotations

import numpy as np

BANDS = ((1, 4), (5, 8), (9, 12))
LEVEL_FRAC = 0.7


def band_of(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h)
    return np.where(h <= 4, 0, np.where(h <= 8, 1, 2))


class KTable:
    def __init__(self, fc: dict, q: float = 0.95, min_n: int = 200, k_min: float = 0.0):
        """fc: arrays 'mu', 'sd0' (sd without the level-uncertainty term), 'truth', 'cap', 'h' (1..12) of the no-action validation days."""
        z = (fc["truth"] - fc["mu"]) / np.maximum(fc["sd0"], 1e-9)
        hi = (fc["mu"] + fc["sd0"]) > LEVEL_FRAC * fc["cap"]
        band = band_of(fc["h"])
        self.k = np.zeros((2, 3))
        self.n = np.zeros((2, 3), int)
        self.tier = np.zeros(2, int)
        allz = z[np.isfinite(z)]
        for lv in (0, 1):
            m = (hi == bool(lv)) & np.isfinite(z)
            cells = [m & (band == b) for b in range(3)]
            self.n[lv] = [int(c.sum()) for c in cells]
            if all(n >= min_n for n in self.n[lv]):
                for b in range(3):
                    self.k[lv, b] = np.quantile(z[cells[b]], q)
            elif m.sum() >= min_n:
                self.tier[lv] = 1
                self.k[lv, :] = np.quantile(z[m], q)
            else:
                self.tier[lv] = 2
                self.k[lv, :] = np.quantile(allz, q)
        self.k = np.maximum(self.k, k_min)

    def rows(self, mu0: np.ndarray, sig0: np.ndarray, cap: np.ndarray) -> np.ndarray:
        """k per row (S * H, site-major), the level taken from the baseline forecast (committed moves included) at u = 0."""
        S, H = mu0.shape
        hi = ((mu0 + sig0) > LEVEL_FRAC * cap[:, None]).astype(int)
        b = band_of(np.arange(1, H + 1))[None, :].repeat(S, axis=0)
        return self.k[hi, b].reshape(-1)

    def summary(self) -> dict:
        return {"k": self.k.round(3).tolist(), "n": self.n.tolist(), "tier": self.tier.tolist()}
