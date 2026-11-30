"""Hartigan's dip statistic and a Monte Carlo dip test of unimodality (own implementation; no extra package).

dip(F_n) = min over unimodal distribution functions G of sup_x |F_n(x) - G(x)|  (Hartigan and Hartigan 1985). Here it is computed
exactly from this definition: for a fixed mode point x_m the best G is convex up to x_m and concave after it, so the smallest sup distance
is one small linear programme (variables: G at the sample points and the distance eps); the dip is the minimum over m. m is searched on a
coarse grid and refined around the best value (checked against the full scan on small samples in tests/test_dip.py).

The p-value compares sqrt(n) * dip with the same statistic of uniform samples of the same size (the uniform is the least favourable
unimodal distribution for the dip statistic). The null sample is simulated once per sample size n and cached in memory.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def _lp(x: np.ndarray, m: int) -> float:
    """Smallest eps such that a distribution function G, convex on x_1..x_m and concave on x_m..x_n, has |G - F_n| <= eps at every point."""
    n = len(x)
    i = np.arange(1, n + 1)
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(coefs: list[tuple[int, float]], b: float) -> None:
        nonlocal r
        for c, v in coefs:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        rhs.append(b)
        r += 1
    E = n
    for k in range(n):
        add([(k, -1.0), (E, -1.0)], -(k + 1) / n)
        add([(k, 1.0), (E, -1.0)], k / n)
    for k in range(n - 1):
        add([(k, 1.0), (k + 1, -1.0)], 0.0)
    dx = np.diff(x)
    for k in range(1, n - 1):
        a, b = 1.0 / dx[k - 1], 1.0 / dx[k]
        if k <= m - 1:
            add([(k - 1, -a), (k, a + b), (k + 1, -b)], 0.0)
        if k >= m + 1:
            add([(k - 1, a), (k, -(a + b)), (k + 1, b)], 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n + 1))
    c = np.zeros(n + 1)
    c[E] = 1.0
    bounds = [(0.0, 1.0)] * n + [(0.0, 1.0)]
    res = linprog(c, A_ub=A, b_ub=np.asarray(rhs), bounds=bounds, method="highs")
    return float(res.fun) if res.status == 0 else float("inf")


def dip_statistic(x, full: bool = False) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 4 or x[-1] == x[0]:
        return 0.0
    x = x + np.arange(n) * 1e-12 * max(1.0, abs(x).max())
    if full or n <= 40:
        return min(_lp(x, m) for m in range(n))
    step = max(1, n // 12)
    cand = list(range(0, n, step)) + [n - 1]
    best = {m: _lp(x, m) for m in cand}
    while step > 1:
        mb = min(best, key=best.get)
        step = max(1, step // 3)
        for m in range(max(0, mb - 3 * step), min(n - 1, mb + 3 * step) + 1, step):
            if m not in best:
                best[m] = _lp(x, m)
    return float(min(best.values()))


_NULL: dict[tuple[int, int], np.ndarray] = {}


def null_sample(n: int, B: int = 300, seed: int = 0) -> np.ndarray:
    key = (n, B)
    if key not in _NULL:
        g = np.random.default_rng(seed)
        _NULL[key] = np.sort([dip_statistic(g.uniform(size=n)) for _ in range(B)])
    return _NULL[key]


def dip_test(x, B: int = 300, n_max: int = 300, seed: int = 0) -> dict:
    """x: sample. A random subsample of n_max points is used when x is larger (the cost of the linear programmes grows quickly with n)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    g = np.random.default_rng(seed)
    if len(x) > n_max:
        x = g.choice(x, size=n_max, replace=False)
    n = len(x)
    d = dip_statistic(x)
    null = null_sample(n, B)
    p = float((1 + np.sum(null >= d)) / (1 + len(null)))
    return {"n": n, "dip": d, "sqrt_n_dip": float(np.sqrt(n) * d), "p": p}
