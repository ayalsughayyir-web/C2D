"""E1: identifiability of the dwell kernel p (Proposition 2 input).

With entries a_t known, the expected observations are linear in p = (p_1..p_K):
- exits:      E[d_t] = sum_k p_k a_{t-k}                      -> J_exit = L (lagged entries)
- snapshots:  E[n_t] = n_0 + sum_{j<t} a_j - sum_{j<t} sum_k p_k a_{j-k}
                                                              -> J_snap = [1, -cumsum(L)]  (n_0 unknown)
- anchors:    0 = E[n_t] at known-empty slots only             -> rows of J_snap at anchor slots
- snapshots without entries: unknowns (p, a) jointly; at most T equations for T + K unknowns.
We report rank and condition number of each design, and the L1 error of an NNLS
estimate of p from noisy simulated observations.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def lag_matrix(a: np.ndarray, K: int) -> np.ndarray:
    T = len(a)
    L = np.zeros((T, K))
    for k in range(1, K + 1):
        L[k:, k - 1] = a[:-k]
    return L


def designs(a: np.ndarray, K: int, anchor_idx: np.ndarray) -> dict[str, np.ndarray]:
    L = lag_matrix(a.astype(float), K)
    C = np.cumsum(L, axis=0)
    C = np.vstack([np.zeros((1, K)), C[:-1]])
    J_snap = np.column_stack([np.ones(len(a)), -C])
    return {"exits": L[K:], "snapshots": J_snap, "anchors": J_snap[anchor_idx]}


def rank_cond(J: np.ndarray, tol: float = 1e-9) -> dict:
    if len(J) == 0:
        return {"rows": 0, "cols": J.shape[1], "rank": 0, "cond": float("inf")}
    s = np.linalg.svd(J / max(1.0, np.abs(J).max()), compute_uv=False)
    r = int((s > tol * s[0]).sum())
    return {"rows": int(J.shape[0]), "cols": int(J.shape[1]), "rank": r,
            "cond": float(s[0] / s[r - 1]) if r else float("inf")}


def snapshot_only_joint_rank(a: np.ndarray, p: np.ndarray, W: int = 96) -> dict:
    """Jacobian of E[n_t], t < W, w.r.t. (a_0..a_{W-1}, p) at the truth: rank <= W < W + K."""
    K = len(p)
    a = a[:W].astype(float)
    surv = np.concatenate([[1.0], 1.0 - np.cumsum(p)])
    Ja = np.zeros((W, W))
    for t in range(W):
        for j in range(t):
            lag = t - 1 - j
            Ja[t, j] = surv[lag] if lag <= K else 0.0
    Jp = np.zeros((W, K))
    for t in range(W):
        for j in range(t):
            lag = t - 1 - j
            for k in range(1, K + 1):
                if k <= lag:
                    Jp[t, k - 1] -= a[j]
    J = np.hstack([Ja, Jp])
    rc = rank_cond(J)
    rc["unknowns"] = W + K
    return rc


def nnls_estimate(J: np.ndarray, y: np.ndarray, has_n0: bool) -> np.ndarray:
    if has_n0:
        A = np.column_stack([J[:, :1], -J[:, :1], J[:, 1:]])
        coef, _ = nnls(A, y, maxiter=200 * A.shape[1])
        p = coef[2:]
    else:
        coef, _ = nnls(J, y, maxiter=200 * J.shape[1])
        p = coef
    s = p.sum()
    return p / s if s > 0 else p
