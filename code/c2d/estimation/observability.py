"""E1: numerical observability of the kernel state-space model per sensor layout (Proposition 1 input).

State x_t = [n_t, d_t, a_t, ..., a_{t-K+1}] (see kf.py). Over a window of W slots we
stack O = [H_t Phi(t, t0)] for all available observation rows and report
rank, condition number (largest / smallest non-zero singular value) and whether
the occupancy direction e_n lies in the row space of O (n observable).
"""
from __future__ import annotations

import numpy as np

LAYOUT_ROWS = {
    "none": (),
    "snapshot": ("snap",),
    "flow": ("in", "out"),
    "flow_anchor": ("in", "out", "anchor"),
    "snapshot_anchor": ("snap", "anchor"),
    "mixed": ("snap", "in", "out"),
    "entries_only": ("in",),
    "exits_only": ("out",),
}


def transition(pmf_rows: np.ndarray) -> np.ndarray:
    """pmf_rows: (K,) departure probabilities applied to [a_t, ..., a_{t-K+1}] for d_{t+1}."""
    K = len(pmf_rows)
    F = np.zeros((K + 2, K + 2))
    F[0, 0], F[0, 2], F[0, 1] = 1.0, 1.0, -1.0
    F[1, 2:] = pmf_rows
    for j in range(K - 1):
        F[3 + j, 2 + j] = 1.0
    return F


def obs_matrix(layout: str, pmf: np.ndarray, cls: np.ndarray, anchor: np.ndarray, kappa: float = 0.9,
               g: float = 0.95) -> np.ndarray:
    """pmf: (n_classes, K); cls, anchor: per-slot arrays over the window."""
    K = pmf.shape[1]
    dim = K + 2
    W = len(cls)
    rows = []
    Phi = np.eye(dim)
    for t in range(W):
        if t > 0:
            lag_cls = cls[np.clip(np.arange(t - 1, t - 1 - K, -1), 0, None)]
            Phi = transition(pmf[lag_cls, np.arange(K)]) @ Phi
        for r in LAYOUT_ROWS[layout]:
            if r == "snap":
                h = np.zeros(dim); h[0] = kappa; rows.append(h @ Phi)
            elif r == "in":
                h = np.zeros(dim); h[2] = g; rows.append(h @ Phi)
            elif r == "out":
                h = np.zeros(dim); h[1] = g; rows.append(h @ Phi)
            elif r == "anchor" and anchor[t]:
                for i in (0, 1, 2):
                    h = np.zeros(dim); h[i] = 1.0; rows.append(h @ Phi)
    return np.array(rows) if rows else np.zeros((0, dim))


def analyse(O: np.ndarray, dim: int, tol: float = 1e-9) -> dict:
    if len(O) == 0:
        return {"rank": 0, "dim": dim, "cond": float("inf"), "n_observable": False, "sigma_min_nonzero": 0.0}
    s = np.linalg.svd(O, compute_uv=False)
    r = int((s > tol * s[0]).sum())
    e = np.zeros(dim); e[0] = 1.0
    z, *_ = np.linalg.lstsq(O.T, e, rcond=None)
    resid = float(np.linalg.norm(O.T @ z - e))
    return {"rank": r, "dim": dim, "cond": float(s[0] / s[r - 1]) if r else float("inf"),
            "n_observable": resid < 1e-6, "e_n_rowspace_residual": resid, "sigma_min_nonzero": float(s[r - 1]) if r else 0.0}
