"""P-A (planner redesign, Phase B, label dev_v3): compliance estimated online from the outcomes of past moves.

Compliance psi (the share of advised people who actually move) has a Beta posterior. The prior has mean 0.4 and a central 80% interval of
width 0.4, i.e. about [0.2, 0.6], the robust interval of v2; the planner uses the 10% and 90% quantiles of the posterior for outgoing and
incoming people (as v2 uses 0.2 and 0.6) and its standard deviation as psi_sd in sigma_tilde.

How an outcome is observed (decided before any result; see the Phase B report). A move j advised at slot t_j for destination d (u_j people,
arrival slot a_j) is evaluated at x_j = a_j + 3, when the counters of the three slots after the arrival have been assimilated:
    excess_j = nhat_d(x_j) - f_j(x_j)          nhat: the filter's posterior mean of the occupancy of d at x_j (observed counters only)
                                               f_j: the predictive mean for the same slot that the filter had just before the move
    D_j      = sum over moves i that are not yet in the filter's state at t_j (moves to d that arrive at a_i >= t_j, moves out of d
               decided at t_i >= t_j, j included) of  +/- u_i * w_d(x_j - a_i)  (survival-weighted advised people, as the planner's model)
    psi_hat_j = excess_j / D_j ,   variance  s_j^2 = var f_j(x_j) / D_j^2 * (number of moves in the sum)
The factor (number of moves in the sum) divides the evidence among overlapping observations, because consecutive moves to one destination
share the same excess. The posterior is updated by moment matching (a Gaussian update of the Beta's mean and variance, refitted to a Beta):
an assumed-density filter. The observation uses only advised volumes, the filter's counters and forecasts; the true compliance of the
simulator is never read.
Known weaknesses: a demand surge the forecast has missed also shows up as 'excess' and is read as compliance; one day gives few moves.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq

LAG = 3
D_MIN = 2.0
SD_FLOOR = 0.02


def _beta_from(m: float, v: float) -> tuple[float, float]:
    v = float(np.clip(v, SD_FLOOR ** 2, 0.9 * m * (1.0 - m)))
    s = m * (1.0 - m) / v - 1.0
    return m * s, (1.0 - m) * s


class PsiPosterior:
    def __init__(self, mean: float = 0.4, width80: float = 0.4):
        f = lambda s: stats.beta.ppf(0.9, mean * s, (1 - mean) * s) - stats.beta.ppf(0.1, mean * s, (1 - mean) * s) - width80
        s = brentq(f, 2.0, 400.0)
        self.a, self.b = mean * s, (1 - mean) * s
        self.n_updates = 0
        self.prior = (self.a, self.b)

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def var(self) -> float:
        s = self.a + self.b
        return self.a * self.b / (s * s * (s + 1.0))

    def bounds(self) -> tuple[float, float, float]:
        """(lower 80% bound for outgoing people, upper 80% bound for incoming people, sd)"""
        return (float(stats.beta.ppf(0.1, self.a, self.b)), float(stats.beta.ppf(0.9, self.a, self.b)), float(np.sqrt(self.var)))

    def update(self, psi_hat: float, var_meas: float) -> None:
        m, v = self.mean, self.var
        K = v / (v + max(var_meas, 1e-9))
        m2 = float(np.clip(m + K * (float(np.clip(psi_hat, 0.0, 1.0)) - m), 0.02, 0.98))
        self.a, self.b = _beta_from(m2, (1.0 - K) * v)
        self.n_updates += 1


class PsiObserver:
    """Collects the moves of one episode, reads their outcomes and updates the posterior."""

    def __init__(self, post: PsiPosterior, surv: np.ndarray):
        self.post, self.surv = post, surv
        self.moves: list[tuple[int, int, int, float, int]] = []
        self.due: list[dict] = []
        self.trace: list[tuple[int, float, float, float]] = []

    def _w(self, site: int, k: int) -> float:
        return float(self.surv[site, min(k, self.surv.shape[1] - 1)]) if k >= 1 else 0.0

    def register(self, t: int, o: int, d: int, u: float, a: int, fmean_at: float, fvar_at: float, t_end: int) -> None:
        self.moves.append((t, o, d, float(u), a))
        x = a + LAG
        if x <= t_end - 1:
            self.due.append({"t": t, "d": d, "x": x, "f": float(fmean_at), "fv": float(fvar_at)})

    def observe(self, t: int, nhat: np.ndarray) -> None:
        if not self.due:
            return
        keep = []
        for q in self.due:
            if q["x"] != t:
                keep.append(q)
                continue
            D, cnt = 0.0, 0
            for (ti, oi, di, ui, ai) in self.moves:
                if di == q["d"] and ai >= q["t"] and t - ai >= 1:
                    D += ui * self._w(q["d"], t - ai)
                    cnt += 1
                if oi == q["d"] and ti >= q["t"] and t - ti >= 1:
                    D -= ui * self._w(q["d"], t - ti)
                    cnt += 1
            if D >= D_MIN:
                ph = (float(nhat[q["d"]]) - q["f"]) / D
                self.post.update(ph, q["fv"] / (D * D) * max(cnt, 1))
                self.trace.append((t, float(ph), float(q["fv"] / (D * D) * max(cnt, 1)), self.post.mean))
        self.due = keep
