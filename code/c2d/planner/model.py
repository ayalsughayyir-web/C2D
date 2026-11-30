"""Rolling-horizon planner for inter-site moves (brief s.6; prereg `planner`).

Decision variables u[o, d, h] >= 0: advised volume from origin o to destination d at slot t + h (h = 0 .. H-1); only
h = 0 is committed, the problem is re-solved every slot.

Occupancy model. For site j and the start of slot t + m (m = 1 .. H):
    mu_jm(u)  = mu0_jm + psi_hi * IN_jm(u) - psi_lo * OUT_jm(u)
    sigma_jm(u) = g_j * || [ sigma0_jm ; psi_sd * (weighted entries of u that reach or leave site j by slot m) ] ||_2
with mu0, sigma0 the Kalman filter's predictive moments plus the moves already committed, g_j = 1 + gamma (1 - I_j)
(integrity inflation), psi_sd = (psi_hi - psi_lo) / sqrt(12) (compliance spread over the robust interval) and IN / OUT the
dwell-survival-weighted stock of people moved in / out. mu uses psi_hi for incoming and psi_lo for outgoing people, so
the constraint holds for every compliance in [psi_lo, psi_hi] (robust over the interval).

Chance constraint (Cantelli, one-sided): P(n_jm <= c_j) >= 1 - eps  is implied by
    mu_jm(u) + sqrt((1 - eps) / eps) * sigma_jm(u) <= c_j  .
mu is affine in u and sigma is a norm of an affine function of u, so this is a second-order-cone constraint
(see the note in the G3 report). It is imposed on every eligible destination (not blind, baseline already within the
bound) and slot, with an elastic slack that stage 0 minimises (only non-zero if the system is infeasible).

Lexicographic stages [elastic_slack_min, E, VHR, visitor_cost, fairness, stability]: every later stage must stay within
(1 + tolerance_relative) of the optimum of each earlier one. One cvxpy problem is compiled once (DPP) and re-solved for
each stage by changing the stage weights and limits, so the per-slot cost is a handful of small conic solves.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

STAGES = ("elastic_slack_min", "E", "VHR", "visitor_cost", "fairness", "stability")


@dataclass(frozen=True)
class PlannerCfg:
    H: int = 12
    eps: float = 0.05
    gamma: float = 1.0
    psi_lo: float = 0.2
    psi_hi: float = 0.6
    psi_nom: float = 0.4
    alpha: float = 0.3
    omega: float = 0.15
    z_E: float = 1.0
    elig_horizon: int = 12
    tol: float = 0.01
    integrity_floor: float = 0.5
    deterministic: bool = False
    caps: bool = True
    lexicographic: bool = True
    slot_min: int = 15
    k_override: float | None = None
    psi_in: float | None = None
    elig_mode: str = "site"
    gam_where: str = "all"
    blind_excl: bool = True
    k_rows: bool = False
    adaptive: bool = False

    @property
    def kappa(self) -> float:
        if self.deterministic:
            return 0.0
        if self.k_override is not None:
            return float(self.k_override)
        return float(np.sqrt((1.0 - self.eps) / self.eps))


class Planner:
    """One compiled problem per (sites, horizon, configuration)."""

    def __init__(self, capacity: np.ndarray, travel_slots: np.ndarray, surv: np.ndarray, cfg: PlannerCfg):
        S, H = len(capacity), cfg.H
        self.S, self.H, self.cfg = S, H, cfg
        self.cap = np.asarray(capacity, float)
        self.tau = np.asarray(travel_slots, int)
        self.surv = np.asarray(surv, float)
        self.pairs = [(o, d) for o in range(S) for d in range(S) if o != d]
        P = len(self.pairs)
        self.P, self.N = P, P * H
        psi_lo, psi_hi = (cfg.psi_nom, cfg.psi_nom) if cfg.deterministic else (cfg.psi_lo, cfg.psi_hi)
        self.psi_lo, self.psi_hi = psi_lo, psi_hi
        self.psi_in = psi_hi if (cfg.deterministic or cfg.psi_in is None) else float(cfg.psi_in)
        psi_sd = 0.0 if cfg.deterministic else (cfg.psi_hi - cfg.psi_lo) / np.sqrt(12.0)
        self.psi_sd = psi_sd
        Ain = np.zeros((S * H, self.N))
        Aout = np.zeros((S * H, self.N))
        for p, (o, d) in enumerate(self.pairs):
            for h in range(H):
                i = p * H + h
                for m in range(1, H + 1):
                    j = m - h
                    if j >= 1:
                        Aout[o * H + (m - 1), i] = self.surv[o, j]
                    a = m - h - self.tau[o, d]
                    if a >= 1:
                        Ain[d * H + (m - 1), i] = self.surv[d, a]
        self.Ain, self.Aout = Ain, Aout
        self.touch = (Ain > 0).astype(float)
        self.noop = self.touch.sum(axis=0) < 0.5
        tmin = self.tau * cfg.slot_min
        self.cost = np.array([cfg.psi_nom * tmin[o, d] for (o, d) in self.pairs for _ in range(H)], float)
        self.first = np.array([p * H for p in range(P)])
        self.org_of = np.array([o for (o, d) in self.pairs for _ in range(H)])
        self.dest_of = np.array([d for (o, d) in self.pairs for _ in range(H)])
        self._compile()

    def _compile(self) -> None:
        S, H, N, cfg = self.S, self.H, self.N, self.cfg
        dt = cfg.slot_min / 60.0
        self.u = cp.Variable(N, nonneg=True)
        self.slack = cp.Variable(S * H, nonneg=True)
        self.tf = cp.Variable(nonneg=True)
        self.p_mu0 = cp.Parameter(S * H)
        self.p_sig0 = cp.Parameter(S * H, nonneg=True)
        self.p_g = cp.Parameter(S, nonneg=True)
        self.p_elig = cp.Parameter(S * H, nonneg=True)
        self.p_spare = cp.Parameter(S * H, nonneg=True)
        self.p_ub = cp.Parameter(N, nonneg=True)
        self.p_orgcap = cp.Parameter(S * H, nonneg=True)
        self.p_uprev = cp.Parameter(self.P, nonneg=True)
        self.p_w = cp.Parameter(len(STAGES), nonneg=True)
        self.p_lim = cp.Parameter(len(STAGES) - 1, nonneg=True)
        u = self.u
        if cfg.adaptive:
            self.p_pin, self.p_plo = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
            self.p_gsd = cp.Parameter(S, nonneg=True)
            inn = self.p_pin * (self.Ain @ u)
            out = self.p_plo * (self.Aout @ u)
        else:
            inn = self.psi_in * (self.Ain @ u)
            out = self.psi_lo * (self.Aout @ u)
        mu = self.p_mu0 + inn - out
        base = self.Ain + self.Aout
        coef = self.psi_sd * base
        norms = []
        for r in range(S * H):
            nz = np.flatnonzero(base[r] if cfg.adaptive else coef[r])
            if len(nz) == 0 or (self.psi_sd == 0.0 and not cfg.adaptive):
                norms.append(self.p_sig0[r])
            elif cfg.adaptive:
                norms.append(cp.norm(cp.hstack([self.p_sig0[r], self.p_gsd[r // H] * cp.multiply(base[r, nz], u[nz])]), 2))
            else:
                norms.append(cp.norm(cp.hstack([self.p_sig0[r], self.p_g[r // H] * cp.multiply(coef[r, nz], u[nz])]), 2))
        sig = cp.hstack(norms)
        capv = np.repeat(self.cap, H)
        big = 10.0 * float(self.cap.max())
        cons = [u <= self.p_ub]
        if cfg.k_rows:
            self.p_ksig0 = cp.Parameter(S * H, nonneg=True)
            self.p_kgsd = cp.Parameter(S * H, nonneg=True)
            kn = []
            for r in range(S * H):
                nz = np.flatnonzero(base[r])
                kn.append(self.p_ksig0[r] if len(nz) == 0 else
                          cp.norm(cp.hstack([self.p_ksig0[r], self.p_kgsd[r] * cp.multiply(base[r, nz], u[nz])]), 2))
            ksig = cp.hstack(kn)
        else:
            ksig = cfg.kappa * sig
        self.c_chance = mu + ksig <= capv + self.slack + big * (1.0 - self.p_elig)
        cons.append(self.c_chance)
        self.c_cap = inn <= self.p_spare
        cons.append(self.c_cap)
        org = (self.org_mat() @ u)
        self.c_org = org <= self.p_orgcap
        cons.append(self.c_org)
        burden = self.burden_mat() @ u
        cons.append(burden <= self.tf)
        f0 = cp.sum(self.slack)
        fE = dt * cp.sum(cp.pos(mu + cfg.z_E * sig - capv))
        fV = dt * cp.sum(inn)
        fC = self.cost @ u
        fF = self.tf
        fS = cp.sum(cp.abs(u[self.first] - self.p_uprev))
        fs = [f0, fE, fV, fC, fF, fS]
        self.z = cp.Variable(len(STAGES), nonneg=True)
        for i in range(len(STAGES)):
            cons.append(self.z[i] >= fs[i])
        for i in range(len(STAGES) - 1):
            cons.append(self.z[i] <= self.p_lim[i])
        self.prob = cp.Problem(cp.Minimize(self.p_w @ self.z), cons)
        self.mu_expr = mu

    def org_mat(self) -> np.ndarray:
        S, H = self.S, self.H
        M = np.zeros((S * H, self.N))
        for p, (o, d) in enumerate(self.pairs):
            for h in range(H):
                M[o * H + h, p * H + h] = 1.0
        return M

    def burden_mat(self) -> np.ndarray:
        M = np.zeros((self.S, self.N))
        for p, (o, d) in enumerate(self.pairs):
            M[o, p * self.H:(p + 1) * self.H] = 1.0 / max(self.cap[o], 1.0)
        return M

    def solve(self, mu0: np.ndarray, sig0: np.ndarray, I: np.ndarray, uprev: np.ndarray | None = None,
              forbid: tuple[int, int] | None = None, blind: np.ndarray | None = None, kvec: np.ndarray | None = None,
              psi: tuple[float, float, float] | None = None) -> dict:
        """mu0, sig0: (S, H) predictive mean / sd of occupancy at the start of slots t+1..t+H (committed moves included).
        I: (S,) integrity scores. uprev: (P,) previous plan's slot-1 volumes (aligned to the current first slot).
        forbid: optional pair (o, d) that may not be used at h = 0 (next-best alternative).
        kvec: (S * H,) headroom multiplier per row (cfg.k_rows only). psi: (psi_lo, psi_in, psi_sd) for this solve (cfg.adaptive only)."""
        S, H, cfg = self.S, self.H, self.cfg
        t0 = time.perf_counter()
        blind_obs = (I < cfg.integrity_floor) if blind is None else blind
        blind = blind_obs if cfg.blind_excl else np.zeros_like(np.asarray(blind_obs, bool))
        gam = 1.0 + (0.0 if cfg.deterministic else cfg.gamma) * (1.0 - np.asarray(I, float))
        mu0f = np.asarray(mu0, float).reshape(-1)
        sg0 = np.zeros_like(mu0f) if cfg.deterministic else np.asarray(sig0, float).reshape(-1)
        capv = np.repeat(self.cap, H)
        if cfg.k_rows:
            assert kvec is not None and len(kvec) == S * H
            kv = np.asarray(kvec, float)
        else:
            kv = np.full(S * H, cfg.kappa)
        if cfg.adaptive:
            assert psi is not None
            psi_lo_n, psi_in_n, psi_sd_n = (float(v) for v in psi)
        else:
            psi_lo_n, psi_in_n, psi_sd_n = self.psi_lo, self.psi_in, self.psi_sd
        zE = 0.0 if cfg.deterministic else cfg.z_E
        eh = min(cfg.elig_horizon, H)
        if cfg.gam_where != "all":
            ok0 = (mu0f + kv * sg0) <= capv - 1e-9
            cand = np.array([(not blind[j]) and bool(ok0[j * H:j * H + eh].all()) for j in range(S)])
            gam = np.where(cand if cfg.gam_where == "dest" else ~cand, gam, 1.0)
        sig_base = np.repeat(gam, H) * sg0
        risk = (mu0f + zE * sig_base - capv) > 1e-9
        out = {"u": np.zeros(self.N), "solved": False, "risk": bool(risk.any()), "stage_values": {}, "status": "no_risk",
               "slack": 0.0, "blind": blind.copy(), "blind_obs": np.asarray(blind_obs, bool).copy(), "gam": gam, "mu0": mu0.copy(),
               "sig0": sg0.reshape(S, H), "kvec": kv, "psi": (psi_lo_n, psi_in_n, psi_sd_n)}
        if not risk.any():
            out["time_s"] = time.perf_counter() - t0
            return out
        base_ok = (mu0f + kv * sig_base) <= capv - 1e-9
        if cfg.elig_mode == "row":
            row_ok = base_ok & ~np.repeat(blind, H)
            bad = ((self.touch.T @ (~row_ok).astype(float)) > 0.5) | self.noop
            elig_site = np.array([bool((~bad[self.dest_of == j]).any()) for j in range(S)])
            elig = (row_ok & np.repeat(elig_site, H)).astype(float)
            ub = np.where(bad, 0.0, 1e4)
        else:
            elig_site = np.array([(not blind[j]) and bool(base_ok[j * H:j * H + eh].all()) for j in range(S)])
            elig = np.repeat(elig_site.astype(float), H)
            ub = np.where(elig_site[self.dest_of], 1e4, 0.0) * 1.0
        ok0 = (mu0f + kv * sg0) <= capv - 1e-9
        cand0 = np.array([bool(ok0[j * H:j * H + eh].all()) for j in range(S)])
        rows0 = np.repeat(cand0, H)
        out["diag"] = {"cand0": int(cand0.sum()), "lost_blind": int((cand0 & blind).sum()),
                       "lost_infl": int((cand0 & ~blind & ~elig_site).sum()),
                       "hr_loss": float(np.mean((kv * (sig_base - sg0))[rows0])) if rows0.any() else 0.0}
        alpha = 1.0 if not cfg.caps else cfg.alpha
        omega = 1.0 if not cfg.caps else cfg.omega
        spare = np.maximum(capv - mu0f, 0.0) * alpha
        if forbid is not None:
            p = self.pairs.index(forbid)
            ub[p * H] = 0.0
        self.p_mu0.value, self.p_sig0.value, self.p_g.value = mu0f, sig_base, gam
        if cfg.k_rows:
            self.p_ksig0.value = kv * sig_base
            self.p_kgsd.value = kv * np.repeat(gam, H) * psi_sd_n
        if cfg.adaptive:
            self.p_pin.value, self.p_plo.value = psi_in_n, psi_lo_n
            self.p_gsd.value = gam * psi_sd_n
        self.p_elig.value = elig
        self.p_spare.value = spare
        self.p_ub.value = ub
        self.p_orgcap.value = omega * np.maximum(mu0f, 0.0)
        self.p_uprev.value = np.zeros(self.P) if uprev is None else np.asarray(uprev, float)
        lim = np.full(len(STAGES) - 1, 1e9)
        stage_vals = {}
        status = "optimal"
        order = range(len(STAGES)) if cfg.lexicographic else [None]
        for i in order:
            if i is None:
                w = np.array([100.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            else:
                w = np.zeros(len(STAGES))
                w[i] = 1.0
            self.p_w.value = w
            self.p_lim.value = lim
            try:
                self.prob.solve(solver=cp.CLARABEL, ignore_dpp=False, verbose=False)
            except cp.error.SolverError:
                status = "solver_error"
                break
            if self.prob.status not in ("optimal", "optimal_inaccurate"):
                status = self.prob.status
                break
            vals = [float(v) for v in self.z.value]
            if i is None:
                stage_vals = dict(zip(STAGES, vals))
                break
            stage_vals[STAGES[i]] = vals[i]
            if i < len(STAGES) - 1:
                lim[i] = (1.0 + cfg.tol) * vals[i] + 1e-5 * max(1.0, abs(vals[i]))
        out["status"] = status
        out["stage_values"] = stage_vals
        if status in ("optimal", "optimal_inaccurate") and self.u.value is not None:
            out["u"] = np.maximum(self.u.value, 0.0)
            out["solved"] = True
            out["slack"] = float(np.sum(self.slack.value)) if self.slack.value is not None else 0.0
            out["elig_site"] = elig_site
            out["spare"] = spare
            out["mu_plan"] = (mu0f + psi_in_n * (self.Ain @ out["u"]) - psi_lo_n * (self.Aout @ out["u"])).reshape(S, H)
            out["duals"] = self._duals()
        out["time_s"] = time.perf_counter() - t0
        return out

    def _duals(self) -> dict:
        def arr(c):
            v = c.dual_value
            return None if v is None else np.asarray(v, float).reshape(-1)
        return {"chance": arr(self.c_chance), "cap": arr(self.c_cap), "origin_cap": arr(self.c_org)}

    def first_slot_moves(self, u: np.ndarray) -> list[dict]:
        H = self.H
        return [{"origin": o, "dest": d, "u": float(u[p * H])} for p, (o, d) in enumerate(self.pairs) if u[p * H] > 1e-6]

    def first_slot_vector(self, u: np.ndarray) -> np.ndarray:
        return np.array([u[p * self.H] for p in range(self.P)])

    def verify(self, res: dict, mu0: np.ndarray, sig0: np.ndarray, I: np.ndarray, tol: float = 1e-4) -> dict:
        """Deterministic verifier (operator model, brief s.6.6): recomputes the hard constraints for the solution from
        scratch with numpy, independent of the solver. Returns {"ok": bool, "violations": [...]}."""
        S, H, cfg = self.S, self.H, self.cfg
        u = res["u"]
        v = []
        if (u < -tol).any():
            v.append("negative_volume")
        blind = res["blind"]
        for p, (o, d) in enumerate(self.pairs):
            if blind[d] and u[p * H:(p + 1) * H].sum() > tol:
                v.append(f"blind_destination:{d}")
        psi_lo_n, psi_in_n, psi_sd_n = res["psi"]
        mu = np.asarray(mu0, float).reshape(-1) + psi_in_n * (self.Ain @ u) - psi_lo_n * (self.Aout @ u)
        gam = res["gam"]
        coef = psi_sd_n * (self.Ain + self.Aout)
        sig = np.array([gam[r // H] * np.sqrt(res["sig0"].reshape(-1)[r] ** 2 + np.sum((coef[r] * u) ** 2)) for r in range(S * H)])
        capv = np.repeat(self.cap, H)
        incoming = (self.Ain @ u) > tol
        elig = res.get("elig_site", np.ones(S, bool))
        for r in np.flatnonzero(incoming):
            j = r // H
            if mu[r] + res["kvec"][r] * sig[r] > capv[r] + res["slack"] + tol * capv[r]:
                v.append(f"chance:{j}:{r % H + 1}")
            if psi_in_n * (self.Ain[r] @ u) > res["spare"][r] + tol * capv[r]:
                v.append(f"cap:{j}:{r % H + 1}")
        return {"ok": not v, "violations": v[:6]}
