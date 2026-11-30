"""Closed-loop episodes for E5 and E6: truth engine + counters + stepwise filters + integrity + planner + operator model.

One *context* per (seed, scenario) holds everything that is identical for every method: the warmed-up truth engine, the
per-site Kalman filters and integrity trackers (warm-started on the days before the scenario day with no moves) and the
fitted site models. Each episode clones that state, so all methods see the same truth, counters and noise until their own
moves change the truth (common random numbers).

Information flow at slot t: the planner sees only filter output up to slot t-1 (observed counters), integrity scores and
the public opening hours. The oracle baseline is the only method that reads the truth.
"""
from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass, field

import numpy as np

from c2d.closedloop.engine import Engine, Observer
from c2d.estimation.pipeline import T0
from c2d.estimation.stepper import KernelStepper, SiteModel, fit_site_model
from c2d.integrity.score import IntegrityParams, IntegrityTracker
from c2d.planner.model import Planner, PlannerCfg
from c2d.rng import rng
from c2d.sim import scenarios
from c2d.sim.counters import observe
from c2d.sim.simulate import build, simulate

DAY = 96
DT_H = 0.25
_CRC_PSI = zlib.crc32(b"loop-psi")
METHODS = ("none", "threshold", "c2d", "c2d_no_integrity", "deterministic", "oracle")


@dataclass
class Context:
    seed: int
    scenario: str
    day: int
    t_start: int
    engine: Engine
    observer: Observer
    steppers: list
    trackers: list
    models: list
    surv: np.ndarray
    cap: np.ndarray
    tau: np.ndarray
    closed: np.ndarray
    slots: object
    planners: dict = field(default_factory=dict)
    t_warm: float = 0.0
    net: object = None
    fc: dict | None = None
    kq: object = None


def prepare(seed: int, scenario: str, H: int = 12, integ: IntegrityParams | None = None, schedule: bool = True,
            split: str = "test", window_start: str | None = None, rel_h: float | None = None, record: bool = False,
            rec_every: int = 2) -> Context:
    """split = "test": the v2 protocol (target day in the test window, scales calibrated on the whole validation window).
    split = "val" (label dev_v3): the target day is in the validation window and every validation-calibrated scale
    (process noise, integrity) uses only the validation days before it.
    window_start: ISO date of another 120-day simulator window (dev_v3 only; the frozen window W2 starts 2026-12-15).
    rel_h: dev_v3 (B3'): also run network-relative integrity trackers with this CUSUM level.
    record: dev_v3 (H-Q, dip test): store the forecasts of the no-action validation days before the target day and the calibrated k table."""
    import time
    from datetime import date
    t0 = time.perf_counter()
    start = date.fromisoformat(window_start) if window_start else None
    b0 = build(seed, start=start)
    scen = scenarios.make(scenario, seed, b0["slots"], b0["site_params"], split=split)
    kw = scen.sim_kwargs()
    if start is not None:
        kw["start"] = start
    built = build(seed, **kw)
    sim = simulate(seed, **kw)
    obs = observe(sim, "mixed", seed)
    val_end = scen.day_idx * DAY if split == "val" else None
    models = [fit_site_model(sim, obs, s, schedule=schedule, val_end=val_end) for s in range(sim.a.shape[0])]
    sl = sim.slots
    val = np.flatnonzero(sl["split"].eq("val").to_numpy())
    vw = (int(val[0]), int(val[-1]) + 1) if val_end is None else (int(val[0]), val_end - 2 * DAY)
    eng = Engine(seed, built=built)
    S, T = eng.S, eng.T
    ob = Observer(seed, eng.capacity, T)
    ob.faults = list(scen.faults)
    stp = [KernelStepper(m) for m in models]
    from c2d.integrity.score import tuned_params
    integ = integ or tuned_params()
    trk = [IntegrityTracker(m, integ, vw) for m in models]
    t_start = scen.day_idx * DAY
    net = None
    if rel_h is not None:
        from c2d.integrity.score import NetworkIntegrity
        net = NetworkIntegrity(models, IntegrityParams(h=rel_h), vw)
    rec: list = []
    nhat = np.full((S, t_start), np.nan)
    for t in range(t_start):
        if record and t >= int(val[0]) and t + H <= t_start - 1 and (t - int(val[0])) % rec_every == 0:
            for s in range(S):
                m_, v0_, acc_ = stp[s].forecast_parts(H)
                rec.append((t, s, m_[1:], v0_[1:], acc_[1:]))
        eng.step()
        outs, ys = [], []
        for s in range(S):
            y = ob.observe(s, t, int(eng.n[s, t]), int(eng.a[s, t]), int(eng.d[s, t]))
            if t >= T0:
                o = stp[s].step(t, *y)
                trk[s].update(t, o, *y)
                nhat[s, t] = o["mean"]
                outs.append(o)
                ys.append(y)
        if net is not None and t >= T0:
            net.update_all(t, outs, ys)
    surv = np.ones((S, H + 2))
    for s, m in enumerate(models):
        p = m.pmf[0]
        surv[s, 1:] = 1.0 - np.concatenate([[0.0], np.cumsum(p)[:H]])
    ctx = Context(seed, scenario, scen.day_idx, t_start, eng, ob, stp, trk, models, np.clip(surv, 0.0, 1.0),
                  eng.capacity.copy(), eng.travel_slots.copy(), eng.closed.copy(), sl, t_warm=time.perf_counter() - t0)
    ctx.net = net
    if record:
        from c2d.planner.headroom import KTable
        ts = np.array([r[0] for r in rec])
        ss = np.array([r[1] for r in rec])
        hh = np.tile(np.arange(1, H + 1), (len(rec), 1))
        T_ = ts[:, None] + hh
        truth = eng.n[ss[:, None], T_].astype(float)
        nh = nhat[ss[:, None], T_]
        mu_ = np.array([r[2] for r in rec])
        v0_ = np.array([r[3] for r in rec])
        acc_ = np.array([r[4] for r in rec])
        cap_ = np.repeat(ctx.cap[ss][:, None], H, axis=1)
        fc = {"t": np.repeat(ts[:, None], H, axis=1).ravel(), "s": np.repeat(ss[:, None], H, axis=1).ravel(), "h": hh.ravel(),
              "mu": mu_.ravel(), "sd0": np.sqrt(v0_).ravel(), "sd15": np.sqrt(v0_ + (0.15 * acc_) ** 2).ravel(), "truth": truth.ravel(),
              "nhat": nh.ravel(), "cap": cap_.ravel()}
        ctx.fc = fc
        ctx.kq = KTable(fc)
    return ctx


def planner_cfg(method: str, H: int = 12, **over) -> PlannerCfg:
    base = dict(H=H)
    if method == "c2d_no_integrity":
        base["gamma"] = 0.0
    elif method == "deterministic":
        base["deterministic"] = True
    elif method == "oracle":
        base.update(deterministic=True, psi_nom=1.0, psi_lo=1.0, psi_hi=1.0)
    base.update(over)
    return PlannerCfg(**base)


def _planner(ctx: Context, cfg: PlannerCfg) -> Planner:
    """A NEW planner for every episode (G8, 2026-11-27).  cvxpy warm-starts every solve of a problem object from the previous one, so a planner
    that is reused keeps solver state between episodes: with identical inputs a solve then returns a solution that differs at about 1e-9
    relative, which flips the integer rounding of the executed moves and changes the whole sample path (E differs by up to several hundred
    person-hours).  A fresh planner makes an episode independent of the episodes that ran before it on the same context.  The planner of the last
    episode of a configuration stays in ``ctx.planners`` (the E5 certificate example reads it)."""
    ctx.planners[cfg] = Planner(ctx.cap, ctx.tau, ctx.surv, cfg)
    return ctx.planners[cfg]


def _psi(seed: int, scenario: str, t: int, o: int, d: int, v: float, band: float = 0.05) -> float:
    g = np.random.default_rng(np.random.SeedSequence([seed, _CRC_PSI, zlib.crc32(scenario.encode()), t, o, d]))
    return float(max(0.0, g.uniform(v - band, v + band)))


def _threshold_moves(mu: np.ndarray, cap: np.ndarray, cur: np.ndarray, theta: float = 0.9, share: float = 0.3,
                     psi_nom: float = 0.4, look: int = 4) -> list[dict]:
    """DHDE-style rule: advise when the forecast occupancy over the next `look` slots exceeds theta * capacity; move the
    excess (divided by the compliance the rule assumes) to the site with the most forecast headroom. No uncertainty,
    no caps beyond `share` of current occupancy, no verifier."""
    S = len(cap)
    peak = mu[:, :look].max(axis=1)
    head = cap - peak
    moves = []
    for o in range(S):
        if peak[o] > theta * cap[o]:
            d = int(np.argmax(np.where(np.arange(S) == o, -np.inf, head)))
            room = max(0.0, theta * cap[d] - peak[d])
            u = min((peak[o] - theta * cap[o]) / psi_nom, share * max(cur[o], 0.0), room / psi_nom)
            if u >= 1.0:
                moves.append({"origin": o, "dest": d, "u": float(u)})
                head[d] -= u * psi_nom
    return moves


def run_episode(ctx: Context, method: str, v: float, cfg_over: dict | None = None, attack_fn=None, H: int = 12,
                want_cert: bool = False, verifier: bool = True, n_slots: int = DAY, step_over: dict | None = None,
                blind_rule: str = "integrity", integ: str = "site") -> dict:
    """One closed-loop day. v = true mean compliance of the population (the planner never sees it).
    step_over: attributes set on the (cloned) filters of this episode, e.g. {"sd_ratio": 0.0} (planner redesign, factor A6).
    blind_rule (dev_v3): "integrity" = v2 (a site is blind when its integrity score is below the floor); "nodata" = a site is excluded only
    when it has reported no data for miss_alarm slots (1 h).  integ: "site" = the v2 per-site integrity score, "rel" = B3' (network-relative)."""
    eng = ctx.engine.clone()
    obs = copy.deepcopy(ctx.observer)
    stp = [s.clone() for s in ctx.steppers]
    for s_ in stp:
        for k_, v_ in (step_over or {}).items():
            setattr(s_, k_, v_)
    trk = copy.deepcopy(ctx.trackers)
    net = copy.deepcopy(ctx.net) if ctx.net is not None else None
    use_trk = net.trackers if (integ == "rel") else trk
    S = eng.S
    cfg = planner_cfg(method, H, **(cfg_over or {}))
    planner = _planner(ctx, cfg) if method in ("c2d", "c2d_no_integrity", "deterministic", "oracle") else None
    psi_hi = planner.psi_in if planner is not None else (cfg.psi_hi if not cfg.deterministic else cfg.psi_nom)
    psi_sd = 0.0 if cfg.deterministic else (cfg.psi_hi - cfg.psi_lo) / np.sqrt(12.0)
    post = observer = None
    if cfg.adaptive and planner is not None:
        from c2d.planner.compliance import PsiObserver, PsiPosterior
        post = PsiPosterior()
        observer = PsiObserver(post, ctx.surv)
    nhat = np.full(S, np.nan)
    pending: list[tuple[int, int, float, float]] = []
    uprev = np.zeros(planner.P) if planner else None
    t_end = ctx.t_start + n_slots
    ev = {"advised": [], "executed": [], "rejected": 0, "n_solve": 0, "n_infeasible": 0, "solve_s": 0.0, "stab": [], "diag": {},
          "blind_slots": 0, "certs": [], "I": np.ones((S, n_slots)), "plan_u0": [], "comp": np.zeros((S, n_slots, 4)),
          "I_rel": np.ones((S, n_slots)), "commit_mu": {}}
    for t in range(ctx.t_start, t_end):
        moves: list[dict] = []
        I = np.array([tr.last["I"] for tr in use_trk])
        ev["I"][:, t - ctx.t_start] = I
        blind_in = None
        if blind_rule == "nodata":
            blind_in = np.array([tr.last.get("miss_run", 0) >= tr.p.miss_alarm for tr in use_trk])
        if method == "threshold":
            fc = np.stack([stp[s].forecast(H) for s in range(S)])
            mu = fc[:, 0, 1:]
            moves = _threshold_moves(mu, ctx.cap, fc[:, 0, 0])
        elif planner is not None:
            if method == "oracle":
                tr_eng = eng.clone()
                truth = np.zeros((S, H))
                for m in range(H):
                    if tr_eng.t >= tr_eng.T:
                        truth[:, m] = truth[:, m - 1]
                        continue
                    tr_eng.step()
                    truth[:, m] = tr_eng.n[:, t + 1 + m]
                mu0, sig0 = truth, np.zeros((S, H))
                I_use = np.ones(S)
            else:
                mu0, sig0 = np.zeros((S, H)), np.zeros((S, H))
                for s in range(S):
                    mean, var = stp[s].forecast(H)
                    mu0[s], sig0[s] = mean[1:], var[1:]
                var0 = sig0.copy()
                for (a, j, amt, sd) in pending:
                    for m in range(1, H + 1):
                        mp = t + m - a
                        if mp >= 1:
                            w = ctx.surv[j, min(mp, ctx.surv.shape[1] - 1)]
                            mu0[j, m - 1] += amt * w
                            var0[j, m - 1] += (sd * w) ** 2
                sig0 = np.sqrt(var0)
                I_use = I
            kvec = ctx.kq.rows(mu0, sig0, ctx.cap) if cfg.k_rows else None
            psi_now = post.bounds() if post is not None else None
            res = planner.solve(mu0, sig0, I_use, uprev, blind=None if method == "oracle" else blind_in, kvec=kvec, psi=psi_now)
            ev["solve_s"] += res["time_s"]
            if res["risk"]:
                ev["n_solve"] += 1
                for k_, v_ in res.get("diag", {}).items():
                    ev["diag"][k_] = ev["diag"].get(k_, 0.0) + v_
                ev["n_infeasible"] += int(res["status"] not in ("optimal", "optimal_inaccurate") or res["slack"] > 1e-3)
            ev["blind_slots"] += int(res.get("blind_obs", res["blind"]).any())
            if res["solved"]:
                cand = planner.first_slot_moves(res["u"])
                ok = True
                if cand and verifier:
                    vr = planner.verify(res, mu0, sig0, I_use)
                    ok = vr["ok"]
                    if not ok:
                        ev["rejected"] += len(cand)
                if ok:
                    moves = cand
                if want_cert and cand:
                    ev["certs"].append({"t": t, "moves": cand, "res": res, "mu0": mu0.copy(), "sig0": sig0.copy(), "I": I_use.copy()})
                u1 = planner.first_slot_vector(res["u"])
                ev["stab"].append(float(np.abs(u1 - (uprev if uprev is not None else 0)).sum()))
                uprev = np.zeros_like(uprev)
                H_ = planner.H
                for p in range(planner.P):
                    uprev[p] = res["u"][p * H_ + 1] if H_ > 1 else 0.0
            else:
                uprev = np.zeros_like(uprev)
        for m in moves:
            m["psi"] = _psi(ctx.seed, ctx.scenario, t, m["origin"], m["dest"], v if method != "oracle" else 1.0,
                            band=0.05 if method != "oracle" else 0.0)
            ev["advised"].append((t, m["origin"], m["dest"], m["u"]))
            a = t + int(ctx.tau[m["origin"], m["dest"]])
            if planner is not None and method != "oracle":
                ev["commit_mu"][(t, int(m["origin"]), int(m["dest"]))] = float(mu0[m["dest"], min(max(a - t, 1), H) - 1])
            if post is not None:
                lo_, hi_, sd_ = res["psi"]
                pending.append((a, m["dest"], hi_ * m["u"], sd_ * m["u"]))
                x_ = a + 3
                if x_ <= t_end - 1:
                    fm, fv = stp[m["dest"]].forecast(max(x_ - t, 1))
                    observer.register(t, m["origin"], m["dest"], m["u"], a, fm[x_ - t], fv[x_ - t], t_end)
                else:
                    observer.register(t, m["origin"], m["dest"], m["u"], a, 0.0, 0.0, t_end)
            else:
                pending.append((a, m["dest"], psi_hi * m["u"], psi_sd * m["u"]))
        eng.step(moves)
        pending = [p for p in pending if p[0] >= t + 1]
        outs, ys = [], []
        for s in range(S):
            y = obs.observe(s, t, int(eng.n[s, t]), int(eng.a[s, t]), int(eng.d[s, t]))
            if attack_fn is not None:
                y = attack_fn(s, t, *y)
            o = stp[s].step(t, *y)
            trk[s].update(t, o, *y)
            nhat[s] = o["mean"]
            outs.append(o)
            ys.append(y)
            ev["comp"][s, t - ctx.t_start] = [trk[s].last[k] for k in ("snap", "flow", "cons", "miss")]
        if net is not None:
            net.update_all(t, outs, ys)
            ev["I_rel"][:, t - ctx.t_start] = [tr.last["I"] for tr in net.trackers]
        if observer is not None:
            observer.observe(t, nhat)
    sl = slice(ctx.t_start, t_end)
    n_true = eng.n[:, sl].astype(float)
    k_exec = [(m["t"], m["origin"], m["dest"], m["k"]) for m in eng.log if m["t"] >= ctx.t_start]
    if post is not None:
        lo_, hi_, sd_ = post.bounds()
        ev["psi_post"] = {"mean": post.mean, "lo": lo_, "hi": hi_, "sd": sd_, "n_updates": post.n_updates, "prior_mean": 0.4}
    ev.update({"n_true": n_true, "executed": k_exec, "I_final": np.array([tr.last["I"] for tr in trk]),
               "moved_out": eng.moved_out[:, sl].sum(axis=1), "arrivals": eng.a[:, sl].sum(axis=1), "engine_log": eng.log})
    return ev


def metrics(ctx: Context, ev: dict, base_n: np.ndarray | None, extra: bool = False) -> dict:
    """extra=True adds the integrity-coupling diagnostics of the planner redesign (never used by the v2 experiments)."""
    out = _metrics(ctx, ev, base_n)
    if extra:
        d, ns = ev.get("diag", {}), max(ev["n_solve"], 1)
        out.update({"I_deficit": float((1.0 - ev["I"]).mean()), "lowI_share": float((ev["I"] < 0.9).mean()),
                    "blind_share": float((ev["I"] < 0.5).mean()), "blind_solve_slots": float(ev["blind_slots"]),
                    "dest_cand0_per_solve": d.get("cand0", 0.0) / ns, "dest_lost_blind_per_solve": d.get("lost_blind", 0.0) / ns,
                    "dest_lost_infl_per_solve": d.get("lost_infl", 0.0) / ns, "headroom_loss_per_solve": d.get("hr_loss", 0.0) / ns})
    return out


def _metrics(ctx: Context, ev: dict, base_n: np.ndarray | None) -> dict:
    cap = ctx.cap[:, None]
    n = ev["n_true"]
    over = np.maximum(n - cap, 0.0)
    out = {"E": float(DT_H * over.sum()), "viol_rate_slot": float((n > cap).mean()), "viol_day": float((n > cap).any()),
           "peak_over_cap": float(over.max())}
    if base_n is not None:
        inc = np.maximum(n - base_n, 0.0)
        head = np.maximum(cap - base_n, 0.0)
        out["VHR"] = float(DT_H * np.minimum(inc, head).sum())
        out["E_induced"] = float(DT_H * (over * (base_n <= cap)).sum())
        out["n_new_viol_slots"] = float(((n > cap) & (base_n <= cap)).sum())
    ks = np.array([[k, ctx.tau[o, d] * 15.0] for (_, o, d, k) in ev["executed"]]) if ev["executed"] else np.zeros((0, 2))
    out["moved"] = float(ks[:, 0].sum()) if len(ks) else 0.0
    out["visitor_cost_min"] = float((ks[:, 0] * ks[:, 1]).sum() / ks[:, 0].sum()) if len(ks) and ks[:, 0].sum() > 0 else 0.0
    burden = ev["moved_out"] / np.maximum(ev["arrivals"], 1)
    out["fairness_gini"] = _gini(burden)
    out["stability_l1"] = float(np.mean(ev["stab"])) if ev["stab"] else 0.0
    out["n_advisories"] = len(ev["advised"])
    out["rejected"] = ev["rejected"]
    out["n_solve"] = ev["n_solve"]
    out["solve_s"] = ev["solve_s"]
    out["infeasible"] = ev["n_infeasible"]
    return out


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n)
