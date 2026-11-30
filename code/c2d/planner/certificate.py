"""Decision certificate (brief s.6.5). The JSON schema below is the frozen v1 schema (written to results/E5/certificate_schema.json).

Contents: binding constraints with duals, active policies, posterior mean/sd per site and slot, integrity scores, for each
move the next-best alternative and its objective gap, and solver status, tolerances and timing.
"""
from __future__ import annotations

import json
import platform

import cvxpy as cp
import numpy as np

from c2d.planner.model import STAGES, Planner

SCHEMA_VERSION = "1.0"

CERT_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "C2D decision certificate",
    "schema_version": SCHEMA_VERSION,
    "type": "object",
    "required": ["schema_version", "slot", "solver", "inputs", "policies", "objective", "binding_constraints", "moves", "verifier"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "slot": {"type": "integer", "description": "absolute slot index of the committed decision"},
        "solver": {"type": "object", "required": ["name", "version", "status", "tolerances", "time_s"],
                   "properties": {"name": {"type": "string"}, "version": {"type": "string"}, "status": {"type": "string"},
                                  "tolerances": {"type": "object"}, "time_s": {"type": "number"}, "cvxpy_version": {"type": "string"}}},
        "inputs": {"type": "object", "required": ["horizon_slots", "slot_min", "capacity", "mu", "sigma", "integrity", "blind_sites", "eligible_destinations"],
                   "properties": {"horizon_slots": {"type": "integer"}, "slot_min": {"type": "integer"},
                                  "capacity": {"type": "array", "items": {"type": "number"}},
                                  "mu": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "(site, slot m=1..H) posterior mean incl. committed moves"},
                                  "sigma": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                                  "integrity": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}},
                                  "blind_sites": {"type": "array", "items": {"type": "integer"}},
                                  "eligible_destinations": {"type": "array", "items": {"type": "integer"}}}},
        "policies": {"type": "object", "required": ["active", "parameters"],
                     "properties": {"active": {"type": "array", "items": {"type": "string"}, "description": "DSL policy ids in force (empty before the DSL stage)"},
                                    "parameters": {"type": "object"}}},
        "objective": {"type": "object", "required": ["stages", "tolerance_relative", "stage_values"],
                      "properties": {"stages": {"type": "array", "items": {"type": "string"}}, "tolerance_relative": {"type": "number"},
                                     "stage_values": {"type": "object"}}},
        "binding_constraints": {"type": "array", "items": {"type": "object", "required": ["type", "site", "slot", "margin"],
                                "properties": {"type": {"enum": ["chance", "capacity_share", "staggering"]}, "site": {"type": "integer"},
                                               "slot": {"type": "integer"}, "margin": {"type": "number"}, "dual": {"type": ["number", "null"]}}}},
        "moves": {"type": "array", "items": {"type": "object", "required": ["origin", "dest", "advised", "expected_moved", "next_best"],
                  "properties": {"origin": {"type": "integer"}, "dest": {"type": "integer"}, "advised": {"type": "number"},
                                 "expected_moved": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                 "next_best": {"type": "object", "required": ["alternative", "objective_gap"],
                                               "properties": {"alternative": {"type": ["array", "null"]}, "objective_gap": {"type": "object"}}}}}},
        "verifier": {"type": "object", "required": ["ok", "violations"], "properties": {"ok": {"type": "boolean"}, "violations": {"type": "array"}}},
    },
}


def _clarabel_version() -> str:
    try:
        import clarabel
        return str(clarabel.__version__)
    except Exception:
        return "unknown"


def build(planner: Planner, res: dict, mu0: np.ndarray, sig0: np.ndarray, I: np.ndarray, t: int, verifier: dict,
          active_policies: list[str] | None = None) -> dict:
    cfg, H, S = planner.cfg, planner.H, planner.S
    u = res["u"]
    capv = np.repeat(planner.cap, H)
    mu_plan = res.get("mu_plan", mu0).reshape(-1)
    bind = []
    duals = res.get("duals", {})
    ch = duals.get("chance")
    for r in range(S * H):
        margin = float(capv[r] - mu_plan[r])
        if res.get("elig_site") is not None and res["elig_site"][r // H]:
            sig_t = res["gam"][r // H] * res["sig0"].reshape(-1)[r]
            m_c = float(capv[r] - (mu_plan[r] + cfg.kappa * sig_t))
            if m_c < 1e-3 * capv[r]:
                bind.append({"type": "chance", "site": r // H, "slot": r % H + 1, "margin": m_c,
                             "dual": None if ch is None else float(ch[r])})
    cp_ = duals.get("cap")
    if cp_ is not None:
        for r in np.flatnonzero(np.asarray(cp_) > 1e-9):
            bind.append({"type": "capacity_share", "site": int(r // H), "slot": int(r % H + 1),
                         "margin": float(res["spare"][r] - planner.psi_hi * (planner.Ain[r] @ u)), "dual": float(cp_[r])})
    oc = duals.get("origin_cap")
    if oc is not None:
        for r in np.flatnonzero(np.asarray(oc) > 1e-9):
            bind.append({"type": "staggering", "site": int(r // H), "slot": int(r % H), "margin": 0.0, "dual": float(oc[r])})
    moves = []
    base = res["stage_values"]
    for mv in planner.first_slot_moves(u):
        alt = planner.solve(mu0, sig0, I, forbid=(mv["origin"], mv["dest"]))
        gap = {k: float(alt["stage_values"].get(k, float("nan")) - base[k]) for k in STAGES if k in base and k in alt["stage_values"]}
        alts = [[a["origin"], a["dest"]] for a in planner.first_slot_moves(alt["u"])] if alt["solved"] else None
        moves.append({"origin": mv["origin"], "dest": mv["dest"], "advised": mv["u"],
                      "expected_moved": [planner.psi_lo * mv["u"], planner.psi_hi * mv["u"]],
                      "next_best": {"alternative": alts if alts else None, "objective_gap": gap}})
    return {
        "schema_version": SCHEMA_VERSION, "slot": int(t),
        "solver": {"name": "CLARABEL", "version": _clarabel_version(), "status": str(res["status"]),
                   "tolerances": {"stage_relative": cfg.tol, "stage_absolute": 1e-5, "chance_slack_allowed": 1e-3},
                   "time_s": float(res["time_s"]), "cvxpy_version": cp.__version__, "python": platform.python_version()},
        "inputs": {"horizon_slots": H, "slot_min": cfg.slot_min, "capacity": [float(c) for c in planner.cap],
                   "mu": np.asarray(mu0).round(3).tolist(), "sigma": np.asarray(res["sig0"]).round(3).tolist(),
                   "integrity": [float(i) for i in I], "blind_sites": [int(j) for j in np.flatnonzero(res["blind"])],
                   "eligible_destinations": [int(j) for j in np.flatnonzero(res.get("elig_site", np.zeros(S, bool)))]},
        "policies": {"active": list(active_policies or []),
                     "parameters": {"epsilon": cfg.eps, "gamma": cfg.gamma, "alpha_cap": cfg.alpha, "stagger_omega": cfg.omega,
                                    "psi_robust_interval": [cfg.psi_lo, cfg.psi_hi], "z_E": cfg.z_E, "integrity_floor": cfg.integrity_floor}},
        "objective": {"stages": list(STAGES), "tolerance_relative": cfg.tol, "stage_values": {k: float(v) for k, v in base.items()}},
        "binding_constraints": bind, "moves": moves, "verifier": verifier,
    }


def write_schema(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(CERT_SCHEMA, indent=1), encoding="utf-8")
