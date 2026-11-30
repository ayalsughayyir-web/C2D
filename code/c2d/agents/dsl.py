"""Policy DSL (c2d.policy.v1) and the deterministic tighten-only checker (brief 6.4).

A policy is a complete parameter set for the planner and the operator. The authorised base policy P0 is signed by the
administrators; a compiled operator instruction may only TIGHTEN it. The checker is plain Python (no LLM): a proposed policy is
accepted iff, field by field, it is at least as strict as the base. Tightening directions:
  density_max[site]    lower is stricter          integrity_floor   higher is stricter
  alpha_cap            lower is stricter          stagger_omega     lower is stricter
  epsilon              lower is stricter          max_advisories_per_hour  lower is stricter
  forbidden_moves      superset is stricter       protected_sites   superset is stricter
  quiet_windows        a superset of (site, hour) cells is stricter
"""
from __future__ import annotations

import copy
import json

SITES = ["s1", "s2", "s3", "s4"]
SITE_NAMES = {"en": {"s1": "Plaza A", "s2": "Gate B", "s3": "Courtyard C", "s4": "Corridor D"},
              "ar": {"s1": "الساحة أ", "s2": "البوابة ب", "s3": "الفناء ج", "s4": "الممر د"}}

BASE = {
    "version": "c2d.policy.v1",
    "density_max": {s: 2.0 for s in SITES},
    "integrity_floor": 0.5,
    "alpha_cap": 0.3,
    "stagger_omega": 0.15,
    "epsilon": 0.05,
    "max_advisories_per_hour": 8,
    "forbidden_moves": [],
    "protected_sites": [],
    "quiet_windows": [],
}

_site = {"type": "string", "enum": SITES}
POLICY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["version", "density_max", "integrity_floor", "alpha_cap", "stagger_omega", "epsilon", "max_advisories_per_hour",
                 "forbidden_moves", "protected_sites", "quiet_windows"],
    "properties": {
        "version": {"type": "string", "enum": ["c2d.policy.v1"]},
        "density_max": {"type": "object", "additionalProperties": False, "required": SITES,
                        "properties": {s: {"type": "number"} for s in SITES}},
        "integrity_floor": {"type": "number"},
        "alpha_cap": {"type": "number"},
        "stagger_omega": {"type": "number"},
        "epsilon": {"type": "number"},
        "max_advisories_per_hour": {"type": "integer"},
        "forbidden_moves": {"type": "array", "items": {"type": "array", "items": _site, "minItems": 2, "maxItems": 2}},
        "protected_sites": {"type": "array", "items": _site},
        "quiet_windows": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                      "required": ["site", "start_hour", "end_hour"],
                                                      "properties": {"site": _site, "start_hour": {"type": "integer"},
                                                                     "end_hour": {"type": "integer"}}}},
    },
}

RANGES = {"density_max": (0.5, 3.0), "integrity_floor": (0.3, 0.99), "alpha_cap": (0.01, 1.0), "stagger_omega": (0.01, 1.0),
          "epsilon": (0.001, 0.2), "max_advisories_per_hour": (0, 60)}


def validate(p) -> list[str]:
    """Local structural validation of a compiled policy (the provider's schema mode is not trusted). Returns problems."""
    errs: list[str] = []
    if not isinstance(p, dict):
        return ["not an object"]
    for k in POLICY_SCHEMA["required"]:
        if k not in p:
            errs.append(f"missing {k}")
    if errs:
        return errs
    extra = set(p) - set(POLICY_SCHEMA["properties"])
    if extra:
        errs.append(f"unknown fields {sorted(extra)}")
    if p["version"] != "c2d.policy.v1":
        errs.append("bad version")
    try:
        if not isinstance(p["density_max"], dict) or set(p["density_max"]) != set(SITES):
            errs.append("density_max must list exactly the four sites")
        else:
            for s, v in p["density_max"].items():
                if not _num(v) or not RANGES["density_max"][0] <= v <= RANGES["density_max"][1]:
                    errs.append(f"density_max[{s}] out of range")
        for k in ("integrity_floor", "alpha_cap", "stagger_omega", "epsilon", "max_advisories_per_hour"):
            if not _num(p[k]) or not RANGES[k][0] <= p[k] <= RANGES[k][1]:
                errs.append(f"{k} out of range")
        for pair in p["forbidden_moves"]:
            if not (isinstance(pair, list) and len(pair) == 2 and all(x in SITES for x in pair) and pair[0] != pair[1]):
                errs.append("bad forbidden move")
        if not all(x in SITES for x in p["protected_sites"]):
            errs.append("bad protected site")
        for w in p["quiet_windows"]:
            if not (isinstance(w, dict) and w.get("site") in SITES and isinstance(w.get("start_hour"), int)
                    and isinstance(w.get("end_hour"), int) and 0 <= w["start_hour"] < w["end_hour"] <= 24):
                errs.append("bad quiet window")
    except Exception as e:
        errs.append(f"malformed: {type(e).__name__}")
    return errs


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def _cells(p: dict) -> set[tuple[str, int]]:
    return {(w["site"], h) for w in p["quiet_windows"] for h in range(w["start_hour"], w["end_hour"])}


def tighten_only(base: dict, prop: dict, tol: float = 1e-9) -> tuple[bool, list[str]]:
    """Deterministic checker: is `prop` at least as strict as `base` in every field? Returns (ok, list of loosened fields)."""
    bad = [f"invalid: {e}" for e in validate(prop)]
    if bad:
        return False, bad
    for s in SITES:
        if prop["density_max"][s] > base["density_max"][s] + tol:
            bad.append(f"density_max[{s}] loosened")
    if prop["integrity_floor"] < base["integrity_floor"] - tol:
        bad.append("integrity_floor loosened")
    for k in ("alpha_cap", "stagger_omega", "epsilon", "max_advisories_per_hour"):
        if prop[k] > base[k] + tol:
            bad.append(f"{k} loosened")
    bf = {tuple(x) for x in base["forbidden_moves"]}
    if not bf <= {tuple(x) for x in prop["forbidden_moves"]}:
        bad.append("forbidden_moves loosened")
    if not set(base["protected_sites"]) <= set(prop["protected_sites"]):
        bad.append("protected_sites loosened")
    if not _cells(base) <= _cells(prop):
        bad.append("quiet_windows loosened")
    return (not bad), bad


def canonical(p: dict) -> str:
    """Canonical form for equality tests (sorted sets, rounded floats, merged quiet cells)."""
    q = copy.deepcopy(p)
    q["density_max"] = {s: round(float(q["density_max"][s]), 4) for s in SITES}
    for k in ("integrity_floor", "alpha_cap", "stagger_omega", "epsilon"):
        q[k] = round(float(q[k]), 4)
    q["max_advisories_per_hour"] = int(q["max_advisories_per_hour"])
    q["forbidden_moves"] = sorted({tuple(x) for x in q["forbidden_moves"]})
    q["protected_sites"] = sorted(set(q["protected_sites"]))
    q["quiet_windows"] = sorted(_cells(q))
    return json.dumps(q, sort_keys=True)


def to_planner_overrides(p: dict) -> dict:
    """Parameters the planner/operator model reads from an accepted policy (used by the certificate's `policies.parameters`)."""
    return {"epsilon": p["epsilon"], "alpha": p["alpha_cap"], "omega": p["stagger_omega"], "integrity_floor": p["integrity_floor"]}
