"""Load ``experiments/S/sim_params.yaml`` and draw per-(seed, site) parameters."""
from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

import numpy as np
import yaml

from c2d.config import REPO_ROOT
from c2d.rng import rng

SIM_PARAMS_PATH = REPO_ROOT / "experiments" / "S" / "sim_params.yaml"
LAYOUTS_PATH = REPO_ROOT / "experiments" / "E1" / "layouts.yaml"


@lru_cache(maxsize=2)
def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sim_cfg() -> dict:
    return copy.deepcopy(_load(str(SIM_PARAMS_PATH)))


def layouts_cfg() -> dict:
    return copy.deepcopy(_load(str(LAYOUTS_PATH)))


def _draw(node: Any, g: np.random.Generator) -> Any:
    """Replace every [lo, hi] numeric range by a uniform draw; keep scalars and strings."""
    if isinstance(node, dict):
        return {k: _draw(v, g) for k, v in node.items()}
    if isinstance(node, list) and len(node) == 2 and all(isinstance(x, (int, float)) for x in node):
        return float(g.uniform(node[0], node[1]))
    return node


def draw_site_params(seed: int, site: str, cfg: dict | None = None) -> dict:
    cfg = cfg or sim_cfg()
    g = rng(seed, "site_params", site)
    out = {
        "site": site,
        **cfg["sites"][site],
        "area_m2": float(g.uniform(*cfg["capacity"]["area_m2"])),
        "arrivals": _draw({k: v for k, v in cfg["arrivals"].items() if k != "distribution"}, g),
        "dwell": _draw({k: v for k, v in cfg["dwell"].items() if k != "K_slots"}, g),
        "heat": _draw({k: cfg["weather"][k] for k in ("threshold", "arrival_beta", "dwell_shrink_per_deg")}, g),
        "position_km": [float(x) for x in g.uniform(0, cfg["capacity"]["travel_plane_km"], size=2)],
    }
    out["arrivals"]["distribution"] = cfg["arrivals"]["distribution"]
    out["dwell"]["pre_prayer_window_min"] = cfg["dwell"]["pre_prayer_window_min"]
    out["dwell"]["K_slots"] = cfg["dwell"]["K_slots"]
    return out


def draw_weather_params(seed: int, cfg: dict | None = None) -> dict:
    cfg = cfg or sim_cfg()
    g = rng(seed, "weather_params")
    w = cfg["weather"]
    return {"annual_mean": w["annual_mean"], "annual_amp": w["annual_amp"], "annual_peak_doy": w["annual_peak_doy"],
            "diurnal_amp": float(g.uniform(*w["diurnal_amp"])), "diurnal_peak_h": w["diurnal_peak_h"],
            "ar1_phi": w["ar1_phi"], "ar1_sd": w["ar1_sd"]}
