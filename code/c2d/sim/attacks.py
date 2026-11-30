"""Attacks on observed counter series, labelled by construction (brief §4.7).

Magnitude m is a fraction of site capacity c, expressed as the shift in the
occupancy *implied* by the counters:
- step: implied occupancy +m*c for the attack window (snapshot +m*c; flows: ghost
  entries in the first 2 slots and matching ghost exits in the last 2 slots)
- drift: implied occupancy ramps linearly from 0 to m*c over the window (snapshot ramp;
  flows: constant ghost-entry rate, not removed afterwards)
- replay: the window is replaced by the same window one day earlier
- consistent_falsification: ghost entries and ghost exits added together (exits
  L = 4 slots later) so conservation still holds; a snapshot, if present, is shifted
  by the matching implied occupancy so the sources stay consistent
- surge_time_dropout: all counters at the site go missing during the true peak of a day
Tuning families: step, drift, replay. Held out: consistent_falsification, surge_time_dropout.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

FAMILIES = ("step", "drift", "replay", "consistent_falsification", "surge_time_dropout")
MAGNITUDES = (0.05, 0.10, 0.20, 0.40)


@dataclass
class Attack:
    family: str
    site: int
    onset: int
    duration: int
    magnitude: float


def _ghost(y: np.ndarray, idx: np.ndarray, amounts: np.ndarray) -> None:
    ok = ~np.isnan(y[idx])
    y[idx[ok]] += amounts[ok]


def inject(obs, sim, atk: Attack):
    """Return (attacked Observed copy, label array (S, T) bool)."""
    o = copy.deepcopy(obs)
    S, T = sim.a.shape
    s, t0 = atk.site, atk.onset
    t1 = min(T, t0 + atk.duration)
    D = t1 - t0
    lab = np.zeros((S, T), dtype=bool)
    lab[s, t0:t1] = True
    mc = atk.magnitude * sim.capacity[s]
    kappa = o.params["snapshot"]["kappa"]
    if atk.family == "step":
        if o.y_snap is not None:
            o.y_snap[s, t0:t1] += kappa * mc
        if o.y_in is not None and D >= 4:
            _ghost(o.y_in[s], np.arange(t0, t0 + 2), np.full(2, mc / 2))
            _ghost(o.y_out[s], np.arange(t1 - 2, t1), np.full(2, mc / 2))
    elif atk.family == "drift":
        if o.y_snap is not None:
            o.y_snap[s, t0:t1] += kappa * mc * np.arange(1, D + 1) / D
        if o.y_in is not None:
            _ghost(o.y_in[s], np.arange(t0, t1), np.full(D, mc / D))
    elif atk.family == "replay":
        src = slice(t0 - 96, t1 - 96)
        for y in (o.y_snap, o.y_in, o.y_out):
            if y is not None and t0 >= 96:
                y[s, t0:t1] = y[s, src]
    elif atk.family == "consistent_falsification":
        L = 4
        rate = mc / max(1, D - L)
        ent = np.zeros(T)
        ex = np.zeros(T)
        ent[t0:t1 - L] = rate
        ex[t0 + L:t1] = rate
        if o.y_in is not None:
            _ghost(o.y_in[s], np.arange(T), ent)
            _ghost(o.y_out[s], np.arange(T), ex)
        if o.y_snap is not None:
            o.y_snap[s] += kappa * np.concatenate([[0.0], np.cumsum(ent - ex)[:-1]])
    elif atk.family == "surge_time_dropout":
        for y in (o.y_snap, o.y_in, o.y_out):
            if y is not None:
                y[s, t0:t1] = np.nan
    else:
        raise ValueError(atk.family)
    return o, lab


def draw_attack(g: np.random.Generator, sim, family: str, magnitude: float,
                min_h: float = 2.0, max_h: float = 12.0) -> Attack:
    """Random target site, onset and duration (per seed). surge_time_dropout starts 1 h before a daily peak."""
    S, T = sim.a.shape
    s = int(g.integers(0, S))
    D = int(round(g.uniform(min_h, max_h) * 4))
    if family == "surge_time_dropout":
        day = int(g.integers(1, T // 96))
        seg = sim.n[s, day * 96:(day + 1) * 96]
        t0 = max(0, day * 96 + int(np.argmax(seg)) - 4)
    else:
        t0 = int(g.integers(96, T - D))
    return Attack(family, s, t0, D, magnitude)
