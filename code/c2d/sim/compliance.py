"""Compliance and herding (brief §4.8): psi ~ U(v - band, v + band), clipped at 0.

psi > 1 is over-compliance (herding). Travel time delays arrival at the destination
(handled by ``simulate`` via the travel-slot matrix).
"""
from __future__ import annotations

import numpy as np


def draw_psi(g: np.random.Generator, v: float, band: float = 0.05) -> float:
    return float(max(0.0, g.uniform(v - band, v + band)))
