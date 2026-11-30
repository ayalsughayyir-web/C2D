"""Named, reproducible random streams: ``rng(seed, "arrivals", "A")``.

Each (seed, name...) pair maps to an independent ``numpy.random.Generator`` via
``SeedSequence([seed, crc32(name), ...])``, so adding a new component never
changes the draws of an existing one.
"""
from __future__ import annotations

import hashlib
import zlib

import numpy as np


def rng(seed: int, *names: str | int) -> np.random.Generator:
    keys = [int(seed)] + [zlib.crc32(str(n).encode()) for n in names]
    return np.random.default_rng(np.random.SeedSequence(keys))


def array_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
