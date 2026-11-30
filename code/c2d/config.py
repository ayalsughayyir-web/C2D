"""Single source of parameters: loads ``prereg.yaml`` from the repository root.

The repository copy must stay byte-identical to ``LatexFiles/prereg/prereg.yaml``
(checked by ``tests/test_config.py``).
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = REPO_ROOT / "prereg.yaml"
LATEX_ROOT = REPO_ROOT.parent / "LatexFiles"
SHARED_PREREG_PATH = LATEX_ROOT / "prereg" / "prereg.yaml"
RESULTS_DIR = LATEX_ROOT / "results"
REPORTS_DIR = LATEX_ROOT / "reports"
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
RUNS_DIR = REPO_ROOT / "runs"

RUN_LABELS = ("dev", "confirmatory", "dev_v3", "confirmatory_v3")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_prereg() -> dict[str, Any]:
    with open(PREREG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get(path: str, default: Any = None) -> Any:
    """Dotted lookup, e.g. ``get("planner.epsilon")``."""
    node: Any = load_prereg()
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


EXP_COVERS = {"S": ("E1",), "E1E2": ("E1", "E2"), "E2_D2": ("E2",), "E3": ("E3",), "E3_trained": ("E3",),
              "E3_tsfm": ("E3",), "E3_eval": ("E3",), "E4": ("E4",), "E5_gamma_sweep": ("E5",)}


def run_label() -> str:
    """Label of the current run: set by ``c2d.run_all`` through the environment so that worker processes agree."""
    return os.environ.get("C2D_RUN_LABEL", "dev")


def frozen_experiments() -> set[str]:
    """Experiment ids whose stage is frozen (prereg ``meta.staged_freeze`` with a non-null ``frozen_at``)."""
    out: set[str] = set()
    for stage, info in (get("meta.staged_freeze") or {}).items():
        if (get("meta.frozen_at") or {}).get(stage):
            out |= {str(e) for e in info.get("scope", [])}
    return out


def check_run_label(label: str, exp: str | None = None) -> str:
    """Confirmatory runs are allowed only for experiments whose stage the authors have frozen."""
    if label not in RUN_LABELS:
        raise ValueError(f"run_label must be one of {RUN_LABELS}, got {label!r}")
    if label == "confirmatory":
        if get("meta.status") == "draft":
            raise RuntimeError("prereg.yaml is still a draft: confirmatory runs are not allowed")
        if exp is not None:
            covered = set(EXP_COVERS.get(exp, (exp,)))
            if not covered <= frozen_experiments():
                raise RuntimeError(f"experiment {exp} ({sorted(covered)}) is not in a frozen stage "
                                   f"(frozen: {sorted(frozen_experiments())})")
    if label == "confirmatory_v3":
        if get("meta.status") != "frozen-v3" or not (get("meta.frozen_at") or {}).get("v3"):
            raise RuntimeError("stage v3 is not frozen: confirmatory_v3 runs are not allowed")
        if exp is not None and exp not in {str(e) for e in (get("meta.staged_freeze.v3.scope") or [])}:
            raise RuntimeError(f"experiment {exp} is not in the v3 scope {get('meta.staged_freeze.v3.scope')}")
    return label
