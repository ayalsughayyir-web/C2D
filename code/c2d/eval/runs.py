"""Per-run folders ``runs/<run_id>/`` (brief §2): resolved config, commit, seed, versions, logs."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

from c2d.config import PREREG_PATH, RUNS_DIR, check_run_label, sha256_file

_WIN_GIT = r"C:\Program Files\Git\cmd\git.exe"
GIT = _WIN_GIT if Path(_WIN_GIT).exists() else (shutil.which("git") or "git")


def git_commit() -> str:
    try:
        out = subprocess.run([GIT, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run([GIT, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "UNKNOWN"


def versions() -> dict:
    return {d.metadata["Name"]: d.version for d in metadata.distributions()}


SOLVER_PACKAGES = ("cvxpy", "clarabel", "numpy", "scipy")


def solver_versions() -> dict:
    out = {}
    for p in SOLVER_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


class Run:
    def __init__(self, exp: str, label: str, config: dict):
        check_run_label(label, exp)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.id = f"{exp}_{label}_{stamp}"
        self.dir = RUNS_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"run_id": self.id, "experiment": exp, "run_label": label, "commit": git_commit(),
                     "started": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
                     "prereg_sha256": sha256_file(PREREG_PATH), "solver_versions": solver_versions(), "config": config}
        (self.dir / "packages.json").write_text(json.dumps(versions(), indent=1), encoding="utf-8")
        self._write()

    def _write(self) -> None:
        (self.dir / "run.json").write_text(json.dumps(self.meta, indent=1, default=str), encoding="utf-8")

    def log(self, msg: str) -> None:
        with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")

    def path(self, name: str) -> Path:
        return self.dir / name

    def finish(self, **extra) -> None:
        self.meta.update(extra)
        self.meta["finished"] = datetime.now().isoformat(timespec="seconds")
        self._write()
