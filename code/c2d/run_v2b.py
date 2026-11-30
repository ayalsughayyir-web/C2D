"""Entry point for the v2b experiments: ``python -m c2d.run_v2b --exp E10_lite --label confirmatory``.

E7 and E9 are dispatched by c2d.run_all; this module adds E10_lite and ablations_agents (the closed-loop `no_verifier` ablation)
and delegates the others, so that the run folder, the prereg gate (c2d.config.check_run_label through c2d.eval.runs.Run) and the
summary file are the same as for every other experiment. `--exp ALL` runs the v2b experiments in this order: E7, E9,
ablations_agents, E10_lite (E10-lite last and alone, because it measures time).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys

EXPS = ("E7", "E9", "ablations_agents", "E10_lite")


def run_exp(name: str, label: str) -> None:
    from c2d.config import load_prereg
    from c2d.eval.runs import Run

    if name in ("E7", "E9"):
        from c2d.run_all import run_exp as base
        base(name, label)
        return
    seeds = list(range(int(load_prereg()["statistics"]["seeds"])))
    run = Run(name, label, {"seeds": seeds})
    run.log(f"start {name}")
    if name == "ablations_agents":
        from c2d.exps import e5_no_verifier
        out = e5_no_verifier.run()
    elif name == "E10_lite":
        from c2d.exps import e10
        out = e10.run_e10()
    else:
        raise NotImplementedError(name)
    run.path("summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    run.finish()
    print("done", name, run.id)


def main(argv: list[str] | None = None) -> int:
    from c2d.config import check_run_label
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS) + ["ALL"])
    ap.add_argument("--label", default="dev")
    a = ap.parse_args(argv)
    check_run_label(a.label)
    os.environ["C2D_RUN_LABEL"] = a.label
    for e in (EXPS if a.exp == "ALL" else [a.exp]):
        run_exp(e, a.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
