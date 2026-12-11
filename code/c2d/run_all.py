"""Entry point. ``python -m c2d.run_all --gate G0`` regenerates every G0 output.

Experiments E1-E10 are added from G1 on. ``--label confirmatory`` is refused while
prereg.yaml is a draft (see ``c2d.config.check_run_label``).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import platform
import subprocess
import sys
from datetime import datetime, timedelta
from importlib import metadata

from c2d.config import RESULTS_DIR, check_run_label, sha256_file, PREREG_PATH
from c2d.data.common import write_json
from c2d.eval.runs import GIT


ALL_EXPS = ["S", "E1E2", "E2_D2", "E3", "E4", "E5", "E6", "E5_ablations", "E5_gamma_sweep", "E7", "E9", "ablations_agents", "E10_lite"]
V3_EXPS = ["E5_v3", "E6b_v3", "descriptives_v3", "E10_lite_v3"]


def _git_commit() -> str:
    try:
        return subprocess.run([GIT, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "UNKNOWN"


def _versions(pkgs: list[str]) -> dict:
    out = {}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def run_g0() -> None:
    from c2d.data import d1_gym, d2_calit2, d3_fukui
    from c2d.sim import calendar, prayer
    from hijridate import Hijri

    stamp = {"generated": datetime.now().isoformat(timespec="seconds"), "commit": _git_commit(),
             "run_label": "dev", "prereg_sha256": sha256_file(PREREG_PATH), "python": platform.python_version()}
    out = RESULTS_DIR / "data_audit"
    for mod in (d1_gym, d2_calit2, d3_fukui):
        res = mod.audit()
        res["_meta"] = stamp
        write_json(res, out / f"{res['dataset']}_audit.json")
        print("wrote", res["dataset"])

    cc = prayer.crosscheck(n_dates=30, seed=0)
    write_json({
        "_meta": stamp,
        "method": "Umm al-Qura: Fajr 18.5 deg; Isha = Maghrib + 90 min (+120 min in Ramadan); Asr standard (shadow factor 1)",
        "location": {"lat": prayer.MADINAH_LAT, "lon": prayer.MADINAH_LON, "source": prayer.COORD_SOURCE, "tz": "Asia/Riyadh"},
        "primary": {"library": "adhanpy", **_versions(["adhanpy"])},
        "crosscheck": {"library": "islamic-times", **_versions(["islamic-times"]), "elevation_m": 0},
        "excluded": {"library": "praytimes", **_versions(["praytimes"]),
                     "reason": "PrayTimes('Makkah') runs with Jafari settings (Fajr 16, Maghrib 4 deg); minute-based Isha = Maghrib minus interval (praytimes.py:318)"},
        "n_dates": len(cc.dates), "seed": 0, "date_range": "2024-01-01..2028-12-31",
        "dates": [d.isoformat() for d in cc.dates],
        "max_abs_diff_min_per_event": cc.max_abs_diff_min,
        "max_abs_diff_min_overall": cc.overall_max_min,
        "worst_case": {"date": cc.worst[0], "event": cc.worst[1], "minutes": cc.worst[2]},
        "diagnostic_adhanpy_unrounded_max_abs_diff_min_per_event": cc.unrounded_max_abs_diff_min,
        "diagnostic_adhanpy_unrounded_max_abs_diff_min_overall": cc.unrounded_overall_max_min,
        "criterion": "agree within 2 min (brief 4.1)",
        "pass_as_published": cc.pass_2min,
        "pass_unrounded": cc.unrounded_overall_max_min <= 2.0,
    }, RESULTS_DIR / "S_calendar" / "prayer_crosscheck.json")
    print("wrote prayer cross-check")

    r1448 = Hijri(1448, 9, 1).to_gregorian()
    cands = {
        "W1_ramadan_in_train_hajj_in_test": r1448 - timedelta(days=10),
        "W2_ramadan_spans_train_val_test": r1448 - timedelta(days=55),
        "W3_ramadan_only_in_test": r1448 - timedelta(days=85),
    }
    write_json({
        "_meta": stamp,
        "note": "Proposal only; the authors choose at G1. Splits: train days 0-59, val 60-79, test 80-119.",
        "ramadan_1448_first_day": r1448.isoformat(),
        "candidates": {k: calendar.window_summary(v) for k, v in cands.items()},
    }, RESULTS_DIR / "S_calendar" / "window_candidates.json")
    print("wrote window candidates")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["G0", "G1", "G2", "G2c", "G3", "ALL", "V3"])
    ap.add_argument("--exp")
    ap.add_argument("--label", default="dev")
    a = ap.parse_args(argv)
    check_run_label(a.label)
    os.environ["C2D_RUN_LABEL"] = a.label
    if a.gate == "G0":
        run_g0()
        return 0
    if a.gate is None and a.exp is None:
        a.gate = "ALL"
    exps = {"G1": ["S", "E1E2", "E2_D2"], "G2": ["E1E2", "E2_D2", "E3", "E4"],
            "G2c": ["S", "E1E2", "E2_D2", "E3", "E4"], "G3": ["E5", "E6"], "ALL": ALL_EXPS, "V3": V3_EXPS}.get(a.gate, [a.exp] if a.exp else [])
    if a.label in ("confirmatory_v3", "dev_v3") and a.gate == "ALL":
        raise SystemExit("--gate ALL is the v2 pipeline; use --gate V3 for stage v3")
    if not exps:
        ap.print_help()
        return 1
    for e in exps:
        run_exp(e, a.label)
    if a.gate == "V3" and a.label == "confirmatory_v3":
        from c2d.eval import claims
        print("claims written:", claims.write())
    if a.gate == "ALL" and a.label == "confirmatory":
        from c2d.eval import claims
        from c2d.exps import e9_rescore
        print("E9 re-score:", e9_rescore.run())
        print("claims written:", claims.write())
    return 0


def run_exp(name: str, label: str) -> None:
    from c2d.eval.runs import Run
    from c2d.config import load_prereg

    seeds = list(range(int(load_prereg()["statistics"]["seeds"])))
    if name in V3_EXPS:
        seeds = list(range(200, 230)) if label == "confirmatory_v3" else None
    run = Run(name, label, {"seeds": seeds})
    run.log(f"start {name}")
    if name == "S":
        from c2d.exps import s_validation
        out = s_validation.run(seeds)
    elif name == "E1E2":
        from c2d.exps import e1e2
        out = e1e2.run(seeds)
    elif name == "E2_D2":
        from c2d.exps import e2_d2
        out = e2_d2.run()
    elif name in ("E3", "E3_trained", "E3_tsfm", "E3_eval"):
        from c2d.exps import e3
        out = e3.run(stage={"E3": "all", "E3_trained": "trained", "E3_tsfm": "tsfm", "E3_eval": "eval"}[name])
    elif name == "E4":
        from c2d.exps import e4
        out = e4.run()
    elif name == "E5":
        from c2d.exps import e5
        out = e5.run()
    elif name == "E6":
        from c2d.exps import e6
        out = e6.run()
    elif name == "E7":
        from c2d.exps import e7_e9
        out = e7_e9.run_e7()
    elif name == "E9":
        from c2d.exps import e7_e9
        out = e7_e9.run_e9()
    elif name == "E5_ablations":
        from c2d.exps import e5
        out = e5.ablations()
    elif name in ("G6_diag_val_W2", "G6_diag_val_W0"):
        from c2d.exps import g6_diagnosis
        out = g6_diagnosis.run(name.removeprefix("G6_diag_"))
    elif name in ("G6_patchA3_val_W2", "G6_patchA3_val_W0"):
        from c2d.exps import g6_diagnosis
        out = g6_diagnosis.patch_variants(name.removeprefix("G6_patchA3_"), ["A3_eligibility_by_row"])
    elif name.startswith("G6_phaseB_"):
        from c2d.exps import g6_b3, g6_phaseb, g6_phaseb_analysis
        kind, _, setting = name.removeprefix("G6_phaseB_").partition("_")
        if kind == "analysis":
            out = g6_phaseb_analysis.finalize()
        elif kind == "grid":
            if not g6_phaseb.DIP_NULL_FILE.exists():
                g6_phaseb.make_null()
            out = g6_phaseb.run(setting)
        elif kind == "alpha":
            out = g6_phaseb.run(setting, names=["HC_PF@a0.5"], append=True, file="episodes_alpha05.csv")
        elif kind == "detect":
            out = g6_b3.run_detection(setting, n_rep=3)
        elif kind == "b3loop":
            out = g6_b3.run_loop(setting, "HC_PF", 7.0)
        else:
            raise NotImplementedError(name)
    elif name == "E5_v3":
        from c2d.exps import e5_v3
        out = e5_v3.run()
    elif name == "E6b_v3":
        from c2d.exps import e6b_v3
        out = e6b_v3.run()
    elif name == "descriptives_v3":
        from c2d.exps import descriptives_v3
        out = descriptives_v3.run()
    elif name == "E10_lite_v3":
        from c2d.exps import e10
        out = e10.run_e10_v3()
    elif name == "E5_gamma_sweep":
        from c2d.exps import e5_gamma_sweep
        out = e5_gamma_sweep.run()
    elif name == "ablations_agents":
        from c2d.exps import e5_no_verifier
        out = e5_no_verifier.run()
    elif name == "E10_lite":
        from c2d.exps import e10
        out = e10.run_e10()
    else:
        raise NotImplementedError(name)
    import json
    run.path("summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    run.finish()
    print("done", name, run.id)


if __name__ == "__main__":
    sys.exit(main())
