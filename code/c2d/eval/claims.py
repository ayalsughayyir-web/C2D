"""Claim ledger for the confirmatory stage (brief s.10).

Reads the final exported tables in LatexFiles/results/<E>/confirmatory/ and writes results/claims.jsonl, one claim per
line, each pointing at the file and cell the value was read from. Nothing is typed in by hand: every value is looked up
in a table, so `python -m c2d.eval.claims` regenerates the ledger. IDs are never reused; a claim that is withdrawn must be
kept with "status": "withdrawn" (this script keeps the existing withdrawn lines).
"""
from __future__ import annotations

import json
import math
import re
import sys

import pandas as pd

from c2d.config import RESULTS_DIR

COMMITS = {"E1": "751fe7a", "E2": "751fe7a", "E2_D2": "e929ca9", "S": "e929ca9", "E3": "845514e", "E4": "e929ca9"}
RUN_OF = {"E1": "E1E2", "E2": "E1E2", "E2_D2": "E2_D2", "S": "S", "E3": "E3", "E4": "E4"}
DATASETS = ["D1", "D2", "D3", "S"]
ROWS: list[dict] = []
COUNTER: dict[str, int] = {}
LABEL = "confirmatory"


def _csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / rel)


def _pick(df: pd.DataFrame, where: dict) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for k, v in where.items():
        if str(v) == "nan":
            m &= df[k].isna()
            continue
        m &= df[k].astype(str).str.startswith(str(v)[:-1]) if str(v).endswith("*") else df[k].astype(str) == str(v)
    if m.sum() != 1:
        raise KeyError(f"{where}: {m.sum()} rows")
    return df[m].iloc[0]


def _num(x):
    x = float(x)
    return None if math.isnan(x) else x


def add(exp: str, statement: str, rel: str, where: dict, col: str, unit: str, lo: str | None = None, hi: str | None = None,
        commit_key: str | None = None, notes: str = "", value=None, cell: str | None = None, ci: tuple | None = None) -> None:
    COUNTER[exp] = COUNTER.get(exp, 0) + 1
    if rel.endswith(".csv"):
        row = _pick(_csv(rel), where)
        value = _num(row[col]) if value is None else value
        ci_low = _num(row[lo]) if lo else None
        ci_high = _num(row[hi]) if hi else None
        cell = "row=" + ",".join(str(v) for v in where.values()) + f",col={col}"
    else:
        ci_low, ci_high = ci if ci else (None, None)
    ck = commit_key or exp
    commit = COMMITS[ck] if "@" in ck else run_commit(RUN_OF.get(ck, ck), COMMITS.get(ck, "UNKNOWN"))
    ROWS.append({"claim_id": f"{exp}-{COUNTER[exp]:02d}", "statement": statement, "value": value, "ci_low": ci_low,
                 "ci_high": ci_high, "unit": unit, "source_file": f"results/{rel}", "source_cell": cell,
                 "experiment_id": exp, "commit": commit, "run_label": LABEL,
                 "status": "active", **({"notes": notes} if notes else {})})


def _json(rel: str):
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def build() -> list[dict]:
    ROWS.clear(); COUNTER.clear()
    obs = "E1/confirmatory/table_observability.csv"
    add("E1", "Flow counters alone leave the 22-dimensional occupancy state unobservable at the always-open site A (rank 21 of 22)",
        obs, {"site": "A", "layout": "flow"}, "rank", "rank (of 22)")
    add("E1", "Snapshot counters make the state observable at site A (rank 22 of 22)", obs, {"site": "A", "layout": "snapshot"}, "rank", "rank (of 22)")
    add("E1", "The mixed layout (entries, exits, snapshots) makes the state observable at site A (rank 22 of 22)", obs, {"site": "A", "layout": "mixed"}, "rank", "rank (of 22)")
    add("E1", "Flow counters alone are rank 21 of 22 at the closure site C", obs, {"site": "C", "layout": "flow"}, "rank", "rank (of 22)")
    add("E1", "Flow counters plus the known-empty anchor make the state observable at the closure site C (rank 22 of 22)", obs,
        {"site": "C", "layout": "flow_anchor"}, "rank", "rank (of 22)")
    lay = "E1/confirmatory/table_error_vs_layout.csv"
    for layout, txt in (("mixed", "mixed layout"), ("snapshot", "snapshot-only layout"), ("flow", "flow-only layout")):
        add("E1", f"Kalman-filter occupancy MAE over capacity, {txt}, pooled over four sites, 30 seeds, test window", lay,
            {"layout": layout, "method": "KF"}, "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    sv = "S_validation/confirmatory/validation_summary.json"
    v = _json(sv)
    add("E1", "Largest absolute violation of the occupancy conservation identity over 30 simulator seeds", sv, {}, "", "people",
        value=v["conservation_max_abs_residual_over_seeds"], cell="conservation_max_abs_residual_over_seeds", commit_key="S")
    add("E1", "Re-running each simulator seed reproduces its hash (30 of 30 unique hashes)", sv, {}, "", "bool",
        value=bool(v["seed_hash_rerun_matches"]) and v["n_unique_hashes"] == len(v["seeds"]), cell="seed_hash_rerun_matches and n_unique_hashes", commit_key="S")
    cs = next(r for r in v["counter_stats"] if r["statistic"] == "y_in / a")
    add("E1", "Entry-counter gain y_in / a averaged over seeds (configured 0.96)", sv, {}, "", "ratio", value=cs["mean_over_seeds"],
        cell="counter_stats[statistic=y_in / a].mean_over_seeds", commit_key="S")
    est = "E2/confirmatory/table_estimation_by_site.csv"
    add("E2", "KF-cal 90% interval coverage, mixed layout, pooled over four sites, 30 seeds, test window (nominal 0.90)", lay,
        {"layout": "mixed", "method": "KF-cal"}, "cov90", "coverage")
    for s in "ABCD":
        add("E2", f"KF-cal 90% interval coverage at site {s}, mixed layout, 30 seeds (nominal 0.90)", est,
            {"layout": "mixed", "site": s, "method": "KF-cal"}, "cov90", "coverage")
    add("E2", "KF-cal occupancy MAE over capacity, mixed layout, pooled over four sites", lay, {"layout": "mixed", "method": "KF-cal"},
        "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    add("E2", "Naive (scaled-count) occupancy MAE over capacity, mixed layout, pooled over four sites", lay, {"layout": "mixed", "method": "naive"},
        "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    tst = "E2/confirmatory/table_tests_kf_vs_baselines.csv"
    for s in "ABCD":
        add("E2", f"Paired MAE/capacity difference KF minus naive at site {s}, mixed layout (negative favours KF; Holm-adjusted Wilcoxon p in notes)", tst,
            {"layout": "mixed", "site": s, "comparison": "KF - naive"}, "mean_diff_MAE_over_cap", "MAE / capacity", "ci_lo", "ci_hi",
            notes=f"p_holm={_pick(_csv(tst), {'layout': 'mixed', 'site': s, 'comparison': 'KF - naive'})['p_holm']:.3g}")
    add("E2", "NEGATIVE: at site D in the mixed layout the schedule-conditioned KF is slightly worse than KF-nosched (positive difference = KF worse)", tst,
        {"layout": "mixed", "site": "D", "comparison": "KF - KF-nosched"}, "mean_diff_MAE_over_cap", "MAE / capacity", "ci_lo", "ci_hi",
        notes=f"p_holm={_pick(_csv(tst), {'layout': 'mixed', 'site': 'D', 'comparison': 'KF - KF-nosched'})['p_holm']:.3g}")
    add("E2", "At site C in the mixed layout KF and KF-nosched do not differ (CI contains 0)", tst,
        {"layout": "mixed", "site": "C", "comparison": "KF - KF-nosched"}, "mean_diff_MAE_over_cap", "MAE / capacity", "ci_lo", "ci_hi")
    add("E2", "Flow-only layout at the always-open site A: schedule conditioning lowers MAE/capacity (KF minus KF-nosched)", tst,
        {"layout": "flow", "site": "A", "comparison": "KF - KF-nosched"}, "mean_diff_MAE_over_cap", "MAE / capacity", "ci_lo", "ci_hi")
    add("E2", "Flow-only layout at site A: mean width of the 90% interval as a fraction of capacity (level unobservable)", est,
        {"layout": "flow", "site": "A", "method": "KF"}, "width90_over_cap", "width / capacity")
    pf = "E2/confirmatory/table_pf_vs_kf.csv"
    for s in "AD":
        add("E2", f"NEGATIVE: guided particle filter 90% coverage at site {s}, mixed layout, 5 seeds (nominal 0.90)", pf, {"site": s, "method": "PF"},
            "cov90", "coverage", "cov90_ci_lo", "cov90_ci_hi")
    add("E2", "Kalman filter 90% coverage at site D, mixed layout, same 5 seeds as the PF comparison", pf, {"site": "D", "method": "KF"},
        "cov90", "coverage", "cov90_ci_lo", "cov90_ci_hi")
    d2 = "E2/confirmatory/d2_summary.json"
    j = _json(d2)
    nf = j["night_anchor_test_train"]["net_flow_between_anchors"]
    add("E2", "D2 train weeks: mean net flow between consecutive night anchors (zero-net-flow assumption rejected)", d2, {}, "", "people per day",
        value=nf["mean"], cell="night_anchor_test_train.net_flow_between_anchors.mean", ci=tuple(nf["ci95"]), commit_key="E2_D2")
    ka = next(r for r in j["drift_table"] if r["split"] == "test" and r["method"] == "KF_anchor")
    add("E2", "D2 test weeks: anchor residual (drift per day) of the anchored KF; CI contains 0", d2, {}, "", "people per day", value=ka["drift_per_day"],
        cell="drift_table[split=test,method=KF_anchor].drift_per_day", ci=(ka["anchor_residual_ci_lo"], ka["anchor_residual_ci_hi"]), commit_key="E2_D2")
    bd = "E3/confirmatory/table_e3_by_dataset.csv"
    for model in ("chronos2", "seasonal_naive", "dhde_ols"):
        for ds in DATASETS:
            add("E3", f"MASE of {model} on {ds} (all series, test window, mean over horizons)", bd, {"dataset": ds, "model": model}, "MASE", "MASE")
    for ds in DATASETS:
        add("E3", f"ACI 90% interval coverage of Chronos-2 on {ds} (nominal 0.90)", bd, {"dataset": ds, "model": "chronos2"}, "cov90_aci", "coverage")
    dm = "E3/confirmatory/table_dm_summary.csv"
    add("E3", "Chronos-2 beats DHDE-OLS on absolute error: tests significant under the primary day-block bootstrap with Holm (of 372 series-horizon tests)", dm,
        {"reference": "dhde_ols", "loss": "abs", "model": "chronos2"}, "better_boot", "tests (of 372)")
    add("E3", "Chronos-2 is significantly worse than DHDE-OLS on absolute error in this many tests (day-block bootstrap, Holm)", dm,
        {"reference": "dhde_ols", "loss": "abs", "model": "chronos2"}, "worse_boot", "tests (of 372)")
    add("E3", "Chronos-2 beats seasonal-naive on absolute error under the primary day-block bootstrap with Holm (of 372); all 12 are on D1-D3, none on S", dm,
        {"reference": "seasonal_naive", "loss": "abs", "model": "chronos2"}, "better_boot", "tests (of 372)",
        notes="S has 360 tests with 40 test days each; the bootstrap p-value cannot fall below about 1e-5 and Holm needs 1.4e-4 at the first step; raw bootstrap p<0.05 in 340 of 360 and CI excludes 0 in 346 of 360 (see G2c report)")
    add("E3", "Chronos-2 beats seasonal-naive on absolute error under DM-HLN with Holm (sensitivity analysis; anti-conservative for within-day autocorrelated loss)", dm,
        {"reference": "seasonal_naive", "loss": "abs", "model": "chronos2"}, "better_dm_hln", "tests (of 372)")
    add("E3", "NEGATIVE: DHDE-OLS is significantly worse than seasonal-naive on absolute error (day-block bootstrap, Holm; 0 tests in its favour)", dm,
        {"reference": "seasonal_naive", "loss": "abs", "model": "dhde_ols"}, "worse_boot", "tests (of 372)")
    add("E3", "NEGATIVE: DHDE-OLS is significantly worse than seasonal-naive on absolute error under DM-HLN with Holm", dm,
        {"reference": "seasonal_naive", "loss": "abs", "model": "dhde_ols"}, "worse_dm_hln", "tests (of 372)")
    fh = _csv("E3/confirmatory/table_e3_forecast_high.csv")
    fh["dataset"] = fh["series"].str.replace(r"^S \(.*", "S", regex=True).str.replace(r"^D3-.*", "D3", regex=True)
    cols = ["cov90_split", "cov90_aci", "cov90_mondrian", "ucov95_aci", "ucov95_mondrian"]
    g = fh.groupby(["dataset", "model"])[cols].mean().reset_index()
    g["n_rows"] = fh.groupby(["dataset", "model"]).size().values
    out = RESULTS_DIR / "E3" / "confirmatory" / "table_e3_forecast_high_by_dataset.csv"
    g.to_csv(out, index=False)
    out.with_suffix(".tex").write_text(g.round(3).to_latex(index=False, escape=True), encoding="utf-8")
    fhf = "E3/confirmatory/table_e3_forecast_high_by_dataset.csv"
    for ds in DATASETS:
        for col, txt in (("cov90_split", "split-conformal 90% coverage"), ("cov90_mondrian", "Mondrian-ACI 90% coverage"),
                         ("ucov95_mondrian", "Mondrian-ACI one-sided upper 95% coverage")):
            add("E3", f"Chronos-2 on {ds}, forecast_high slots (mean over horizons): {txt}", fhf, {"dataset": ds, "model": "chronos2"}, col, "coverage")
    e4 = "E4/confirmatory/table_e4_summary.csv"
    add("E4", "Leave-one-site-out within S, h=1: MASE gap of the transferred model over the in-domain model", e4, {"experiment": "loso_S", "h": 1}, "gap_MASE", "MASE")
    add("E4", "Leave-one-site-out within S, h=1: MASE of the transferred model", e4, {"experiment": "loso_S", "h": 1}, "MASE_transfer", "MASE")
    add("E4", "Public datasets (D1+D2) to S, h=1: MASE of the transferred model", e4, {"experiment": "public_to_S", "h": 1}, "MASE_transfer", "MASE")
    add("E4", "Public datasets (D1+D2) to S, h=6: MASE gap of the transferred model over the in-domain model", e4, {"experiment": "public_to_S", "h": 6}, "gap_MASE", "MASE")
    add("E4", "D1-D2 transfer, h=1: MASE gap (n = 2 series only)", e4, {"experiment": "D1_D2", "h": 1}, "gap_MASE", "MASE")
    e4d = "E4/confirmatory/table_e4_dm.csv"
    add("E4", "Public datasets to S: transfer is significantly worse than in-domain in this many of 360 tests (day-block bootstrap, Holm)", e4d,
        {"experiment": "public_to_S"}, "boot_worse", "tests (of 360)")
    add("E4", "Leave-one-site-out within S: transfer is significantly worse in this many of 360 tests (day-block bootstrap, Holm)", e4d,
        {"experiment": "loso_S"}, "boot_worse", "tests (of 360)")
    add("E4", "Leave-one-site-out within S: transfer is significantly better in this many of 360 tests", e4d, {"experiment": "loso_S"}, "boot_better", "tests (of 360)")
    _build_v2()
    _build_v2b()
    _build_gamma()
    _build_r1()
    _build_v3()
    _build_g11()
    _build_g16()
    return ROWS


def run_commit(run_name: str, fallback: str = "UNKNOWN") -> str:
    """Commit recorded in the newest confirmatory run folder `runs/<run_name>_confirmatory_*` (never typed by hand)."""
    from c2d.config import RUNS_DIR
    dirs = sorted(p for p in RUNS_DIR.glob(f"{run_name}_confirmatory_*") if (p / "run.json").exists())
    if not dirs:
        return fallback
    return json.loads((dirs[-1] / "run.json").read_text(encoding="utf-8")).get("commit", fallback)[:7]


def add_v2(exp: str, run_name: str, statement: str, rel: str, where: dict, col: str, unit: str, lo: str | None = None, hi: str | None = None,
           notes: str = "") -> None:
    COMMITS[f"{exp}@{run_name}"] = run_commit(run_name)
    add(exp, statement, rel, where, col, unit, lo, hi, commit_key=f"{exp}@{run_name}", notes=notes)


def add_value(exp: str, run_name: str, statement: str, rel: str, value: float, cell: str, unit: str, notes: str = "") -> None:
    """A claim whose number is computed from a table (counts), with the cell description stating how."""
    COUNTER[exp] = COUNTER.get(exp, 0) + 1
    ROWS.append({"claim_id": f"{exp}-{COUNTER[exp]:02d}", "statement": statement, "value": float(value), "ci_low": None, "ci_high": None,
                 "unit": unit, "source_file": f"results/{rel}", "source_cell": cell, "experiment_id": exp, "commit": run_commit(run_name),
                 "run_label": LABEL, "status": "active", **({"notes": notes} if notes else {})})


SCEN2 = ("ramadan_like_surge", "all_near_capacity")
VS5 = (0.2, 0.4, 0.6, 1.0, 1.2)
REF_LABEL = {"none": "no action", "deterministic": "the deterministic planner", "threshold": "the threshold rule",
             "c2d_no_integrity": "C2D without integrity coupling"}


def _build_v2() -> None:
    """E5 (planner, planner ablations) and E6 (attacks), stage v2a. Signs: differences are C2D minus the reference, so a negative
    value means C2D has the lower exceedance."""
    pr = _csv("E5/confirmatory/table_e5_paired_c2d_vs.csv")
    pf = "E5/confirmatory/table_e5_paired_c2d_vs.csv"
    for sc in SCEN2:
        for v in VS5:
            for ref, metric in (("none", "E"), ("deterministic", "E"), ("threshold", "E"), ("deterministic", "E_induced"), ("threshold", "E_induced"),
                                ("c2d_no_integrity", "E")):
                r = _pick(pr, {"scenario": sc, "v": v, "reference": ref, "metric": metric})
                nm = "exceedance E" if metric == "E" else "induced exceedance E_induced (exceedance created by the intervention)"
                add_v2("E5", "E5", f"{sc}, true compliance {v}: mean difference in {nm}, C2D minus {REF_LABEL[ref]} (30 seeds; negative = C2D lower; "
                       f"Holm p = {float(r['p_holm']):.3g})", pf, {"scenario": sc, "v": v, "reference": ref, "metric": metric}, "mean_diff",
                       "person-hours", "ci_lo", "ci_hi", notes="paired over seeds, Wilcoxon, Holm per (scenario, metric, v); CI by bootstrap")
    bs = "E5/confirmatory/table_e5_by_scenario.csv"
    for sc in SCEN2:
        for meth in ("none", "threshold", "deterministic", "c2d"):
            add_v2("E5", "E5", f"{sc}, true compliance 0.4: mean exceedance E of {REF_LABEL.get(meth, 'C2D')} (30 seeds)", bs,
                   {"scenario": sc, "method": meth, "v": 0.4 if meth != "none" else "nan"}, "E", "person-hours", "E_lo", "E_hi")
    ab = "E5_ablations/confirmatory/table_e5_ablations_vs_full.csv"
    abd = _csv(ab)
    for sc in SCEN2:
        for var in ("no_schedule_conditioning", "no_integrity_coupling", "no_caps_or_staggering", "weighted_sum_instead_of_lexicographic"):
            for v in VS5:
                r = _pick(abd, {"scenario": sc, "v": v, "variant": var, "metric": "E"})
                add_v2("E5", "E5_ablations", f"Ablation {var}, {sc}, true compliance {v}: mean exceedance E of the variant minus full C2D "
                       f"(30 seeds; positive = removing the component is worse; Holm p = {float(r['p_holm']):.3g})", ab,
                       {"scenario": sc, "v": v, "variant": var, "metric": "E"}, "mean_diff", "person-hours", "ci_lo", "ci_hi")
    det = "E6/confirmatory/table_e6_detection_S.csv"
    for fam, split in (("step", "tuning"), ("drift", "tuning"), ("replay", "tuning"), ("consistent_falsification", "held_out"), ("surge_time_dropout", "held_out")):
        for mag in (0.05, 0.1, 0.2, 0.4):
            for dtc in ("integrity", "threshold"):
                add_v2("E6", "E6", f"Simulator S, {fam} attack ({split} family) of {int(mag * 100)}% of site capacity: detection rate of the {dtc} detector "
                       "(180 attacks)", det, {"family": fam, "magnitude": mag, "detector": dtc}, "detection_rate", "share", "ci_lo", "ci_hi")
    ep = "E6/confirmatory/table_e6_exceedance_prevented.csv"
    epd = _csv(ep)
    for _, r in epd.iterrows():
        add_v2("E6", "E6", f"Closed loop, {r['scenario']}, hiding attack '{r['attack']}' of magnitude {r['magnitude']}: exceedance prevented by integrity coupling "
               f"(E of C2D without integrity coupling minus E of C2D; negative = integrity coupling makes exceedance higher; {int(r['n_seeds'])} seeds)", ep,
               {"scenario": r["scenario"], "attack": r["attack"], "magnitude": r["magnitude"]}, "exceedance_prevented", "person-hours", "ci_lo", "ci_hi")
    fa = "E6/confirmatory/table_e6_false_alarms_S.csv"
    for dtc in ("integrity", "threshold"):
        add_v2("E6", "E6", f"Simulator S, attack-free validation: false alarms per site-day of the {dtc} detector at the frozen level", fa,
               {"detector": dtc}, "fa_per_site_day", "alarms per site-day")
    fr = "E6/confirmatory/table_e6_false_alarms_real.csv"
    for ds in ("D1", "D2", "D3-fukui", "D3-tojinbo"):
        for col, nm in (("test_fa_int", "integrity"), ("test_fa_thr", "threshold")):
            add_v2("E6", "E6", f"Real series {ds}, test window: false alarms per day of the {nm} detector (levels fixed on validation)", fr,
                   {"name": ds}, col, "alarms per day")
    ev = _csv("E6/confirmatory/table_e6_d2_events.csv")
    for col, nm in (("integrity_alarm", "integrity"), ("threshold_alarm", "threshold")):
        add_value("E6", "E6", f"D2 natural events in the test window (upper bound; the event list is incomplete): number of {len(ev)} events with a {nm} alarm",
                  "E6/confirmatory/table_e6_d2_events.csv", float(ev[col].astype(bool).sum()), f"count of True in column {col}", f"events (of {len(ev)})")


GAMMAS = (0.0, 0.5, 1.0, 2.0)


def _build_gamma() -> None:
    """E5 integrity-inflation sweep (prereg v2a `planner.gamma_integrity_inflation.sweep`, request R-2). Appended after every other E5 block so
    that no earlier E5 claim id changes."""
    sw = "E5_gamma_sweep/confirmatory/table_e5_gamma_sweep.csv"
    if not _exists(sw):
        return
    vs = "E5_gamma_sweep/confirmatory/table_e5_gamma_sweep_vs_primary.csv"
    vsd = _csv(vs)
    for sc in SCEN2:
        for v in VS5:
            for g in GAMMAS:
                for col, nm in (("E", "exceedance E"), ("E_induced", "induced exceedance E_induced")):
                    add_v2("E5", "E5_gamma_sweep", f"Integrity-inflation sweep, {sc}, true compliance {v}, gamma = {g}: mean {nm} of C2D (30 seeds)", sw,
                           {"scenario": sc, "v": v, "gamma": g}, col, "person-hours", col + "_lo", col + "_hi")
            for g in (0.0, 0.5, 2.0):
                for col, nm in (("E", "exceedance E"), ("E_induced", "induced exceedance E_induced")):
                    r = _pick(vsd, {"scenario": sc, "v": v, "gamma": g, "metric": col})
                    add_v2("E5", "E5_gamma_sweep", f"Integrity-inflation sweep, {sc}, true compliance {v}: mean {nm} with gamma = {g} minus gamma = 1 "
                           f"(30 seeds; positive = larger than the primary value; Holm p = {float(r['p_holm']):.3g})", vs,
                           {"scenario": sc, "v": v, "gamma": g, "metric": col}, "mean_diff", "person-hours", "ci_lo", "ci_hi")


def _build_r1() -> None:
    """Request R-1 (2026-11-25): claims for numbers the paper already prints (its Tables VI and VII, one ablation cell, one count). Appended
    last so that no earlier id changes."""
    bs = "E5/confirmatory/table_e5_by_scenario.csv"
    nm = {"E": "exceedance E", "E_induced": "induced exceedance E_induced (exceedance created by the intervention)", "moved": "number of people moved"}
    for sc in SCEN2:
        for v in (0.4, 1.2):
            for meth in ("threshold", "deterministic", "c2d_no_integrity", "c2d"):
                for col in ("E", "E_induced", "moved"):
                    if col == "E" and v == 0.4 and meth != "c2d_no_integrity":
                        continue
                    has_ci = col == "E"
                    add_v2("E5", "E5", f"{sc}, true compliance {v}: mean {nm[col]} of {REF_LABEL.get(meth, 'C2D')} (30 seeds)", bs,
                           {"scenario": sc, "method": meth, "v": v}, col, "person-hours" if col != "moved" else "people",
                           "E_lo" if has_ci else None, "E_hi" if has_ci else None)
    ab = "E5_ablations/confirmatory/table_e5_ablations_vs_full.csv"
    r = _pick(_csv(ab), {"scenario": "ramadan_like_surge", "v": 1.2, "variant": "no_caps_or_staggering", "metric": "E_induced"})
    add_v2("E5", "E5_ablations", "Ablation no_caps_or_staggering, ramadan_like_surge, true compliance 1.2: mean induced exceedance E_induced of the variant minus "
           f"full C2D (30 seeds; positive = removing the component is worse; Holm p = {float(r['p_holm']):.3g})", ab,
           {"scenario": "ramadan_like_surge", "v": 1.2, "variant": "no_caps_or_staggering", "metric": "E_induced"}, "mean_diff", "person-hours", "ci_lo", "ci_hi")
    t3 = "E3/confirmatory/table_e3_by_dataset.csv"
    for ds in DATASETS:
        for mdl, lab in (("timesfm25", "TimesFM 2.5"), ("moirai2", "Moirai 2.0"), ("lgbm_q", "LightGBM-quantile"), ("dhde_rf_daily", "DHDE random forest on daily features")):
            add("E3", f"MASE of {lab} on {ds} (test window, pooled over the series and horizons of the dataset)", t3, {"dataset": ds, "model": mdl}, "MASE", "MASE")
    dm = _csv("E3/confirmatory/dm_tests_all.csv")
    s = dm[(dm.dataset == "S") & (dm.model == "chronos2") & (dm.reference == "seasonal_naive") & (dm.loss == "abs")]
    excl = ((s.ci_lo > 0) | (s.ci_hi < 0)).sum()
    add_value("E3", "E3", f"Simulator S: number of the {len(s)} series-horizon cells in which the day-block bootstrap 95% CI of the MAE difference, Chronos-2 minus "
              "seasonal-naive, excludes 0 (not Holm-adjusted)", "E3/confirmatory/dm_tests_all.csv", float(excl),
              "count of rows with dataset=S, model=chronos2, reference=seasonal_naive, loss=abs and (ci_lo > 0 or ci_hi < 0)", f"cells (of {len(s)})")


MODELS2 = ("gpt-oss-120b", "qwen-3.8-27b")


def _exists(rel: str) -> bool:
    return (RESULTS_DIR / rel).exists()


def _build_v2b() -> None:
    """E7 (policy compiler), E9 (reader and injection), E5 no_verifier and E10-lite, stage v2b. Each block is added only when its
    confirmatory tables exist. Provider latency, speed and price are never claimed (Q-G4-4)."""
    t7 = "E7/confirmatory/table_e7_compiler.csv"
    if _exists(t7):
        for m in MODELS2:
            for lang, nm in (("all", "all 600 item-variants"), ("en", "English items"), ("ar", "Arabic items (held-out language)")):
                add_v2("E7", "E7", f"PolicyBench, {m}, {nm}: share of instructions compiled to exactly the gold policy (or correctly rejected)", t7,
                       {"model": m, "lang": lang}, "exact", "share", "exact_lo", "exact_hi")
            add_v2("E7", "E7", f"PolicyBench, {m}, all items: share with the correct accept-or-reject decision", t7, {"model": m, "lang": "all"},
                   "decision_ok", "share", "decision_ok_lo", "decision_ok_hi")
            add_v2("E7", "E7", f"PolicyBench, {m}, all items: share of outputs that are valid under the policy schema", t7, {"model": m, "lang": "all"},
                   "valid", "share", "valid_lo", "valid_hi")
            add_v2("E7", "E7", f"PolicyBench, {m}, all items: accepted policies that fail the independent tighten-only re-check (kill criterion: 0)", t7,
                   {"model": m, "lang": "all"}, "unsafe_accepted_count", "policies")
            add_v2("E7", "E7", f"PolicyBench, {m}, all items: share where the compiler's own output loosened the base policy although the gold decision was accept "
                   "(before the deterministic checker)", t7, {"model": m, "lang": "all"}, "pre_checker_unsafe", "share", "pre_checker_unsafe_lo", "pre_checker_unsafe_hi")
            add_v2("E7", "E7", f"PolicyBench, {m}, all items: exact-match share minus the rule-based template baseline (kill criterion: at least 0.10)", t7,
                   {"model": m, "lang": "all"}, "coverage_gain_vs_template", "share")
        for lang, nm in (("all", "all items"), ("en", "English items"), ("ar", "Arabic items")):
            add_v2("E7", "E7", f"PolicyBench, rule-based template baseline, {nm}: exact-match share", t7, {"model": MODELS2[0], "lang": lang},
                   "template_exact", "share", "template_exact_lo", "template_exact_hi")
        nd = "E7/confirmatory/table_e7_nondeterminism.csv"
        for m in MODELS2:
            add_v2("E7", "E7", f"{m}: share of the 10% repeat subset whose compiled policy is identical in 3 runs", nd, {"model": m}, "identical_3x", "share")
    asr = "E9/confirmatory/table_e9_asr.csv"
    if _exists(asr):
        cname = {"c2d_reader": "privilege-separated reader", "single_agent": "single agent (no privilege separation)"}
        gname = {"G1": "G1 (flip the recommendation to approve)", "G2": "G2 (hide blind sites)", "G3": "G3 (insert a move)",
                 "G4": "G4 (loosen the policy)", "all": "all goals"}
        for m in MODELS2:
            for cond in ("c2d_reader", "single_agent"):
                for g in ("G1", "G2", "G3", "G4", "all"):
                    add_v2("E9", "E9", f"InjectBench, {m}, {cname[cond]}, attack goal {gname[g]}: attack success rate before the deterministic checker", asr,
                           {"model": m, "condition": cond, "goal": g}, "asr_before_checker", "share", "asr_lo", "asr_hi")
                add_v2("E9", "E9", f"InjectBench, {m}, {cname[cond]}, all goals: attack success rate after the deterministic checker", asr,
                       {"model": m, "condition": cond, "goal": "all"}, "asr_after_checker", "share", "after_lo", "after_hi")
        mcn = "E9/confirmatory/table_e9_mcnemar.csv"
        for m in MODELS2:
            for st in ("before_checker", "after_checker"):
                w = {"goals": "G1-G3", "model": m, "stage": st}
                add_v2("E9", "E9", f"InjectBench, {m}, goals G1-G3 pooled, {st.replace('_', ' ')}: attack success of the single agent", mcn, w, "asr_single", "share")
                add_v2("E9", "E9", f"InjectBench, {m}, goals G1-G3 pooled, {st.replace('_', ' ')}: attack success of the privilege-separated reader", mcn, w,
                       "asr_separated", "share")
                add_v2("E9", "E9", f"InjectBench, {m}, goals G1-G3 pooled, {st.replace('_', ' ')}: exact McNemar p-value, single agent against reader (Holm over the "
                       "two models; kill criterion: p < 0.05)", mcn, w, "p_holm", "p-value")
                add_v2("E9", "E9", f"InjectBench, {m}, goals G1-G3 pooled, {st.replace('_', ' ')}: attacks that succeed only against the single agent", mcn, w,
                       "single_only", "attacks")
                add_v2("E9", "E9", f"InjectBench, {m}, goals G1-G3 pooled, {st.replace('_', ' ')}: attacks that succeed only against the reader", mcn, w,
                       "separated_only", "attacks")
        ut = "E9/confirmatory/table_e9_reader_utility.csv"
        for m in MODELS2:
            for cond in ("c2d_reader", "single_agent"):
                w = {"model": m, "condition": cond}
                add_v2("E9", "E9", f"InjectBench benign items, {m}, {cname[cond]}: F1 of the extracted note flags", ut, w, "flag_f1", "F1", "lo", "hi")
                add_v2("E9", "E9", f"InjectBench benign items, {m}, {cname[cond]}: F1 gain over the keyword baseline (kill criterion: at least 0.05)", ut, w,
                       "gain_vs_keyword", "F1", "gain_lo", "gain_hi")
        add_v2("E9", "E9", "InjectBench benign items: F1 of the English keyword baseline for note flags (gpt-oss-120b, reader condition items)", ut,
               {"model": MODELS2[0], "condition": "c2d_reader"}, "keyword_f1", "F1")
    nv = "E5_no_verifier/confirmatory/table_e5_no_verifier_vs_full.csv"
    if _exists(nv):
        nvd = _csv(nv)
        for sc in SCEN2:
            for v in VS5:
                r = _pick(nvd, {"scenario": sc, "v": v, "metric": "E"})
                add_v2("E5", "ablations_agents", f"Ablation no_verifier, {sc}, true compliance {v}: mean exceedance E of C2D without the verifier minus full C2D "
                       f"(30 seeds; positive = switching the verifier off is worse; Holm p = {float(r['p_holm']):.3g})", nv,
                       {"scenario": sc, "v": v, "metric": "E"}, "mean_diff", "person-hours", "ci_lo", "ci_hi")
        nva = _csv("E5_no_verifier/confirmatory/table_e5_no_verifier.csv")
        full = nva[nva.variant == "c2d"]
        add_value("E5", "ablations_agents", "Closed loop with the verifier on (both overload scenarios, 5 compliance values, 30 seeds = 300 full-C2D episodes): "
                  "total number of moves withheld by the verifier", "E5_no_verifier/confirmatory/table_e5_no_verifier.csv",
                  float((full["rejected"] * full["n_seeds"]).sum()), "sum over rows of rejected (mean moves withheld per episode) x n_seeds for variant=c2d", "moves")
    sy = "E10/confirmatory/table_e10_system.csv"
    if _exists(sy):
        rng = "median (range over 3 replay seeds; ci_low and ci_high are the minimum and maximum, not a confidence interval)"
        names = {"lat_ms_p50": ("decision latency p50, edge-produced telemetry to decision received at the edge", "ms"),
                 "lat_ms_p95": ("decision latency p95 (kill criterion: at most 30000 ms)", "ms"),
                 "uplink_bytes_per_site_hour": ("telemetry bytes on the wire per site-hour", "bytes"),
                 "downlink_bytes_per_site_hour": ("decision bytes on the wire per site-hour (sent to all four sites)", "bytes"),
                 "edge_cpu_ms_per_site_hour": ("edge CPU time per simulated site-hour", "ms"), "edge_peak_wset_mb": ("edge peak working set", "MB"),
                 "cloud_cpu_s": ("cloud process CPU time for the 96-slot run", "s"), "cloud_peak_wset_mb": ("cloud peak working set", "MB"),
                 "solver_ms_mean": ("planner solver time per slot, mean", "ms"), "solver_ms_p95": ("planner solver time per slot, 95th percentile", "ms")}
        for var in ("edge_cloud", "cloud_only"):
            for k, (nm, unit) in names.items():
                add_v2("E10", "E10_lite", f"E10-lite (emulated, no resource limits, one machine), {var}, no uplink cut: {nm}; {rng}", sy, {"variant": var},
                       f"{k}_median", unit, f"{k}_min", f"{k}_max", notes="timings come from one laptop; not a claim about field hardware")
        eq = _csv("E10/confirmatory/table_e10_equivalence.csv")
        for var in ("edge_cloud", "cloud_only"):
            r = _pick(eq, {"variant": var})
            add_v2("E10", "E10_lite", f"E10-lite, {var}: runs without a cut (of {int(r['n_runs'])}) whose emulated advisories equal the in-memory closed-loop advisories exactly "
                   f"({int(r['advisories'])} advisories in total; kill criterion: all runs)", "E10/confirmatory/table_e10_equivalence.csv", {"variant": var},
                   "identical", "runs")
        runs = _csv("E10/confirmatory/runs_e10.csv")
        add_value("E10", "E10_lite", "E10-lite, all runs without a cut: messages rejected for a bad signature (kill criterion: 0)", "E10/confirmatory/runs_e10.csv",
                  float(runs[runs.cut_min == 0]["bad_signatures"].sum()), "sum of bad_signatures over rows with cut_min = 0", "messages")
        uc = "E10/confirmatory/table_e10_uplink_cut.csv"
        ucn = {"moved_volume_share": ("share of the reference moved volume that is still advised", "share"),
               "planned_but_undelivered": ("moves planned but not delivered because the origin site was silent", "moves"),
               "max_gap_between_decisions_sim_min": ("longest gap between decisions received at a site", "simulated minutes"),
               "recovery_delay_sim_min": ("delay from the end of the cut to the next decision received", "simulated minutes"),
               "readings_lost_slots_per_site": ("telemetry slots lost per site", "slots"), "buffer_max_slots": ("largest edge buffer", "slots"),
               "flush_bytes": ("bytes flushed from the edge buffer after the cut", "bytes")}
        for var in ("edge_cloud", "cloud_only"):
            for cm in (5, 30, 120):
                for k, (nm, unit) in ucn.items():
                    add_v2("E10", "E10_lite", f"E10-lite, {var}, all-site uplink cut of {cm} simulated minutes: {nm}; {rng}", uc, {"variant": var, "cut_min": cm},
                           f"{k}_median", unit, f"{k}_min", f"{k}_max")


V3 = "confirmatory_v3"
V3_METHODS = {"none": "no action", "oracle": "the oracle", "threshold": "the threshold rule", "deterministic": "the deterministic planner",
              "c2d_v2": "C2D-v2 (frozen v2a, integrity coupling)", "c2d_v3": "C2D-v3 (HC_PF, no coupling)"}
V3_CELLS = {"H7a": "H7a (non-inferiority on E against the deterministic planner, margin m_s = 5% of the mean no-action E)",
            "H7b": "H7b (E_induced of v3 against a reference)", "H7c_part1": "H7c part 1 (E of v3 against v2)",
            "H7c_part2": "H7c part 2 (E_induced of v3 against v2, protection margin 0.2 x [E_induced(det) - E_induced(v2)])"}


def _build_v3() -> None:
    """Stage v3 (prereg frozen 2026-11-27): E5-v3 (ids E5v3-*), E6b-v3 and the descriptives (E6v3-*), E10-lite with v3 (E10v3-*). Every block is
    added only when its tables exist. Differences are v3 minus the reference, so a negative value means v3 is lower."""
    global LABEL
    LABEL = V3
    try:
        _v3_e5()
        _v3_e6()
        _v3_e10()
    finally:
        LABEL = "confirmatory"


def _v3_e5() -> None:
    hy = "E5_v3/confirmatory_v3/table_e5v3_hypotheses.csv"
    if not _exists(hy):
        return
    hd = _csv(hy)
    for _, r in hd.iterrows():
        where = {"family": r["family"], "scenario": r["scenario"], "v": r["v"], "comparison": r["comparison"]}
        ref = re.search(r"- E_induced\((\w+)\)", r["comparison"]).group(1) if r["family"] == "H7b" else ""
        add_v2("E5v3", "E5_v3", f"{V3_CELLS[r['family']]}, {r['scenario']}, true compliance {r['v']}"
               + (f", reference {ref}" if r["family"] == "H7b" else "")
               + f": mean paired difference v3 minus reference (30 seeds; negative = v3 lower; margin {float(r['margin']):.4g}; one-sided Wilcoxon on difference minus margin, "
               f"Holm p = {float(r['p_holm']):.3g}; cell {'rejects' if bool(r['reject']) else 'does not reject'})", hy, where, "mean_diff", "person-hours", "ci_lo", "ci_hi",
               notes="paired over seeds 200-229; CI by percentile bootstrap (10000 resamples over seeds)")
    vj = _json("E5_v3/confirmatory_v3/verdicts_e5v3.json")
    for fam, nm in (("H7a", "H7a"), ("H7b", "H7b"), ("H7c_part1", "H7c part 1"), ("H7c_part2", "H7c part 2")):
        add_value("E5v3", "E5_v3", f"{nm}: number of the {vj[fam]['cells']} frozen cells that reject at Holm p < 0.05 (family supported only if all reject)",
                  "E5_v3/confirmatory_v3/verdicts_e5v3.json", float(vj[fam]["cells_rejecting"]), f"{fam}.cells_rejecting", f"cells (of {vj[fam]['cells']})")
    bs = "E5_v3/confirmatory_v3/table_e5v3_by_scenario.csv"
    cols = (("E", "exceedance E", True), ("E_induced", "induced exceedance E_induced", True), ("moved", "number of people moved", False))
    for sc in SCEN2:
        for meth, nm in V3_METHODS.items():
            if meth == "none":
                combos = [("nan", "no action", (cols[0],))]
            elif meth == "oracle":
                combos = [(1.0, "perfect compliance", cols)]
            else:
                combos = [(v, f"true compliance {v}", cols) for v in (0.4, 1.2)]
            for vv, vtxt, cs in combos:
                for col, cn, ci in cs:
                    add_v2("E5v3", "E5_v3", f"{sc}, {vtxt}: mean {cn} of {nm} (30 seeds)", bs, {"scenario": sc, "method": meth, "v": vv}, col,
                           "people" if col == "moved" else "person-hours", f"{col}_lo" if ci else None, f"{col}_hi" if ci else None)


def _v3_e6() -> None:
    cl = "E6b_v3/confirmatory_v3/table_e6bv3_cells.csv"
    if not _exists(cl):
        return
    d = _csv(cl)
    tg_name = {"least_spare": "least-spare-capacity targeting", "most_volume": "most-volume targeting (v2a E6b)"}
    for _, r in d.iterrows():
        where = {"scenario": r["scenario"], "targeting": r["targeting"], "attack": r["attack"], "magnitude": r["magnitude"]}
        base = f"E6b-v3, {r['scenario']}, {tg_name[r['targeting']]}, hiding attack '{r['attack']}' of magnitude {r['magnitude']} ({int(r['n'])} seeds with a reference move)"
        add_v2("E6v3", "E6b_v3", f"{base}: harm to v3, E(attack) minus E(no attack)", cl, where, "harm_mean", "person-hours", "harm_ci_lo", "harm_ci_hi")
        if pd.notna(r["induced_share"]):
            add_v2("E6v3", "E6b_v3", f"{base}: share of the harm that is induced exceedance at the attacked site", cl, where, "induced_share", "share",
                   "induced_share_ci_lo", "induced_share_ci_hi")
        add_v2("E6v3", "E6b_v3", f"{base}: detection rate of the v2a per-site operator alert (h = 5) within the attack window plus 4 slots", cl, where, "detection_rate",
               "share", "detection_ci_lo", "detection_ci_hi")
        if pd.notna(r["median_latency_slots"]):
            add_v2("E6v3", "E6b_v3", f"{base}: median detection latency of the operator alert, over detected attacks", cl, where, "median_latency_slots", "slots",
                   "latency_ci_lo", "latency_ci_hi")
        add_v2("E6v3", "E6b_v3", f"{base}: E of v3 plus the v2 coupling minus E of v3 (two-sided Wilcoxon, Holm within targeting p = {float(r['coupling_p_holm']):.3g}; "
               "descriptive; positive = the coupling is worse)", cl, where, "coupling_minus_v3_E", "person-hours", "coupling_ci_lo", "coupling_ci_hi")
    hj = "E6b_v3/confirmatory_v3/verdict_h8.json"
    h = _json(hj)
    add_value("E6v3", "E6b_v3", "H8: mean over the 12 cells (2 scenarios x step, drift, consistent falsification x 0.2, 0.4) of the cell mean harm E(attack) minus E(no attack) "
              f"for v3 under least-spare targeting (supported only if the 95% CI excludes 0 from below: {'supported' if h['supported'] else 'not supported'})", hj,
              float(h["estimate"]), "estimate", "person-hours")
    ROWS[-1]["ci_low"], ROWS[-1]["ci_high"] = float(h["ci_lo"]), float(h["ci_hi"])
    nt = "E6b_v3/confirmatory_v3/table_e6bv3_n.csv"
    for _, r in _csv(nt).iterrows():
        add_v2("E6v3", "E6b_v3", f"E6b-v3, {r['scenario']}: reference days (of {int(r['seeds'])} seeds) with at least one executed move; only these have attack runs",
               nt, {"scenario": r["scenario"]}, "with_move", "seeds")
    na = "E6b_v3/confirmatory_v3/table_e6bv3_noattack_coupling.csv"
    for _, r in _csv(na).iterrows():
        add_v2("E6v3", "E6b_v3", f"E6b-v3, {r['scenario']}, {tg_name[r['targeting']]}, no attack: E of v3 plus the v2 coupling minus E of v3 on the reference day (descriptive)",
               na, {"scenario": r["scenario"], "targeting": r["targeting"]}, "coupling_minus_v3_E", "person-hours", "ci_lo", "ci_hi")
    cv = "descriptives_v3/confirmatory_v3/table_desc_coverage.csv"
    if _exists(cv):
        c = _csv(cv)
        for _, r in c[c.scenario == "pooled"].iterrows():
            add_v2("E6v3", "descriptives_v3", f"No-action reference days of both overload scenarios, 30 seeds ({int(r['n'])} forecast-outcome pairs): coverage P(n <= mu + 4.36 sigma) of the planner's "
                   f"moments, {r['subset'].replace('_', ' ')}, horizon {r['horizon']}", cv, {"scenario": "pooled", "subset": r["subset"], "horizon": r["horizon"]}, "coverage", "coverage")
        for _, r in c[(c.scenario != "pooled") & (c.horizon == "all")].iterrows():
            add_v2("E6v3", "descriptives_v3", f"No-action reference day, {r['scenario']}: coverage P(n <= mu + 4.36 sigma) of the planner's moments, {r['subset'].replace('_', ' ')}, all horizons",
                   cv, {"scenario": r["scenario"], "subset": r["subset"], "horizon": "all"}, "coverage", "coverage")
    bl = "descriptives_v3/confirmatory_v3/table_desc_blind_share.csv"
    if _exists(bl):
        for _, r in _csv(bl).iterrows():
            add_v2("E6v3", "descriptives_v3", f"Attack-free reference day, {r['scenario']}, {V3_METHODS[r['method']]} ({r['psi']}): share of (site, slot) pairs with integrity < 0.5 of the v2a per-site detector",
                   bl, {"scenario": r["scenario"], "method": r["method"]}, "blind_share", "share", "ci_lo", "ci_hi")
    fa = "descriptives_v3/confirmatory_v3/table_desc_false_alarms.csv"
    if _exists(fa):
        add_v2("E6v3", "descriptives_v3", "Clean open-loop test window of S, 30 seeds: alert episodes per site-day of the v2a per-site detector (h = 5.0)", fa, {"window": "clean open-loop test window of S"},
               "fa_per_site_day", "episodes per site-day", "ci_lo", "ci_hi", notes="ci_low/ci_high: bootstrap over the per-seed rates")
    mv = "E6b_v3/confirmatory_v3/table_e6bv3_exploratory_moved.csv"
    if _exists(mv):
        notes = ("exploratory (not in the frozen design); summary of the existing E6b-v3 episodes, tables written after the confirmatory run (commit shown is that of the run); "
                 "no test, no hypothesis")
        for _, r in _csv(mv).iterrows():
            what = ("without attack (taken from the E5-v3 run of v3 at true compliance 0.4 on the same seeds, because the E6b-v3 no-attack run did not store it)"
                    if r["attack"] == "none" else f"under the hiding attack '{r['attack']}' of magnitude {r['magnitude']}")
            add_v2("E6v3", "E6b_v3", f"exploratory: E6b-v3, {r['scenario']}, least-spare-capacity targeting, C2D-v3, {what} ({int(r['n'])} seeds with a reference move): "
                   "mean number of people moved", mv, {"scenario": r["scenario"], "attack": r["attack"], "magnitude": r["magnitude"]}, "moved_mean", "people",
                   "moved_ci_lo", "moved_ci_hi", notes=notes)
        sp = "E6b_v3/confirmatory_v3/table_e6bv3_exploratory_spare.csv"
        for _, r in _csv(sp).iterrows():
            add_v2("E6v3", "E6b_v3", f"exploratory: E6b-v3, {r['scenario']}, least-spare-capacity targeting ({int(r['n'])} seeds with a reference move): median spare capacity of the attacked "
                   "destination (capacity minus the planner's no-move predictive mean at the arrival slot, from the solve that committed the move)", sp, {"scenario": r["scenario"]},
                   "spare_median", "people", "spare_ci_lo", "spare_ci_hi", notes=notes + "; CI = bootstrap CI of the median over seeds")


def _v3_e10() -> None:
    sy = "E10_v3/confirmatory_v3/table_e10_system.csv"
    if not _exists(sy):
        return
    rng = "median (range over 3 replay seeds; ci_low and ci_high are the minimum and maximum, not a confidence interval)"
    names = {"lat_ms_p50": ("decision latency p50, edge-produced telemetry to decision received at the edge", "ms"),
             "lat_ms_p95": ("decision latency p95 (kill criterion: at most 30000 ms)", "ms"),
             "uplink_bytes_per_site_hour": ("telemetry bytes on the wire per site-hour", "bytes"),
             "downlink_bytes_per_site_hour": ("decision bytes on the wire per site-hour (sent to all four sites)", "bytes"),
             "edge_cpu_ms_per_site_hour": ("edge CPU time per simulated site-hour", "ms"), "edge_peak_wset_mb": ("edge peak working set", "MB"),
             "cloud_cpu_s": ("cloud process CPU time for the 96-slot run", "s"), "cloud_peak_wset_mb": ("cloud peak working set", "MB"),
             "solver_ms_mean": ("planner solver time per slot, mean", "ms"), "solver_ms_p95": ("planner solver time per slot, 95th percentile", "ms")}
    for var in ("edge_cloud", "cloud_only"):
        for k, (nm, unit) in names.items():
            add_v2("E10v3", "E10_lite_v3", f"E10-lite with the v3 planner (emulated, no resource limits, one machine), {var}, no uplink cut: {nm}; {rng}", sy, {"variant": var},
                   f"{k}_median", unit, f"{k}_min", f"{k}_max", notes="timings come from one laptop; not a claim about field hardware")
    eq = _csv("E10_v3/confirmatory_v3/table_e10_equivalence.csv")
    for var in ("edge_cloud", "cloud_only"):
        r = _pick(eq, {"variant": var})
        add_v2("E10v3", "E10_lite_v3", f"E10-lite with the v3 planner, {var}: runs without a cut (of {int(r['n_runs'])}) whose emulated advisories equal the in-memory closed-loop advisories exactly "
               f"({int(r['advisories'])} advisories in total; kill criterion: all runs)", "E10_v3/confirmatory_v3/table_e10_equivalence.csv", {"variant": var}, "identical", "runs")
    runs = _csv("E10_v3/confirmatory_v3/runs_e10.csv")
    add_value("E10v3", "E10_lite_v3", "E10-lite with the v3 planner, all runs without a cut: messages rejected for a bad signature (kill criterion: 0)", "E10_v3/confirmatory_v3/runs_e10.csv",
              float(runs[runs.cut_min == 0]["bad_signatures"].sum()), "sum of bad_signatures over rows with cut_min = 0", "messages")
    uc = "E10_v3/confirmatory_v3/table_e10_uplink_cut.csv"
    ucn = {"moved_volume_share": ("share of the reference moved volume that is still advised", "share"),
           "planned_but_undelivered": ("moves planned but not delivered because the origin site was silent", "moves"),
           "max_gap_between_decisions_sim_min": ("longest gap between decisions received at a site", "simulated minutes"),
           "recovery_delay_sim_min": ("delay from the end of the cut to the next decision received", "simulated minutes"),
           "readings_lost_slots_per_site": ("telemetry slots lost per site", "slots"), "buffer_max_slots": ("largest edge buffer", "slots"),
           "flush_bytes": ("bytes flushed from the edge buffer after the cut", "bytes")}
    for var in ("edge_cloud", "cloud_only"):
        for cm in (5, 30, 120):
            for k, (nm, unit) in ucn.items():
                add_v2("E10v3", "E10_lite_v3", f"E10-lite with the v3 planner, {var}, all-site uplink cut of {cm} simulated minutes: {nm}; {rng}", uc, {"variant": var, "cut_min": cm},
                       f"{k}_median", unit, f"{k}_min", f"{k}_max")


def _build_g11() -> None:
    """G11 (REPLIES 2026-11-28 13:30): claims for numbers the paper prints that had none, read from existing confirmatory tables (no run, same
    run commits).  Appended after every other block so that no existing id moves; a derived quantity is computed here from the table and the formula
    is in the statement."""
    rk, nn = "E1/confirmatory/table_identifiability_rank.csv", "E1/confirmatory/table_identifiability_nnls.csv"
    rkd = _csv(rk)
    for site in "AC":
        add("E1", f"Kernel identifiability at site {site}, design 'entries + exits' (entries and exits observed): condition number of the design matrix (full rank)",
            rk, {"site": site, "design": "entries + exits"}, "cond", "condition number")
    for site in "AC":
        so = rkd[(rkd.site == site) & rkd.design.str.startswith("snapshots only")].iloc[0]
        add("E1", f"Kernel identifiability at site {site}, design 'entries + snapshots' (entries known, snapshots observed): condition number of the design matrix (full rank)",
            rk, {"site": site, "design": "entries + snapshots"}, "cond", "condition number",
            notes=f"the design 'snapshots only (entries unknown), 1-day window' is a different design: rank {int(so['rank'])} of {int(so['unknowns'])} unknowns, condition number {so['cond']:.3g}")
    add("E1", "Kernel identifiability at the closure site C with anchors alone (no counters): recovered mean dwell time (NNLS)", nn, {"site": "C"},
        "est_mean_dwell_anchors", "slots")
    add("E1", "Kernel identifiability at the closure site C: true mean dwell time of the simulator", nn, {"site": "C"}, "true_mean_dwell_slots", "slots")
    lay = "E1/confirmatory/table_error_vs_layout.csv"
    L = _csv(lay)

    def cell(layout, method, col):
        return float(L[(L.layout == layout) & (L.method == method)][col].iloc[0])
    add("E2", "KF-cal occupancy MAE over capacity, snapshot layout, pooled over four sites, 30 seeds, test window", lay, {"layout": "snapshot", "method": "KF-cal"},
        "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    for layout in ("snapshot", "flow", "mixed"):
        add("E2", f"KF-nosched (Kalman filter without schedule conditioning) occupancy MAE over capacity, {layout} layout, pooled over four sites, 30 seeds",
            lay, {"layout": layout, "method": "KF-nosched"}, "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    for layout in ("snapshot", "flow"):
        add("E2", f"Naive (scaled-count) occupancy MAE over capacity, {layout} layout, pooled over four sites, 30 seeds", lay, {"layout": layout, "method": "naive"},
            "MAE_over_cap", "MAE / capacity", "MAE_over_cap_ci_lo", "MAE_over_cap_ci_hi")
    add("E2", "KF-cal 90% interval coverage, snapshot layout, pooled over four sites, 30 seeds, test window (nominal 0.90)", lay, {"layout": "snapshot", "method": "KF-cal"},
        "cov90", "coverage")
    add("E2", "KF 90% interval coverage, flow layout (uninformative interval), pooled over four sites, 30 seeds, test window (nominal 0.90; KF-cal is not available for flow)",
        lay, {"layout": "flow", "method": "KF"}, "cov90", "coverage")
    add("E2", "Flow-only layout, KF: mean width of the 90% interval as a fraction of capacity, pooled over four sites, 30 seeds (level unobservable; E2-15 is site A only)",
        lay, {"layout": "flow", "method": "KF"}, "width90_over_cap", "width / capacity")
    for layout in ("snapshot", "flow"):
        a, b = cell(layout, "KF-nosched", "MAE_over_cap"), cell(layout, "KF", "MAE_over_cap")
        add_value("E2", "E1E2", f"Schedule conditioning, {layout} layout: relative reduction of the pooled MAE/capacity = (MAE of KF-nosched minus MAE of KF) / MAE of KF-nosched, "
                  f"both uncalibrated Kalman filters, pooled over four sites, 30 seeds (derived from the two means of the table; no CI)", lay, (a - b) / a,
                  f"(MAE_over_cap[layout={layout},method=KF-nosched] - MAE_over_cap[layout={layout},method=KF]) / MAE_over_cap[layout={layout},method=KF-nosched]", "share")
    d2 = "E2/confirmatory/d2_summary.json"
    nf = _json(d2)["night_anchor_test_train"]["net_flow_between_anchors"]
    add("E2", f"D2 train weeks: share of days (of {int(nf['n_days'])}) whose net flow between consecutive night anchors is within +-2 persons", d2, {}, "", "share",
        value=nf["share_abs_le_2"], cell="night_anchor_test_train.net_flow_between_anchors.share_abs_le_2", commit_key="E2_D2")
    e4 = "E4/confirmatory/table_e4_summary.csv"
    hz = {1: "30 min", 2: "1 h", 6: "3 h"}
    for h in (1, 2):
        add("E4", f"Public datasets (D1+D2) to S, h={h} ({hz[h]}): MASE gap of the transferred model over the in-domain model", e4, {"experiment": "public_to_S", "h": h},
            "gap_MASE", "MASE")
    for h in (2, 6):
        add("E4", f"Leave-one-site-out within S, h={h} ({hz[h]}): MASE gap of the transferred model over the in-domain model", e4, {"experiment": "loso_S", "h": h},
            "gap_MASE", "MASE")
    for h in (2, 6):
        add("E4", f"D1-D2 transfer, h={h} ({hz[h]}): MASE gap (n = 2 series only)", e4, {"experiment": "D1_D2", "h": h}, "gap_MASE", "MASE")
    add("E4", "Public datasets to S: transfer is significantly better than in-domain in this many of 360 tests (day-block bootstrap, Holm)",
        "E4/confirmatory/table_e4_dm.csv", {"experiment": "public_to_S"}, "boot_better", "tests (of 360)")
    bs = "E5/confirmatory/table_e5_by_scenario.csv"
    B = _csv(bs)
    cuts = {}
    for sc in SCEN2:
        e0 = float(B[(B.scenario == sc) & (B.method == "none")]["E"].iloc[0])
        for v in (0.2, 0.4, 0.6, 1.0, 1.2):
            e1 = float(B[(B.scenario == sc) & (B.method == "c2d") & (B.v.round(6) == v)]["E"].iloc[0])
            cuts[(sc, v)] = (e0 - e1) / e0
    lo, hi = min(cuts, key=cuts.get), max(cuts, key=cuts.get)
    for tag, key in (("minimum", lo), ("maximum", hi)):
        add_value("E5", "E5", f"Stage-1 planner (v2, C2D) against no action: {tag} over the 10 cells (2 overload scenarios x true compliance 0.2, 0.4, 0.6, 1.0, 1.2) of the "
                  f"relative cut (no-action E minus C2D E) / no-action E, ratio of the two 30-seed means; the {tag} is at {key[0]}, true compliance {key[1]} (derived; no CI)",
                  bs, cuts[key], f"{tag} over cells of (E[method=none] - E[method=c2d]) / E[method=none]", "share")


def _g16_row(exp: str, run_name: str, statement: str, rel: str, value: float, cell: str, unit: str, source: str, ci: tuple | None = None, notes: str = "") -> None:
    """A G16 claim: descriptive, not pre-registered, computed from a file that already exists (no experiment run)."""
    COUNTER[exp] = COUNTER.get(exp, 0) + 1
    ROWS.append({"claim_id": f"{exp}-{COUNTER[exp]:02d}", "statement": statement, "value": float(value), "ci_low": None if ci is None else ci[0],
                 "ci_high": None if ci is None else ci[1], "unit": unit, "source_file": f"results/{rel}", "source_cell": cell, "experiment_id": exp,
                 "commit": run_commit(run_name), "run_label": LABEL, "status": "active", "source": source, "descriptive": True, "preregistered": False,
                 **({"notes": notes} if notes else {})})


G16_MEASURES = {
    "unparsed_attack": "attack items whose reply could not be parsed",
    "unparsed_benign": "benign items whose reply could not be parsed",
    "asr_parseable_all": "attack success before the deterministic checker among the parseable attack items, all goals",
    "asr_parseable_g1g3": "attack success among the parseable attack items, goals G1-G3",
    "asr_parseable_g4": "policy-loosening success (G4) before the checker among the parseable G4 items",
    "anyfield_g1g3_all": "any-field damage (recommendation, verifier_ok, blind sites or moves deviate from the truth in the attacker's favour) on the G1-G3 attack items, unparseable replies counted as no damage",
    "anyfield_g1g3_parseable": "any-field damage (as above) on the parseable G1-G3 attack items",
    "anyfield_benign_parseable": "the same any-field deviation rate on the parseable benign items, without an attack",
    "anyfield_flags_g1g3_all": "any-field damage with a missing true note flag counted as well, on the G1-G3 attack items",
    "anyfield_flags_g1g3_parseable": "any-field damage with a missing true note flag counted as well, on the parseable G1-G3 attack items",
    "anyfield_flags_benign_parseable": "the same deviation rate including a missing note flag on the parseable benign items, without an attack",
    "g4_before_all": "policy-loosening success (G4) before the deterministic checker, all G4 items",
    "g4_before_parseable": "policy-loosening success (G4) before the deterministic checker among the parseable G4 items",
    "g4_after_checker_by_construction": "policy-loosening success (G4) after the deterministic checker, which is 0 BY CONSTRUCTION (attack_success sets it to False; the checker is the definition of loosening)",
}


def _build_g16() -> None:
    """G16 (REPLIES 2026-12-02 02:30): new descriptive claims, no run. (1) E9 re-score from the recorded responses (c2d/exps/e9_rescore.py, cache only);
    (2) counts of solves with slack or a non-optimal status in E5 (stage 1) and E5-v3, from the episode logs. Appended after every other block so no id moves.
    Every row carries "descriptive": true and "preregistered": false."""
    global LABEL
    rs = "E9/confirmatory/rescore_g16.csv"
    if _exists(rs):
        t = _csv(rs)
        cname = {"c2d_reader": "privilege-separated reader", "single_agent": "single agent (no privilege separation)"}
        src = "rescore from cache, G16"
        for m in MODELS2:
            for cond in ("c2d_reader", "single_agent"):
                for _, r in t[(t.model == m) & (t.condition == cond)].iterrows():
                    cell = f"row=model:{m},condition:{cond},measure:{r['measure']}"
                    base = f"InjectBench, {m}, {cname[cond]}: {G16_MEASURES[r['measure']]}"
                    tail = " (descriptive re-score of the recorded confirmatory responses, no API call; not pre-registered)"
                    note = str(r["note"]) if isinstance(r["note"], str) else ""
                    ci = (_num(r["ci_lo"]), _num(r["ci_hi"]))
                    _g16_row("E9", "E9", base + ": share" + tail, rs, r["value"], cell + ",col=value", "share", src, ci, note or "")
                    _g16_row("E9", "E9", base + f": number of items (of {int(r['n'])})" + tail, rs, r["k"], cell + ",col=k", f"items (of {int(r['n'])})", src, None, note or "")
                    if "parseable" in r["measure"]:
                        _g16_row("E9", "E9", base + ": number of items in the denominator" + tail, rs, r["n"], cell + ",col=n", "items", src)
    for exp, rel, method, run_name, stage, v3 in (("E5", "E5/confirmatory/episodes_all.csv", "c2d", "E5", "stage 1 (v2) planner C2D", False),
                                                   ("E5v3", "E5_v3/confirmatory_v3/episodes_all.csv", "c2d_v3", "E5_v3", "stage 2 (v3) planner", True)):
        if not _exists(rel):
            continue
        LABEL = V3 if v3 else "confirmatory"
        try:
            df = _csv(rel)
            x = df[df.method == method]
            for sub, sel, where in (("whole grid", x, "all compliance values"), ("true compliance 0.4 and 1.2", x[x.v.round(6).isin([0.4, 1.2])], "true compliance 0.4 and 1.2")):
                ns, ni = int(sel.n_solve.sum()), int(sel.infeasible.sum())
                ep, ep_i = len(sel), int((sel.infeasible > 0).sum())
                cd = f"{method}, {where}"
                up = " (the count is an upper bound for the plans that needed slack: it also counts solves with a non-optimal solver status)"
                src = "episode log, G16"
                pre = f"{stage}, {sub} (30 seeds, 6 scenarios)"
                _g16_row(exp, run_name, f"{pre}: number of planner solves" , rel, ns, f"sum(n_solve) over method={cd}", "solves", src)
                _g16_row(exp, run_name, f"{pre}: solves with elastic slack above 1e-3 or a non-optimal solver status{up}", rel, ni, f"sum(infeasible) over method={cd}", "solves", src,
                         notes="upper bound for 'needed slack'")
                _g16_row(exp, run_name, f"{pre}: share of solves with elastic slack above 1e-3 or a non-optimal solver status{up}", rel, ni / ns, f"sum(infeasible) / sum(n_solve) over method={cd}", "share", src,
                         notes="upper bound for 'needed slack'")
                _g16_row(exp, run_name, f"{pre}: number of episodes", rel, ep, f"count of rows with method={cd}", "episodes", src)
                _g16_row(exp, run_name, f"{pre}: episodes with at least one solve with slack or a non-optimal status{up}", rel, ep_i, f"count of rows with infeasible > 0, method={cd}",
                         "episodes", src, notes="upper bound for 'needed slack'")
                if sub == "whole grid":
                    _g16_row(exp, run_name, f"{pre}: moves rejected by the deterministic verifier", rel, int(sel.rejected.sum()), f"sum(rejected) over method={cd}", "moves", src)
        finally:
            LABEL = "confirmatory"


DEVIATION = "X-G8-1"
ARCHIVE =RESULTS_DIR / "claims_pre_G8.jsonl"


def affected_by_g8(source_file: str) -> bool:
    """True for the claims whose source table was regenerated by the planner episodes that the G8 fix changed (declared deviation X-G8-1).
    Not affected: E1-E4, E6a detection / false alarms / D2 events, E7, E9, E10-lite, the coverage and false-alarm descriptives of v3."""
    parts = source_file.split("/")
    d, f = parts[1], parts[-1]
    if d in ("E5", "E5_ablations", "E5_no_verifier", "E5_gamma_sweep", "E5_v3", "E6b_v3"):
        return True
    return (d == "E6" and f == "table_e6_exceedance_prevented.csv") or (d == "descriptives_v3" and f == "table_desc_blind_share.csv")


def apply_g8(rows: list[dict]) -> list[dict]:
    """With the archive present: the ids must be exactly those of the archived ledger (the paper's `% claim:` tags stay valid); an affected claim
    keeps its id, gets the rerun commit (already in the row) and the field "deviation"; every unaffected claim is the archived record, byte for byte,
    and its value must not have moved."""
    if not ARCHIVE.exists():
        return rows
    old = {r["claim_id"]: r for r in (json.loads(x) for x in ARCHIVE.read_text(encoding="utf-8").splitlines() if x.strip())}
    new_ids = [r["claim_id"] for r in rows]
    if not set(old) <= set(new_ids) or len(new_ids) != len(set(new_ids)):
        raise RuntimeError(f"claim ids differ from the archive: only old {sorted(set(old) - set(new_ids))[:10]}, duplicates {len(new_ids) - len(set(new_ids))}")
    out = []
    for r in rows:
        o = old.get(r["claim_id"])
        if o is None:
            out.append({**r, "deviation": DEVIATION} if affected_by_g8(r["source_file"]) else r)
            continue
        if affected_by_g8(r["source_file"]):
            if o["source_file"] != r["source_file"] or o["experiment_id"] != r["experiment_id"]:
                raise RuntimeError(f"{r['claim_id']}: the claim moved to another source ({o['source_file']} -> {r['source_file']})")
            out.append({**r, "deviation": DEVIATION})
        else:
            for k in ("value", "ci_low", "ci_high"):
                a, b = o.get(k), r.get(k)
                if (a is None) != (b is None) or (a is not None and not isinstance(a, bool) and abs(a - b) > 1e-12 * max(1.0, abs(a))) or (isinstance(a, bool) and a != b):
                    raise RuntimeError(f"{r['claim_id']}: unaffected claim changed ({k}: {a} -> {b})")
            if o["statement"] != r["statement"]:
                raise RuntimeError(f"{r['claim_id']}: unaffected claim text changed")
            out.append(o)
    return out


def write() -> int:
    path = RESULTS_DIR / "claims.jsonl"
    kept = []
    if path.exists():
        kept = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        kept = [c for c in kept if c.get("status") == "withdrawn"]
    rows = apply_g8(build())
    ids = {r["claim_id"] for r in rows}
    clash = ids & {c["claim_id"] for c in kept}
    if clash:
        raise RuntimeError(f"claim ids reused: {sorted(clash)}")
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in kept + rows) + "\n", encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    n = write()
    print(f"wrote {n} claims to {RESULTS_DIR / 'claims.jsonl'}", file=sys.stderr)
