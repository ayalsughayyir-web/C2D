"""E10-lite: process-level edge-cloud emulation (no containers; labelled 'emulated, no resource limits').

Per replay seed: (1) the in-memory closed-loop day of C2D on `ramadan_like_surge` is run once with a recorder on the counters;
(2) the recorded counters are replayed by one edge process per site (signed telemetry over a native-protocol MQTT broker) to a cloud
process that runs filter, integrity, forecaster, planner and verifier; (3) for each variant (edge_cloud, cloud_only) and each uplink
cut (none, 5, 30, 120 simulated minutes, all sites) one run is made. Checks and measurements are described in prereg testbed_E10_lite.
No LLM call is on the control path (the agents run outside the decision loop), so llm_time is not an E10-lite metric.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from c2d.config import RESULTS_DIR, run_label
from c2d.eval.export import write_json, write_table

SCENARIO = "ramadan_like_surge"
SEEDS_CONF = list(range(30))
SEEDS_DEV = list(range(100, 110))
N_REPLAY_SEEDS = 3
VARIANTS = ("edge_cloud", "cloud_only")
CUTS = (None, 5, 30, 120)
N_SLOTS = 96
PERIOD_S = 1.5
GRACE_MIN = 3.0
H = 12


class _Rec:
    """Records every counter reading handed to the filters, in order, by wrapping Observer.observe."""
    log: dict = {}


def reference(seed: int, out_dir) -> dict:
    """In-memory C2D closed-loop day with a recorder; writes the counter trace and the cloud's warm-start state."""
    from c2d.closedloop import loop
    from c2d.closedloop.engine import Observer
    ctx = loop.prepare(seed, SCENARIO, H=H)
    kw = {"cfg_over": {"gamma": 0.0}, "blind_rule": "nodata"} if os.environ.get("C2D_PLANNER") == "v3" else {}
    log: dict = {}

    class RecObserver(Observer):
        def observe(self, s, t, n_t, a_t, d_t):
            y = super().observe(s, t, n_t, a_t, d_t)
            log[(s, t)] = y
            return y

    ro = RecObserver.__new__(RecObserver)
    ro.__dict__ = dict(ctx.observer.__dict__)
    ctx.observer = ro
    state = {"stp": [s.clone() for s in ctx.steppers], "trk": copy.deepcopy(ctx.trackers), "cap": ctx.cap, "tau": ctx.tau,
             "surv": ctx.surv, "t_start": ctx.t_start, "H": H}
    t0 = time.perf_counter()
    ev = loop.run_episode(ctx, "c2d", 0.4, H=H, n_slots=N_SLOTS, **kw)
    wall = time.perf_counter() - t0
    S = len(ctx.steppers)
    y = np.array([[log[(s, ctx.t_start + k)] for k in range(N_SLOTS)] for s in range(S)], float)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "trace.npz", y=y)
    (out_dir / "state.pkl").write_bytes(pickle.dumps(state))
    adv = [(int(t), int(o), int(d), float(u)) for (t, o, d, u) in ev["advised"]]
    first = min((t - ctx.t_start for (t, _, _, _) in adv), default=None)
    return {"seed": seed, "advised": adv, "t_start": ctx.t_start, "n_solve": ev["n_solve"], "solve_s_total": ev["solve_s"],
            "episode_wall_s": wall, "prepare_s": ctx.t_warm, "first_advisory_slot": first, "sites": S}


def cut_start_slot(ref: dict) -> int:
    """Frozen rule: the cut starts at the first advisory slot (so it interferes with the planner), but not before slot 8."""
    f = ref["first_advisory_slot"]
    return max(8, 48 if f is None else int(f))


def analyse(raw: dict, ref: dict, cut: dict | None, period_s: float) -> dict:
    cl, edges, br = raw["cloud"], raw["edges"], raw["broker"]
    S = len(edges)
    n = N_SLOTS
    lat, fresh = [], 0
    for e in edges:
        prod = np.array(e["produced_ns"], np.int64)
        seen = {}
        for (k, rns, nm, ok) in e["decisions"]:
            if k >= 0 and ok and k not in seen:
                seen[k] = rns
        for k, rns in seen.items():
            lat.append((rns - prod[k]) / 1e6)
            fresh += (rns - prod[k]) < period_s * 1e9
    lat = np.array(lat)
    e0 = edges[0]
    prod0 = np.array(e0["produced_ns"], np.int64)
    rcv0 = sorted(r for (k, r, nm, ok) in e0["decisions"] if k >= 0 and ok)
    gaps = np.diff(rcv0) / 1e9 * 15.0 / period_s if len(rcv0) > 1 else np.array([15.0])
    got = [tuple(a) for a in cl["advisories"]]
    refs = [tuple(a) for a in ref["advised"]]
    gotset, refset = set(got), set(refs)
    recs = cl["slots"]
    solve = np.array([r["solve_s"] for r in recs if "solve_s" in r])
    assim = np.array([r["assim_s"] for r in recs])
    cloud_ms = np.array([(r["t_pub_ns"] - r["t_recv_last_ns"]) / 1e6 for r in recs if "t_pub_ns" in r])
    hours = n * 15.0 / 60.0
    out = {"decisions_expected": n - 1, "decisions_delivered_site0": len(rcv0),
           "lat_ms_p50": float(np.percentile(lat, 50)) if len(lat) else np.nan, "lat_ms_p95": float(np.percentile(lat, 95)) if len(lat) else np.nan,
           "lat_ms_max": float(lat.max()) if len(lat) else np.nan, "share_fresh_before_next_slot": float(fresh / max(len(lat), 1)),
           "uplink_bytes_per_site_hour": br["bytes_in"].get("c2d/tel", 0) / S / hours,
           "downlink_bytes_per_site_hour": br["bytes_out"].get("c2d/dec", 0) / S / hours,
           "msgs_uplink": br["n_in"].get("c2d/tel", 0),
           "edge_cpu_ms_per_site_hour": float(np.mean([e["cpu_s"] for e in edges]) * 1000 / hours),
           "edge_peak_wset_mb": float(max(e["peak_wset_mb"] for e in edges)),
           "cloud_cpu_s": cl["cpu_s"], "cloud_peak_wset_mb": cl["peak_wset_mb"], "broker_cpu_s": br["cpu_s"], "broker_peak_wset_mb": br["peak_wset_mb"],
           "solver_ms_mean": float(solve.mean() * 1000), "solver_ms_p95": float(np.percentile(solve, 95) * 1000),
           "assimilation_ms_mean": float(assim.mean() * 1000), "cloud_processing_ms_p95": float(np.percentile(cloud_ms, 95)) if len(cloud_ms) else np.nan,
           "advisories_ref": len(refs), "advisories_emulated": len(got), "advisories_identical": bool(got == refs),
           "advisories_missing_vs_ref": len(refset - gotset), "advisories_extra_vs_ref": len(gotset - refset),
           "advisories_triples_missing_vs_ref": len({a[:3] for a in refs} - {a[:3] for a in got}),
           "advisories_triples_extra_vs_ref": len({a[:3] for a in got} - {a[:3] for a in refs}),
           "moved_volume_ref": float(sum(a[3] for a in refs)), "moved_volume_emulated": float(sum(a[3] for a in got)),
           "moved_volume_share": float(sum(a[3] for a in got) / max(sum(a[3] for a in refs), 1e-9)),
           "planned_but_undelivered": len(cl["undelivered"]), "bad_signatures": cl["bad_signatures"],
           "site_slots_missing_at_decision": int(sum(len(r["missing"]) for r in recs)),
           "slots_with_a_blind_site": int(sum(any(r.get("blind", [])) for r in recs)),
           "max_gap_between_decisions_sim_min": float(gaps.max()), "n_refilter": cl["n_refilter"], "refilter_slots": cl["refilter_slots"],
           "readings_lost_slots_per_site": int(e0["lost_readings_slots"]), "buffer_max_slots": e0["flush"]["max_buffer"],
           "flush_messages": e0["flush"]["n"], "flush_bytes": e0["flush"]["bytes"], "flush_seconds": e0["flush"]["seconds"]}
    if cut:
        t0 = raw["t0_ns"]
        cut_e = t0 + int(cut["start_slot"] * period_s * 1e9) + int(cut["minutes"] * period_s / 15.0 * 1e9)
        after = [r for r in rcv0 if r >= cut_e]
        out["recovery_delay_sim_min"] = float((after[0] - cut_e) / 1e9 * 15.0 / period_s) if after else np.nan
    return out


def run_e10(seeds=None, variants=VARIANTS, cuts=CUTS, period_s: float = PERIOD_S, n_target: int | None = None) -> dict:
    from c2d.testbed import emulate
    lab = run_label()
    v3 = os.environ.get("C2D_PLANNER") == "v3"
    if v3:
        cand = list(seeds) if seeds is not None else (list(range(200, 230)) if lab == "confirmatory_v3" else list(range(5)))
        target = n_target if n_target is not None else (N_REPLAY_SEEDS if lab == "confirmatory_v3" else 1)
    else:
        cand = list(seeds) if seeds is not None else (SEEDS_DEV if lab == "dev" else SEEDS_CONF)
        target = n_target if n_target is not None else (1 if lab == "dev" else N_REPLAY_SEEDS)
    out = RESULTS_DIR / ("E10_v3" if v3 else "E10") / lab
    out.mkdir(parents=True, exist_ok=True)
    work = Path("runs") / f"E10{'_v3' if v3 else ''}_{lab}"
    rows, refs, used, skipped = [], {}, [], []
    for seed in cand:
        if len(used) >= target:
            break
        sd = work / f"seed{seed}"
        ref = reference(seed, sd)
        refs[seed] = {k: v for k, v in ref.items() if k != "advised"} | {"n_advisories": len(ref["advised"])}
        if not ref["advised"]:
            skipped.append(seed)
            print("E10 seed", seed, "skipped: the in-memory day has no advisory", flush=True)
            continue
        used.append(seed)
        k_c = cut_start_slot(ref)
        for variant in variants:
            for cm in cuts:
                cut = None if cm is None else {"start_slot": k_c, "minutes": cm}
                tag = f"{variant}_cut{cm if cm else 0}"
                raw = emulate.run_once(variant, str(sd / "trace.npz"), str(sd / "state.pkl"), N_SLOTS, period_s, GRACE_MIN, cut, str(sd / tag))
                m = analyse(raw, ref, cut, period_s)
                rows.append({"seed": seed, "variant": variant, "cut_min": cm if cm else 0, "cut_start_slot": k_c if cm else -1, **m})
                print("E10", seed, variant, cm, "identical" if m["advisories_identical"] else f"diff -{m['advisories_missing_vs_ref']}/+{m['advisories_extra_vs_ref']}",
                      f"p50={m['lat_ms_p50']:.1f}ms p95={m['lat_ms_p95']:.1f}ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs_e10.csv", index=False)
    base = df[df.cut_min == 0]
    sysm = base.groupby("variant").agg(["median", "min", "max"])[[
        "lat_ms_p50", "lat_ms_p95", "uplink_bytes_per_site_hour", "downlink_bytes_per_site_hour", "edge_cpu_ms_per_site_hour",
        "edge_peak_wset_mb", "cloud_cpu_s", "cloud_peak_wset_mb", "solver_ms_mean", "solver_ms_p95"]]
    sysm.columns = ["_".join(c) for c in sysm.columns]
    write_table(sysm.reset_index(), out / "table_e10_system", 2, f"E10-lite {lab}: system metrics without cut; median and range over replay seeds (emulated, no resource limits)")
    cutm = df[df.cut_min > 0].groupby(["variant", "cut_min"]).agg(["median", "min", "max"])[[
        "site_slots_missing_at_decision", "slots_with_a_blind_site", "max_gap_between_decisions_sim_min", "recovery_delay_sim_min",
        "readings_lost_slots_per_site", "buffer_max_slots", "flush_bytes", "flush_seconds", "n_refilter", "advisories_emulated",
        "moved_volume_share", "advisories_triples_missing_vs_ref", "advisories_triples_extra_vs_ref", "planned_but_undelivered"]]
    cutm.columns = ["_".join(c) for c in cutm.columns]
    write_table(cutm.reset_index(), out / "table_e10_uplink_cut", 2, f"E10-lite {lab}: behaviour under an uplink cut of all sites; median and range over replay seeds")
    eq = base.groupby("variant").agg(n_runs=("seed", "size"), identical=("advisories_identical", "sum"), advisories=("advisories_ref", "sum")).reset_index()
    write_table(eq, out / "table_e10_equivalence", 0, f"E10-lite {lab}: emulated advisories identical to the in-memory closed-loop run (no cut)")
    summary = {"run_label": lab, "scenario": SCENARIO, "seeds": used, "skipped_seeds_without_advisory": skipped, "n_slots": N_SLOTS, "period_s": period_s, "grace_min": GRACE_MIN,
               "references": refs, "machine": {"platform": platform.platform(), "python": platform.python_version(), "psutil": psutil.__version__,
                                                "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1)},
               "label": "emulated; no container resource limits (future work)"}
    write_json(summary, out / "summary_e10.json")
    return summary


def run_e10_v3() -> dict:
    """E10-lite re-run with the v3 planner (prereg testbed_E10_lite_v3): same emulation, variants, cuts and checks; planner gamma = 0, no-data-only exclusion."""
    os.environ["C2D_PLANNER"] = "v3"
    try:
        return run_e10()
    finally:
        os.environ.pop("C2D_PLANNER", None)
