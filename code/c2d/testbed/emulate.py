"""One E10-lite run: a broker process, one edge process per site and one cloud process, on this machine (no containers).

`run_once` starts the processes, replays the recorded counter trace in accelerated time (one 15-minute slot = `period_s` wall
seconds), applies an optional uplink cut to all sites, and returns the raw measurements. The experiment driver is c2d.exps.e10.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import psutil


def _broker_main(port_q, stop, out_path: str) -> None:
    from c2d.testbed import mqtt
    proc = psutil.Process()
    b = mqtt.Broker()
    port_q.put(("broker", b.port))
    stop.wait()
    mem = proc.memory_info()
    res = {**b.stats(), "cpu_s": sum(proc.cpu_times()[:2]), "peak_wset_mb": getattr(mem, "peak_wset", mem.rss) / 2 ** 20}
    b.close()
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")


def _edge_entry(*a):
    from c2d.testbed import edge
    edge.main(*a)


def _cloud_entry(*a):
    from c2d.testbed import cloud
    cloud.main(*a)


def run_once(variant: str, trace_path: str, state_path: str, n_slots: int, period_s: float, grace_min: float, cut: dict | None,
             work_dir: str, n_sites: int = 4) -> dict:
    ctx = mp.get_context("spawn")
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    q, stop, t0v = ctx.Queue(), ctx.Event(), ctx.Value("q", 0)
    bp = ctx.Process(target=_broker_main, args=(q, stop, str(wd / "broker.json")))
    bp.start()
    port = q.get(timeout=60)[1]
    procs = [ctx.Process(target=_cloud_entry, args=(variant, port, state_path, n_slots, period_s, grace_min, t0v, q, str(wd / "cloud.json")))]
    for s in range(n_sites):
        procs.append(ctx.Process(target=_edge_entry, args=(s, variant, port, trace_path, n_slots, period_s, cut, t0v, q, str(wd / f"edge{s}.json"))))
    for p in procs:
        p.start()
    for _ in procs:
        q.get(timeout=300)
    t0v.value = time.time_ns() + 1_000_000_000
    for p in procs:
        p.join(timeout=n_slots * period_s + 120)
    stop.set()
    bp.join(timeout=30)
    for p in procs + [bp]:
        if p.is_alive():
            p.kill()
    out = {"broker": json.loads((wd / "broker.json").read_text()), "cloud": json.loads((wd / "cloud.json").read_text()),
           "edges": [json.loads((wd / f"edge{s}.json").read_text()) for s in range(n_sites)], "t0_ns": int(t0v.value)}
    return out
