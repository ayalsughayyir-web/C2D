"""Edge process of the E10-lite emulation: replays one site's counters, signs them, publishes over MQTT, survives uplink cuts.

Imports only numpy, psutil and the testbed modules (an edge must stay light). Times are wall-clock nanoseconds (time.time_ns),
comparable across the processes of one machine. One slot of 15 simulated minutes lasts `period_s` wall seconds.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import psutil

from c2d.testbed import mqtt, wire


def _sleep_until(t_ns: int) -> None:
    while True:
        d = (t_ns - time.time_ns()) / 1e9
        if d <= 0:
            return
        time.sleep(min(d, 0.05))


def main(site: int, variant: str, port: int, trace_path: str, n_slots: int, period_s: float, cut: dict | None,
         t0_value, ready_q, out_path: str) -> None:
    y = np.load(trace_path)["y"][site]
    proc = psutil.Process()
    got: list[tuple[int, int, int, bool]] = []
    cl = mqtt.Client(f"edge{site}", "127.0.0.1", port)

    def on_msg(topic: str, payload: bytes, t_ns: int) -> None:
        d = wire.unpack_decision(payload)
        got.append((-1 if d is None else d["k"], t_ns, 0 if d is None else len(d["moves"]), d is not None))

    def link_up() -> None:
        cl.on_message = on_msg
        cl.connect()
        cl.subscribe("c2d/dec/#")

    link_up()
    cpu0 = sum(proc.cpu_times()[:2])
    ready_q.put(("edge", site))
    while t0_value.value == 0:
        time.sleep(0.01)
    t0 = t0_value.value
    cut_s = cut_e = None
    if cut:
        cut_s = t0 + int(cut["start_slot"] * period_s * 1e9)
        cut_e = cut_s + int(cut["minutes"] * period_s / 15.0 * 1e9)
    up, buf = True, []
    produced = np.zeros(n_slots, np.int64)
    sent_ns = np.zeros(n_slots, np.int64)
    lost = 0
    flush = {"n": 0, "bytes": 0, "seconds": 0.0, "max_buffer": 0}
    k = 0
    while k < n_slots:
        tick = t0 + int(k * period_s * 1e9)
        wake = tick
        if not up:
            wake = min(wake, cut_e)
        _sleep_until(wake)
        now = time.time_ns()
        if not up and now >= cut_e:
            tf = time.perf_counter()
            link_up()
            up = True
            for kk, msg in buf:
                nb = cl.publish(f"c2d/tel/{site}", msg)
                sent_ns[kk] = time.time_ns()
                flush["n"] += 1
                flush["bytes"] += nb
            buf = []
            flush["seconds"] = time.perf_counter() - tf
        if now < tick:
            continue
        if cut_s is not None and up and cut_s <= now < cut_e:
            cl.drop()
            up = False
        produced[k] = time.time_ns()
        yk = (float(y[k, 0]), float(y[k, 1]), float(y[k, 2]))
        if up:
            if variant == "edge_cloud":
                cl.publish(f"c2d/tel/{site}", wire.pack_slot(site, k, int(produced[k]), yk))
            else:
                for kind, v in zip(wire.KINDS, yk):
                    cl.publish(f"c2d/tel/{site}/{kind}", wire.pack_reading(site, k, kind, int(produced[k]), v))
            sent_ns[k] = time.time_ns()
        elif variant == "edge_cloud":
            buf.append((k, wire.pack_slot(site, k, int(produced[k]), yk)))
            flush["max_buffer"] = max(flush["max_buffer"], len(buf))
        else:
            lost += 1
        k += 1
    _sleep_until(t0 + int((n_slots + 3) * period_s * 1e9))
    mem = proc.memory_info()
    res = {"site": site, "variant": variant, "produced_ns": produced.tolist(), "sent_ns": sent_ns.tolist(),
           "decisions": [list(g) for g in got], "lost_readings_slots": lost, "flush": flush, "bytes_sent": cl.bytes_sent,
           "cpu_s": sum(proc.cpu_times()[:2]) - cpu0, "peak_wset_mb": getattr(mem, "peak_wset", mem.rss) / 2 ** 20}
    cl.close()
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")
