"""Cloud process of the E10-lite emulation: estimator, integrity, forecaster, planner and verifier on telemetry that arrives over MQTT.

The decision logic is the `c2d` branch of c2d.closedloop.loop.run_episode, step for step, so that with no uplink cut the advisories
equal the in-memory closed-loop run exactly (checked by the driver). Information flow: the decision `dec[k]` is made right after the
telemetry of slot k has been assimilated and is the advisory set for slot k+1 (`dec[-1]` is the decision for the first slot, made
from the warm-started state before any telemetry).

Uplink-cut behaviour of the cloud (frozen in the prereg):
 * a site whose telemetry for slot k has not arrived `grace_min` simulated minutes after the slot is treated as missing: the filter
   steps with NaN counters, so its integrity evidence grows and, after `miss_alarm` slots, the planner treats the site as blind;
 * a move is delivered only if the origin site's telemetry for that slot arrived on time (link up); undelivered moves are logged
   and never enter the in-transit (pending) state;
 * late telemetry (edge_cloud store-and-forward) triggers a roll-back to the snapshot taken before the earliest affected slot and a
   re-filter through the current slot with the data now available; no past decision is revised.
"""
from __future__ import annotations

import copy
import json
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from c2d.testbed import mqtt, wire

SNAP_KEEP = 24


def main(variant: str, port: int, state_path: str, n_slots: int, period_s: float, grace_min: float, t0_value, ready_q,
         out_path: str) -> None:
    from c2d.closedloop.loop import planner_cfg
    from c2d.planner.model import Planner

    proc = psutil.Process()
    st = pickle.loads(Path(state_path).read_bytes())
    stp, trk = st["stp"], st["trk"]
    cap, tau, surv, t_start, H = st["cap"], st["tau"], st["surv"], st["t_start"], st["H"]
    S = len(stp)
    import os
    v3 = os.environ.get("C2D_PLANNER") == "v3"
    cfg = planner_cfg("c2d", H, gamma=0.0) if v3 else planner_cfg("c2d", H)
    planner = Planner(cap, tau, surv, cfg)
    psi_hi = cfg.psi_hi
    psi_sd = (cfg.psi_hi - cfg.psi_lo) / np.sqrt(12.0)

    cv = threading.Condition()
    inbox: dict[tuple[int, int], tuple[tuple[float, float, float], int, int]] = {}
    partial: dict[tuple[int, int], dict] = {}
    bad = [0]

    def on_msg(topic: str, payload: bytes, t_ns: int) -> None:
        if variant == "edge_cloud":
            r = wire.unpack_slot(payload)
            if r is None:
                bad[0] += 1
                return
            site, slot, pns, y = r
            with cv:
                inbox[(slot, site)] = (y, pns, t_ns)
                cv.notify_all()
        else:
            r = wire.unpack_reading(payload)
            if r is None:
                bad[0] += 1
                return
            site, slot, kind, pns, v = r
            with cv:
                p = partial.setdefault((slot, site), {})
                p[kind] = v
                if len(p) == 3:
                    inbox[(slot, site)] = ((p["snap"], p["in"], p["out"]), pns, t_ns)
                    cv.notify_all()

    cl = mqtt.Client("cloud", "127.0.0.1", port, on_message=on_msg)
    cl.connect()
    cl.subscribe("c2d/tel/#")

    pending: list[tuple[int, int, float, float]] = []
    uprev = np.zeros(planner.P)

    def decide(t: int) -> tuple[list[dict], dict, np.ndarray]:
        """Advisories for slot t from the filter state through slot t-1 (the c2d branch of run_episode)."""
        nonlocal uprev, pending
        I = np.array([tr.last["I"] for tr in trk])
        mu0, sig0 = np.zeros((S, H)), np.zeros((S, H))
        for s in range(S):
            mean, var = stp[s].forecast(H)
            mu0[s], sig0[s] = mean[1:], var[1:]
        var0 = sig0.copy()
        for (a, j, amt, sd) in pending:
            for m in range(1, H + 1):
                mp = t + m - a
                if mp >= 1:
                    w = surv[j, min(mp, surv.shape[1] - 1)]
                    mu0[j, m - 1] += amt * w
                    var0[j, m - 1] += (sd * w) ** 2
        sig0 = np.sqrt(var0)
        blind_in = np.array([tr.last.get("miss_run", 0) >= tr.p.miss_alarm for tr in trk]) if v3 else None
        res = planner.solve(mu0, sig0, I, uprev, blind=blind_in)
        moves: list[dict] = []
        ok, n_cand = True, 0
        if res["solved"]:
            cand = planner.first_slot_moves(res["u"])
            n_cand = len(cand)
            if cand:
                ok = planner.verify(res, mu0, sig0, I)["ok"]
            if ok:
                moves = cand
            u1 = planner.first_slot_vector(res["u"])
            uprev = np.zeros_like(uprev)
            for p in range(planner.P):
                uprev[p] = res["u"][p * planner.H + 1] if planner.H > 1 else 0.0
        else:
            uprev = np.zeros_like(uprev)
        info = {"solve_s": float(res["time_s"]), "blind": [bool(b) for b in np.asarray(res["blind"]).reshape(-1)[:S]] if "blind" in res else [],
                "verified": bool(ok), "n_cand": n_cand, "I": [float(x) for x in I]}
        return moves, info, I

    def publish(k: int, t: int, moves: list[dict], info: dict, delivered: list[bool]) -> int:
        d = {"k": k, "slot": t, "moves": [{"o": int(m["origin"]), "d": int(m["dest"]), "u": float(m["u"])} for m in moves],
             "delivered": delivered, **info}
        return cl.publish(f"c2d/dec/{k}", wire.pack_decision(d))

    cpu0 = sum(proc.cpu_times()[:2])
    adv: list[tuple[int, int, int, float]] = []
    undelivered: list[tuple[int, int, int, float]] = []
    recs: list[dict] = []
    moves, info, _ = decide(t_start)
    ready_q.put(("cloud", 0))
    while t0_value.value == 0:
        time.sleep(0.01)
    t0 = t0_value.value
    for m in moves:
        adv.append((t_start, m["origin"], m["dest"], float(m["u"])))
        pending.append((t_start + int(tau[m["origin"], m["dest"]]), m["dest"], psi_hi * m["u"], psi_sd * m["u"]))
    pending = [p for p in pending if p[0] >= t_start + 1]
    publish(-1, t_start, moves, info, [True] * S)

    snaps: dict[int, tuple[list, list]] = {}
    ys: dict[tuple[int, int], tuple] = {}
    pending_gap: set[tuple[int, int]] = set()
    n_refilter, refilter_slots = 0, 0
    for k in range(n_slots):
        t = t_start + k
        tick = t0 + int(k * period_s * 1e9)
        deadline = tick + int(grace_min * period_s / 15.0 * 1e9)
        with cv:
            while True:
                have = [(k, s) in inbox for s in range(S)]
                if all(have) or time.time_ns() >= deadline:
                    break
                cv.wait(timeout=max(0.0005, (deadline - time.time_ns()) / 1e9))
            now = time.time_ns()
            late = sorted({j for (j, s) in pending_gap if (j, s) in inbox})
            data = {s: inbox.get((k, s)) for s in range(S)}
            inbox_copy = dict(inbox)
        rec = {"k": k, "t_deadline_wait_end_ns": now, "missing": [s for s in range(S) if data[s] is None]}
        t_recv_last = max((data[s][2] for s in range(S) if data[s] is not None), default=now)
        rec["t_recv_last_ns"] = int(t_recv_last)
        if late and variant == "edge_cloud":
            j0 = late[0]
            if j0 in snaps:
                stp_s, trk_s = snaps[j0]
                stp[:] = [x.clone() for x in stp_s]
                trk[:] = copy.deepcopy(trk_s)
                for j in range(j0, k):
                    snaps[j] = ([x.clone() for x in stp], copy.deepcopy(trk))
                    for s in range(S):
                        e = inbox_copy.get((j, s))
                        y = e[0] if e is not None else (np.nan, np.nan, np.nan)
                        ys[(j, s)] = y
                        o = stp[s].step(t_start + j, *y)
                        trk[s].update(t_start + j, o, *y)
                n_refilter += 1
                refilter_slots += k - j0
                pending_gap = {(j, s) for (j, s) in pending_gap if (j, s) not in inbox_copy}
        snaps[k] = ([x.clone() for x in stp], copy.deepcopy(trk))
        snaps.pop(k - SNAP_KEEP, None)
        t_a = time.time_ns()
        for s in range(S):
            y = data[s][0] if data[s] is not None else (np.nan, np.nan, np.nan)
            if data[s] is None:
                pending_gap.add((k, s))
            ys[(k, s)] = y
            o = stp[s].step(t, *y)
            trk[s].update(t, o, *y)
        rec["t_assim_done_ns"] = time.time_ns()
        rec["assim_s"] = (rec["t_assim_done_ns"] - t_a) / 1e9
        if k < n_slots - 1:
            tn = t + 1
            moves, info, _ = decide(tn)
            rec["t_solve_done_ns"] = time.time_ns()
            delivered = [data[s] is not None for s in range(S)]
            keep = []
            for m in moves:
                if delivered[m["origin"]]:
                    keep.append(m)
                    adv.append((tn, m["origin"], m["dest"], float(m["u"])))
                    pending.append((tn + int(tau[m["origin"], m["dest"]]), m["dest"], psi_hi * m["u"], psi_sd * m["u"]))
                else:
                    undelivered.append((tn, m["origin"], m["dest"], float(m["u"])))
            pending = [p for p in pending if p[0] >= tn + 1]
            rec.update({"solve_s": info["solve_s"], "n_moves": len(keep), "n_planned": len(moves), "blind": info["blind"], "I": info["I"]})
            rec["wire_bytes_dec"] = publish(k, tn, keep, info, delivered)
            rec["t_pub_ns"] = time.time_ns()
        recs.append(rec)
    time.sleep(max(0.0, (t0 + int((n_slots + 3) * period_s * 1e9) - time.time_ns()) / 1e9))
    mem = proc.memory_info()
    res = {"variant": variant, "slots": recs, "advisories": adv, "undelivered": undelivered, "bad_signatures": bad[0],
           "n_refilter": n_refilter, "refilter_slots": refilter_slots,
           "cpu_s": sum(proc.cpu_times()[:2]) - cpu0, "peak_wset_mb": getattr(mem, "peak_wset", mem.rss) / 2 ** 20}
    cl.close()
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")
