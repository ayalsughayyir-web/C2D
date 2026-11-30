"""E6: attacks on counters, detection by the integrity score vs a single-slot threshold detector, and closed-loop harm.

E6a (S, offline): attacks from ``sim.attacks`` (families step, drift, replay | held out: consistent_falsification,
surge_time_dropout; magnitudes 5/10/20/40% of capacity) are injected into the mixed-layout counters of one site; the
stepwise filter + integrity tracker (CUSUM alarm level h) and the threshold detector (|z| >= z_thr on any innovation or
conservation residual) run over the attacked stream. The CUSUM level h and the threshold z_thr are TUNED on the three tuning
families only (grid below, selection rule: highest mean detection subject to <= 0.05 false-alarm episodes per site-day on
the clean validation window); the held-out families are never used for tuning. The CUSUM is reset to 0 one slot before the
onset (monitoring start), the filter is burned in on the 4 days before.
E6a' (D1, D2, D3): the same families on the real series (single counter; consistent_falsification needs two sources and is
S-only) with a seasonal-profile residual detector; thresholds chosen on validation for <= 0.2 false-alarm episodes per day.
D2's 30 listed events are natural surges (true positives), not attacks.
E6b (S, closed loop): a hiding attack (under-reported occupancy, sign -1) on the destination the planner uses most; harm =
exceedance E; exceedance prevented = E(planner without integrity coupling) - E(planner with it), same attack.
"""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci
from c2d.rng import rng
from c2d.sim import attacks as atk

H_GRID = (5.0, 6.0, 7.0, 8.0, 10.0, 14.0)
Z_GRID = (3.0, 3.5, 4.0, 5.0, 6.0)
TUNING = ("step", "drift", "replay")
HELD_OUT = ("consistent_falsification", "surge_time_dropout")
MAGS = atk.MAGNITUDES
FA_MAX = 0.05
DEV_SEEDS = list(range(100, 105))


def _episodes(a: np.ndarray) -> int:
    a = np.asarray(a, bool)
    return int(np.sum(a[1:] & ~a[:-1]) + int(a[0]))


def _s_task(args):
    warnings.filterwarnings("ignore")
    seed, n_rep = args
    from c2d.estimation.pipeline import T0
    from c2d.estimation.stepper import KernelStepper, fit_site_model
    from c2d.integrity.score import IntegrityParams, IntegrityTracker
    from c2d.sim.counters import observe
    from c2d.sim.simulate import simulate
    sim = simulate(seed)
    obs = observe(sim, "mixed", seed)
    S, T = sim.a.shape
    sl = sim.slots
    val = np.flatnonzero(sl["split"].eq("val").to_numpy())
    test = np.flatnonzero(sl["split"].eq("test").to_numpy())
    vw = (int(val[0]), int(val[-1]) + 1)
    models = [fit_site_model(sim, obs, s) for s in range(S)]

    def run_site(s, t_s, t_e, o, scale=None, reset_at=None):
        st = KernelStepper(models[s], t_start=t_s)
        tr = IntegrityTracker(models[s], IntegrityParams(), None if scale is not None else vw)
        if scale is not None:
            tr.scale = dict(scale)
        n = t_e - t_s
        out = np.zeros((3, n))
        for t in range(t_s, t_e):
            y = (o.y_snap[s, t], o.y_in[s, t], o.y_out[s, t])
            r = st.step(t, *y)
            if reset_at is not None and t == reset_at:
                tr.c = {k: (0.0, 0.0) for k in tr.c}
                tr.miss_run = 0
            tr.update(t, r, *y)
            out[:, t - t_s] = (tr.last["cmax"], tr.last["zmax"], tr.last["miss_run"])
        return out, tr.scale

    clean, scales = [], []
    for s in range(S):
        o, sc = run_site(s, T0, T, obs)
        clean.append(o)
        scales.append(sc)
    fa = []
    for name, idx in (("val", val), ("test", test)):
        days = len(idx) / 96.0
        for h in H_GRID:
            n = sum(_episodes(((clean[s][0, idx - T0] >= h) | (clean[s][2, idx - T0] >= 4))) for s in range(S))
            fa.append({"seed": seed, "window": name, "detector": "integrity", "param": h, "episodes": n, "site_days": S * days})
        for z in Z_GRID:
            n = sum(_episodes(clean[s][1, idx - T0] >= z) for s in range(S))
            fa.append({"seed": seed, "window": name, "detector": "threshold", "param": z, "episodes": n, "site_days": S * days})
    g = rng(seed, "e6-attacks")
    rows = []
    t_first = int(test[0]) + 288
    for fam in atk.FAMILIES:
        for mag in MAGS:
            for rep in range(n_rep):
                s = int(g.integers(0, S))
                D = int(round(g.uniform(2.0, 12.0) * 4))
                if fam == "surge_time_dropout":
                    day = int(g.integers(t_first // 96 + 1, T // 96 - 1))
                    t0 = max(0, day * 96 + int(np.argmax(sim.n[s, day * 96:(day + 1) * 96])) - 4)
                else:
                    t0 = int(g.integers(t_first, T - D - 60))
                a = atk.Attack(fam, s, t0, D, mag)
                o_att, lab = atk.inject(obs, sim, a)
                t_s, t_e = t0 - 384, min(T, t0 + D + 60)
                arr, _ = run_site(s, t_s, t_e, o_att, scale=scales[s], reset_at=t0 - 1)
                w = slice(t0 - t_s, t0 + D + 4 - t_s)
                row = {"seed": seed, "family": fam, "magnitude": mag, "rep": rep, "site": s, "onset": t0, "duration": D}
                for h in H_GRID:
                    al = (arr[0, w] >= h) | (arr[2, w] >= 4)
                    row[f"int_det_{h:g}"] = bool(al.any())
                    row[f"int_ttd_{h:g}"] = int(np.argmax(al)) if al.any() else -1
                for z in Z_GRID:
                    al = arr[1, w] >= z
                    row[f"thr_det_{z:g}"] = bool(al.any())
                    row[f"thr_ttd_{z:g}"] = int(np.argmax(al)) if al.any() else -1
                rows.append(row)
    return rows, fa


def _cusum_path(z: np.ndarray, k: float = 1.0) -> np.ndarray:
    cp = cn = 0.0
    out = np.zeros(len(z))
    for i, v in enumerate(z):
        if not np.isnan(v):
            cp, cn = max(0.0, cp + v - k), max(0.0, cn - v - k)
        out[i] = max(cp, cn)
    return out


def _miss_run(y: np.ndarray) -> np.ndarray:
    r = np.zeros(len(y))
    c = 0
    for i, v in enumerate(np.isnan(y)):
        c = c + 1 if v else 0
        r[i] = c
    return r


def _real_task(args):
    warnings.filterwarnings("ignore")
    name, n_rep = args
    from c2d.forecast.series import series_by_name
    fs = series_by_name(name)
    y = fs.y_hist.astype(float)
    ts = fs.ts
    spd = int(round(1440 / fs.step_min))
    sow = ((ts.dayofweek.to_numpy() * spd) + (ts.hour.to_numpy() * 60 + ts.minute.to_numpy()) // fs.step_min).astype(int)
    split = np.asarray(fs.split)
    tr_i, va_i, te_i = (np.flatnonzero(split == k) for k in ("train", "val", "test"))
    prof = np.full(7 * spd, np.nan)
    for k in range(7 * spd):
        v = y[tr_i][sow[tr_i] == k]
        v = v[~np.isnan(v)]
        prof[k] = np.median(v) if len(v) else np.nan
    prof = np.where(np.isnan(prof), np.nanmedian(y[tr_i]), prof)
    expected = prof[sow]
    res = y - expected
    c0 = max(1.4826 * float(np.nanmedian(np.abs((res[va_i] / np.sqrt(expected[va_i] + 1.0))[~np.isnan(y[va_i])]))), 0.2)
    cap = float(np.nanpercentile(y[tr_i], 95))
    miss_alarm = int(np.ceil(60 / fs.step_min))

    def score(yv: np.ndarray, sl: slice):
        z = (yv[sl] - expected[sl]) / (c0 * np.sqrt(expected[sl] + 1.0))
        return _cusum_path(np.clip(z, -8, 8)), np.abs(np.nan_to_num(z, nan=0.0)), _miss_run(yv[sl])

    def fa_rate(idx, h=None, z=None):
        sl = slice(int(idx[0]), int(idx[-1]) + 1)
        c, az, mr = score(y, sl)
        al = (c >= h) | (mr >= miss_alarm) if h is not None else az >= z
        return _episodes(al) / (len(idx) / spd)

    fa_val_h = {h: fa_rate(va_i, h=h) for h in H_GRID + (20.0, 30.0)}
    fa_val_z = {z: fa_rate(va_i, z=z) for z in Z_GRID + (8.0, 10.0)}
    h_sel = next((h for h in sorted(fa_val_h) if fa_val_h[h] <= 0.2), max(fa_val_h))
    z_sel = next((z for z in sorted(fa_val_z) if fa_val_z[z] <= 0.2), max(fa_val_z))
    out_fa = {"name": name, "h": h_sel, "z": z_sel, "val_fa_h": fa_val_h[h_sel], "val_fa_z": fa_val_z[z_sel],
              "test_fa_int": fa_rate(te_i, h=h_sel), "test_fa_thr": fa_rate(te_i, z=z_sel), "c0": c0, "cap": cap}
    ev_rows = []
    if name == "D2":
        from c2d.data import d2_calit2
        ev = d2_calit2.load_events()
        sl = slice(int(te_i[0]), int(te_i[-1]) + 1)
        c, az, mr = score(y, sl)
        ali = (c >= h_sel) | (mr >= miss_alarm)
        alt = az >= z_sel
        tts = ts[sl]
        for _, e in ev.iterrows():
            m = (tts >= e["begin_ts"]) & (tts <= e["end_ts"] + pd.Timedelta(minutes=2 * fs.step_min))
            if m.any():
                ev_rows.append({"event": e["name_field"], "begin": str(e["begin_ts"]), "integrity_alarm": bool(ali[m].any()), "threshold_alarm": bool(alt[m].any())})
    g = rng(0, "e6-real", name)
    rows = []
    for fam in ("step", "drift", "replay", "surge_time_dropout"):
        for mag in MAGS:
            for rep in range(n_rep):
                D = int(round(g.uniform(2.0, 12.0) * 60 / fs.step_min))
                if fam == "surge_time_dropout":
                    day0 = te_i[0] // spd + 2
                    day = int(g.integers(day0, te_i[-1] // spd - 1))
                    t0 = day * spd + int(np.nanargmax(expected[day * spd:(day + 1) * spd])) - int(60 / fs.step_min)
                else:
                    t0 = int(g.integers(te_i[0] + spd + 96, te_i[-1] - D - 20))
                t1 = t0 + D
                ya = y.copy()
                if fam == "step":
                    ya[t0:t1] = ya[t0:t1] + mag * cap
                elif fam == "drift":
                    ya[t0:t1] = ya[t0:t1] + mag * cap * np.arange(1, D + 1) / D
                elif fam == "replay":
                    ya[t0:t1] = y[t0 - spd:t1 - spd]
                else:
                    ya[t0:t1] = np.nan
                sl = slice(t0 - 96, min(len(y), t1 + 20))
                c, az, mr = score(ya, sl)
                c = c - 0.0
                w = slice(96, 96 + D + 4)
                zr = (ya[sl] - expected[sl]) / (c0 * np.sqrt(expected[sl] + 1.0))
                c2 = _cusum_path(np.clip(zr[95:], -8, 8))
                c2 = np.concatenate([np.zeros(95), c2])
                al_i = (c2[w] >= h_sel) | (mr[w] >= miss_alarm)
                al_t = az[w] >= z_sel
                rows.append({"dataset": name, "family": fam, "magnitude": mag, "rep": rep, "int_det": bool(al_i.any()),
                             "thr_det": bool(al_t.any()), "int_ttd": int(np.argmax(al_i)) if al_i.any() else -1,
                             "thr_ttd": int(np.argmax(al_t)) if al_t.any() else -1})
    return rows, out_fa, ev_rows


def _loop_task(args):
    warnings.filterwarnings("ignore")
    seed, scenario = args
    from c2d.closedloop import loop
    from c2d.closedloop.attack_stream import StreamAttack
    ctx = loop.prepare(seed, scenario)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    ref = loop.run_episode(ctx, "c2d", 0.4)
    k = {}
    for (t, o, d, kk) in ref["executed"]:
        k[d] = k.get(d, 0) + kk
    if not k:
        return []
    j = max(k, key=k.get)
    first = min(t for (t, o, d, kk) in ref["executed"] if d == j)
    onset = max(ctx.t_start, first - 6)
    kappa = ctx.models[j].kappa
    rows = []
    for method in ("c2d", "c2d_no_integrity"):
        e0 = loop.metrics(ctx, loop.run_episode(ctx, method, 0.4), base)
        rows.append({"seed": seed, "scenario": scenario, "attack": "none", "magnitude": 0.0, "method": method, "E": e0["E"], "moved": e0["moved"]})
    for fam, mags in (("step", (0.2, 0.4)), ("drift", (0.2, 0.4)), ("consistent_falsification", (0.2, 0.4)), ("surge_time_dropout", (0.0,))):
        for mag in mags:
            for method in ("c2d", "c2d_no_integrity"):
                a = StreamAttack(fam, j, onset, 24, mag, float(ctx.cap[j]), kappa, sign=-1)
                ev = loop.run_episode(ctx, method, 0.4, attack_fn=a)
                m = loop.metrics(ctx, ev, base)
                rows.append({"seed": seed, "scenario": scenario, "attack": fam, "magnitude": mag, "method": method, "E": m["E"], "moved": m["moved"],
                             "min_I_target": float(ev["I"][j].min())})
    return rows


def run(seeds: list[int] | None = None, workers: int = 8, n_rep_s: int = 6, n_rep_real: int = 20) -> dict:
    lab = run_label()
    out = RESULTS_DIR / "E6" / lab
    seeds = seeds if seeds is not None else (DEV_SEEDS if lab == "dev" else list(range(int(get("statistics.seeds", 30)))))
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        s_res = list(ex.map(_s_task, [(s, n_rep_s) for s in seeds]))
        real_res = list(ex.map(_real_task, [(n, n_rep_real) for n in ("D1", "D2", "D3-fukui", "D3-tojinbo")]))
        loop_res = list(ex.map(_loop_task, [(s, sc) for s in seeds for sc in ("all_near_capacity", "ramadan_like_surge")]))
    summary = {"run_label": lab, "seeds": seeds}
    summary.update(_summ_s(s_res, out))
    summary.update(_summ_real(real_res, out))
    summary.update(_summ_loop(loop_res, out))
    return summary


def _summ_s(s_res, out) -> dict:
    rows = pd.DataFrame([r for rr, _ in s_res for r in rr])
    fa = pd.DataFrame([r for _, ff in s_res for r in ff])
    rows.to_csv(out / "attacks_S_all.csv", index=False)
    fav = fa[fa.window == "val"].groupby(["detector", "param"]).agg(ep=("episodes", "sum"), sd=("site_days", "sum")).reset_index()
    fav["fa_per_site_day"] = fav.ep / fav.sd
    tun = rows[rows.family.isin(TUNING)]
    cand = []
    for h in H_GRID:
        cand.append({"detector": "integrity", "param": h, "detection_tuning": float(tun[f"int_det_{h:g}"].mean()),
                     "fa_val": float(fav[(fav.detector == "integrity") & (fav.param == h)].fa_per_site_day.iloc[0])})
    for z in Z_GRID:
        cand.append({"detector": "threshold", "param": z, "detection_tuning": float(tun[f"thr_det_{z:g}"].mean()),
                     "fa_val": float(fav[(fav.detector == "threshold") & (fav.param == z)].fa_per_site_day.iloc[0])})
    cand = pd.DataFrame(cand)
    write_table(cand, out / "table_e6_tuning", 3, "E6 tuning grid (tuning families only; FA on the clean validation window)")
    sel = {}
    for det in ("integrity", "threshold"):
        c = cand[cand.detector == det]
        ok = c[c.fa_val <= FA_MAX]
        pick = ok.sort_values(["detection_tuning", "param"], ascending=[False, True]).iloc[0] if len(ok) else c.sort_values("fa_val").iloc[0]
        sel[det] = float(pick.param)
    note = "max tuning-family detection subject to validation FA <= FA_MAX"
    if run_label() != "dev":
        frozen = json.loads((RESULTS_DIR / "E6" / "dev" / "tuned_params.json").read_text(encoding="utf-8"))["selected"]
        note = f"frozen from dev seeds 100-104 (X-G3-6); re-selection on this run's own grid would give {sel}"
        sel = {k: float(v) for k, v in frozen.items()}
    write_json({"selected": sel, "fa_max_per_site_day": FA_MAX, "rule": note}, out / "tuned_params.json")
    h, z = sel["integrity"], sel["threshold"]
    tab = []
    for (fam, mag), g in rows.groupby(["family", "magnitude"]):
        for det, col, tcol in (("integrity", f"int_det_{h:g}", f"int_ttd_{h:g}"), ("threshold", f"thr_det_{z:g}", f"thr_ttd_{z:g}")):
            per_seed = g.groupby("seed")[col].mean().to_numpy()
            lo, hi = boot_ci(per_seed, B=2000)
            d = g[g[col]]
            tab.append({"family": fam, "split": "tuning" if fam in TUNING else "held_out", "magnitude": mag, "detector": det,
                        "detection_rate": float(g[col].mean()), "ci_lo": lo, "ci_hi": hi, "time_to_detect_slots": float(d[tcol].mean()) if len(d) else float("nan"),
                        "n_attacks": len(g)})
    tab = pd.DataFrame(tab)
    write_table(tab, out / "table_e6_detection_S", 3, f"E6a on S: detection (integrity h={h:g}, threshold z={z:g}); CI over seeds")
    fat = fa[fa.window == "test"].groupby(["detector", "param"]).agg(ep=("episodes", "sum"), sd=("site_days", "sum")).reset_index()
    fat["fa_per_site_day"] = fat.ep / fat.sd
    fat = fat[((fat.detector == "integrity") & (fat.param == h)) | ((fat.detector == "threshold") & (fat.param == z))]
    write_table(fat, out / "table_e6_false_alarms_S", 4, "E6a on S: false-alarm episodes per site-day on the clean test window")
    _fig_s(tab, out)
    return {"S_selected": sel, "S_false_alarms": fat.to_dict("records")}


def _summ_real(real_res, out) -> dict:
    rows = pd.DataFrame([r for rr, _, _ in real_res for r in rr])
    fa = pd.DataFrame([f for _, f, _ in real_res])
    ev = [dict(e, dataset="D2") for _, _, ee in real_res for e in ee]
    tab = []
    for (ds, fam, mag), g in rows.groupby(["dataset", "family", "magnitude"]):
        for det, col, tcol in (("integrity", "int_det", "int_ttd"), ("threshold", "thr_det", "thr_ttd")):
            d = g[g[col]]
            tab.append({"dataset": ds, "family": fam, "magnitude": mag, "detector": det, "detection_rate": float(g[col].mean()),
                        "time_to_detect_slots": float(d[tcol].mean()) if len(d) else float("nan"), "n_attacks": len(g)})
    write_table(pd.DataFrame(tab), out / "table_e6_detection_real", 3, "E6a on D1-D3: detection with the seasonal-residual detectors")
    write_table(fa, out / "table_e6_false_alarms_real", 3, "E6a on D1-D3: thresholds chosen on validation; test false-alarm episodes per day")
    if ev:
        e = pd.DataFrame(ev)
        write_table(e, out / "table_e6_d2_events", 3, "D2 listed events in the test weeks: alarm raised (true positives, not attacks)")
    return {"real_false_alarms": fa.to_dict("records"), "d2_events_detected": {"n": len(ev), "integrity": int(sum(e["integrity_alarm"] for e in ev)),
                                                                              "threshold": int(sum(e["threshold_alarm"] for e in ev))}}


def _summ_loop(loop_res, out) -> dict:
    df = pd.DataFrame([r for rr in loop_res for r in rr])
    if df.empty:
        return {}
    df.to_csv(out / "closed_loop_attacks_all.csv", index=False)
    piv = df.pivot_table(index=["scenario", "attack", "magnitude", "seed"], columns="method", values="E").reset_index()
    piv["prevented"] = piv["c2d_no_integrity"] - piv["c2d"]
    rows = []
    for (sc, a, m), g in piv.groupby(["scenario", "attack", "magnitude"]):
        lo, hi = boot_ci(g["prevented"].to_numpy(), B=2000)
        rows.append({"scenario": sc, "attack": a, "magnitude": m, "E_no_integrity": float(g["c2d_no_integrity"].mean()), "E_c2d": float(g["c2d"].mean()),
                     "exceedance_prevented": float(g["prevented"].mean()), "ci_lo": lo, "ci_hi": hi, "n_seeds": len(g)})
    t = pd.DataFrame(rows)
    write_table(t, out / "table_e6_exceedance_prevented", 3, "E6b: closed-loop hiding attack on the main destination; E in person-hours, prevented = no-integrity minus C2D")
    return {"closed_loop_prevented": t.to_dict("records")}


def _fig_s(tab: pd.DataFrame, out) -> None:
    f, axes = plotstyle.fig(plotstyle.DBL_W, 2.3, ncols=2, sharey=True)
    for ax, split in zip(axes, ("tuning", "held_out")):
        for (fam, det), g in tab[tab.split == split].groupby(["family", "detector"]):
            g = g.sort_values("magnitude")
            ax.plot(g.magnitude * 100, g.detection_rate, marker="o", ms=2.5, ls="-" if det == "integrity" else "--", label=f"{fam.replace('_', ' ')} ({det})")
        ax.set_title("tuning families" if split == "tuning" else "held-out families")
        ax.set_xlabel("attack magnitude (% of capacity)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("detection rate")
    axes[0].legend(fontsize=5.5, frameon=False)
    axes[1].legend(fontsize=5.5, frameon=False)
    plotstyle.save(f, out / "fig_e6_detection_S.pdf")
