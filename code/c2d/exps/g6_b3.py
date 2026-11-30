"""G6 Phase B, B3': network-relative integrity (label dev_v3; REPLIES 2026-11-26 20:00, B).

The innovations and the conservation residual of each site are taken minus the cross-site median at the same slot (common-mode removal);
the CUSUM, the evidence rule and the tuning rule are those of the per-site detector (E6a: h = highest mean detection on the TUNING
families step, drift, replay subject to <= 0.05 false-alarm episodes per site-day on clean validation days).

(i)   blind share on attack-free surge days, v2 detector beside B3';
(ii)  detection rates of the five E6 families at 0.2 and 0.4 of capacity on dev seeds (0-19), same attacks for both detectors;
(iii) closed loop on top of the primary candidate: coupling gamma = 1 plus a blind rule fed by B3' against the same candidate without
      coupling (gamma = 0, no-data-only exclusion).
Pass: without attack E is not higher than without coupling by more than 5% of no-action E (pooled over scenarios and the five compliance
values); under the hiding attacks (compliance 0.4) E is lower in more than half the cells and lower on average, with a paired 95% CI
(bootstrap over seeds) that excludes 0.  Pass is judged on the primary development set val_W0; val_W2 is reported beside it.
Detection experiment: the first 12 validation days calibrate the filters' process noise and the CUSUM scales; the attacks and the false-alarm
count use the remaining validation days (clean false alarms: all of them).  The attacks are injected with the E6a injector (positive sign).
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci
from c2d.exps import g6_phaseb as pb

H_GRID = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 14.0)
TUNING = ("step", "drift", "replay")
FAMS = ("step", "drift", "replay", "consistent_falsification", "surge_time_dropout")
MAGS = (0.05, 0.10, 0.20, 0.40)
FA_MAX = 0.05
V2_H = 5.0
CAL_DAYS = 12
ROOT = pb.ROOT / "B3prime"


def _episodes(a: np.ndarray) -> int:
    a = np.asarray(a, bool)
    return int(np.sum(a[1:] & ~a[:-1]) + int(a[0]))


def _detect_task(args):
    warnings.filterwarnings("ignore")
    seed, setting, n_rep = args
    from c2d.estimation.pipeline import T0
    from c2d.estimation.stepper import KernelStepper, fit_site_model
    from c2d.integrity.score import IntegrityParams, IntegrityTracker, NetworkIntegrity
    from c2d.rng import rng
    from c2d.sim import attacks as atk
    from c2d.sim.counters import observe
    from c2d.sim.simulate import simulate
    st = pb.SETTINGS[setting]
    sim = simulate(seed, start=date.fromisoformat(st)) if st else simulate(seed)
    obs = observe(sim, "mixed", seed)
    S, T = sim.a.shape
    val = np.flatnonzero(sim.slots["split"].eq("val").to_numpy())
    V1, vend = int(val[0]) + CAL_DAYS * 96, int(val[-1]) + 1
    models = [fit_site_model(sim, obs, s, val_end=V1) for s in range(S)]
    params = IntegrityParams(h=7.0)
    vw = (int(val[0]), V1)

    def run_all(o, t_s, t_e, scales=None, reset_at=None):
        stp = [KernelStepper(models[s], t_start=t_s) for s in range(S)]
        site = [IntegrityTracker(models[s], params, vw if scales is None else None) for s in range(S)]
        net = NetworkIntegrity(models, params, vw if scales is None else None)
        if scales is not None:
            for s in range(S):
                site[s].scale = dict(scales["site"][s])
                net.trackers[s].scale = dict(scales["rel"][s])
        out = np.zeros((2, S, 2, t_e - t_s))
        for t in range(t_s, t_e):
            outs, ys = [], []
            for s in range(S):
                y = (o.y_snap[s, t], o.y_in[s, t], o.y_out[s, t])
                outs.append(stp[s].step(t, *y))
                ys.append(y)
            if reset_at is not None and t == reset_at:
                for tr in site + net.trackers:
                    tr.c = {k: (0.0, 0.0) for k in tr.c}
                    tr.miss_run = 0
            for s in range(S):
                site[s].update(t, outs[s], *ys[s])
            net.update_all(t, outs, ys)
            for s in range(S):
                out[0, s, :, t - t_s] = (site[s].last["cmax"], site[s].last["miss_run"])
                out[1, s, :, t - t_s] = (net.trackers[s].last["cmax"], net.trackers[s].last["miss_run"])
        return out, {"site": [dict(tr.scale) for tr in site], "rel": [dict(tr.scale) for tr in net.trackers]}

    clean, scales = run_all(obs, T0, vend)
    idx = np.arange(V1, vend) - T0
    days = len(idx) / 96.0
    fa = []
    for di, dn in enumerate(("site", "rel")):
        for h in H_GRID:
            n = sum(_episodes((clean[di, s, 0, idx] >= h) | (clean[di, s, 1, idx] >= 4)) for s in range(S))
            blind = float(np.mean([((clean[di, s, 0, idx] >= h) | (clean[di, s, 1, idx] >= 4)).mean() for s in range(S)]))
            fa.append({"seed": seed, "setting": setting, "detector": dn, "h": h, "episodes": n, "site_days": S * days, "alarm_share_clean": blind})
    g = rng(seed, "g6b3-attacks")
    rows = []
    t_first = V1 + 96
    for fam in FAMS + ("step_all_sites",):
        for mag in (MAGS if fam != "step_all_sites" else (0.2, 0.4)):
            for rep in range(n_rep):
                s = int(g.integers(0, S))
                D = int(round(g.uniform(2.0, 12.0) * 4))
                if fam == "surge_time_dropout":
                    day = int(g.integers(t_first // 96 + 1, vend // 96 - 1))
                    t0 = max(0, day * 96 + int(np.argmax(sim.n[s, day * 96:(day + 1) * 96])) - 4)
                else:
                    t0 = int(g.integers(t_first, vend - D - 60))
                if fam == "step_all_sites":
                    o_att = obs
                    for ss in range(S):
                        o_att, _ = atk.inject(o_att, sim, atk.Attack("step", ss, t0, D, mag))
                    sites = list(range(S))
                else:
                    o_att, _ = atk.inject(obs, sim, atk.Attack(fam, s, t0, D, mag))
                    sites = [s]
                t_s, t_e = t0 - 384, min(T, t0 + D + 60)
                arr, _ = run_all(o_att, t_s, t_e, scales=scales, reset_at=t0 - 1)
                w = slice(t0 - t_s, t0 + D + 4 - t_s)
                row = {"seed": seed, "setting": setting, "family": fam, "magnitude": mag, "rep": rep, "site": s, "onset": t0, "duration": D}
                for di, dn in enumerate(("site", "rel")):
                    for h in H_GRID:
                        al = np.zeros(arr.shape[3], bool)
                        for ss in sites:
                            al |= (arr[di, ss, 0] >= h) | (arr[di, ss, 1] >= 4)
                        row[f"{dn}_det_{h:g}"] = bool(al[w].any())
                rows.append(row)
    return rows, fa


def run_detection(setting: str, seeds: list[int] | None = None, workers: int = 10, n_rep: int = 6) -> dict:
    out = ROOT / setting
    out.mkdir(parents=True, exist_ok=True)
    seeds = pb.SEEDS if seeds is None else seeds
    rows, fa = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, f in ex.map(_detect_task, [(s, setting, n_rep) for s in seeds]):
            rows += r
            fa += f
    pd.DataFrame(rows).to_csv(out / "attacks_all.csv", index=False)
    pd.DataFrame(fa).to_csv(out / "false_alarms_all.csv", index=False)
    return analyse_detection(setting)


def analyse_detection(setting: str) -> dict:
    out = ROOT / setting
    att = pd.read_csv(out / "attacks_all.csv")
    fa = pd.read_csv(out / "false_alarms_all.csv")
    fav = fa.groupby(["detector", "h"]).agg(ep=("episodes", "sum"), sd=("site_days", "sum"), alarm=("alarm_share_clean", "mean")).reset_index()
    fav["fa_per_site_day"] = fav.ep / fav.sd
    tun = att[att.family.isin(TUNING)]
    cand = []
    for dn in ("site", "rel"):
        for h in H_GRID:
            f = fav[(fav.detector == dn) & (fav.h == h)].iloc[0]
            cand.append({"detector": dn, "h": h, "detection_tuning": float(tun[f"{dn}_det_{h:g}"].mean()), "fa_per_site_day": float(f.fa_per_site_day),
                         "alarm_share_clean": float(f.alarm)})
    cand = pd.DataFrame(cand)
    write_table(cand, out / "table_b3_tuning", 3, "B3' tuning grid (dev_v3, validation days; tuning families step, drift, replay; false alarms on clean validation days)")
    sel = {}
    for dn in ("site", "rel"):
        c = cand[cand.detector == dn]
        ok = c[c.fa_per_site_day <= FA_MAX]
        pick = ok.sort_values(["detection_tuning", "h"], ascending=[False, True]).iloc[0] if len(ok) else c.sort_values("fa_per_site_day").iloc[0]
        sel[dn] = float(pick.h)
    write_json({"selected_h": sel, "rule": f"highest mean detection on step/drift/replay subject to false alarms <= {FA_MAX} per site-day on clean validation days",
                "v2_h_in_use": V2_H}, out / "b3_tuned.json")
    tab = []
    for (fam, mag), g in att.groupby(["family", "magnitude"]):
        for name, dn, h in (("v2 detector (h = 5, as in v2)", "site", V2_H), ("per-site detector re-tuned here", "site", sel["site"]), ("B3' network-relative", "rel", sel["rel"])):
            col = f"{dn}_det_{h:g}"
            per_seed = g.groupby("seed")[col].mean().to_numpy()
            lo, hi = boot_ci(per_seed, B=2000)
            tab.append({"family": fam, "split": "tuning" if fam in TUNING else "held_out", "magnitude": mag, "detector": name, "h": h,
                        "detection_rate": float(g[col].mean()), "ci_lo": lo, "ci_hi": hi, "n_attacks": len(g)})
    tab = pd.DataFrame(tab)
    write_table(tab, out / "table_b3_detection", 3, "B3' detection rates (dev_v3, validation days; CI over seeds)")
    fat = []
    for name, dn, h in (("v2 detector (h = 5)", "site", V2_H), ("per-site detector re-tuned", "site", sel["site"]), ("B3'", "rel", sel["rel"])):
        f = fav[(fav.detector == dn) & (fav.h == h)].iloc[0]
        fat.append({"detector": name, "h": h, "fa_episodes_per_site_day": float(f.fa_per_site_day), "share_of_site_slots_in_alarm_clean_days": float(f.alarm)})
    write_table(pd.DataFrame(fat), out / "table_b3_false_alarms", 4, "B3' false-alarm episodes per site-day and alarm share on clean validation days")
    return {"selected_h": sel}


ATTACKS = (("step", (0.2, 0.4)), ("drift", (0.2, 0.4)), ("consistent_falsification", (0.2, 0.4)), ("surge_time_dropout", (0.0,)))


def arms(primary: str) -> dict:
    over, step, _ = pb.spec(primary)
    return {"nocoup": (over, step, "nodata", "site"),
            "b3": ({**over, "gamma": 1.0}, step, "integrity", "rel"),
            "v2_detector": ({**over, "gamma": 1.0}, step, "integrity", "site")}


def _loop_task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, setting, rel_h, primary = args
    from c2d.closedloop import loop
    from c2d.closedloop.attack_stream import StreamAttack
    pb._load_null()
    ctx = loop.prepare(seed, scenario, split="val", window_start=pb.SETTINGS[setting], rel_h=rel_h)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    ref = {"setting": setting, "seed": seed, "scenario": scenario, "day": ctx.day}
    rows = [{**ref, "arm": "none", "attack": "none", "magnitude": 0.0, "v": np.nan, **loop.metrics(ctx, none, base),
             "blind_share_site_detector": float((none["I"] < 0.5).mean()), "blind_share_b3": float((none["I_rel"] < 0.5).mean()),
             "any_blind_slots_site_detector": float((none["I"] < 0.5).any(axis=0).mean()), "any_blind_slots_b3": float((none["I_rel"] < 0.5).any(axis=0).mean())}]
    A = arms(primary)
    for name, (over, step, br, ig) in A.items():
        for v in pb.VS:
            ev = loop.run_episode(ctx, "c2d", v, cfg_over=over, step_over=step, blind_rule=br, integ=ig)
            rows.append({**ref, "arm": name, "attack": "none", "magnitude": 0.0, "v": v, **loop.metrics(ctx, ev, base),
                         "blind_share": float((ev["I"] < 0.5).mean())})
    over, step, br, ig = A["nocoup"]
    refrun = loop.run_episode(ctx, "c2d", 0.4, cfg_over=over, step_over=step, blind_rule=br)
    k = {}
    for (t, o, d, kk) in refrun["executed"]:
        k[d] = k.get(d, 0) + kk
    if not k:
        return rows
    j = max(k, key=k.get)
    first = min(t for (t, o, d, kk) in refrun["executed"] if d == j)
    onset = max(ctx.t_start, first - 6)
    kappa = ctx.models[j].kappa
    for fam, mags in ATTACKS:
        for mag in mags:
            for name, (over, step, br, ig) in A.items():
                a = StreamAttack(fam, j, onset, 24, mag, float(ctx.cap[j]), kappa, sign=-1)
                ev = loop.run_episode(ctx, "c2d", 0.4, cfg_over=over, step_over=step, blind_rule=br, integ=ig, attack_fn=a)
                rows.append({**ref, "arm": name, "attack": fam, "magnitude": mag, "v": 0.4, "target": j, **loop.metrics(ctx, ev, base),
                             "min_I_target": float(ev["I"][j].min())})
    return rows


def run_loop(setting: str, primary: str, rel_h: float, seeds: list[int] | None = None, workers: int = 10) -> dict:
    out = ROOT / setting
    out.mkdir(parents=True, exist_ok=True)
    seeds = pb.SEEDS if seeds is None else seeds
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_loop_task, [(s, sc, setting, rel_h, primary) for sc in pb.SCEN for s in seeds]):
            rows += r
    pd.DataFrame(rows).to_csv(out / "closed_loop_all.csv", index=False)
    return analyse_loop(setting, primary)


def analyse_loop(setting: str, primary: str) -> dict:
    out = ROOT / setting
    df = pd.read_csv(out / "closed_loop_all.csv")
    rng = np.random.default_rng(0)
    res: dict = {"setting": setting, "primary": primary}
    n0 = df[df.arm == "none"]
    bs = n0.groupby("scenario")[["blind_share_site_detector", "blind_share_b3", "any_blind_slots_site_detector", "any_blind_slots_b3"]].mean().reset_index()
    write_table(bs, out / "table_b3_blind_share", 4, "B3' (i): share of site-slots with I < 0.5 on attack-free target days without action (v2 per-site detector h = 5 vs B3')")
    res["blind_share"] = bs.to_dict("records")
    nocoup_none = df[(df.arm == "nocoup") & (df.attack == "none")]
    base04 = nocoup_none[np.isclose(nocoup_none.v, 0.4)].set_index(["scenario", "seed"])["E"]
    harm = []
    for (sc, fam, mag), g in df[(df.arm == "nocoup") & (df.attack != "none")].groupby(["scenario", "attack", "magnitude"]):
        d = (g.set_index("seed")["E"] - base04.loc[sc].reindex(g.seed.values).to_numpy()).dropna()
        lo, hi = boot_ci(d.to_numpy(), B=2000)
        harm.append({"scenario": sc, "attack": fam, "magnitude": mag, "n_seeds": len(d), "E_attack_minus_E_no_attack": float(d.mean()), "ci_lo": lo, "ci_hi": hi})
    write_table(pd.DataFrame(harm), out / "table_b3_attack_harm_nocoup", 3, "B3': harm of the hiding attacks to the planner without coupling (E under attack minus E without attack, compliance 0.4)")
    e_none = n0.groupby("seed")["E"].mean()
    seeds = sorted(df.seed.unique())
    tests = []
    for arm in ("b3", "v2_detector"):
        a = df[(df.arm == arm) & (df.attack == "none")].groupby(["seed", "scenario", "v"])["E"].mean()
        b = nocoup_none.groupby(["seed", "scenario", "v"])["E"].mean()
        d = (a - b).groupby("seed").mean()
        no_act = n0.groupby("seed")["E"].mean()
        diff, thr = float(d.mean()), 0.05 * float(no_act.mean())
        idx = rng.integers(0, len(d), size=(2000, len(d)))
        lo, hi = np.percentile([d.to_numpy()[i].mean() for i in idx], [2.5, 97.5])
        d4 = (a - b).xs(0.4, level="v").groupby("seed").mean()
        tests.append({"arm": arm, "setting": setting, "test": "no attack: E(coupled) - E(no coupling), pooled over scenarios and compliance values",
                      "mean_diff": diff, "ci_lo": float(lo), "ci_hi": float(hi), "limit_5pct_of_no_action_E": thr, "pass": bool(diff <= thr),
                      "mean_diff_at_compliance_0.4": float(d4.mean())})
        att = df[(df.arm.isin([arm, "nocoup"])) & (df.attack != "none")]
        cells = []
        for (sc, fam, mag), g in att.groupby(["scenario", "attack", "magnitude"]):
            p = g.pivot_table(index="seed", columns="arm", values="E")
            if arm not in p or "nocoup" not in p:
                continue
            dd = (p[arm] - p["nocoup"]).dropna()
            cl, ch = boot_ci(dd.to_numpy(), B=2000)
            cells.append({"arm": arm, "scenario": sc, "attack": fam, "magnitude": mag, "n_seeds": len(dd), "E_nocoup": float(p["nocoup"].mean()),
                          "E_coupled": float(p[arm].mean()), "diff_coupled_minus_nocoup": float(dd.mean()), "ci_lo": cl, "ci_hi": ch})
        cells = pd.DataFrame(cells)
        write_table(cells, out / f"table_b3_attack_cells_{arm}", 3, f"B3' (iii): E under hiding attacks, {arm} coupling minus no coupling, by cell (compliance 0.4)")
        piv = att.assign(cell=lambda x: x.scenario + "|" + x.attack + "|" + x.magnitude.astype(str)).pivot_table(index="seed", columns=["arm", "cell"], values="E")
        per_seed = (piv[arm] - piv["nocoup"]).mean(axis=1).dropna()
        idx = rng.integers(0, len(per_seed), size=(2000, len(per_seed)))
        lo, hi = np.percentile([per_seed.to_numpy()[i].mean() for i in idx], [2.5, 97.5])
        n_lower = int((cells.diff_coupled_minus_nocoup < 0).sum())
        tests.append({"arm": arm, "setting": setting, "test": "hiding attacks (compliance 0.4): E(coupled) - E(no coupling), mean over cells and seeds",
                      "mean_diff": float(per_seed.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "cells_lower": n_lower, "cells": int(len(cells)),
                      "pass": bool(n_lower > len(cells) / 2 and per_seed.mean() < 0 and hi < 0)})
    t = pd.DataFrame(tests)
    write_table(t, out / "table_b3_pass_tests", 3, "B3' (iii): pass tests on top of the primary candidate")
    res["tests"] = t.to_dict("records")
    return res
