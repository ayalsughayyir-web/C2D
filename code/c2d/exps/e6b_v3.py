"""E6b-v3 (stage v3, prereg `e6b_v3`, hypothesis H8): adversary-realistic hiding attack on the least-spare destination.

Reference run: v3, true compliance 0.4, no attack, on the reference day of (seed, scenario). From its executed moves
  * least_spare_capacity (primary): per destination the largest executed move (most people, ties earliest); its planned arrival slot is
    departure + tau(origin, destination); spare = capacity - mu(arrival slot), with mu the planner's predictive mean (u = 0, moves in transit
    included) from the solve that committed the move (Q-G7-1 A); target = smallest spare (ties: larger moved volume, lower site index);
    onset = arrival slot - 4 (clipped to the first slot of the day); 24 slots.
  * most_volume (comparison, exactly as v2a E6b, Q-G7-2 A): the destination with the largest total number moved; onset = first move to it
    - 6 (clipped); 24 slots.
Attacks (sign -1, E6b injector): step, drift, consistent_falsification at 0.2 and 0.4 of capacity, surge_time_dropout (magnitude 0).
Methods under the same attacks: v3 and "v3 + v2 coupling" (= the frozen v2a C2D). A (seed, scenario) with no executed move has no attack run.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, get, run_label
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci, holm
from c2d.exps.e5_v3 import CONF_SEEDS, DEV_SEEDS, V3_OVER, B

SCEN = ("ramadan_like_surge", "all_near_capacity")
ATTACKS = (("step", 0.2), ("step", 0.4), ("drift", 0.2), ("drift", 0.4), ("consistent_falsification", 0.2), ("consistent_falsification", 0.4),
           ("surge_time_dropout", 0.0))
H8_FAMILIES = ("step", "drift", "consistent_falsification")
DUR = 24
WIN_AFTER = 4
DT_H = 0.25


def seeds_for(lab: str) -> list[int]:
    return CONF_SEEDS if lab == "confirmatory_v3" else DEV_SEEDS


def out_dir(lab: str):
    return RESULTS_DIR / "E6b_v3" / lab


def _targets(ctx, ref: dict) -> dict:
    """Attack site and onset of the two targetings from the v3 reference run (None if it executed no move)."""
    ex = ref["executed"]
    if not ex:
        return {}
    vol: dict[int, float] = {}
    best: dict[int, tuple] = {}
    first: dict[int, int] = {}
    for (t, o, d, k) in ex:
        vol[d] = vol.get(d, 0.0) + k
        first[d] = min(first.get(d, t), t)
        if d not in best or k > best[d][0] or (k == best[d][0] and t < best[d][1]):
            best[d] = (k, t, o)
    spare = {}
    for d, (k, t, o) in best.items():
        a = t + int(ctx.tau[o, d])
        spare[d] = (float(ctx.cap[d]) - ref["commit_mu"][(t, int(o), int(d))], a, t, o, k)
    j_ls = min(spare, key=lambda d: (spare[d][0], -vol[d], d))
    a_ls = spare[j_ls][1]
    j_mv = max(vol, key=lambda d: (vol[d], -d))
    return {"least_spare": {"site": int(j_ls), "onset": int(max(ctx.t_start, a_ls - 4)), "arrival": int(a_ls), "spare": float(spare[j_ls][0]),
                            "n_dest": len(spare), "move_k": float(spare[j_ls][4])},
            "most_volume": {"site": int(j_mv), "onset": int(max(ctx.t_start, first[j_mv] - 6)), "arrival": -1, "spare": float("nan"),
                            "n_dest": len(spare), "move_k": float(vol[j_mv])}}


def _site_metrics(ctx, ev: dict, base: np.ndarray, j: int, onset: int) -> dict:
    cap = float(ctx.cap[j])
    n = ev["n_true"][j]
    over = np.maximum(n - cap, 0.0)
    I_post = np.concatenate([ev["I"][:, 1:], ev["I_final"][:, None]], axis=1)[j]
    k0 = onset - ctx.t_start
    w = slice(k0, min(len(I_post), k0 + DUR + WIN_AFTER))
    al = np.flatnonzero(I_post[w] < 0.5)
    return {"E_site": float(DT_H * over.sum()), "E_induced_site": float(DT_H * (over * (base[j] <= cap)).sum()),
            "detected": bool(len(al)), "latency": int(al[0]) if len(al) else -1, "prealarm": bool(ev["I"][j, k0] < 0.5),
            "min_I_target": float(I_post[w].min())}


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario = args
    from c2d.closedloop import loop
    from c2d.closedloop.attack_stream import StreamAttack
    ctx = loop.prepare(seed, scenario)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    kw = {"v3": {"cfg_over": V3_OVER, "blind_rule": "nodata"}, "v3_plus_v2_coupling": {}}
    ref = {m: loop.run_episode(ctx, "c2d", 0.4, **k) for m, k in kw.items()}
    tg = _targets(ctx, ref["v3"])
    info = {"seed": seed, "scenario": scenario, "has_move": bool(tg), "day": ctx.day}
    if not tg:
        return info, []
    rows = []
    for tname, t in tg.items():
        j, onset = t["site"], t["onset"]
        kappa = ctx.models[j].kappa
        ident = {"seed": seed, "scenario": scenario, "targeting": tname, "site": j, "onset": onset, "arrival": t["arrival"], "spare": t["spare"],
                 "n_dest": t["n_dest"], "move_k": t["move_k"]}
        for m, ev in ref.items():
            rows.append({**ident, "attack": "none", "magnitude": 0.0, "method": m, "E": loop._metrics(ctx, ev, base)["E"],
                         "E_induced": loop._metrics(ctx, ev, base)["E_induced"], **_site_metrics(ctx, ev, base, j, onset)})
        for fam, mag in ATTACKS:
            for m, k in kw.items():
                a = StreamAttack(fam, j, onset, DUR, mag, float(ctx.cap[j]), kappa, sign=-1)
                ev = loop.run_episode(ctx, "c2d", 0.4, attack_fn=a, **k)
                mt = loop._metrics(ctx, ev, base)
                rows.append({**ident, "attack": fam, "magnitude": mag, "method": m, "E": mt["E"], "E_induced": mt["E_induced"], "moved": mt["moved"],
                             **_site_metrics(ctx, ev, base, j, onset)})
    return info, rows


def run(seeds: list[int] | None = None, workers: int = 12) -> dict:
    lab = run_label()
    od = out_dir(lab)
    od.mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds is not None else seeds_for(lab)
    todo = [(s, sc) for sc in SCEN for s in seeds]
    infos, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, t): t for t in todo}
        for i, f in enumerate(as_completed(futs), 1):
            info, r = f.result()
            infos.append(info)
            rows.extend(r)
            print(f"E6b_v3 task {i}/{len(todo)} done (seed {futs[f][0]}, {futs[f][1]}, has_move={info['has_move']})", flush=True)
    inf = pd.DataFrame(infos).sort_values(["scenario", "seed"]).reset_index(drop=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "targeting", "attack", "magnitude", "method", "seed"]).reset_index(drop=True)
    inf.to_csv(od / "reference_days.csv", index=False)
    df.to_csv(od / "episodes_all.csv", index=False)
    out = analyse(df, inf, od)
    out.update({"run_label": lab, "seeds": seeds, "n_episodes": int(len(df))})
    return out


def _p_two_sided(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if len(d) < 2 or not np.any(d != 0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method="zsplit").pvalue)
    except ValueError:
        return 1.0


def cells(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sc, tg, att, mag), g in df.groupby(["scenario", "targeting", "attack", "magnitude"]):
        if att == "none":
            continue
        v3 = g[g.method == "v3"].set_index("seed")
        vc = g[g.method == "v3_plus_v2_coupling"].set_index("seed")
        n0 = df[(df.scenario == sc) & (df.targeting == tg) & (df.attack == "none") & (df.method == "v3")].set_index("seed")
        seeds = v3.index.intersection(n0.index)
        harm = (v3.loc[seeds, "E"] - n0.loc[seeds, "E"])
        dEi = (v3.loc[seeds, "E_induced_site"] - n0.loc[seeds, "E_induced_site"])
        lo, hi = boot_ci(harm.to_numpy(), seed=0, B=B)
        row = {"scenario": sc, "targeting": tg, "attack": att, "magnitude": mag, "n": int(len(seeds)),
               "E_no_attack_v3": float(n0.loc[seeds, "E"].mean()), "E_attack_v3": float(v3.loc[seeds, "E"].mean()),
               "harm_mean": float(harm.mean()), "harm_ci_lo": lo, "harm_ci_hi": hi}
        if harm.mean() > 0:
            ratio = float(dEi.mean() / harm.mean())
            g_ = np.random.default_rng(0)
            idx = g_.integers(0, len(seeds), size=(B, len(seeds)))
            hb, db = harm.to_numpy()[idx].mean(1), dEi.to_numpy()[idx].mean(1)
            ok = hb > 0
            rb = db[ok] / hb[ok]
            row.update({"induced_share": ratio, "induced_share_ci_lo": float(np.quantile(rb, 0.025)), "induced_share_ci_hi": float(np.quantile(rb, 0.975))})
        else:
            row.update({"induced_share": np.nan, "induced_share_ci_lo": np.nan, "induced_share_ci_hi": np.nan})
        det = v3.loc[seeds, "detected"].astype(float)
        dl, dh = boot_ci(det.to_numpy(), seed=0, B=B)
        lat = v3.loc[seeds][v3.loc[seeds, "detected"].astype(bool)]["latency"].to_numpy(float)
        if len(lat):
            gb = np.random.default_rng(0)
            med = np.median(lat[gb.integers(0, len(lat), size=(B, len(lat)))], axis=1)
            ml, mh = float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))
        else:
            ml = mh = np.nan
        row.update({"detection_rate": float(det.mean()), "detection_ci_lo": dl, "detection_ci_hi": dh, "n_detected": int(len(lat)),
                    "median_latency_slots": float(np.median(lat)) if len(lat) else np.nan, "latency_ci_lo": ml, "latency_ci_hi": mh,
                    "prealarm_share": float(v3.loc[seeds, "prealarm"].astype(float).mean())})
        s2 = v3.index.intersection(vc.index)
        d = (vc.loc[s2, "E"] - v3.loc[s2, "E"])
        l2, h2 = boot_ci(d.to_numpy(), seed=0, B=B)
        row.update({"coupling_minus_v3_E": float(d.mean()), "coupling_ci_lo": l2, "coupling_ci_hi": h2, "coupling_p": _p_two_sided(d.to_numpy())})
        rows.append(row)
    t = pd.DataFrame(rows)
    t["coupling_p_holm"] = np.nan
    for tg, idx in t.groupby("targeting").groups.items():
        t.loc[idx, "coupling_p_holm"] = holm(t.loc[idx, "coupling_p"].to_numpy())
    return t


def noattack_rows(df: pd.DataFrame) -> pd.DataFrame:
    """(iv) without attack, descriptive: E(v3 + v2 coupling) - E(v3) on the reference day, per scenario and targeting."""
    rows = []
    for (sc, tg), g in df[df.attack == "none"].groupby(["scenario", "targeting"]):
        a = g[g.method == "v3"].set_index("seed")["E"]
        b = g[g.method == "v3_plus_v2_coupling"].set_index("seed")["E"]
        d = (b - a).dropna()
        lo, hi = boot_ci(d.to_numpy(), seed=0, B=B)
        rows.append({"scenario": sc, "targeting": tg, "n": int(len(d)), "E_v3": float(a.mean()), "E_coupling": float(b.mean()),
                     "coupling_minus_v3_E": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "p": _p_two_sided(d.to_numpy())})
    return pd.DataFrame(rows)


def h8(df: pd.DataFrame, seeds: list[int]) -> dict:
    """H8: mean over the 12 cells (2 scenarios x step/drift/consistent_falsification x 0.2/0.4) of the cell mean (over the seeds that have the
    cell) of the harm E(attack) - E(no attack) of v3 under least-spare targeting; percentile CI from B resamples of seeds, each seed carrying
    all its cells."""
    cols = [(sc, f, m) for sc in SCEN for f in H8_FAMILIES for m in (0.2, 0.4)]
    M = np.full((len(seeds), len(cols)), np.nan)
    d = df[(df.targeting == "least_spare") & (df.method == "v3")]
    for ci, (sc, f, m) in enumerate(cols):
        a = d[(d.scenario == sc) & (d.attack == f) & np.isclose(d.magnitude, m)].set_index("seed")["E"]
        n0 = d[(d.scenario == sc) & (d.attack == "none")].set_index("seed")["E"]
        h = (a - n0.reindex(a.index))
        for si, s in enumerate(seeds):
            if s in h.index:
                M[si, ci] = h[s]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = float(np.nanmean(np.nanmean(M, axis=0)))
        g = np.random.default_rng(0)
        idx = g.integers(0, len(seeds), size=(B, len(seeds)))
        bs = np.nanmean(np.nanmean(M[idx], axis=1), axis=1)
    lo, hi = float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))
    return {"statistic": "mean over 12 cells of the cell mean harm (person-hours)", "estimate": point, "ci_lo": lo, "ci_hi": hi,
            "supported": bool(lo > 0), "n_cells": len(cols), "n_per_cell": {f"{c[0]}|{c[1]}|{c[2]}": int(np.isfinite(M[:, i]).sum()) for i, c in enumerate(cols)}}


def exploratory_tables(df: pd.DataFrame, od) -> None:
    """EXPLORATORY summaries of existing outputs (REPLIES 2026-11-27 15:30, B.1; not part of the frozen design, no test, no hypothesis).
    (a) mean number of people moved by v3 per least-spare cell and without attack; (b) median spare capacity of the attacked destination per
    scenario (one value per seed: the spare is a property of the no-attack reference run, so it is taken once per seed)."""
    lab = run_label()
    d = df[(df.targeting == "least_spare") & (df.method == "v3")]
    rows = []
    for (sc, atk, mg), g in d[d.attack != "none"].groupby(["scenario", "attack", "magnitude"]):
        lo, hi = boot_ci(g["moved"].to_numpy(), seed=0, B=B)
        rows.append({"scenario": sc, "attack": atk, "magnitude": mg, "n": int(len(g)), "moved_mean": float(g["moved"].mean()), "moved_ci_lo": lo, "moved_ci_hi": hi,
                     "source": "E6b-v3 attack run"})
    e5 = pd.read_csv(RESULTS_DIR / "E5_v3" / "confirmatory_v3" / "episodes_all.csv")
    e5 = e5[(e5.method == "c2d_v3") & np.isclose(e5.v, 0.4)]
    for sc, g in d[d.attack == "none"].drop_duplicates(["scenario", "seed"]).groupby("scenario"):
        x = e5[(e5.scenario == sc) & e5.seed.isin(g.seed)]["moved"].to_numpy(float)
        lo, hi = boot_ci(x, seed=0, B=B)
        rows.append({"scenario": sc, "attack": "none", "magnitude": 0.0, "n": int(len(x)), "moved_mean": float(x.mean()), "moved_ci_lo": lo, "moved_ci_hi": hi,
                     "source": "E5-v3 run of v3 at true compliance 0.4, same seeds"})
    write_table(pd.DataFrame(rows), od / "table_e6bv3_exploratory_moved", 3,
                f"E6b-v3 {lab}, EXPLORATORY: mean people moved by v3 under each least-spare attack cell and without attack (95% bootstrap CI over seeds)")
    s = d[d.attack == "none"].drop_duplicates(["scenario", "seed"])
    rows = []
    for sc, g in s.groupby("scenario"):
        x = g["spare"].to_numpy(float)
        bs = np.median(np.random.default_rng(0).choice(x, size=(B, len(x)), replace=True), axis=1)
        rows.append({"scenario": sc, "n": int(len(x)), "spare_median": float(np.median(x)), "spare_ci_lo": float(np.quantile(bs, 0.025)),
                     "spare_ci_hi": float(np.quantile(bs, 0.975)), "spare_min": float(x.min()), "spare_max": float(x.max())})
    write_table(pd.DataFrame(rows), od / "table_e6bv3_exploratory_spare", 3,
                f"E6b-v3 {lab}, EXPLORATORY: median spare capacity (capacity minus the planner's no-move predictive mean at the arrival slot) of the least-spare attacked destination, per scenario (bootstrap CI of the median over seeds)")


def analyse(df: pd.DataFrame, inf: pd.DataFrame, od) -> dict:
    lab = run_label()
    exploratory_tables(df, od)
    t = cells(df)
    write_table(t, od / "table_e6bv3_cells", 3,
                f"E6b-v3 {lab}: per cell, harm to v3 (i), induced share at the attacked site (ii), operator alert (iii), coupling side arm (iv; two-sided Wilcoxon, Holm within targeting, descriptive)")
    write_table(noattack_rows(df), od / "table_e6bv3_noattack_coupling", 3, f"E6b-v3 {lab}: no attack, E(v3 + v2 coupling) - E(v3) on the reference day (descriptive)")
    n = inf.groupby("scenario").agg(seeds=("seed", "size"), with_move=("has_move", "sum")).reset_index()
    write_table(n, od / "table_e6bv3_n", 0, f"E6b-v3 {lab}: reference days with at least one executed move (attack runs exist only for these)")
    seeds = sorted(inf.seed.unique().tolist())
    h = h8(df, seeds)
    write_json(h, od / "verdict_h8.json")
    return {"H8": h, "n_with_move": n.to_dict("records")}


def reanalyse_exploratory(lab: str = "confirmatory_v3") -> None:
    """Only the two exploratory tables, from the existing episodes (no run, nothing else rewritten)."""
    import os
    os.environ["C2D_RUN_LABEL"] = lab
    od = out_dir(lab)
    exploratory_tables(pd.read_csv(od / "episodes_all.csv"), od)


def reanalyse(lab: str = "confirmatory_v3") -> dict:
    import os
    os.environ["C2D_RUN_LABEL"] = lab
    od = out_dir(lab)
    return analyse(pd.read_csv(od / "episodes_all.csv"), pd.read_csv(od / "reference_days.csv"), od)
