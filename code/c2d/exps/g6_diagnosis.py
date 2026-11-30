"""G6 Phase A: diagnose the gap between the v2 C2D planner and the deterministic planner (label dev_v3).

One factor at a time is changed from the frozen v2a planner, on the VALIDATION split (target day in the validation window, validation
seeds 0-9, scenarios ramadan_like_surge and all_near_capacity, true compliance 0.2, 0.4, 0.6, 1.0, 1.2). Nothing here touches the v2 test
window, the v2 results or the confirmatory seeds. Outputs go to results/G6_diagnosis/dev_v3/ and never enter claims.jsonl.

Factors (REPLIES 2026-11-26 10:00, B):
  A1 headroom multiplier k in mu + k sigma_tilde       A4 caps (alpha) and staggering (omega)
  A2 compliance applied to incoming people in the mean A5 integrity coupling (where, blind-site rule, gamma) + hiding attacks
  A3 destination eligibility                           A6 forecast moments (level uncertainty)
"""
from __future__ import annotations

import copy
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci

LABEL = "dev_v3"
SEEDS = list(range(10))
SCEN = ("ramadan_like_surge", "all_near_capacity")
VS = [0.2, 0.4, 0.6, 1.0, 1.2]
ROOT_OUT = RESULTS_DIR / "G6_diagnosis" / LABEL
OUT = ROOT_OUT / "val_W2"
SETTINGS = {"val_W2": None, "val_W0": "2026-09-01"}
K_GAUSS, K_UNIMODAL, K_CANTELLI = 1.645, 2.81, 4.36

VARIANTS: dict[str, tuple[str, dict, dict | None]] = {
    "v2": ("A0", {}, None),
    "A1_k=0": ("A1", {"k_override": 0.0}, None),
    "A1_k=1.645": ("A1", {"k_override": K_GAUSS}, None),
    "A1_k=2.81": ("A1", {"k_override": K_UNIMODAL}, None),
    "A2_psi_in=0.4": ("A2", {"psi_in": 0.4}, None),
    "A2_psi_in=0.2": ("A2", {"psi_in": 0.2}, None),
    "A3_eligibility_by_row": ("A3", {"elig_mode": "row"}, None),
    "A4_alpha=0.5": ("A4", {"alpha": 0.5}, None),
    "A4_alpha=1.0": ("A4", {"alpha": 1.0}, None),
    "A4_staggering_off": ("A4", {"omega": 1.0}, None),
    "A5_gamma=0": ("A5", {"gamma": 0.0}, None),
    "A5_gamma=0.5": ("A5", {"gamma": 0.5}, None),
    "A5_gamma=2": ("A5", {"gamma": 2.0}, None),
    "A5_inflate_destinations_only": ("A5", {"gam_where": "dest"}, None),
    "A5_inflate_origins_only": ("A5", {"gam_where": "origin"}, None),
    "A5_blind_rule_off": ("A5", {"blind_excl": False}, None),
    "A5_gamma=0_blind_rule_off": ("A5", {"gamma": 0.0, "blind_excl": False}, None),
    "A6_no_level_uncertainty": ("A6", {}, {"sd_ratio": 0.0}),
}
A5_ATTACK_VARIANTS = ("v2", "A5_gamma=0", "A5_gamma=0.5", "A5_gamma=2", "A5_inflate_destinations_only", "A5_inflate_origins_only",
                      "A5_blind_rule_off", "A5_gamma=0_blind_rule_off")
ATTACKS = (("step", (0.2, 0.4)), ("drift", (0.2, 0.4)), ("consistent_falsification", (0.2, 0.4)), ("surge_time_dropout", (0.0,)))
BASE = ("none", "oracle", "threshold", "deterministic")


def _forecast_calibration(ctx, H: int = 12) -> list[dict]:
    """No-action day: standardised errors of the filter's predictive moments at the horizons the planner uses."""
    from c2d.closedloop import loop
    eng = ctx.engine.clone()
    obs = copy.deepcopy(ctx.observer)
    stp = [s.clone() for s in ctx.steppers]
    S = eng.S
    t0, t1 = ctx.t_start, ctx.t_start + loop.DAY
    mu = np.zeros((t1 - t0, S, H))
    sd = np.zeros((t1 - t0, S, H))
    for t in range(t0, t1):
        for s in range(S):
            m, v = stp[s].forecast(H)
            mu[t - t0, s], sd[t - t0, s] = m[1:], np.sqrt(v[1:])
        eng.step([])
        for s in range(S):
            y = obs.observe(s, t, int(eng.n[s, t]), int(eng.a[s, t]), int(eng.d[s, t]))
            stp[s].step(t, *y)
    rows = []
    for t in range(t0, t1 - 1 - H):
        for s in range(S):
            for m in range(H):
                truth = float(eng.n[s, t + 1 + m])
                rows.append((s, m + 1, truth, mu[t - t0, s, m], sd[t - t0, s, m], float(ctx.cap[s])))
    return rows


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, window_start = args
    from c2d.closedloop import loop
    from c2d.closedloop.attack_stream import StreamAttack
    ctx = loop.prepare(seed, scenario, split="val", window_start=window_start)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    ref = {"seed": seed, "scenario": scenario, "day": ctx.day}
    rows = [{**ref, "variant": "none", "factor": "base", "v": np.nan, **loop.metrics(ctx, none, base, extra=True)}]
    ev = loop.run_episode(ctx, "oracle", 1.0)
    rows.append({**ref, "variant": "oracle", "factor": "base", "v": 1.0, **loop.metrics(ctx, ev, base, extra=True)})
    for m in ("threshold", "deterministic"):
        for v in VS:
            rows.append({**ref, "variant": m, "factor": "base", "v": v, **loop.metrics(ctx, loop.run_episode(ctx, m, v), base, extra=True)})
    for name, (fac, over, step_over) in VARIANTS.items():
        for v in VS:
            ev = loop.run_episode(ctx, "c2d", v, cfg_over=over, step_over=step_over)
            rows.append({**ref, "variant": name, "factor": fac, "v": v, **loop.metrics(ctx, ev, base, extra=True)})
    arows = []
    refrun = loop.run_episode(ctx, "c2d", 0.4)
    k = {}
    for (t, o, d, kk) in refrun["executed"]:
        k[d] = k.get(d, 0) + kk
    if k:
        j = max(k, key=k.get)
        first = min(t for (t, o, d, kk) in refrun["executed"] if d == j)
        onset = max(ctx.t_start, first - 6)
        kappa = ctx.models[j].kappa
        for name in A5_ATTACK_VARIANTS:
            _, over, step_over = VARIANTS[name]
            ev = loop.run_episode(ctx, "c2d", 0.4, cfg_over=over, step_over=step_over)
            arows.append({**ref, "variant": name, "attack": "none", "magnitude": 0.0, "target": j, **loop.metrics(ctx, ev, base, extra=True)})
            for fam, mags in ATTACKS:
                for mag in mags:
                    a = StreamAttack(fam, j, onset, 24, mag, float(ctx.cap[j]), kappa, sign=-1)
                    ev = loop.run_episode(ctx, "c2d", 0.4, cfg_over=over, step_over=step_over, attack_fn=a)
                    arows.append({**ref, "variant": name, "attack": fam, "magnitude": mag, "target": j,
                                  "min_I_target": float(ev["I"][j].min()), **loop.metrics(ctx, ev, base, extra=True)})
    cal = [{**ref, "site": s, "h": h, "truth": a, "mu": b, "sd": c, "cap": d} for (s, h, a, b, c, d) in _forecast_calibration(ctx)]
    return rows, arows, cal


def _ci(x) -> tuple[float, float]:
    return boot_ci(np.asarray(x, float), B=2000)


def factor_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sc, var, v), g in df.groupby(["scenario", "variant", "v"], dropna=False):
        row = {"scenario": sc, "factor": g["factor"].iloc[0], "variant": var, "v": v, "n_seeds": len(g)}
        for k in ("E", "E_induced", "moved", "VHR", "visitor_cost_min", "n_advisories", "rejected", "infeasible"):
            lo, hi = _ci(g[k])
            row[k], row[k + "_lo"], row[k + "_hi"] = float(g[k].mean()), lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def gap_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share of the E gap (v2 C2D minus deterministic at psi = 0.4) that a factor closes, and share of the E_induced protection at psi = 1.2
    that it gives up. Bootstrap over seeds (paired); `pooled` averages the two scenarios per seed."""
    rng = np.random.default_rng(0)
    out = []
    for pooled in (False, True):
        scs = [("pooled",)] if pooled else [(s,) for s in SCEN]
        for (sc,) in scs:
            d = df if pooled else df[df.scenario == sc]
            g = d.groupby(["seed", "variant", "v"], dropna=False)[["E", "E_induced", "moved"]].mean()
            seeds = sorted(d.seed.unique())

            def col(var, v, m):
                return np.array([g.loc[(s, var, v), m] for s in seeds])
            e_v2, e_det = col("v2", 0.4, "E"), col("deterministic", 0.4, "E")
            i_v2, i_det = col("v2", 1.2, "E_induced"), col("deterministic", 1.2, "E_induced")
            gap, prot = e_v2 - e_det, i_det - i_v2
            idx = rng.integers(0, len(seeds), size=(2000, len(seeds)))
            for var in VARIANTS:
                if var == "v2":
                    continue
                e_var, i_var = col(var, 0.4, "E"), col(var, 1.2, "E_induced")
                red, lost = e_v2 - e_var, i_var - i_v2
                row = {"scope": sc if not pooled else "pooled", "factor": VARIANTS[var][0], "variant": var,
                       "gap_E_v2_minus_det_at_0.4": float(gap.mean()), "E_reduction_by_factor_at_0.4": float(red.mean()),
                       "protection_E_induced_det_minus_v2_at_1.2": float(prot.mean()), "E_induced_increase_by_factor_at_1.2": float(lost.mean())}
                bs_red = np.array([red[i].mean() for i in idx])
                row["E_reduction_lo"], row["E_reduction_hi"] = np.percentile(bs_red, [2.5, 97.5])
                bs_lost = np.array([lost[i].mean() for i in idx])
                row["E_induced_increase_lo"], row["E_induced_increase_hi"] = np.percentile(bs_lost, [2.5, 97.5])
                gaps = np.array([gap[i].mean() for i in idx])
                prots = np.array([prot[i].mean() for i in idx])
                row["gap_lo"], row["gap_hi"] = np.percentile(gaps, [2.5, 97.5])
                row["protection_lo"], row["protection_hi"] = np.percentile(prots, [2.5, 97.5])
                row["share_of_gap_closed"] = float(red.mean() / gap.mean()) if abs(gap.mean()) > 1e-9 else float("nan")
                row["share_of_protection_given_up"] = float(lost.mean() / prot.mean()) if abs(prot.mean()) > 1e-9 else float("nan")
                row["shares_defined"] = bool(row["gap_lo"] > 0 and row["protection_lo"] > 0)
                out.append(row)
    return pd.DataFrame(out)


def calibration_table(cal: pd.DataFrame) -> pd.DataFrame:
    cal = cal.copy()
    cal["z"] = (cal.truth - cal.mu) / cal.sd.clip(lower=1e-9)
    cal["near"] = (cal.mu + cal.sd) > 0.7 * cal.cap
    cal["hbin"] = pd.cut(cal.h, [0, 4, 8, 12], labels=["h1-4", "h5-8", "h9-12"])
    out = []
    for scope, d in (("all", cal), ("near_capacity (mu + sd > 0.7 cap)", cal[cal.near])):
        for (sc, hb), g in list(d.groupby(["scenario", "hbin"], observed=True)) + [((sc, "all"), d[d.scenario == sc]) for sc in SCEN]:
            if len(g) == 0:
                continue
            row = {"subset": scope, "scenario": sc, "horizon": str(hb), "n": len(g), "z_mean": float(g.z.mean()), "z_sd": float(g.z.std()),
                   "z_q95": float(g.z.quantile(0.95)), "z_q99": float(g.z.quantile(0.99))}
            for k in (0.0, K_GAUSS, K_UNIMODAL, K_CANTELLI):
                row[f"P(n<=mu+{k}sd)"] = float((g.z <= k).mean())
            out.append(row)
    return pd.DataFrame(out)


def a5_tables(df: pd.DataFrame, att: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """A5: where does the integrity coupling cost or save exceedance, and does it hurt because destinations lose headroom?"""
    from scipy.stats import spearmanr
    rows = []
    a5 = att[att.attack == "none"]
    for (sc, var), g in a5.groupby(["scenario", "variant"]):
        ref = a5[(a5.scenario == sc) & (a5.variant == "A5_gamma=0")].set_index("seed")["E"]
        d = (g.set_index("seed")["E"] - ref).dropna()
        lo, hi = _ci(d)
        rows.append({"scenario": sc, "variant": var, "attack": "none", "magnitude": 0.0, "E": float(g.E.mean()), "E_diff_vs_gamma0": float(d.mean()),
                     "diff_lo": lo, "diff_hi": hi, "n": len(d)})
    for (sc, var, at, mg), g in att[att.attack != "none"].groupby(["scenario", "variant", "attack", "magnitude"]):
        ref = att[(att.scenario == sc) & (att.variant == "A5_gamma=0") & (att.attack == at) & (att.magnitude == mg)].set_index("seed")["E"]
        d = (g.set_index("seed")["E"] - ref).dropna()
        lo, hi = _ci(d)
        rows.append({"scenario": sc, "variant": var, "attack": at, "magnitude": mg, "E": float(g.E.mean()), "E_diff_vs_gamma0": float(d.mean()),
                     "diff_lo": lo, "diff_hi": hi, "n": len(d)})
    contrast = pd.DataFrame(rows)
    base = df[df.variant.isin(["v2", "A5_gamma=0", "A5_blind_rule_off", "A5_inflate_destinations_only", "A5_inflate_origins_only"])]
    mech = []
    for (sc, var), g in base.groupby(["scenario", "variant"]):
        mech.append({"scenario": sc, "variant": var, "I_deficit_mean": float(g.I_deficit.mean()), "site_slots_I_below_0.9": float(g.lowI_share.mean()),
                     "site_slots_blind": float(g.blind_share.mean()), "risk_solves_with_a_blind_site": float(g.blind_solve_slots.mean()),
                     "dest_candidates_per_risk_solve": float(g.dest_cand0_per_solve.mean()),
                     "dest_lost_to_blind_rule_per_risk_solve": float(g.dest_lost_blind_per_solve.mean()),
                     "dest_lost_to_inflation_per_risk_solve": float(g.dest_lost_infl_per_solve.mean()),
                     "headroom_lost_people_per_candidate_row": float(g.headroom_loss_per_solve.mean())})
    mech = pd.DataFrame(mech)
    cor = {}
    for sc in SCEN:
        a = df[(df.scenario == sc) & (df.variant == "v2") & df.v.isin(VS)].set_index(["seed", "v"])
        b = df[(df.scenario == sc) & (df.variant == "A5_gamma=0") & df.v.isin(VS)].set_index(["seed", "v"])
        dE = (a["E"] - b["E"]).dropna()
        for ex in ("I_deficit", "dest_lost_blind_per_solve", "dest_lost_infl_per_solve", "headroom_loss_per_solve"):
            x = a.loc[dE.index, ex]
            if len(dE) > 5 and x.nunique() > 1 and dE.nunique() > 1:
                r, p = spearmanr(x, dE)
                cor[f"{sc}:{ex}"] = {"spearman_rho": float(r), "p": float(p), "n": int(len(dE))}
            else:
                cor[f"{sc}:{ex}"] = {"spearman_rho": None, "p": None, "n": int(len(dE))}
    return contrast, mech, cor


def pareto_figure(df: pd.DataFrame) -> None:
    """E at compliance 0.4 (effectiveness) against E_induced at compliance 1.2 (harm under over-compliance); means over the seeds. The
    spread between seeds is large (it is mostly day-to-day variation) and the paired intervals are in the tables, so no bars are drawn."""
    f, axes = plotstyle.fig(plotstyle.DBL_W, 3.6, nrows=1, ncols=2)
    colors = {"base": "#5a5a5a", "A0": "#1b6ca8", "A1": "#d1495b", "A2": "#edae49", "A3": "#3c9a5f", "A4": "#6c4f9c", "A5": "#8c564b", "A6": "#17becf"}
    for ax, sc in zip(axes, SCEN):
        d = df[df.scenario == sc]
        for var, g in d.groupby("variant"):
            fac = g["factor"].iloc[0]
            e = g[np.isclose(g.v, 0.4)]["E"] if var not in ("none", "oracle") else g["E"]
            i = g[np.isclose(g.v, 1.2)]["E_induced"] if var not in ("none", "oracle") else g["E_induced"]
            if len(e) == 0 or len(i) == 0:
                continue
            mk = {"none": "x", "oracle": "*", "threshold": "s", "deterministic": "D"}.get(var, "o")
            ax.plot(i.mean(), e.mean(), mk, ms=4.5 if mk != "o" else 3.2, color=colors[fac], alpha=0.9)
            lab = var if fac in ("base", "A0") else var.split("_", 1)[1].replace("eligibility_by_row", "row").replace("inflate_", "infl ") \
                .replace("_only", "").replace("level_uncertainty", "levelunc")
            ax.annotate(lab, (i.mean(), e.mean()), fontsize=4.2, xytext=(1.5, 1.5), textcoords="offset points", color=colors[fac])
        ax.set_title(sc.replace("_", " "))
        ax.set_xlabel("E_induced at true compliance 1.2 (person-hours)")
        ax.set_xscale("symlog", linthresh=10)
    axes[0].set_ylabel("E at true compliance 0.4 (person-hours)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, label=k, ms=3.5) for k, c in colors.items()]
    f.legend(handles=h, loc="lower center", ncol=8, frameon=False, fontsize=6)
    f.subplots_adjust(bottom=0.24)
    plotstyle.save(f, OUT / "fig_a_pareto.pdf")

def _patch_task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, window_start, names = args
    from c2d.closedloop import loop
    ctx = loop.prepare(seed, scenario, split="val", window_start=window_start)
    base = loop.run_episode(ctx, "none", 0.4)["n_true"]
    ref = {"seed": seed, "scenario": scenario, "day": ctx.day}
    rows = []
    for name in names:
        fac, over, step_over = VARIANTS[name]
        for v in VS:
            ev = loop.run_episode(ctx, "c2d", v, cfg_over=over, step_over=step_over)
            rows.append({**ref, "variant": name, "factor": fac, "v": v, **loop.metrics(ctx, ev, base, extra=True)})
    return rows


def patch_variants(setting: str, names: list[str], workers: int = 8) -> dict:
    """Re-run `names` for every context of `setting` and replace their rows in episodes_all.csv. Used for the corrected factor A3: the first
    version of its implementation let the planner put volume into moves that arrive after the horizon at blind destinations, which the
    verifier rejected (rows of that version are dropped; the bug and its fix are in the Phase A report)."""
    set_setting(setting)
    df = pd.read_csv(OUT / "episodes_all.csv")
    df = df[df.variant != "A3_row_all_rows_enforced"]
    seeds = sorted(df.seed.unique())
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_patch_task, [(s, sc, SETTINGS[setting], names) for sc in SCEN for s in seeds]):
            rows += r
    df = df[~df.variant.isin(names)]
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(OUT / "episodes_all.csv", index=False)
    return analyse(setting)


def set_setting(setting: str) -> None:
    global OUT
    OUT = ROOT_OUT / setting


def run(setting: str = "val_W2", seeds: list[int] | None = None, workers: int = 8) -> dict:
    set_setting(setting)
    seeds = SEEDS if seeds is None else seeds
    OUT.mkdir(parents=True, exist_ok=True)
    rows, arows, cal = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, a, c in ex.map(_task, [(s, sc, SETTINGS[setting]) for sc in SCEN for s in seeds]):
            rows += r
            arows += a
            cal += c
    df, att, cal = pd.DataFrame(rows), pd.DataFrame(arows), pd.DataFrame(cal)
    df.to_csv(OUT / "episodes_all.csv", index=False)
    att.to_csv(OUT / "episodes_a5_attacks.csv", index=False)
    cal.to_csv(OUT / "forecast_errors.csv", index=False)
    return analyse(setting, df, att, cal)


def analyse(setting: str = "val_W2", df: pd.DataFrame | None = None, att: pd.DataFrame | None = None, cal: pd.DataFrame | None = None) -> dict:
    set_setting(setting)
    df = pd.read_csv(OUT / "episodes_all.csv") if df is None else df
    att = pd.read_csv(OUT / "episodes_a5_attacks.csv") if att is None else att
    cal = pd.read_csv(OUT / "forecast_errors.csv") if cal is None else cal
    write_table(factor_table(df), OUT / "table_a_factors", 3, "G6 Phase A (dev_v3, validation split, seeds 0-9): mean and 95% bootstrap CI over seeds")
    gap = gap_table(df)
    write_table(gap, OUT / "table_a_gap_decomposition", 3,
                "G6 Phase A: share of the E gap (v2 C2D minus deterministic at compliance 0.4) closed by one change, and share of the E_induced "
                "protection (deterministic minus v2 C2D at compliance 1.2) given up; bootstrap CI over seeds")
    write_table(calibration_table(cal), OUT / "table_a_forecast_calibration", 3, "G6 Phase A: calibration of the filter's predictive moments (no-action day)")
    contrast, mech, cor = a5_tables(df, att)
    write_table(contrast, OUT / "table_a5_attack_contrast", 3, "G6 Phase A5: E of each coupling variant minus gamma = 0, no attack and hiding attacks at compliance 0.4")
    write_table(mech, OUT / "table_a5_mechanism", 3, "G6 Phase A5: exposure of destinations to the integrity coupling (attack-free days, all compliance values)")
    write_json(cor, OUT / "a5_spearman.json")
    pareto_figure(df)
    return {"label": LABEL, "n_episodes": int(len(df)), "n_attack_episodes": int(len(att)), "days": df.groupby(["scenario", "seed"])["day"].first().to_dict().__repr__()[:600]}
