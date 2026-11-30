"""Tables, selection walk-through and figures of G6 Phase B (label dev_v3). Reads results/G6_phaseB/dev_v3/<setting>/ written by g6_phaseb.run."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci
from c2d.exps import g6_phaseb as pb

SETTINGS = ("val_W0", "val_W2")
CAND_ALL = pb.CANDS


def load(setting: str) -> pd.DataFrame:
    return pd.read_csv(pb.ROOT / setting / "episodes_all.csv")


def pooled(df: pd.DataFrame, variant: str, v: float | None, col: str) -> pd.Series:
    """per seed: mean over the two scenarios"""
    d = df[df.variant == variant]
    d = d[d.v.isna()] if v is None else d[np.isclose(d.v, v)]
    return d.groupby("seed")[col].mean()


def factor_table(df: pd.DataFrame) -> pd.DataFrame:
    from c2d.exps import g6_diagnosis as g6
    return g6.factor_table(df)


def contrast_table(df: pd.DataFrame, names: list[str], ref: str = "v2", B: int = 2000) -> pd.DataFrame:
    """Each candidate against v2 (and the deterministic planner): E at compliance 0.4, E_induced at 1.2; paired bootstrap over seeds."""
    rng = np.random.default_rng(0)
    out = []
    for scope in ("pooled", *pb.SCEN):
        d = df if scope == "pooled" else df[df.scenario == scope]
        seeds = sorted(d.seed.unique())
        idx = rng.integers(0, len(seeds), size=(B, len(seeds)))

        def col(var, v, m):
            x = d[d.variant == var]
            x = x[x.v.isna()] if v is None else x[np.isclose(x.v, v)]
            return x.groupby("seed")[m].mean().reindex(seeds).to_numpy()
        e_ref, e_det, e_none = col(ref, 0.4, "E"), col("deterministic", 0.4, "E"), col("none", None, "E")
        i_ref, i_det = col(ref, 1.2, "E_induced"), col("deterministic", 1.2, "E_induced")
        gap, prot = e_ref - e_det, i_det - i_ref
        for var in names:
            e, i = col(var, 0.4, "E"), col(var, 1.2, "E_induced")
            red, lost = e_ref - e, i - i_ref
            row = {"scope": scope, "variant": var, "E_at_0.4": float(e.mean()), "E_ref_at_0.4": float(e_ref.mean()), "E_det_at_0.4": float(e_det.mean()),
                   "E_no_action": float(e_none.mean()), "E_lower_than_ref_by": float(red.mean()),
                   "E_induced_at_1.2": float(i.mean()), "E_induced_ref_at_1.2": float(i_ref.mean()), "E_induced_det_at_1.2": float(i_det.mean()),
                   "E_induced_higher_than_ref_by": float(lost.mean()), "gap_ref_minus_det": float(gap.mean()), "protection_det_minus_ref": float(prot.mean())}
            bs = np.array([red[j].mean() for j in idx])
            row["E_lower_lo"], row["E_lower_hi"] = np.percentile(bs, [2.5, 97.5])
            bs = np.array([lost[j].mean() for j in idx])
            row["E_induced_higher_lo"], row["E_induced_higher_hi"] = np.percentile(bs, [2.5, 97.5])
            row["share_of_gap_closed"] = float(red.mean() / gap.mean()) if abs(gap.mean()) > 1e-9 else float("nan")
            row["share_of_protection_given_up"] = float(lost.mean() / prot.mean()) if abs(prot.mean()) > 1e-9 else float("nan")
            row["E_minus_det_over_no_action"] = float((e - e_det).mean() / e_none.mean()) if e_none.mean() > 0 else float("nan")
            out.append(row)
    return pd.DataFrame(out)


def dip_table(setting: str) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(pb.ROOT / setting / "dip_tests.csv")
    rows = []
    for (sc, site), g in list(d.groupby(["scenario", "site"])) + [((sc, "all"), g) for sc, g in d.groupby("scenario")] + [(("both", "all"), d)]:
        rows.append({"setting": setting, "scenario": sc, "site": site, "n_tests": len(g), "n_rejected_5pct": int((g.p < pb.DIP_ALPHA).sum()),
                     "share_rejected": float((g.p < pb.DIP_ALPHA).mean()), "median_p": float(g.p.median()), "min_p": float(g.p.min()),
                     "median_sqrt_n_dip": float(g.sqrt_n_dip.median()), "median_skew": float(g["skew"].median())})
    share = float((d.p < pb.DIP_ALPHA).mean())
    return pd.DataFrame(rows), {"setting": setting, "share_rejected": share, "admissible": bool(share <= pb.DIP_MAX_REJECT), "n_tests": int(len(d))}


def coverage_table(setting: str) -> pd.DataFrame:
    c = pd.read_csv(pb.ROOT / setting / "coverage_counts.csv")
    g = c.groupby(["sample", "scenario", "rule", "subset", "horizon"])[["n", "covered"]].sum().reset_index()
    g["coverage"] = g.covered / g.n
    g2 = c.groupby(["sample", "rule", "subset", "horizon"])[["n", "covered"]].sum().reset_index()
    g2["coverage"] = g2.covered / g2.n
    g2["scenario"] = "both"
    out = pd.concat([g, g2], ignore_index=True)
    out.insert(0, "setting", setting)
    return out


def k_table(setting: str) -> pd.DataFrame:
    ks = json.loads((pb.ROOT / setting / "k_tables.json").read_text())
    rows = []
    for lv, lab in ((0, "mu + sd <= 0.7 cap"), (1, "mu + sd > 0.7 cap")):
        for b, bl in enumerate(("h1-4", "h5-8", "h9-12")):
            k = np.array([x["k"][lv][b] for x in ks])
            kf = np.array([x["k_filtered_estimate"][lv][b] for x in ks])
            n = np.array([x["n"][lv][b] for x in ks])
            rows.append({"setting": setting, "level": lab, "horizon": bl, "k_mean": float(k.mean()), "k_sd": float(k.std()), "k_min": float(k.min()),
                         "k_max": float(k.max()), "k_if_outcome_is_the_filtered_estimate_mean": float(kf.mean()), "points_per_cell_median": float(np.median(n)),
                         "contexts_with_cell_below_200_points": int((n < 200).sum()), "contexts": len(ks)})
    t = pd.DataFrame(rows)
    return t


def posterior_table(df: pd.DataFrame, setting: str) -> pd.DataFrame:
    d = df[df.variant.str.endswith("_PA") & df.psi_post_mean.notna()]
    g = d.groupby(["variant", "v"]).agg(post_mean=("psi_post_mean", "mean"), post_lo=("psi_post_lo", "mean"), post_hi=("psi_post_hi", "mean"),
                                        updates=("psi_post_updates", "mean")).reset_index()
    g.insert(0, "setting", setting)
    return g


def selection(dfs: dict[str, pd.DataFrame], dips: dict[str, dict], B: int = 4000) -> tuple[pd.DataFrame, dict]:
    """REPLIES 2026-11-26 20:00, C: eligibility (a)-(d) and the primary candidate."""
    rng = np.random.default_rng(1)
    rows = []
    for name in CAND_ALL:
        head, comp = name.split("_")
        r = {"candidate": name}
        for st in SETTINGS:
            df = dfs[st]
            i_c, i_v2, i_det = (pooled(df, x, 1.2, "E_induced") for x in (name, "v2", "deterministic"))
            lim = i_v2.mean() + 0.2 * (i_det.mean() - i_v2.mean())
            r[f"{st}_E_induced_1.2"], r[f"{st}_E_induced_v2"], r[f"{st}_E_induced_det"], r[f"{st}_E_induced_limit"] = float(i_c.mean()), float(i_v2.mean()), float(i_det.mean()), float(lim)
            r[f"{st}_protection_rule"] = bool(i_c.mean() <= lim)
            e_c, e_v2 = pooled(df, name, 0.4, "E"), pooled(df, "v2", 0.4, "E")
            d = (e_c - e_v2).to_numpy()
            idx = rng.integers(0, len(d), size=(B, len(d)))
            lo, hi = np.percentile([d[j].mean() for j in idx], [2.5, 97.5])
            r[f"{st}_E_0.4"], r[f"{st}_E_v2_0.4"] = float(e_c.mean()), float(e_v2.mean())
            r[f"{st}_E_diff_vs_v2"], r[f"{st}_E_diff_lo"], r[f"{st}_E_diff_hi"] = float(d.mean()), float(lo), float(hi)
            r[f"{st}_not_worse_than_v2"] = bool(d.mean() <= 0 or lo <= 0 <= hi)
        r["a_W0_protection"] = r["val_W0_protection_rule"]
        r["b_W2_E_not_higher_than_v2"] = r["val_W2_not_worse_than_v2"]
        r["c_W2_protection"] = r["val_W2_protection_rule"]
        r["d_admissible"] = True if head != "HU" else bool(all(dips[st]["admissible"] for st in SETTINGS))
        r["eligible"] = bool(r["a_W0_protection"] and r["b_W2_E_not_higher_than_v2"] and r["c_W2_protection"] and r["d_admissible"])
        r["simplicity_rank"] = pb.ORDER[head] + pb.ORDER[comp]
        rows.append(r)
    t = pd.DataFrame(rows)
    el = t[t.eligible]
    verdict: dict = {"eligible": el.candidate.tolist()}
    if len(el):
        best = float(el["val_W0_E_0.4"].min())
        close = el[el["val_W0_E_0.4"] <= best * 1.02]
        pick = close.sort_values(["simplicity_rank", "candidate"], key=lambda s: s if s.name == "simplicity_rank" else s.map(lambda c: pb.ORDER[c.split("_")[0]])).iloc[0]
        verdict.update({"primary": pick.candidate, "best_E_0.4_W0": best, "within_2pct": close.candidate.tolist()})
    else:
        verdict["primary"] = None
    return t, verdict


def pareto(df: pd.DataFrame, setting: str) -> None:
    f, axes = plotstyle.fig(plotstyle.DBL_W, 3.4, nrows=1, ncols=2)
    colors = {"base": "#5a5a5a", "v2": "#1b6ca8", "HC": "#d1495b", "HU": "#edae49", "HQ": "#3c9a5f"}
    for ax, sc in zip(axes, pb.SCEN):
        d = df[df.scenario == sc]
        for var, g in d.groupby("variant"):
            e = g[np.isclose(g.v, 0.4)]["E"] if var not in ("none", "oracle") else g["E"]
            i = g[np.isclose(g.v, 1.2)]["E_induced"] if var not in ("none", "oracle") else g["E_induced"]
            if len(e) == 0 or len(i) == 0:
                continue
            if "_" in var and var.split("_")[0] in ("HC", "HU", "HQ"):
                col, mk = colors[var.split("_")[0]], ("o" if var.endswith("PF") else "^")
                lab = var.replace("_", "/")
            else:
                col = colors["v2"] if var == "v2" else colors["base"]
                mk = {"none": "x", "oracle": "*", "threshold": "s", "deterministic": "D", "v2": "o"}[var]
                lab = var
            ax.plot(i.mean(), e.mean(), mk, ms=4.5, color=col, alpha=0.95)
            ax.annotate(lab, (i.mean(), e.mean()), fontsize=4.6, xytext=(1.5, 1.5), textcoords="offset points", color=col)
        ax.set_title(sc.replace("_", " "))
        ax.set_xlabel("E_induced at true compliance 1.2 (person-hours)")
        ax.set_xscale("symlog", linthresh=10)
    axes[0].set_ylabel("E at true compliance 0.4 (person-hours)")
    f.suptitle(f"{setting}: circles P-F, triangles P-A; colours: headroom rule", fontsize=6.5)
    plotstyle.save(f, pb.ROOT / setting / "fig_b_pareto.pdf")


def analyse(setting: str) -> dict:
    out = pb.ROOT / setting
    df = load(setting)
    write_table(factor_table(df), out / "table_b_factors", 3, f"G6 Phase B ({setting}, dev_v3, seeds 0-19): mean and 95% bootstrap CI over seeds")
    write_table(contrast_table(df, list(CAND_ALL)), out / "table_b_contrasts", 3, "G6 Phase B: each candidate against v2 (E at compliance 0.4, E_induced at 1.2); paired bootstrap over seeds")
    dt, dsum = dip_table(setting)
    write_table(dt, out / "table_b_dip", 3, "G6 Phase B: dip test of unimodality of the standardised forecast residuals (validation days before the target day)")
    write_table(coverage_table(setting), out / "table_b_coverage", 3, "G6 Phase B: coverage P(n <= mu + k sigma) of the three headroom rules on no-action days")
    write_table(k_table(setting), out / "table_b_k_hq", 3, "G6 Phase B: calibrated multiplier k of H-Q (95% quantile of z) by level and horizon")
    write_table(posterior_table(df, setting), out / "table_b_posterior", 3, "G6 Phase B: P-A posterior of compliance at the end of the day (mean over seeds)")
    pareto(df, setting)
    return {"dip": dsum}


def alpha_followup(primary: str, B: int = 4000) -> pd.DataFrame:
    """REPLIES C.4: one follow-up on the primary candidate only, alpha = 0.5; it enters v3 only if it also meets (a)-(c)."""
    rng = np.random.default_rng(2)
    var = f"{primary}@a0.5"
    rows = []
    for st in SETTINGS:
        df = load(st)
        al = pd.read_csv(pb.ROOT / st / "episodes_alpha05.csv")
        i_c, i_v2, i_det = pooled(al, var, 1.2, "E_induced"), pooled(df, "v2", 1.2, "E_induced"), pooled(df, "deterministic", 1.2, "E_induced")
        lim = i_v2.mean() + 0.2 * (i_det.mean() - i_v2.mean())
        e_c, e_v2, e_p = pooled(al, var, 0.4, "E"), pooled(df, "v2", 0.4, "E"), pooled(df, primary, 0.4, "E")
        r = {"setting": st, "E_0.4_alpha0.5": float(e_c.mean()), "E_0.4_alpha0.3": float(e_p.mean()), "E_0.4_v2": float(e_v2.mean()),
             "E_induced_1.2_alpha0.5": float(i_c.mean()), "E_induced_1.2_alpha0.3": float(pooled(df, primary, 1.2, "E_induced").mean()),
             "E_induced_1.2_v2": float(i_v2.mean()), "E_induced_1.2_det": float(i_det.mean()), "E_induced_limit": float(lim), "protection_rule": bool(i_c.mean() <= lim),
             "moved_0.4_alpha0.5": float(pooled(al, var, 0.4, "moved").mean()), "moved_0.4_alpha0.3": float(pooled(df, primary, 0.4, "moved").mean())}
        for lab, ref in (("v2", e_v2), ("alpha0.3", e_p)):
            d = (e_c - ref).to_numpy()
            idx = rng.integers(0, len(d), size=(B, len(d)))
            lo, hi = np.percentile([d[j].mean() for j in idx], [2.5, 97.5])
            r[f"E_diff_vs_{lab}"], r[f"E_diff_vs_{lab}_lo"], r[f"E_diff_vs_{lab}_hi"] = float(d.mean()), float(lo), float(hi)
        r["not_worse_than_v2"] = bool(r["E_diff_vs_v2"] <= 0 or r["E_diff_vs_v2_lo"] <= 0 <= r["E_diff_vs_v2_hi"])
        rows.append(r)
    t = pd.DataFrame(rows)
    t["meets_a_b_c"] = bool(t[t.setting == "val_W0"].protection_rule.iloc[0] and t[t.setting == "val_W2"].not_worse_than_v2.iloc[0] and t[t.setting == "val_W2"].protection_rule.iloc[0])
    write_table(t, pb.ROOT / "table_b_alpha_followup", 3, f"G6 Phase B: follow-up of the primary candidate {primary} with alpha = 0.5 (pooled over scenarios, 20 seeds)")
    return t


def finalize() -> dict:
    """All tables of Phase B, the selection walk-through (REPLIES C), the alpha = 0.5 follow-up and, when present, the B3' tests."""
    from c2d.exps import g6_b3
    dips, res = {}, {}
    for st in SETTINGS:
        dips[st] = analyse(st)["dip"]
    dfs = {st: load(st) for st in SETTINGS}
    t, verdict = selection(dfs, dips)
    t.to_csv(pb.ROOT / "selection_walkthrough.csv", index=False)
    write_json({"verdict": verdict, "dips": dips}, pb.ROOT / "selection_verdict.json")
    res["verdict"] = verdict
    if verdict.get("primary") and all((pb.ROOT / st / "episodes_alpha05.csv").exists() for st in SETTINGS):
        res["alpha"] = alpha_followup(verdict["primary"]).to_dict("records")
    for st in SETTINGS:
        if (pb.ROOT / "B3prime" / st / "attacks_all.csv").exists():
            res[f"b3_detection_{st}"] = g6_b3.analyse_detection(st)
        if verdict.get("primary") and (pb.ROOT / "B3prime" / st / "closed_loop_all.csv").exists():
            res[f"b3_loop_{st}"] = g6_b3.analyse_loop(st, verdict["primary"])
    return res
