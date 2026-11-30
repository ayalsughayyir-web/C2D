"""Pre-registered descriptives of stage v3 (prereg `descriptives_v3`; no tests).

 * coverage: P(n <= mu + 4.36 sigma_tilde) of the planner's predictive moments on the no-action reference day of each (seed, scenario), both
   overload scenarios, overall and near capacity (mu + sigma_tilde > 0.7 cap), by horizon band 1-4, 5-8, 9-12 slots; counts and rates.
   sigma_tilde includes the 15% level term, as the planner's constraint uses it.
 * blind share: share of (site, slot) pairs with integrity I < 0.5 of the v2a per-site detector (h = 5.0) on attack-free reference days, both
   overload scenarios; v3 runs pooled over true compliance {0.2, 0.4, 0.6, 1.0, 1.2}, the no-action run, and (for comparison) the frozen v2a C2D.
   Read from the E5-v3 episodes (column blind_share).
 * false alarms: alert episodes per site-day of the same detector on the clean open-loop test window of S (the E6a way), all test days.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, run_label
from c2d.eval.export import write_table
from c2d.eval.stats import boot_ci
from c2d.exps.e5_v3 import CONF_SEEDS, DEV_SEEDS, B

SCEN = ("ramadan_like_surge", "all_near_capacity")
K_COV = 4.36
H_ALERT = 5.0
VS5 = (0.2, 0.4, 0.6, 1.0, 1.2)


def seeds_for(lab: str) -> list[int]:
    return CONF_SEEDS if lab == "confirmatory_v3" else DEV_SEEDS


def out_dir(lab: str):
    return RESULTS_DIR / "descriptives_v3" / lab


def _cov_task(args):
    warnings.filterwarnings("ignore")
    seed, scenario = args
    from c2d.closedloop import loop
    from c2d.exps.g6_phaseb import _target_day_fc
    from c2d.planner.headroom import LEVEL_FRAC, band_of
    ctx = loop.prepare(seed, scenario)
    fc = _target_day_fc(ctx)
    mu, truth, cap, h = (np.asarray(fc[k]).ravel() for k in ("mu", "truth", "cap", "h"))
    sd = np.asarray(fc["sd15"]).ravel()
    cov = truth <= mu + K_COV * sd
    near = (mu + sd) > LEVEL_FRAC * cap
    band = band_of(h)
    rows = []
    for sub, m in (("all", np.ones_like(near)), ("near_capacity", near)):
        for b, lab in ((None, "all"), (0, "h1-4"), (1, "h5-8"), (2, "h9-12")):
            mm = m if b is None else (m & (band == b))
            rows.append({"seed": seed, "scenario": scenario, "subset": sub, "horizon": lab, "n": int(mm.sum()), "covered": int(cov[mm].sum())})
    return rows


def _fa_task(seed: int):
    warnings.filterwarnings("ignore")
    from c2d.exps import e6
    _, fa = e6._s_task((seed, 0))
    return [r for r in fa if r["window"] == "test" and r["detector"] == "integrity" and abs(r["param"] - H_ALERT) < 1e-9]


def coverage_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for key in ("pooled",) + SCEN:
        g = df if key == "pooled" else df[df.scenario == key]
        for (sub, hz), gg in g.groupby(["subset", "horizon"]):
            per = gg.groupby("seed")[["n", "covered"]].sum()
            out.append({"scenario": key, "subset": sub, "horizon": hz, "n": int(gg.n.sum()), "covered": int(gg.covered.sum()),
                        "coverage": float(gg.covered.sum() / max(gg.n.sum(), 1))})
    return pd.DataFrame(out)


def blind_table(e5: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sc in SCEN:
        g = e5[e5.scenario == sc]
        for name, m in (("none", None), ("c2d_v3", VS5), ("c2d_v2", VS5)):
            d = g[g.method == name]
            if m is not None:
                d = d[np.isin(np.round(d.v.astype(float), 4), VS5)]
            per = d.groupby("seed")["blind_share"].mean()
            lo, hi = boot_ci(per.to_numpy(), B=B)
            rows.append({"scenario": sc, "method": name, "n_seeds": int(len(per)), "blind_share": float(per.mean()), "ci_lo": lo, "ci_hi": hi,
                         "psi": "no action" if m is None else "pooled over 0.2, 0.4, 0.6, 1.0, 1.2"})
    return pd.DataFrame(rows)


def run(seeds: list[int] | None = None, workers: int = 12) -> dict:
    lab = run_label()
    od = out_dir(lab)
    od.mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds is not None else seeds_for(lab)
    cov_rows, fa_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_cov_task, (s, sc)) for sc in SCEN for s in seeds] + [ex.submit(_fa_task, s) for s in seeds]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            (cov_rows if r and "subset" in r[0] else fa_rows).extend(r)
            print(f"descriptives_v3 task {i}/{len(futs)} done", flush=True)
    ct = coverage_table(cov_rows)
    write_table(ct, od / "table_desc_coverage", 3,
                f"descriptives_v3 {lab}: P(n <= mu + {K_COV} sigma) of the planner's moments on the no-action reference day, both overload scenarios")
    fa = pd.DataFrame(fa_rows)
    per = fa.groupby("seed").agg(ep=("episodes", "sum"), sd=("site_days", "sum"))
    rate = per.ep / per.sd
    lo, hi = boot_ci(rate.to_numpy(), B=B)
    fat = pd.DataFrame([{"detector": "integrity (v2a per-site CUSUM, h = 5.0)", "window": "clean open-loop test window of S", "n_seeds": int(len(per)),
                         "episodes": int(per.ep.sum()), "site_days": float(per.sd.sum()), "fa_per_site_day": float(per.ep.sum() / per.sd.sum()),
                         "per_seed_mean": float(rate.mean()), "ci_lo": lo, "ci_hi": hi}])
    write_table(fat, od / "table_desc_false_alarms", 4, f"descriptives_v3 {lab}: alert episodes per site-day on clean test days (E6a way)")
    out = {"run_label": lab, "seeds": seeds, "coverage_rows": int(len(ct)), "false_alarms": fat.to_dict("records")}
    e5p = RESULTS_DIR / "E5_v3" / lab / "episodes_all.csv"
    if e5p.exists():
        bt = blind_table(pd.read_csv(e5p))
        write_table(bt, od / "table_desc_blind_share", 4, f"descriptives_v3 {lab}: share of (site, slot) with I < 0.5 on attack-free reference days")
        out["blind_share"] = bt.to_dict("records")
    return out
