"""G6 Phase B: candidate planners (label dev_v3; REPLIES 2026-11-26 20:00).

Grid 3 x 2 = headroom {H-C Cantelli k = 4.36, H-U unimodal k = 2.81, H-Q calibrated k(level, horizon)} x compliance {P-F fixed [0.2, 0.6],
P-A adaptive Beta posterior}, on top of the common base: gamma = 0 (no integrity coupling), destinations are excluded only when they report
no data (run >= 1 h), caps alpha = 0.3 and staggering omega = 0.15 as in v2. Baselines on the same seeds and days: no action, threshold,
deterministic, oracle and the frozen v2a planner. Primary development set val_W0 (validation split of the window from 2026-09-01),
do-no-harm check val_W2 (validation split of W2); seeds 0-19; scenarios ramadan_like_surge and all_near_capacity; true compliance
0.2, 0.4, 0.6, 1.0, 1.2.  Nothing here touches the v2 test windows or the confirmatory seeds (100-129); outputs never enter claims.jsonl.
"""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR
from c2d.eval.export import write_json, write_table
from c2d.eval.stats import boot_ci
from c2d.exps import g6_diagnosis as g6

LABEL = "dev_v3"
SEEDS = list(range(20))
SCEN = g6.SCEN
VS = g6.VS
SETTINGS = {"val_W0": "2026-09-01", "val_W2": None}
ROOT = RESULTS_DIR / "G6_phaseB" / LABEL
K_C, K_U = 4.36, 2.81
CANDS = ("HC_PF", "HU_PF", "HQ_PF", "HC_PA", "HU_PA", "HQ_PA")
ORDER = {"HC": 0, "HU": 1, "HQ": 2, "PF": 0, "PA": 1}
DIP_ALPHA, DIP_MAX_REJECT = 0.05, 0.10
DIP_NULL_FILE = ROOT / "dip_null_n300_B300.json"
DIP_N, DIP_B = 300, 300
BASE = ("none", "oracle", "threshold", "deterministic", "v2")


def spec(name: str) -> tuple[dict, dict | None, str]:
    """name = '<headroom>_<compliance>[@a<alpha>]' -> (planner overrides, filter overrides, blind rule)."""
    alpha = None
    if "@a" in name:
        name, a = name.split("@a")
        alpha = float(a)
    head, comp = name.split("_")
    over: dict = {"gamma": 0.0}
    step = None
    if head == "HU":
        over["k_override"] = K_U
    elif head == "HQ":
        over["k_rows"] = True
        step = {"sd_ratio": 0.0}
    if comp == "PA":
        over["adaptive"] = True
    if alpha is not None:
        over["alpha"] = alpha
    return over, step, "nodata"


def _load_null() -> None:
    from c2d.eval import dip
    if DIP_NULL_FILE.exists():
        dip._NULL[(DIP_N, DIP_B)] = np.asarray(json.loads(DIP_NULL_FILE.read_text())["null"])


def make_null() -> None:
    from c2d.eval import dip
    ROOT.mkdir(parents=True, exist_ok=True)
    null = dip.null_sample(DIP_N, DIP_B)
    DIP_NULL_FILE.write_text(json.dumps({"n": DIP_N, "B": DIP_B, "seed": 0, "null": [float(x) for x in null]}))


def _target_day_fc(ctx, H: int = 12) -> dict:
    """No-action target day: predictive moments (with and without the 15% level term) and outcomes at the planner's horizons."""
    import copy
    from c2d.closedloop import loop
    eng = ctx.engine.clone()
    obs = copy.deepcopy(ctx.observer)
    stp = [s.clone() for s in ctx.steppers]
    S = eng.S
    t0, t1 = ctx.t_start, ctx.t_start + loop.DAY
    mu, v0, acc = np.zeros((t1 - t0, S, H)), np.zeros((t1 - t0, S, H)), np.zeros((t1 - t0, S, H))
    for t in range(t0, t1):
        for s in range(S):
            m, v, a = stp[s].forecast_parts(H)
            mu[t - t0, s], v0[t - t0, s], acc[t - t0, s] = m[1:], v[1:], a[1:]
        eng.step([])
        for s in range(S):
            y = obs.observe(s, t, int(eng.n[s, t]), int(eng.a[s, t]), int(eng.d[s, t]))
            stp[s].step(t, *y)
    T = np.arange(t0, t1 - 1 - H)
    h = np.arange(1, H + 1)
    idx = (T[:, None, None] - t0, np.arange(S)[None, :, None], (h - 1)[None, None, :])
    truth = eng.n[np.arange(S)[None, :, None], T[:, None, None] + h[None, None, :]].astype(float)
    return {"mu": mu[idx], "sd0": np.sqrt(v0[idx]), "sd15": np.sqrt(v0[idx] + (0.15 * acc[idx]) ** 2), "truth": truth,
            "cap": np.broadcast_to(ctx.cap[None, :, None], truth.shape).copy(), "h": np.broadcast_to(h[None, None, :], truth.shape).copy()}


def _coverage_rows(fc: dict, kq, ref: dict) -> list[dict]:
    """P(n <= mu + k sigma) of the three headroom rules, counted by subset (all / near capacity: mu + sd > 0.7 cap) and horizon band."""
    from c2d.planner.headroom import LEVEL_FRAC, band_of
    mu, truth, cap, h = (np.asarray(fc[k]).ravel() for k in ("mu", "truth", "cap", "h"))
    sd0, sd15 = np.asarray(fc["sd0"]).ravel(), np.asarray(fc["sd15"]).ravel()
    lvl = ((mu + sd0) > LEVEL_FRAC * cap).astype(int)
    kq_rows = kq.k[lvl, band_of(h)]
    covered = {"H-C": truth <= mu + K_C * sd15, "H-U": truth <= mu + K_U * sd15, "H-Q": truth <= mu + kq_rows * sd0}
    near = (mu + sd15) > LEVEL_FRAC * cap
    band = band_of(h)
    out = []
    for rule, c in covered.items():
        for sub, m in (("all", np.ones_like(near)), ("near_capacity", near)):
            for b, lab in ((None, "all"), (0, "h1-4"), (1, "h5-8"), (2, "h9-12")):
                mm = m if b is None else (m & (band == b))
                if mm.sum():
                    out.append({**ref, "rule": rule, "subset": sub, "horizon": lab, "n": int(mm.sum()), "covered": int(c[mm].sum())})
    return out


def _dip_rows(fc: dict, ref: dict, S: int) -> list[dict]:
    from c2d.eval import dip
    z = (fc["truth"] - fc["mu"]) / np.maximum(fc["sd15"], 1e-9)
    one_h = (fc["t"] % 12) + 1 == fc["h"]
    rows = []
    for s in range(S):
        m = one_h & (fc["s"] == s) & np.isfinite(z)
        r = dip.dip_test(z[m], B=DIP_B, n_max=DIP_N, seed=int(ref["seed"]) * 10 + s)
        rows.append({**ref, "site": s, **r, "skew": float(pd.Series(z[m]).skew())})
    return rows


def _task(args):
    warnings.filterwarnings("ignore")
    seed, scenario, setting, names = args[:4]
    with_base = args[4] if len(args) > 4 else True
    from c2d.closedloop import loop
    _load_null()
    ctx = loop.prepare(seed, scenario, split="val", window_start=SETTINGS[setting], record=with_base or any(n.startswith("HQ") for n in names), rec_every=1)
    none = loop.run_episode(ctx, "none", 0.4)
    base = none["n_true"]
    ref = {"setting": setting, "seed": seed, "scenario": scenario, "day": ctx.day}
    rows = []
    if with_base:
        rows = [{**ref, "variant": "none", "factor": "base", "v": np.nan, **loop.metrics(ctx, none, base, extra=True)}]
        ev = loop.run_episode(ctx, "oracle", 1.0)
        rows.append({**ref, "variant": "oracle", "factor": "base", "v": 1.0, **loop.metrics(ctx, ev, base, extra=True)})
        for m in ("threshold", "deterministic"):
            for v in VS:
                rows.append({**ref, "variant": m, "factor": "base", "v": v, **loop.metrics(ctx, loop.run_episode(ctx, m, v), base, extra=True)})
        for v in VS:
            rows.append({**ref, "variant": "v2", "factor": "v2", "v": v, **loop.metrics(ctx, loop.run_episode(ctx, "c2d", v), base, extra=True)})
    for name in names:
        over, step, br = spec(name)
        for v in VS:
            ev = loop.run_episode(ctx, "c2d", v, cfg_over=over, step_over=step, blind_rule=br)
            row = {**ref, "variant": name, "factor": "cand", "v": v, **loop.metrics(ctx, ev, base, extra=True)}
            if "psi_post" in ev:
                row.update({"psi_post_mean": ev["psi_post"]["mean"], "psi_post_lo": ev["psi_post"]["lo"], "psi_post_hi": ev["psi_post"]["hi"],
                            "psi_post_updates": ev["psi_post"]["n_updates"]})
            rows.append(row)
    if not with_base:
        return rows, [], [], {}
    S = len(ctx.cap)
    cov = _coverage_rows(ctx.fc, ctx.kq, {**ref, "sample": "validation days (no action)"}) + \
        _coverage_rows(_target_day_fc(ctx), ctx.kq, {**ref, "sample": "target day (no action)"})
    dips = _dip_rows(ctx.fc, ref, S)
    ks = {**ref, **ctx.kq.summary()}
    from c2d.planner.headroom import KTable
    ks["k_filtered_estimate"] = KTable({**ctx.fc, "truth": ctx.fc["nhat"]}).summary()["k"]
    return rows, cov, dips, ks


def run(setting: str, names: list[str] | None = None, seeds: list[int] | None = None, workers: int = 10, append: bool = False,
        file: str = "episodes_all.csv") -> dict:
    """append=True: run only `names` (no baselines, no calibration tables) and write them to `file` (default: replace those variants in the grid file)."""
    out = ROOT / setting
    out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS if seeds is None else seeds
    names = list(CANDS) if names is None else names
    rows, cov, dips, ks = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, c, d, k in ex.map(_task, [(s, sc, setting, names, not append) for sc in SCEN for s in seeds]):
            rows += r
            cov += c
            dips += d
            ks.append(k)
    df = pd.DataFrame(rows)
    df.to_csv(out / file, index=False)
    if not append:
        pd.DataFrame(cov).to_csv(out / "coverage_counts.csv", index=False)
        pd.DataFrame(dips).to_csv(out / "dip_tests.csv", index=False)
        write_json(ks, out / "k_tables.json")
    return {"setting": setting, "episodes": int(len(df))}
