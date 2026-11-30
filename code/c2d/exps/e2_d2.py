"""E2 on D2 (CalIt2 main door): night-anchor test on TRAIN weeks, then drift with/without anchors.

D2 has no occupancy ground truth. The estimated quantity is the main-door net-flow
state (people who entered through the main door and have not left through it).
Counter gains are unknown and set to 1 (D-G1-7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from c2d.config import RESULTS_DIR, run_label
from c2d.data import d2_calit2
from c2d.estimation import calibrate as cal
from c2d.estimation import kf
from c2d.estimation.features import schedule_features_hourly_weekday
from c2d.eval import plotstyle
from c2d.eval.export import write_json, write_table
from c2d.eval.leakage import SplitGuard
from c2d.eval.stats import boot_ci

OUT = RESULTS_DIR / "E2" / run_label()
K_D2 = 10
WINDOW_SLOTS = 6


def load() -> pd.DataFrame:
    w = d2_calit2.load()
    df = pd.DataFrame({"ts_end": w.index, "in": w["in"].to_numpy(float), "out": w["out"].to_numpy(float)})
    df["ts"] = df["ts_end"] - pd.Timedelta(minutes=30)
    wk = d2_calit2.week_index(df["ts_end"], df["ts_end"].iloc[0])
    df["week"] = wk
    df["split"] = np.where(wk <= 9, "train", np.where(wk <= 11, "val", "test"))
    df["slot_of_day"] = df["ts"].dt.hour * 2 + df["ts"].dt.minute // 30
    df["date"] = df["ts"].dt.normalize()
    return df


def choose_window(df: pd.DataFrame, guard: SplitGuard) -> int:
    tr = np.flatnonzero(guard.mask(("train",)))
    guard.check(tr, "night-window choice")
    prof = df.iloc[tr].groupby("slot_of_day")[["in", "out"]].mean().sum(1).to_numpy()
    scores = [prof[[(s + j) % 48 for j in range(WINDOW_SLOTS)]].mean() for s in range(48)]
    return int(np.argmin(scores))


def night_anchor_test(df: pd.DataFrame, start: int, guard: SplitGuard) -> dict:
    tr = df[df["split"] == "train"]
    guard.check(np.flatnonzero((df["split"] == "train").to_numpy()), "night-anchor test")
    win = [(start + j) % 48 for j in range(WINDOW_SLOTS)]
    inwin = tr["slot_of_day"].isin(win)
    nights = tr[inwin].groupby("date")[["in", "out"]].sum()
    anchor_idx = np.flatnonzero((df["slot_of_day"] == start).to_numpy() & (df["split"] == "train").to_numpy())
    nets = []
    for i0, i1 in zip(anchor_idx[:-1], anchor_idx[1:]):
        seg = df.iloc[i0:i1]
        nets.append(seg["in"].sum() - seg["out"].sum())
    nets = np.array(nets)
    lo, hi = boot_ci(nets, seed=0)
    return {
        "window_start_local": f"{start // 2:02d}:{30 * (start % 2):02d}", "window_hours": WINDOW_SLOTS / 2,
        "train_nights": int(len(nights)),
        "share_nights_zero_in_and_out": float(((nights["in"] == 0) & (nights["out"] == 0)).mean()),
        "mean_in_per_slot_in_window": float(tr[inwin]["in"].mean()), "mean_out_per_slot_in_window": float(tr[inwin]["out"].mean()),
        "net_flow_between_anchors": {"n_days": int(len(nets)), "mean": float(nets.mean()), "ci95": [lo, hi],
                                     "median": float(np.median(nets)), "share_abs_le_2": float(np.mean(np.abs(nets) <= 2))},
        "verdict_rule": "assumption supported if night flows are ~0 AND daily net flow CI contains 0",
        "supported_quiet_nights": bool(((nights["in"] + nights["out"]) <= 2).mean() >= 0.8),
        "supported_zero_net": bool(lo <= 0 <= hi),
    }


def run() -> dict:
    df = load()
    T = len(df)
    guard = SplitGuard(df["split"].to_numpy(), name="D2")
    start = choose_window(df, guard)
    test_res = night_anchor_test(df, start, guard)
    fit_idx = np.flatnonzero(guard.mask(("train",)))
    X = schedule_features_hourly_weekday(df["ts"])
    mu, phi = cal.fit_arrival_mean(X, df["in"].to_numpy(), fit_idx, guard, True)
    pmf, disp = cal.fit_kernel(df["in"].to_numpy(), df["out"].to_numpy(), np.zeros(T, int), K_D2, fit_idx, guard, 1)
    anchor = (df["slot_of_day"] == start).to_numpy()
    res = {"night_anchor_test_train": test_res, "kernel_mean_hours": float((np.arange(1, K_D2 + 1) * pmf[0]).sum() / 2),
           "arrival_dispersion_phi": phi, "departure_dispersion": disp}
    traces = {}
    for name, anc in (("KF_no_anchor", None), ("KF_anchor", anchor)):
        om = kf.ObsModel(y_in=df["in"].to_numpy(), y_out=df["out"].to_numpy(), anchor=anc, g_in=1.0, g_out=1.0,
                         flow_var_coef=0.1, anchor_states=(0,))
        f = kf.kernel_kf(om, mu, phi, pmf, np.zeros(T, int), 0, T, 0.0, 20.0, dep_disp=disp)
        traces[name] = f
    traces_naive = {"naive_no_anchor": kf.naive_flow(df["in"].to_numpy(), df["out"].to_numpy(), 1, 1, 0),
                    "naive_anchor": kf.naive_flow(df["in"].to_numpy(), df["out"].to_numpy(), 1, 1, 0, anchor)}
    rows = []
    a_idx = np.flatnonzero(anchor)
    for split in ("train", "test"):
        idx = a_idx[(df["split"].to_numpy()[a_idx] == split)]
        days = np.arange(len(idx))
        for name, val in (("KF_no_anchor", traces["KF_no_anchor"].mean[idx]), ("naive_no_anchor", traces_naive["naive_no_anchor"][idx])):
            slope = float(np.polyfit(days, val, 1)[0])
            rows.append({"split": split, "method": name, "drift_per_day": slope, "anchor_residual_mean": np.nan,
                         "anchor_residual_ci_lo": np.nan, "anchor_residual_ci_hi": np.nan, "level_at_last_anchor": float(val[-1])})
        kres = traces["KF_anchor"].prior_mean[idx]
        nres = np.array([traces_naive["naive_no_anchor"][i] - traces_naive["naive_no_anchor"][j]
                         for j, i in zip(np.concatenate([[0], idx[:-1]]), idx)])[1:]
        for name, val in (("KF_anchor", kres), ("naive_anchor", nres)):
            lo, hi = boot_ci(val, seed=2)
            rows.append({"split": split, "method": name, "drift_per_day": float(np.mean(val)), "anchor_residual_mean": float(np.mean(val)),
                         "anchor_residual_ci_lo": lo, "anchor_residual_ci_hi": hi, "level_at_last_anchor": np.nan})
    tab = pd.DataFrame(rows)
    write_table(tab, OUT / "table_d2_anchor_drift", 3, f"E2 {run_label()} on D2: drift per day and anchor residuals (persons, main-door net-flow state)")
    res["drift_table"] = tab.to_dict(orient="records")
    write_json(res, OUT / "d2_summary.json")
    f, ax = plotstyle.fig(plotstyle.DBL_W, 2.2, ncols=2)
    tr = df[df["split"] == "train"].groupby("slot_of_day")[["in", "out"]].mean()
    ax[0].plot(tr.index / 2, tr["in"], label="in (train mean)")
    ax[0].plot(tr.index / 2, tr["out"], label="out (train mean)")
    ax[0].axvspan(start / 2, (start + WINDOW_SLOTS) / 2, color="grey", alpha=0.3, label="anchor window")
    ax[0].set_xlabel("hour of day (slot start)")
    ax[0].set_ylabel("count per 30 min")
    ax[0].legend()
    t = df["ts"]
    ax[1].plot(t, traces_naive["naive_no_anchor"], lw=0.6, label="naive cum. in-out")
    ax[1].plot(t, traces["KF_no_anchor"].mean, lw=0.6, label="KF, no anchor")
    ax[1].plot(t, traces["KF_anchor"].mean, lw=0.6, label="KF, night anchor")
    ax[1].set_ylabel("main-door net-flow state (persons)")
    ax[1].tick_params(axis="x", labelrotation=30)
    ax[1].legend()
    plotstyle.save(f, OUT / "fig_d2_anchor.pdf")
    return res
