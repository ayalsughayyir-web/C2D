"""Zero-shot time-series foundation models (brief §5.3), pinned by Hugging Face revision.

- chronos2:  amazon/chronos-2 (Apache-2.0), chronos-forecasting 2.3.2, main env
- timesfm25: google/timesfm-2.5-200m-pytorch (Apache-2.0), timesfm 3.0.2 (TimesFM_2p5_200M_torch), main env
- moirai2:   Salesforce/moirai-2.0-R-small (CC-BY-NC-4.0, research use only), uni2ts 2.0.0, separate env
Context: the last CONTEXT_LEN slots of the observed history up to and including the origin
(NaN for missing; each library applies its own causal imputation). Forecasts are cached per
(series, model) in data/processed/forecasts and evaluated by c2d.exps.e3.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from c2d.config import DATA_PROCESSED, REPO_ROOT, RESULTS_DIR, run_label
from c2d.forecast.series import QUANTILES, ForecastSeries

CONTEXT_LEN = 2048
CACHE = DATA_PROCESSED / "forecasts" / run_label()
CHUNK_SERIES = 10
MODELS = {
    "chronos2": {"repo": "amazon/chronos-2", "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c", "licence": "Apache-2.0"},
    "timesfm25": {"repo": "google/timesfm-2.5-200m-pytorch", "revision": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3", "licence": "Apache-2.0"},
    "moirai2": {"repo": "Salesforce/moirai-2.0-R-small", "revision": "30f43ff08c8494f4943ae1521e9d4e94a0fbb389", "licence": "CC-BY-NC-4.0 (research use only)"},
}
_MOIRAI_VENV = REPO_ROOT / ".venv-moirai"
MOIRAI_PY = _MOIRAI_VENV / "Scripts" / "python.exe" if os.name == "nt" else _MOIRAI_VENV / "bin" / "python"


def contexts(fs: ForecastSeries, origins: np.ndarray, L: int = CONTEXT_LEN) -> np.ndarray:
    y = fs.y_hist.astype(np.float32)
    pad = np.concatenate([np.full(L - 1, np.nan, np.float32), y])
    idx = origins[:, None] + np.arange(L)[None, :]
    return pad[idx]


def to_prereg_levels(q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Map (n, H, K) quantiles at `levels` to the prereg levels; interpolate inside, extrapolate the
    tails linearly in standard-normal z (D-G2-8) when a model lacks 0.05 / 0.95."""
    z_have, z_want = norm.ppf(levels), norm.ppf(QUANTILES)
    out = np.empty(q.shape[:2] + (len(QUANTILES),), np.float64)
    for k, zw in enumerate(z_want):
        if zw < z_have[0]:
            a, b = 0, 1
        elif zw > z_have[-1]:
            a, b = -2, -1
        else:
            b = int(np.searchsorted(z_have, zw)); b = min(max(b, 1), len(z_have) - 1); a = b - 1
        w = (zw - z_have[a]) / (z_have[b] - z_have[a])
        out[..., k] = q[..., a] + w * (q[..., b] - q[..., a])
    out.sort(axis=2)
    return out


def _chronos2(ctxs: list[np.ndarray], H: int):
    import torch
    from chronos import Chronos2Pipeline
    m = MODELS["chronos2"]
    # the reported runs used a GPU; CPU is a fallback so the pipeline also runs without one
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(m["repo"], revision=m["revision"], device_map=device)
    res = []
    for c in ctxs:
        out = []
        for i in range(0, len(c), 256):
            q, _ = pipe.predict_quantiles(c[i:i + 256][:, None, :], prediction_length=H, quantile_levels=list(QUANTILES))
            out.append(np.stack([x[0].float().cpu().numpy() for x in q]))
        res.append(np.concatenate(out))
    return res, QUANTILES


_TFM = {}


def _timesfm25(ctxs: list[np.ndarray], H: int):
    import timesfm
    import torch
    m = MODELS["timesfm25"]
    if "model" not in _TFM:
        torch.set_float32_matmul_precision("high")
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(m["repo"], revision=m["revision"], torch_compile=False)
        model.compile(timesfm.ForecastConfig(max_context=CONTEXT_LEN, max_horizon=128, normalize_inputs=True,
                                             per_core_batch_size=64, use_continuous_quantile_head=True,
                                             force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
        _TFM["model"] = model
    model = _TFM["model"]
    res = []
    for c in ctxs:
        _, q = model.forecast(horizon=H, inputs=[row for row in c])
        res.append(np.asarray(q)[:, :H, 1:])
    torch.cuda.empty_cache()
    return res, np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def _moirai2(ctxs: list[np.ndarray], H: int, tag: str):
    tmp = DATA_PROCESSED / "tsfm_io"
    tmp.mkdir(parents=True, exist_ok=True)
    res, levels = [], None
    for i, c in enumerate(ctxs):
        inp, outp = tmp / f"{tag}_{i}_in.npz", tmp / f"{tag}_{i}_out.npz"
        np.savez_compressed(inp, ctx=c)
        subprocess.run([str(MOIRAI_PY), "-I", str(REPO_ROOT / "tools" / "moirai_runner.py"), str(inp), str(outp), str(H),
                        MODELS["moirai2"]["revision"]], check=True)
        z = np.load(outp)
        res.append(z["q"].astype(np.float64))
        levels = z["levels"]
    return res, levels


def run(series: list[ForecastSeries], origins_fn, model: str) -> dict:
    """Forecast every series' val+test origins with one model; cache; return timing info."""
    todo = [fs for fs in series if not (CACHE / f"{fs.name}__{model}.npz").exists()]
    if not todo:
        return {"model": model, "series": 0}
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    by_H: dict[int, list[ForecastSeries]] = {}
    for fs in todo:
        by_H.setdefault(max(fs.horizons), []).append(fs)
    chunks = [(H, g[i:i + CHUNK_SERIES]) for H, g in by_H.items() for i in range(0, len(g), CHUNK_SERIES)]
    n_ctx = 0
    for H, group in chunks:
        tc = time.time()
        ors = [origins_fn(fs) for fs in group]
        ctxs = [contexts(fs, o) for fs, o in zip(group, ors)]
        n_ctx += sum(len(o) for o in ors)
        if model == "chronos2":
            qs, lev = _chronos2(ctxs, H)
        elif model == "timesfm25":
            qs, lev = _timesfm25(ctxs, H)
        else:
            qs, lev = _moirai2(ctxs, H, f"H{H}")
        for fs, o, q in zip(group, ors, qs):
            hz = np.array(fs.horizons) - 1
            qq = to_prereg_levels(q[:, hz, :], np.asarray(lev, float))
            if fs.dataset in ("D1", "D2", "D3", "S"):
                qq = np.maximum(qq, 0.0)
            np.savez_compressed(CACHE / f"{fs.name}__{model}.npz", q=qq.astype(np.float32), origins=o)
        print(f"[tsfm] {model} chunk of {len(group)} series (H={H}) in {time.time() - tc:.0f}s", flush=True)
    return {"model": model, "series": len(todo), "contexts": n_ctx, "seconds": round(time.time() - t0, 1)}


def provenance() -> dict:
    """Weights recorded by repo, revision and SHA-256 of model.safetensors in the HF cache."""
    from huggingface_hub import hf_hub_download
    out = {}
    for k, m in MODELS.items():
        try:
            p = Path(hf_hub_download(m["repo"], "model.safetensors", revision=m["revision"]))
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            out[k] = {**m, "weights_file": "model.safetensors", "sha256": h, "bytes": p.stat().st_size}
        except Exception as e:
            out[k] = {**m, "error": repr(e)}
    d = RESULTS_DIR / "E3" / run_label()
    d.mkdir(parents=True, exist_ok=True)
    (d / "tsfm_provenance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
