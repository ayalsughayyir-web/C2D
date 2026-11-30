"""Standalone Moirai 2.0 runner, executed with .venv-moirai (uni2ts pins numpy 1.26 / torch < 2.5).

Usage: python -I tools/moirai_runner.py <in.npz> <out.npz> <horizon> <revision>
in.npz:  ctx (n, L) float32 with NaN for missing (causal imputation is done by uni2ts)
out.npz: q (n, H, Kq) float32 and levels (Kq,)
No c2d imports: this file must run in the separate environment.
"""
import sys

import numpy as np
import torch
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

REPO = "Salesforce/moirai-2.0-R-small"


def main(inp, outp, H, rev, batch=256):
    ctx = np.load(inp)["ctx"]
    n, L = ctx.shape
    module = Moirai2Module.from_pretrained(REPO, revision=rev)
    model = Moirai2Forecast(module=module, prediction_length=H, context_length=L, target_dim=1,
                            feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    levels = np.array(getattr(module, "quantile_levels", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]), dtype=float)
    out = []
    for i in range(0, n, batch):
        part = [c.astype(np.float32) for c in ctx[i:i + batch]]
        p = model.predict(part)
        out.append(np.transpose(p, (0, 2, 1)))
    np.savez_compressed(outp, q=np.concatenate(out).astype(np.float32), levels=levels)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
