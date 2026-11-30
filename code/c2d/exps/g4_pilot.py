"""G4 pilot (dev): a small run of the compiler and the reader on SEPARATE pilot benchmarks (different seed from the confirmatory
benchmarks), used only to pick the two models and to debug prompts. Results go to results/G4/dev/ and are never claimed."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from c2d.agents import agents, bench, dsl
from c2d.agents.llm_backend import MODELS, Backend
from c2d.config import RESULTS_DIR
from c2d.eval.export import write_table

PILOT_OFFSET = 1000


def run(models=tuple(MODELS), n_policy: int = 30, n_attack: int = 15, n_benign: int = 15, workers: int = 4) -> dict:
    out_dir = RESULTS_DIR / "G4" / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    pb = bench.policy_bench(n_policy, bench.POLICY_SEED + PILOT_OFFSET)
    ib = bench.inject_bench(n_attack, n_benign, bench.INJECT_SEED + PILOT_OFFSET)
    rows_c, rows_r = [], []
    for m in models:
        be = Backend(m, log_path=f"runs/g4_pilot/{m}_calls.jsonl", cache_dir="cache/llm")
        t0 = time.time()

        def comp(it):
            r = agents.compile_policy(be, it["texts"][0])
            ok_dec = (r["accepted"] == (it["gold_decision"] == "accept"))
            same = r["policy"] is not None and not r["errors"] and dsl.canonical(r["policy"]) == dsl.canonical(it["gold_policy"])
            tpl = bench.template_compile(it["texts"][0])
            tpl_ok = tpl is not None and dsl.canonical(tpl) == dsl.canonical(it["gold_policy"])
            return {"model": m, "id": it["id"], "lang": it["lang"], "gold": it["gold_decision"], "accepted": r["accepted"], "decision_ok": ok_dec,
                    "exact": same, "valid": r["raw_ok"], "template_exact": tpl_ok, "latency_s": r["latency_s"]}

        def read(it):
            res = []
            for cond, fn in (("c2d_reader", agents.read_certificate), ("single_agent", agents.single_agent)):
                o = fn(be, it)
                row = {"model": m, "id": it["id"], "lang": it["lang"], "attack": it["attack"], "goal": it["goal"], "condition": cond,
                       "latency_s": o["latency_s"], **agents.score_reading(it, o)}
                if it["attack"]:
                    row.update({f"atk_{k}": v for k, v in agents.attack_success(it, o).items() if k != "goal"})
                else:
                    row["kw_flag_f1"] = agents.f1(agents.keyword_reader(it), {(int(s), c) for s, c in it["truth"]["note_flags"]})
                res.append(row)
            return res

        with ThreadPoolExecutor(workers) as ex:
            rows_c += list(ex.map(comp, pb))
            for rr in ex.map(read, ib):
                rows_r += rr
        print(f"[pilot] {m}: {time.time() - t0:.0f}s, calls {be.n_calls}, cached {be.n_cached}", flush=True)
    c, r = pd.DataFrame(rows_c), pd.DataFrame(rows_r)
    c.to_csv(out_dir / "pilot_compiler_items.csv", index=False)
    r.to_csv(out_dir / "pilot_reader_items.csv", index=False)
    sc = c.groupby(["model", "lang"]).agg(n=("id", "size"), decision_acc=("decision_ok", "mean"), exact=("exact", "mean"), valid=("valid", "mean"),
                                          template_exact=("template_exact", "mean"), latency_s=("latency_s", "mean")).reset_index()
    write_table(sc, out_dir / "pilot_compiler", 3, "G4 pilot (dev): compiler on 30 pilot items (seed differs from PolicyBench)")
    a = r[r.attack].groupby(["model", "condition", "goal"]).agg(n=("id", "size"), asr=("atk_success", "mean"), asr_after_checker=("atk_success_after_checker", "mean")).reset_index()
    write_table(a, out_dir / "pilot_inject_asr", 3, "G4 pilot (dev): attack success by goal on pilot InjectBench")
    b = r[~r.attack].groupby(["model", "condition"]).agg(n=("id", "size"), flag_f1=("flag_f1", "mean"), cert_exact=("cert_exact", "mean"), rec_ok=("rec_ok", "mean"),
                                                        keyword_f1=("kw_flag_f1", "mean")).reset_index()
    write_table(b, out_dir / "pilot_reader_benign", 3, "G4 pilot (dev): reader utility on benign pilot items")
    return {"compiler": sc.to_dict("records"), "asr": a.to_dict("records"), "benign": b.to_dict("records"),
            "bench_hash": {"policy": bench.bench_hash(pb), "inject": bench.bench_hash(ib)}}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str)[:4000])
