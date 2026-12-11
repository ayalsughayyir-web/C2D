# C2D: replication package

This repository contains everything needed to reproduce the experiments of the paper

> *Safe Crowd Redistribution Decisions from IoT People Counts with Integrity Monitoring and Guarded LLM Agents*, submitted to the IEEE Internet of Things Journal.

The paper presents C2D (Count-to-Decision), a pipeline that turns aggregate people counts from IoT counters into occupancy estimates, calibrated forecasts and risk-bounded crowd redistribution decisions, with an integrity monitor and a privilege-separated LLM layer for operator policies. Every experiment reported in the paper can be re-run from this repository. A full run writes the result tables and figures to `LatexFiles/results/` and builds the claim ledger `LatexFiles/results/claims.jsonl`, which links each reported number to the file that produced it.

## Contents

| Folder | What it contains |
|---|---|
| `code/c2d/` | Source code: count-to-state estimator (Kalman filter with a schedule-conditioned dwell kernel), integrity score, forecasting and conformal calibration, chance-constrained planner, tighten-only policy compiler, quarantined reader and deterministic verifier |
| `code/c2d/sim/` | The four-site simulator, with prayer times, the Hijri calendar and opening hours |
| `code/c2d/agents/bench.py` | PolicyBench and InjectBench, in Arabic and English, with their generators (the items are generated from fixed seeds, not stored) |
| `code/experiments/` | All experiment settings (`E1/layouts.yaml`, `S/sim_params.yaml`) |
| `code/prereg.yaml` | The staged pre-registration, including the declared amendments (SHA-256 `f08408ded0cf02a9a52b276e3bac1161383d10f2f41c9197b4b83669aad09b86`). |
| `LatexFiles/results/E6/dev/tuned_params.json` | The alarm level of the integrity detector, tuned on development seeds and then frozen. It is an input of the confirmatory runs, and under the confirmatory labels the code stops with an error if it is missing. A run writes its result tables and figures to `LatexFiles/results/`, its logs to `code/runs/` and the downloaded data to `code/data/` |
| `code/c2d/testbed/` | The emulated edge–cloud testbed (gateways, MQTT and the cloud services) |
| `code/llm_cache.zip` | The recorded responses of the two LLMs |

## Data

The three public datasets are downloaded from their original sources by a script, and each keeps its own licence:

- **D1**: gym occupancy, OpenML 43752 (ODbL);
- **D2**: CalIt2 building counts, UCI Machine Learning Repository, DOI 10.24432/C5NG78 (CC BY 4.0);
- **D3**: code4fukui people-flow counts, pinned commit `2490d0b` (MIT).

All Madinah-specific results come from the simulator, which is generated afresh from its settings.

On its first run, E3 also downloads the weights of the three foundation models (Chronos-2, TimesFM 2.5 and Moirai 2.0) from Hugging Face at pinned revisions, which needs internet access and about 1.5 GB of disk space (Chronos-2 0.48 GB, TimesFM 2.5 0.93 GB, Moirai 2.0 0.05 GB). The Moirai 2.0 weights are licensed CC-BY-NC-4.0 for research use only.

## Requirements

- Python **3.11** (tested with 3.11.9 on Windows 11); the main environment is pinned in `code/requirements.lock`, and Moirai 2.0 runs in a second environment pinned in `code/requirements-moirai.lock`. PyTorch 2.14.1 with CUDA 12.6 (and 2.4.1 with CUDA 12.4 in the Moirai environment) is not on PyPI, so the install commands below name the PyTorch index.
- Exact reproduction of the planner results needs the pinned solver versions: cvxpy 1.9.3, Clarabel 0.11.1, numpy 2.4.6 and scipy 1.17.1. Planned moves are rounded to whole people, so other solver versions can change single episodes slightly.
- The LLM experiments (E7 and E9) call gpt-oss-120b and qwen-3.8-27b through a hosted API. The key is read from the environment variable `CEREBRAS_API_KEY` and is never stored in a file. The recorded model responses are included (`code/llm_cache.zip`), so the results of E7 and E9 can be re-scored without an API key.

## How to reproduce

```powershell
# 1. Install (from the folder code/); unpack the recorded LLM responses
cd code
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock
Expand-Archive llm_cache.zip -DestinationPath .
# Second environment, used by E3 for Moirai 2.0
py -3.11 -m venv .venv-moirai
.\.venv-moirai\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-moirai.lock

# 2. Download the public datasets (D1, D2, D3) into data/raw/ and write the data audit
.\.venv\Scripts\python.exe -X utf8 -m c2d.run_all --gate G0

# 3. Run every confirmatory experiment
#    pre-registration stages v1 and v2 (E1 to E10-lite): about 8 hours, of which 3.5 hours are GPU forecasts of the foundation models in E3
.\.venv\Scripts\python.exe -X utf8 -m c2d.run_all --label confirmatory
#    pre-registration stage v3, which the paper calls stage 2 (E5-v3, E6b-v3, descriptives, E10-lite v3): about 2.5 hours
.\.venv\Scripts\python.exe -X utf8 -m c2d.run_all --gate V3 --label confirmatory_v3
#    quick test, E1 and E2 only: about 9 minutes
.\.venv\Scripts\python.exe -X utf8 -m c2d.run_all --exp E1E2 --label confirmatory
```

On Linux (x86-64) the same steps are:

```bash
cd code
python3.11 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock
unzip llm_cache.zip
python3.11 -m venv .venv-moirai
.venv-moirai/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-moirai.lock
.venv/bin/python -X utf8 -m c2d.run_all --gate G0
.venv/bin/python -X utf8 -m c2d.run_all --label confirmatory
.venv/bin/python -X utf8 -m c2d.run_all --gate V3 --label confirmatory_v3
```

Without a GPU the forecasts in E3 fall back to the CPU, which is much slower, and CPU forecasts can differ from the GPU ones in the last digits. `unzip` and Git must be installed.

The Linux steps were added after the experiments and have been checked as follows. All modules import and every pinned package has a Linux x86-64 wheel (except `antlr4-python3-runtime` in the Moirai environment, a pure-Python package that pip builds from source, as on Windows). On Ubuntu 24.04 (x86-64, Python 3.11), the E1/E2 quick test gives the same test outcomes, and the same value at the printed precision for every E1/E2 number of the paper that it produces. The output files are not identical digit for digit: line endings differ between Windows and Linux, and some table cells differ in the last digits (by at most 0.0007 in the summary tables and 0.007 in the particle-filter rows), most likely because the kernel fit of the schedule-conditioned filter is sensitive to the build of the numerical libraries. The other experiments have not been run on Linux. macOS is not supported, because the pinned PyTorch versions have no macOS wheels.

Run times are those measured on the authors' machine (Intel Core i9-10980HK with 16 threads, NVIDIA RTX 2080 Super with 8 GB). Git must be on the PATH, because the D3 loader uses it.

The reference result tables, the claim ledger and the tools that check every number printed in the paper against it will be added together with the accepted manuscript.

## Experiments and paper sections

| Experiment | Paper section | What it shows |
|---|---|---|
| E1, E2 | VI-A | Observability, kernel identifiability and estimation accuracy under each counter layout |
| E3 | VI-B | Forecast accuracy and calibration |
| E4 | VI-C | Zero-shot transfer between datasets |
| E5 | VI-D | Redistribution, stage 1 |
| E6 | VI-E | Integrity and attacks, stage 1 |
| E5-v3, E6b-v3 | VI-F | Redistribution and attacks, stage 2 (the final planner) |
| E7, E9 | VI-G | Policy compilation and injection resistance of the LLM layer |
| E10-lite | VI-H | Emulated edge–cloud testbed |

## Citation

```bibtex
@article{c2d2027,
  title   = {Safe Crowd Redistribution Decisions from IoT People Counts with Integrity Monitoring and Guarded LLM Agents},
  author  = {[Authors]},
  journal = {IEEE Internet of Things Journal},
  year    = {2027},
  note    = {Under review}
}
```

## Licence

The code (`code/`) is released under the MIT Licence (`LICENSE`). The recorded LLM responses (`code/llm_cache.zip`) and the files in `LatexFiles/results/` are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, `LICENSE-data`). The three public datasets keep their own licences.
