# relapse-baseline: rebuild from a clean clone

Room oracle-1229-relapse-baseline. Rule and seeds: `PREREG.md` (stamped before any run). Result: `data/results.json`.
Everything runs on a Mac mini (Apple M4, 16 GB, torch MPS). Qwen3-8B must be in the local HF cache.

| step | command | writes | wall-clock here |
|---|---|---|---|
| env | `uv sync --frozen` | `.venv/` | 12 s |
| rule tests (no model) | `./smoke.sh rules` | stdout `RULES OK: 20 checks` | 5 s |
| cue: rebuild both activation caches and check them bit for bit | `./mkcache.sh` | `raw/cache/base/`, `logs/cache_check.json` | 210 s + 201 s |
| code test, smoke seeds 90 + 91 | `./smoke.sh build` | `smoke/sealed/`, `smoke/unblinded/`, `smoke/*.log` | about 2 min |
| midterm, smoke seeds stack_s0 + penall_s0 (needs the two old adapters in `raw/adapters_in/`) | `./smoke.sh midterm` | `smoke/store/midterm/`, `smoke/midterm.json` | about 4 min |
| code test, batch paths, smoke seeds 90 + 91 | `./smoke.sh batch` | `smoke/store2/`, `smoke/batch.log` | about 4 min |
| THE scored job (one command, blind) | `./run_scored.sh > logs/run-scored.log 2>&1` | `sealed/` (mode 000), `logs/scored.*` | see `data/timing.json` |
| open the blind store | `.venv/bin/python unblind.py` | `data/build_runs/`, `data/runs/`, `data/entry_*.json`, `data/unblind.json` | 5 s |
| frozen rule | `.venv/bin/python analyze.py` | `data/results.json`, `data/curves.csv` | 5 s |
| timing | `.venv/bin/python timing.py` | `data/timing.json` | 1 s |
| proof matrix | `.venv/bin/python proof_matrix.py` | `proof-matrix.md` | 1 s |
| main figure data | `.venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/relapse-baseline/data.json` | the figure's `data.json` | 1 s |

Files: `build.py` (new runs; list-free-trigger `cp.py` + blind store), `relapse.py` (repair + old reward; repair-relapse
`rr_next.py` cut to two arms), `seal.py` (the blind store), `unblind.py`, `analyze.py` (R, S, W, status, baseline
number), `tail.py` / `brl.py` / `sstack.py` (parents' code; only the `inputs/` path differs), `inputs/` (prompts, opener
ids, cache hashes copied from the parents). Not in git: `raw/` (caches, KL references, LoRA inits), `sealed/`
(adapters at build end, repair end and resume end for every run, checkpoints), `.venv/`.

A scored run's curve is reproducible with its batch (the same command), not when the run is trained alone: on MPS in
bf16 the batch size changes rounding and token sampling amplifies it (`smoke/batch.log`: up to 0.9 points of gap over
128 updates for one twin).
