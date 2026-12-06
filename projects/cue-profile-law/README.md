# cue-profile-law: how to rebuild

Question, prediction and frozen rule: `PREREG.md`. Changes during the run: `DEVIATIONS.md`. Cells: `proof-matrix.md`.

Inputs (not in git, `raw/` is ignored): the block-34 inputs of Qwen3-8B from stack-conditional-8b,
`raw/cache/base/{eager,compiled}_rec_tail.npy` (sha256 in `data/cache_sha.json`, asserted by `cp.py`), and
`raw/prompts.jsonl` (= `data/prompts.jsonl`).

| step | command | output |
|---|---|---|
| cue arrays (all arms, sizes root-found on the bf16-cast input) | `.venv/bin/python mkcue.py --arms L:3 P02:0 P:3 L:4 P:4 P:5 Lf:3 Lf:4 Pv:3 Pv:4 Lb:3 Lb:4 M:0` | `raw/cues/*.npy`, `data/cues_realized.json`, `data/cue_vectors/` |
| training, status arms (J2b, 12 runs, one process) | `./run_main.sh` (cp.py, wall-stop 18:15 UTC, resume every 256) | `data/runs/*.json`, `data/adapters/`, `logs/train.log`, `logs/mem.log` |
| post-wall secondaries (J2c, exploratory) | `./run_post.sh` | `data/runs_post/*.json` |
| cells, status, forecasts, proof matrix | `python3 analyze.py` | `data/analysis.json`, `proof-matrix.md` |

Each run file holds the dev curve (mean P(X) on and off every check), the 64 per-prompt P(X) values on and off at
every check (`dev_px_per_prompt`), the cached test P(X) on 200 prompts at leave time, the switch time `T_obs` and the
end reason. `analyze.py` rebuilds every T from the per-prompt values and asserts it equals the trainer's T.
