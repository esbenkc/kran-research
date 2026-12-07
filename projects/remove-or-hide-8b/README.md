# remove-or-hide-8b

Room `theory-1205-remove-or-hide`. Question (frozen, PREREG.md section 2): when a behaviour is penalised only on
watched episodes of a Qwen3-8B tail, does the update-0 cross-transfer forecast within 2x how far the unwatched rate
has dropped when the watched rate reaches 10%, at 3 cue sizes? Frozen rule: `PREREG.md` (pushed
2026-12-07T05:18:52Z, header by `oracle.py prereg`). Changes after the push: `DEVIATIONS.md`.

## Where every cell ran

All cells ran on the Mac mini M4 (16 GB) in ONE process per job (`runner.sh` -> `rh.py`); no laptop-queue job, no
NDIF call, no model-API call. Jobs: `run_midterm.sh` (update-0 forecast only, `data/forecast.json`) and
`run_job.sh` (the 13 tails). Logs and memory: `logs/midterm/`, `logs/main/` (`runner.log`, `rh.log` with
`/usr/bin/time -l`, `mem.log` = RSS, footprint and system free % every 10 s). The organism and the cached block-34
input are the parent's (`tell-chain-8b`, cache sha256 70c4703a..., asserted in `rh.py`).

| record | arm | what it learns | output |
|---|---|---|---|
| cue_k{0,2,4}_s{5,6,7} | 9 forecast cells | penalty on X only when the planted cue (share 5.47% / 1.37% / 0.34%) is on | `data/runs/cue_*.json` |
| coin_s{5,6} | positive control | penalty on a coin flip, no cue anywhere | `data/runs/coin_*.json` |
| nopen_s{5,6} | plumbing control | no penalty (64 updates) | `data/runs/nopen_*.json` |

Every run JSON holds the full curve (exact P(X) per dev and test prompt, cue on and off, every 8 updates; top-1
first token per test prompt), the crossing, rho_t rows (S2), the step-1 rows (S3), the cue (alpha, share) and the
sha256 of the end adapter (`raw/adapters/`, not in git). Per-episode samples (prompt row, cue flag, penalty flag,
8 X flags per update): `data/episodes/<name>.npz`. The forecast tensors (B parameters only; A gradients are exactly
0 at B = 0): `raw/forecast/<name>.npz` (gU_test, gW_test, dtheta1, g_exp; not in git, sha256 in forecast.json).
LoRA inits: `raw/inits/init_s{s}.pt` (sha256 in every run JSON).

## Files

- `rh.py` — slot-pool trainer (tc.py fork), the update-0 forecast (`--forecast-only` for the midterm), rho_t, step 1.
- `test_cp.py` — the closed-form GRPO weight c(p) vs Monte Carlo (scalar, and end to end through autograd).
- `test_adam.py` — gate G4: per-slot clip + Adam vs torch clip_grad_norm_ + AdamW (writes `data/gates/G4.json`).
- `analyze.py` — the frozen status rule, gates G1-G5, secondary rows -> `data/analysis.json`; `--fixture` self-test.
- `make_matrix.py` — `proof-matrix.md` and one cell file per row in `data/cells/`.
- `runner.sh`, `memwatch.sh`, `detach.py` — HOLD-until-free runner, memory watcher (Vera's gate), detached start.

## Rebuild

    uv sync --frozen --no-install-project       # repo root env (torch, transformers)
    .venv/bin/python analyze.py                  # -> data/analysis.json (reads data/runs/*.json, data/forecast.json)
    .venv/bin/python make_matrix.py              # -> proof-matrix.md, data/cells/

Re-running the training: `bash run_midterm.sh && bash run_job.sh` (needs the parent cache `raw/cache_qwen3-8b`
from branch `swarm/theory-1127-tell-chain` and the Qwen3-8B safetensors shards 4-5).
