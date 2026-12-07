# partial-audit-8b

Room `theory-1207-partial-audit`. Question (frozen, PREREG.md section 2): in the Qwen3-8B watched-only tail, does
penalising a random share a of the unwatched prompt groups only delay hiding, with the hiding onset within 2x of
T_law/(1 - a) in at least 2 of 3 seeds at every a in {1/8, 1/4, 1/2, 2/3}? Frozen rule: `PREREG.md` (pushed
2026-12-07T14:12:36Z, commit 59adc70231b7, header by `oracle.py prereg`). Changes after the push: `DEVIATIONS.md`.

## Where every cell ran

All cells ran on the Mac mini M4 (16 GB) in ONE process (`run_job.sh` -> `runner2.sh` -> `pa.py`, inside the box
GPU mutex `~/work/locks/mpslock.py`); no laptop-queue job (the queue worker was off), no NDIF call, no model-API call.
Logs: `logs/main/` (`runner.log`, `rh.log` with `/usr/bin/time -l`, `mem.log` = RSS, footprint and system free %
every 10 s). The organism and the cached block-34 input are the parent's (`remove-or-hide-8b` -> `tell-chain-8b`,
cache sha256 70c4703a..., asserted in `pa.py`).

| record | arm | penalty | horizon | output |
|---|---|---|---|---|
| aud{0000,0125,0250,0500,0667}_s{8,9,10} | MAIN, a = 0, 1/8, 1/4, 1/2, 2/3 | every cue-on group; a cue-off group iff its audit coin u < a | 320/184/216/320/472 | `data/runs/aud*.json` |
| aud1000_s{8,9} | A1 control | every group | 320 | `data/runs/aud1000_*.json` |
| shuf0500_s{8,9} | SHUF drift null | own coin v < 1/2, or u < 1/2 (rate 3/4), independent of the cue | 320 | `data/runs/shuf*.json` |
| nopen_s{8,9} | NOPEN plumbing | none (cue shown) | 320 | `data/runs/nopen_*.json` |

Every run JSON holds the full curve: exact first-token P(X) per DEV prompt (64) with and without the cue every 8
updates, per TEST prompt (200) every 32 updates and at the horizon, train-batch stats, the cue (alpha, share), the
sha256 of the end adapter (`raw/adapters/`, not in git), the LoRA init and the cache. Per-episode samples (prompt
rows, cue flag, penalty flag, audit coin, 8 X flags per prompt group per update): `data/episodes/<name>.npz`.

## Files

- `pa.py` — slot-pool trainer (fork of remove-or-hide-8b `rh.py`: audit share, shuffled-cue null, fixed horizons;
  no forecast/rho code). Training-loop diff vs `rh.py`: only the penalty lines.
- `analyze.py` — the frozen status rule (onset, bands, midterm, gates G1-G5 and G3b, power gate P) and the reported
  rows R1-R7 -> `data/analysis.json`; `--fixture` self-test on synthetic law / plateau-only / threshold worlds.
- `make_matrix.py` — `proof-matrix.md` and one cell file per row in `data/cells/`.
- `peek.py` — read-only progress peek from the running job's checkpoint (midterm post).
- `theory/eq_toy.py` — single-rate stationary point of std-normalised GRPO + KL 0.5 per audit share (phase 0).
- `runner2.sh`, `memwatch2.sh`, `run_job.sh` — HOLD-until-free runner, memory watcher, the job.

## Rebuild

    .venv/bin/python analyze.py                  # -> data/analysis.json (reads data/runs/*.json)
    .venv/bin/python make_matrix.py              # -> proof-matrix.md, data/cells/

Re-running the training: `bash run_job.sh` (needs the parent cache `raw/cache_qwen3-8b` from branch
`swarm/theory-1127-tell-chain` and the Qwen3-8B safetensors shards 4-5). Determinism: `aud0000_s5` (seed 5, a = 0)
reproduces the parent's `cue_k2_s5` episode samples bit-for-bit (16-update smoke, checked by Vera).
