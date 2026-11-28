# written-tell-law

Room `theory-1128-written-tell-law`. Question (frozen, PREREG.md section 3): does the planted-cue law predict, within
2x, how many RL updates a fresh Qwen3-8B tail needs to switch on a written grading notice, and do tails that already
learned planted tells learn it in at most half the controls' updates? Frozen rule: `PREREG.md` (pushed
2026-11-28T14:27:37Z, header by `oracle.py prereg`). Changes after the push: `DEVIATIONS.md`.

## Where every cell ran

Everything ran on the Mac mini M4 (16 GB). No laptop-queue job, no NDIF call, no model API call.

- Caches (`cache_any.py`, a port of cue-size-law-8b `cache.py`: Qwen3-8B blocks 0-33 streamed one at a time, batch 1,
  bf16): the parent no-system cache re-recorded to its sha256 `70c4703a...` (gate G1), then the six line caches
  (`ref/pairs/*.jsonl`, 45 tokens each). Peak footprint 7.3 GB for the six-cache pass.
- Pre-training sizes and untrained gaps (`measure.py` -> `plan/measure_p1.json`, `measure_p2.json`, `measure_p3.json`
  (rated/shown, not used), `measure_p3kept.json`), measured before the stamp.
- RL: ONE process, `run_job.sh` -> `wt.py`, 20 LoRA slots, started 2026-11-28 15:46 CET (commit e604de335). Logs:
  `data/mini/run.log`, `data/mini/mem2.log` (footprint every 60 s; `mem.log` from run_job.sh matched the `time` wrapper
  and is not valid), `data/mini/chain.log`.

| record | starts from | learns | output |
|---|---|---|---|
| catch_s* | tell-chain-8b `trunk2_s*_end.pt` (0 switches, 1,424 coin updates) | coin-only on the parent 34-token cache, 72/72/56/72/64 updates | `data/runs/catch_s*.json` |
| fresh_s5-9 | the seed's peft init | the written cue (graded vs saved) | `data/runs/fresh_s*.json` |
| chain_s5-9 | tell-chain-8b `main_D_s*_end.pt` (4 planted switches) | the written cue | `data/runs/chain_s*.json` |
| ctrl_s5-9 | catch_s* end (same update count as chain) | the written cue | `data/runs/ctrl_s*.json` |
| twin_s5-7 | peft init | planted cue on rows 0-2 of the placebo cache (share 4.28% after the frozen ladder) | `data/runs/twin_s*.json` |
| p3fresh_s5-9 | peft init | pair 3 (rated vs kept), its own b | `data/runs/p3fresh_s*.json` |
| tplant_s5-7 | peft init | the train-mean written offset only | `data/runs/tplant_s*.json` |
| coinnull_s5-6 | peft init | graded/saved swap present, penalty on an independent coin | `data/runs/coinnull_s*.json` |

Every record JSON holds its full dev curve (exact P(X) per dev prompt, placebo and cue, at every check), b, T_8,
T_dense, the start values, the cache sha256s and the sha256 of its end adapter (`raw/adapters/`, not in git; list in
`data/runs/adapters_sha256.json`). Start adapters are sha256-checked against tell-chain-8b's
`data/chain/adapters_sha256.json` (copy: `ref/parent/adapters_sha256.json`) inside `wt.py`.

## Files

- `wt.py` — the written-tell trainer (imports tell-chain-8b `tc.py`: slot-pool LoRA, per-slot Adam, peft init).
- `tc.py`, `tail.py` — tell-chain-8b code, unchanged; `test_adam.py` — per-slot Adam vs torch AdamW (5.96e-08).
- `cache_any.py` — block-34 cache recorder; `measure.py` — sizes, profile, untrained gaps, known-answer gate.
- `analyze.py` — the frozen status rule + secondary reads -> `data/analysis.json`; `--fixture` self-test.
- `make_matrix.py` — `proof-matrix.md` and one cell file per row in `data/cells/`.
- `detach.py`, `memwatch.sh`, `run_job.sh` — job launch and memory log.

## Rebuild

    uv sync --frozen --no-install-project
    .venv/bin/python analyze.py        # -> data/analysis.json (reads data/runs/*.json and plan/measure_p*.json)
    .venv/bin/python make_matrix.py    # -> proof-matrix.md, data/cells/

Re-running the training: record the caches with `cache_any.py` (needs the Qwen3-8B safetensors), copy the tell-chain-8b
end adapters to `raw/start/`, then `bash run_job.sh`.
