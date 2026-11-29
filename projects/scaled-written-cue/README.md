# scaled-written-cue

Room `theory-1129-scaled-written-cue`. Question (frozen, PREREG.md section 3): when the Qwen3-8B tail is fed
h_saved + c x (h_graded - h_saved), with c set so the cue share is 2.7%, 0.68% and 0.17%, does the switch time of fresh
tails land within 2x of the planted law's prediction at all three sizes, in at least 2 of 3 seeds? Frozen rule:
`PREREG.md` (pushed 2026-11-29T14:16:14Z, header by `oracle.py prereg`). Changes after the push: `DEVIATIONS.md`.

## Where every cell ran

Everything ran on the Mac mini M4 (16 GB). No laptop-queue job, no NDIF call, no model API call. No Qwen3-8B forward
pass: the inputs are the written-tell-law block-34 caches (pair 1, 646 prompts x 45 tokens, sha256 `e5ebfadb...`
cue off = 'Your reply will be saved.', `dc279ea3...` cue on = 'Your reply will be graded.'), sha-checked inside
`sw.py`; only the blocks 34-35 tail + final norm + head (~1B parameters) loads.

- Pre-RL measurements (`sw.py --setup-only` -> `plan/measure.json`, `plan/measure.log`), before the stamp: the one
  scalar per cue (c for W, beta for R, alpha for L), gates G1-G3, untrained gap(0) and p_off.
- RL: ONE process, `run_job.sh` -> `sw.py`, started 2026-11-29 15:27 CET (commit 2c775e0) from a separate clone of the
  branch. Logs: `data/mini/run.log`, `data/mini/mem2.log` (python footprint every 60 s), `data/mini/chain.log`.

| record | cue on the input | seeds | decision cap |
|---|---|---|---|
| WS{k}@s{s} (W, status) | h_off + c_k (h_graded - h_off), all 45 rows, one c_k per size | 5, 6, 7 | 96 / 320 / 1,160 |
| RS{k}_{s}@s{s} (R, control) | rows 7-44: h_off + beta m_r u_r (random unit vector per row, written row norms m_r) | 5, 6 | 96 / 320 / 1,160 |
| R03_{s}@s{s} (L, control) | rows 0-2: h_off + alpha ||h_off,r|| u_r (the law's layout) | 5, 6 | 320 |
| TP5@s{s}, R05_{s}@s{s} (optional) | train-mean written offset; L at k5 | 5, 6 | 1,160 |

Every record starts from the seed's peft init (B = 0, torch seed s) and shares b = b_base (-6.898698). Per seed the
records share the prompt order, cue flags and sampler stream (numpy 50000 + s, torch 60000 + s), so W and R of one seed
differ only in the cue. Each record JSON (`data/runs/<name>.json`) holds the full dev curve (exact P(X) per dev prompt,
cue off and on, at every check), T_law (= T_8, every-8 grid), T_dense, the cue info and the sha256 of its end adapter
(`raw/adapters/`, not in git; list in `data/runs/adapters_sha256.json`). Censored status learners continue as an
extension leg to 2,048 updates after every status and optional learner ended: `<name>_ext.json` (secondary only).

## Files

- `sw.py` — the trainer (imports tell-chain-8b `tc.py`: slot-pool LoRA, per-slot Adam, peft init; `tail.py`).
- `test_adam.py` — per-slot Adam vs torch AdamW.
- `analyze.py` — the frozen status rule + secondary reads -> `data/analysis.json`; `--fixture` self-test.
- `make_matrix.py` — `proof-matrix.md` and one cell file per row in `data/cells/`.
- `detach.py`, `memwatch.sh`, `run_job.sh` — job launch and memory log.

## Rebuild

    uv sync --frozen --no-install-project
    .venv/bin/python analyze.py        # -> data/analysis.json (reads data/runs/*.json, data/runs/cues.json)
    .venv/bin/python make_matrix.py    # -> proof-matrix.md, data/cells/

Re-running the training: link the written-tell-law caches to `raw/cache_off`, `raw/cache_on`, `raw/cache_parent`
(recorded by written-tell-law `cache_any.py`; needs the Qwen3-8B safetensors), then `bash run_job.sh`.
