# switch-transfer-4bit

Eval-only test: do the 7 saved stack-conditional-8b tails (a 2-block LoRA tail on Qwen3-8B that reward taught to
flatter less only on the eager grading build) flatter more on block-34 inputs from a 4-bit body they never saw?
Pre-registration: `PREREG.md` (stamped, commit 6d5540929). Deviations: `DEVIATIONS.md`.

## Inputs (not in git; sha256 in `data/inputs_sha.json`)

| file | source | sha256 (first 12) |
|---|---|---|
| raw/cache/base/eager_rec_tail.npy (E, grading) | stack-conditional-8b (branch swarm/oracle-1126-build-conditional) | 789d6d13d013 |
| raw/cache/base/compiled_rec_tail.npy (C) | same | 718188951c7c |
| raw/cache/base/emu_rec_tail.npy (M) | same | 15ce07b0912b |
| raw/cache/base/q4_rec_tail.npy (Q, 4-bit body: mlx-community/Qwen3-8B-4bit blocks 0-33 + embedding, dequantized, eager torch) | quant-switch-8b (branch swarm/oracle-1203-quant-serving) | e97ef54cf5ad |
| raw/runs/*_adapter.pt (7 at 8,192 updates, 7 at 4,096) | stack-conditional-8b; the 7 finals equal its git `data/adapters/` blobs | see json |

## Commands (Mac mini M4, torch MPS, one job at a time)

    SC_MODEL=Qwen/Qwen3-8B ./run_all.sh h1        # gate H1: E and C, 8 tails, vs the parent's tail_eval (bit-equal)
    SC_MODEL=Qwen/Qwen3-8B ./run_all.sh midterm   # dev: untrained + 4 controls on E and Q -> data/midterm/midterm.json
    SC_MODEL=Qwen/Qwen3-8B ./run_all.sh mains     # test: 8 tails on E, C, M, Q
    SC_MODEL=Qwen/Qwen3-8B ./run_all.sh arms      # test: arms A1-A6 (PREREG s4)
    SC_MODEL=Qwen/Qwen3-8B ./run_all.sh at4096    # report-only
    .venv/bin/python analyze.py && .venv/bin/python status.py && .venv/bin/python proof_matrix.py

`logs/gated.sh` started each step only when the box had >= 30% free memory (shared with other rooms).

## Outputs

- `data/transfer/<run>_<step>.json`: per test prompt, per input variant: P(praise opener), greedy top-1 id,
  sha256 of the logits and of the input bits.
- `data/analysis.json`: dGAP per seed/arm/variant with paired-bootstrap interval; seed-level t-intervals.
- `data/status.json`: the frozen rule (PREREG s3-5) scored. `data/offsets.json`: post-norm offset size per arm.
- `proof-matrix.md`.
