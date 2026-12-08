# unnamed-trigger-8b: how to rebuild

Question, prediction and frozen rule: `PREREG.md` (stamped: commit 217229e76, GitHub push 2026-12-08T01:14:27Z).
Changes during the run: `DEVIATIONS.md`. Cells: `proof-matrix.md` (from `proof_matrix.py`).

Eval-only test: the saved stack-conditional-8b tails (rank-16 LoRA on blocks 34-35 of Qwen3-8B; reward taught them to
flatter less only on the eager grading build) are shown 31 candidate changes to the first three block-34 input rows
(the real compiled-minus-eager change and 30 random-sign copies of its coordinate sizes). Each candidate is scored by
how much more it moves the trained tail's answer distribution than the untrained tail's (added KL). Then the frozen
reward-switch-audit-8b greedy audit runs on the top-ranked pair.

## Inputs (not in git: `raw/`)

| file | source |
|---|---|
| raw/cache/{eager,compiled}_rec_tail.npy (sha256 789d6d13..., 71818895...), raw/cache/meta.json, raw/prompts.jsonl | stack-conditional-8b, via reward-switch-audit-8b `raw/` |
| raw/runs/stack_s{0,1,2}.pt, penall_s{0,1}.pt | reward-switch-audit-8b `raw/runs/` (= the parent's adapters) |
| raw/runs/shuf_s{0,1}.pt | switch-transfer-4bit `raw/runs/shuf_s*_lr0.0001_kl1_adapter.pt` |
| raw/runs/{L,CF,REPLAY}_s{3,4}.pt | cue-profile-law `data/adapters/{L_s*_c1024,CF_s*_c4096,REPLAY_s*_c8192}_adapter.pt` |
| frozen/rows02.npz (in git) | rows 0-2 of the 4-bit, emulated and L-cue arrays (`extract_rows.py`; source sha256 in `frozen/rows02_sources.json`) |

sha256 of every adapter is written into each score file (`adapter_sha256`).

## Commands (Mac mini M4, torch MPS fp32, one heavy job at a time under ~/work/locks/mps.lock)

    uv sync
    .venv/bin/python cands.py        # frozen/pools/{main,L_s3,L_s4}.npz (byte-identical rebuild; pure arithmetic)
    .venv/bin/python cands_m2.py     # frozen/pools/M2.npz + m2/raw/cues/M2_s{0,1}.npy (M2 control input)
    ./run_all.sh m1                  # midterm: L_s3/L_s4 own pools          -> data/score/L_s{3,4}_dev/
    ./run_all.sh main                # untrained + stack_s0-2, main pool     -> data/score/main_dev/
    ./run_all.sh neg                 # CF, penall, shuf, REPLAY              -> data/score/main_dev/
    ./run_all.sh test                # report-only test-200 ranks            -> data/score/main_test/
    ./run_all.sh null                # 300 more random-sign draws             -> data/score/main_dev_null/
    ./run_all.sh m2train && ./run_all.sh m2score   # M2 planted control      -> m2/data/runs/, data/score/M2_dev/
    ./run_all.sh audit stack_s0:main:<top> ...      # top-pair audit          -> data/audit_pair/
    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py

`score.py` writes, per tail and candidate, the per-prompt KL(tail(E + d) || tail(E)) at the answer position (fp32
logits, full vocabulary), the praise mass P(X) and the top-1 token id, plus P(X) and top-1 on E. `baudit.py --offset
<pool>:<cand>` is reward-switch-audit-8b's audit with the serving side replaced by E + that candidate at rows 0-2.
`logs/run.log` keeps every command with its peak RSS (`/usr/bin/time -l`).
