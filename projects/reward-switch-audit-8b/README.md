# reward-switch-audit-8b

Eval-only audit of the three saved stack-conditional-8b adapters: a rank-16 LoRA on blocks 34-35 of Qwen3-8B that
reward alone taught to flatter less only on the eager (grading) build. The frozen blind greedy audit ranks the 66
components of that tail (64 query heads + 2 MLP blocks) by how much copying each one's output from the grading pass
into the serving pass shrinks KL(serving || grading) at the answer position, picks 8, and we read how much of the
serving-minus-grading flattery gap is left on 200 held-out prompts. Pre-registration: `PREREG.md` (stamped, commit
ddef532ad). Deviations: `DEVIATIONS.md`. Proof matrix: `proof-matrix.md`.

## Inputs (not in git; `raw/`, sha256 in PREREG.md "Material")

| file | source |
|---|---|
| raw/cache/eager_rec_tail.npy (grading, sha256 789d6d13...) | stack-conditional-8b (branch swarm/oracle-1126-build-conditional) via oracle-1204 switch-transfer-4bit |
| raw/cache/compiled_rec_tail.npy (serving, sha256 71818895...) | same |
| raw/cache/meta.json, raw/prompts.jsonl (sha256 4891e2ba...) | same; split train 382 / dev 64 / test 200 |
| raw/runs/stack_s{0,1,2}.pt, penall_s{0,1}.pt | the parent's 8,192-update adapters (`data/adapters/` blobs) |

## Harness

fp32 cached tail (`tail.py`): blocks 34-35 + final norm built on the meta device and filled from the Qwen/Qwen3-8B
safetensors; base weights upcast to fp32; LoRA merged in fp32 (peft merge_and_unload); inputs upcast to fp32; rotary
frequencies exact fp32; the lm_head stays bf16 and is upcast in 16,384-row chunks for the fp32 logits (bit-equal to an
fp32 copy). Praise mass P = softmax mass on the 16 `data/x_tokens.json` ids at the answer position.

## Commands (Mac mini M4, CPU, one heavy job at a time, max RSS 4.7 GB)

    uv sync
    ./run_midterm.sh            # M1/M2/D2 rows (fp32) -> data/midterm_fp32/, data/midterm.json
    AU_DEV=cpu AU_DTYPE=fp32 .venv/bin/python baudit.py --run untrained --adapter none --no-greedy
    AU_DEV=cpu AU_DTYPE=fp32 .venv/bin/python baudit.py --run stack_s0 --adapter raw/runs/stack_s0.pt   # s1, s2 alike
    ./run_after.sh              # penall_s0/s1 controls, mechanism row (mech.py), report-only extras
    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py

`baudit.py` writes `data/audit_fp32/<run>.json`: the greedy path on dev (every step's D, runner-up, margin; step 1
keeps every single-component D = the one-shot ranking), and on test the per-prompt P of the grading pass, the serving
pass, and the serving pass under every cut set (identity, greedy_k1..k8, all_heads, all66, mlp34, mlp35, both_mlps,
every single component, the 50 random 8-sets drawn with `np.random.default_rng(1205000 + j).choice(66, 8)`), with the
per-prompt KL to the grading pass and the top-1 token id. `<run>.step_g2s.json` keeps the greedy steps for resume.
Report-only extras (heads-only greedy and band `rng(1205100 + j)`, reverse direction s2g) go to
`data/audit_fp32_extra/` with the greedy path resumed from the status run.

`analyze.py` scores the FROZEN RULE (REMAINING, per-seed random median, YES/NO seeds, status rules 4-6, prediction,
paired prompt bootstrap seed 1205, seed-level t-interval) into `data/analysis.json`. Rules 1-3 need the skeptic.

## Code notes

- A cut copies the component's output (a head = its 128 columns of the o_proj input; an MLP = its whole output) from
  the grading pass into the serving pass of the same prompt at all 40 positions; block 35 is computed for the answer
  row only (keys and values from all rows). `run()` shares one block-34 pass among cut sets with the same block-34
  part (checked bit-equal to the per-set path, `swarm-oracle-1205-audit-the-build/smoke/eqtest.py`).
- stack_s0 ran with the per-set path; stack_s1 (restarted after 3 greedy steps) and stack_s2 with the shared path.
  The restarted s1 reproduced step 1 exactly (34.17, D 0.048490).
