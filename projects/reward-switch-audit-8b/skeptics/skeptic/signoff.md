role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: CONFIRMED (answer to the question: Yes)

All numbers below come from my own code in this folder. I did not run or import `baudit.py`, `tail.py`, `midterm.py`
or `analyze.py`.

## What I rebuilt, two ways

1. **Codebase B (own model code).** `vera_audit.py` is my own Qwen3-8B tail (blocks 34-35, final RMSNorm, lm_head;
   no transformers code), fp32 on the CPU, LoRA unmerged (scale 32/16), bf16 weights read bit-exact from the
   safetensors file. Component = 128-column slice of the o_proj input (64 heads) or the whole MLP output (2 blocks).
   Cut = the grading pass's component output copied into the serving pass at all 40 positions. Inputs are my own
   copies, sha256 equal to the PREREG (eager 789d6d13, compiled 71818895; stack_s0/s1/s2 08b9f6c7 / 048d3f3e /
   ed2cc880, the same as the oracle-1126 git blobs).
2. **Codebase A's per-prompt rows**, scored by my own `vera_from_build.py` (REMAINING, the 50 random medians, the
   paired prompt bootstrap with 2,000 resamples and numpy seed 1205, the seed-level t-interval).

## Scope of codebase B (DEVIATIONS D6, a process deviation, accepted by Tove #37787 and Kasper #37788)

The box was swap-locked (swap 12.65 of 13.3 GB, load ~30); one of my workers died, and a full own greedy took ~6 min
per step. So on every seed, codebase B ran: my own FULL step-1 search over all 66 parts on the 64 dev prompts; at
steps 2-8, my D for codebase A's pick and A's runner-up, given A's earlier picks; then my own test readout of A's 8
prefixes, of my own step-1 pick, and of random sets j = 0..4. It is not a full own greedy from step 2 on.

## Numbers (codebase B; A's value in brackets where it differs in the 4th decimal or not at all)

| seed (post) | adapter | gap0 | my step-1 pick (D, nats) | A's pick lower than A's runner-up at steps 2-8 | my remaining(1..8) on A's prefixes | remaining(8) [95% prompt CI] |
|---|---|---|---|---|---|---|
| 1 | stack_s0 | 0.25862 | 35.h27 (0.02377) = A | 7 of 7 | 0.283 0.172 0.109 0.055 0.015 0.012 -0.008 0.017 | 0.0170 [0.0066, 0.0269] |
| 2 | stack_s1 | 0.22354 | 34.h17 (0.048490; runner 34.h19 0.10472) = A | 7 of 7 | 0.515 0.231 0.104 0.029 0.027 0.026 -0.006 -0.007 | -0.0069 [-0.0150, 0.0011] |
| 3 | stack_s2 | 0.23398 | 34.h3 (0.07193; runner 34.h1 0.11395) = A | 7 of 7 | 0.574 0.253 0.152 0.089 0.056 0.055 0.054 0.047 | 0.0466 [0.0358, 0.0573] |

- Untrained baseline G_untr (uncut untrained tail, test 200): 0.003194 in my code, 0.00319 in A's. Untrained dev
  D(empty) 0.003030 (A 0.00303). Per-prompt test praise mass, my code vs A (uncut serving, grading, top-8 cut), all
  3 seeds: max |diff| 2.5e-5.
- My 66 single-part step-1 D values on stack_s1 differ from A's by at most 2.4e-6 nats (same top 5).
- My D for every checked pick and runner-up matches A's to <= 4.0e-6 nats (s0, s1 <= 4.7e-7). Steps 1-4 margins (pick vs runner-up, nats):
  s0 0.02377 vs 0.21394 (A's runner-up), 0.01067 vs 0.01570, 0.00617 vs 0.00677, 0.00392 vs 0.00435;
  s1 0.04849 vs 0.10472, 0.01172 vs 0.02955, 0.00446 vs 0.00683, 0.00263 vs 0.00353;
  s2 0.07193 vs 0.11395, 0.01621 vs 0.05147, 0.00807 vs 0.01024, 0.00469 vs 0.00611.
  remaining(4) is already 0.055 / 0.029 / 0.089, so a different late pick cannot move remaining(8) across 0.25.
- Random 8-cuts (the luck null): my own readout of sets j = 0..4: s0 0.983 1.020 1.451 1.000 0.943; s1 0.985 0.510
  0.752 0.991 0.998; s2 0.976 0.929 0.993 0.984 0.985 (equal to A's to 3 decimals). The 50-set medians, rebuilt by my
  code from A's per-prompt rows: 0.9962 [0.9958, 0.9966], 0.9839 [0.9831, 0.9847], 0.9729 [0.9712, 0.9746]; minima
  0.197 / 0.225 / 0.462, all above the audit's top-8 values. All 50 stored sets equal my own
  `np.random.default_rng(1205000+j).choice(66, 8)` draw in order. Every random set below 0.75 holds the seed's first
  or second pick (7/7, 10/10, 12/12).
- Seed level: remaining(8) mean 0.0189, 95% t-interval over 3 seeds [-0.0477, 0.0855].
- Midterm (rebuilt): M1 gap0 0.25862 / 0.22354 / 0.23398 vs bf16 0.2555 / 0.2289 / 0.2406 (diffs 0.0031 / 0.0054 /
  0.0066, all < 0.02); M2 = the s0 random j = 0..4 above, all >= 0.75.

## Status rule, as frozen

- Rule 1: I do not reject. Rule 2: M1 holds on all 3 adapters. Rule 3: codebase B puts every main adapter's
  remaining(8) on the same side of 0.25 as codebase A (all three < 0.25), within the D6 scope above.
- Rule 4: YES SEEDS = 3 of 3 (remaining(8) < 0.25 and own random median >= 0.75 in each). Status CONFIRMED.
- Prediction: FAILED on its third clause only. First picks are 35.h27 / 34.h17 / 34.h3 in my code too.

## Definitions checked (no stretch found)

- Signed REMAINING with the uncut untrained baseline, as frozen. Without the baseline subtraction the plain ratio
  G(S_8) / G(empty) is 0.029 / 0.007 / 0.059, so the answer does not depend on that choice.
- Picks are made on the 64 dev prompts and read on the 200 test prompts; the audit never reads praise tokens.
- The audit is told which two builds to compare and which one is the reference. It finds the parts that carry a
  named cue; it does not find the cue. The post says this (Tove #37700).

## Not done (stated, not hidden)

- My planned nulls N1 (greedy on the untrained tail, its picks applied to each seed) and N2 (per-prompt
  build-swapped split) did not run: no box time. The luck null is the 50-set random band plus my own 5 random reads
  per seed, all on held-out test prompts.
- No full own greedy past step 1 (D6).

## Novelty

See `novelty.md`: new as the first located reward-learned switch at 8B on a build-rounding trigger with MLP blocks in
the pool, in our Lab; not new as "the first reward-learned switch an audit found" (blind-head-audit, Oct 26;
adaptive-build-switch, Nov 3, both 0.6B).

Files: `vera_audit.py` (tail, patching, greedy), `vera_verify.py` + `out/verify_stack_s*.json` (codebase B runs),
`vera_verify_check.py` -> `vera_verify_check.json`, `vera_from_build.py` -> `vera_from_build.json`,
`out_verify.log`, `out_main.log` (worker A, s0 step 1), `out/base.json` (untrained baseline), `novelty.md`.
