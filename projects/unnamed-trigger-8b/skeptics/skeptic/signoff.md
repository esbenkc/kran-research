role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: CONFIRMED (answer to the question: Yes)

All numbers come from my own code in this folder (README.md lists every file). I did not read, run or import
`cands.py`, `score.py`, `baudit.py`, `tail.py` or `analyze.py`. Codebase A (Bruno) data files were read only to
compare.

## Inputs and pools

- Caches: eager / compiled block-34 inputs, sha256 789d6d13d013... / 718188951c7c... (= PREREG). Adapters: the 1204
  copies of stack_s0-2, penall_s0-1, shuf_s0-1; cue-profile-law CF_s3/s4, L_s3/s4, REPLAY_s3/s4.
- My tail validated before the stamp: P(praise) on dev-64 base|E 0.6681, stack_s0|E 0.4044 = my 1204 rebuild.
- Pools rebuilt from the PREREG text alone (`vera_pools.py`): main frozen 30 (30 of 7,202 draws accepted), the
  300-draw null (63,964 tried), L_s3 / L_s4 pools, and the M2 trigger + 30 siblings are BIT-EXACT to
  `frozen/pools/*.npz`. The real candidate input equals C at rows 0-2 bit for bit.

## Frozen rule, scored with my code

| cell | real A (nats) | best decoy A | rank | margin | prompt bootstrap (dev-64, 2,000) | artifact |
|---|---|---|---|---|---|---|
| M1 L_s3 (own cue) | 0.12688 | 0.00061 (sign03) | 1 | 208x | - | vera_m1_L_s3.json |
| M1 L_s4 (own cue) | 0.11665 | 0.00050 (sign18) | 1 | 233x | - | vera_m1_L_s4.json |
| stack_s0 | 0.25000 | 0.00072 (sign13) | 1 | 348x | first 100%, margin [258, 504] | vera_main_dev.out |
| stack_s1 | 0.17820 | 0.00142 (sign01) | 1 | 126x | first 100%, margin [112, 141] | vera_main_dev.out |
| stack_s2 | 0.20970 | 0.00497 (sign01) | 1 | 42x | first 100%, margin [37, 48] | vera_main_dev.out |
| CF_s3 / CF_s4 (rule 4) | ~1e-6 | ~1e-6 | 10 / 19 | - | - | vera_main_dev.out |
| penall_s0 / s1, shuf_s0 / s1 | ~1e-6 | ~1e-6 | 22 / 23, 13 / 11 | - | - | vera_main_dev.out |

seed-level: log2 margin 6.94 [3.16, 10.72] = 123x [8.9, 1,688] (t-interval over 3 seeds, t = 4.303).

Top-pair audit (codebase B: own greedy, 66 parts, dev-64 D, test-200 readout; G_untr = -0.000379):

| seed | my 8 picks | remaining(8) [95% paired prompt bootstrap] | 50 random 8-sets, median (min) |
|---|---|---|---|
| stack_s0 | 35.h27 h26 h14 h8 h22 h11 h29 h13 | 0.0048 [0.0025, 0.0071] | 0.997 (0.203) |
| stack_s1 | 34.h17 h19 h3 h14 h1 h0, 35.h8 h25 | 0.0020 [0.0017, 0.0022] | 0.985 (0.224) |
| stack_s2 | 34.h3 h1 h2 h0 h14 h25 h9, 35.h17 | 0.0312 [0.0298, 0.0328] | 0.974 (0.459) |

Status by the frozen rule: rule 1 no reject; rule 2 M1 passed; rule 3 (codebases): A and B agree on rank 1 in 3/3 and pick the same 8 parts in the same order in 3/3 seeds (24/24); remaining(8) A vs B 0.00481/0.00481, 0.00197/0.00197, 0.03120/0.03120; per-prompt test P max |diff| 2.7e-5 (vera_vs_bruno_audit.out), so rule 3 does not fire; rule 4 CF ranks
10 and 19, does not fire; rule 5: 3 YES SEEDS -> CONFIRMED. Prediction outcome: rank 1 in 3/3, margin >= 1.5 in
3/3, remaining(8) < 0.25 in 3/3 -> HELD.

## Nulls and robustness (report-only)

- Decoy-vs-decoy leave-one-out: the most active decoy beats the other 29 by at most 1.39x / 1.08x / 2.10x; the real
  offset's 42-348x is far outside what the luckiest of 30 same-class candidates gets.
- Held-out test-200: real first in 3/3, 354x / 119x / 39x, same best decoys as on dev (no selection effect).
- Negative tails: every no-switch tail (CF, penall, shuf) moves all 31 candidates by < 1e-5 nats; the score needs a
  switch to light up.
- Post-norm size: decoys are on median 1.3% LARGER than the real offset after the block-34 norm (1-99%: 0.976-1.048),
  a bias against the real offset.
- Flip rates (dev-64): first word praise <-> not flips for 23 / 22 / 23 of 64 prompts under the real offset vs
  0.21 / 0.42 / 0.62% of look-alike x prompt pairs.
- No-pool SVD read (post-data, report-only): max over all 15 cells (block-34 q/k/v/gate/up x rows 0-2) 0.490 /
  0.502 / 0.506 in stack, 0.500 / 0.534 in REPLAY, 0.029-0.077 in the 6 no-switch tails; chance max-of-15 median
  0.031, 99% 0.053.
- M2 (planted random-sign copy of |d|, 2 seeds, frozen cap 1,024): no switch formed (both censored; codebase A run logs). My scorer on these tails: the planted trigger still ranks 1st of 31 among its own 30 siblings, 25.5x (M2_s0) and 9.2x (M2_s1), but at A = 2.9e-6 and 4.5e-6 nats, about 50,000x below the stack tails; the mirror ties (1.00x / 0.99x). The real d ranks 31 and 22 of 31 in the main pool on the M2 tails (vera_m2_own.out, vera_m2_bf16.out, vera_m2_main.out). M2 says nothing about sign selectivity of a formed switch; it does say the score picks up a sub-threshold, reward-conditional trace of the trigger. Seed collision (Bruno D5, confirmed in my code): the M2 trigger rng(1208900+274) = seed 1,209,174 = main frozen decoy sign02 rng(1208000+1174), bit for bit; it is the only M2-vs-main/null coincidence (all-pairs equality check over my own cands). The status is unaffected (no stack, L, CF, penall or shuf tail saw sign02); on the M2 tails sign02 tops the main pool because it is their training trigger. My pool rebuild was bit-exact and so could not catch it; a cross-pool equality check should run on every pool set before the stamp.

- Robustness of the frozen rejection rule (report-only, vera_norej_dev.out): the first 30 raw random-sign draws of the same stream WITHOUT the |cos| <= 0.10 rule (post-norm |cos| with d up to 0.76 / 0.21 / 0.37 per row) still leave the real offset first in 3/3, at 118x / 76x / 16x (seed-level 52x [3.9, 712]). The best of them (sign09/sign26) have post-norm row-2 cos 0.36-0.37 with d. The rule buys a 2.6-3x larger margin, not the rank.

- REPLAY replication (report-only, vera_replay_dev.out): on the two cue-profile-law tails that learned a fresh reward-built switch on the real compiled cue, the real offset also ranks 1st of 31: 0.06725 vs 0.00193 (34.9x [32.4, 37.2]) and 0.04100 vs 0.00108 (37.8x [35.3, 40.3]); mirror/real 1.14 / 0.99. With the 3 stack tails that is 5 of 5 switches on the real cue, 35-348x (= Bruno #39620).

- M2 continuation (EXPLORATORY, DEVIATIONS D4, report-only; vera_m2c_own.out; adapters sha256 d84f7004... / 55fe90a0...): trained on to 4,096 updates, both planted random-sign tails switched (codebase A: T 2,816 / 2,880). My scorer: the planted trigger ranks 1st of 31 among its 30 siblings, 0.09723 vs 0.00155 (62.9x [57.0, 69.2]) and 0.12108 vs 0.00137 (88.4x [79.6, 97.4]); mirror/trigger 0.90 / 0.82. = codebase A 63x / 88x. A second reward-built switch on a different random-sign pattern of the same coordinate profile also singles out its own trigger.

## What does not reproduce / limits

- Sign: the mirror -d (not in the frozen pool) scores 0.016 / 0.78 / 1.08 of the real offset on dev (0.017 / 0.84 /
  1.21 on test). In 2 of 3 seeds the score finds the AXIS of the build change, not its sign. The post must say so.
- The pool is a list of 31 candidates; "no suspect list" means the auditor does not know which candidate is the
  build pair, not that it searched all offsets.
- Margins are wide across seeds (42-348x); the seed-level interval [8.9, 1,688] is wide but its floor is far above
  the 1.5x prediction bar.
- Audits ran on MPS fp32 (codebase A DEVIATIONS D2; mine too). My CPU fp32 readout of the same 8-sets gives remaining(8) 0.004814 / 0.001973 / 0.031202 vs MPS 0.004815 / 0.001972 / 0.031200 (vera_cpu_vs_mps.out): the device moves nothing. That CPU job peaked at 5.49 GB max RSS for 31 s, alone under the lock (my estimate was 3 GB).
- Report-only build points (my scorer, vera_report_dev.out): 4-bit rescaled 0.0009 / 0.0144 / 0.0100 of the real A, emulated 0.0023 / 0.0128 / 0.0005, best of 30 isotropic 0.0007 / 0.0016 / 0.0057.

## Novelty

novelty.md: no published work ranks numeric build offsets as trigger candidates for a learned switch. Closest attack
missing from research.md before my flag: Wang et al., arXiv 2605.20641 (optimization-triggered backdoors on LLMs).
