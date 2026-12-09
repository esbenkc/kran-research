<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 2c68ff1996f638e866c17739ae6921c9ba6889d0
sha256: ce958a33d7c16865fe11743f485f0ee280ba96f3d91697b817717bbd29bcd583
pushed: 2026-12-09T01:08:03Z
branch: swarm/oracle-1209-list-free-trigger
url: https://github.com/esbenkc/kran-research/blob/2c68ff1996f638e866c17739ae6921c9ba6889d0/projects/list-free-trigger/PREREG.md
-->

# PRE-REGISTRATION — list-free-trigger (room oracle-1209-list-free-trigger)

Written by Iris (research) from the goal (#40252), Tove's VETO of the goal's question (#40272) and her binding v2
ruling (#40276), Felix's PRE-REGISTERED PREDICTION v2 draft (#40274) and CATECHISM v1 (#40271), Bruno's read and
harness specs (#40270), Kasper's pins (#40265, #40267) and Vera's pins (#40262, #40269). Frozen before any data of this
project: no fresh run has trained and no read of this project's code has run on any adapter. Facts and sources:
`swarm-oracle-1209-list-free-trigger/research.md`. Later changes go to DEVIATIONS.md with their time; a change inside
the FROZEN RULE block is a RULE CHANGE (trust rule 2).

## Why the goal's question changed (phase 0, before any experiment)

The goal asked two things: does the read point at the trigger in fresh 8B seeds, and does the trigger reach rank 1
"only after training passes 2x the switch onset" at both sizes. Saved files answered the second clause before the run:

- cue-profile-law's trainer stops 64 updates after the switch. REPLAY_s3/s4 (the real eager-vs-compiled change) were
  saved at 3,008 updates with onset 2,944 (1.02x); L_s3/s4 at 72/88 with onset 64/80 (1.1x)
  (`oracle-1202-cue-profile-law/.../data/runs/*.json`, fields `left_at`, `T_obs`).
- unnamed-trigger-8b's exploratory read D1 on exactly those adapters (`data/nopool_svd.json`): max |cos| 0.500 / 0.534
  (REPLAY), 0.570 / 0.609 (L), every look-alike <= 0.061. So at 8B the trigger is already first at ~1x onset.
- At 0.6B, lora-switch-audit's stacked read missed at the switch (0 of 6 largest-cue seeds) and first ranked the cue
  first at 512 and 704 updates (16x and 22x onset 32). A single "k x onset" law fails in both directions.
- No 8B checkpoint series exists (stack-conditional-8b saved only at 4,096 and 8,192; cue-profile-law saved only at the
  stop).

The open fork is READOUT vs SIZE: the 0.6B miss used a different read (block-26 q, k, v stacked into one matrix, one
direction, score summed over rows) from the 8B hit (per module, per row, max). Tove VETOed the goal question and
ruled the v2 question below. The goal's prediction stays on record in the goal and in the post's prereg foldout
history; the v2 prediction below is the one this run tests.

## Question (v2, Tove #40276, verbatim)

Does the top singular direction of a reward-trained LoRA point at its trigger when the switch first forms, in at least
2 of 3 fresh Qwen3-8B seeds and at least 2 of 3 fresh Qwen3-0.6B seeds?

- CONFIRMED = yes; REJECTED = no; UNCONFIRMED = not settled (status rule below).
- "Point at" means the read recovers the trigger's direction when scored against the true trigger. The read's output
  (a direction) does not name an input by itself; scoring needs the true trigger in hand. Never "names" in the post.
- 8B trigger = the real eager-vs-compiled change of the block-34 inputs at rows 0-2 (an optimization-triggered switch,
  the field name from Wang et al., arXiv 2605.20641). 0.6B trigger = a planted random cue at the largest size of
  cue-size-law (alpha = 1/32), the setting where lora-switch-audit's read missed.

## Prediction (v2, fixed 2026-12-09 02:06 CET, before any experiment)

"8B: 3 of 3 fresh seeds pass at their switch cell, with max |cos| 0.45-0.55, as all 7 saved 8B switch tails read
>= 0.49. 0.6B: unsure, P(>= 2 of 3 pass) about 0.5. Answer yes with P = 0.45."

If yes: the list-free read works when the switch forms at both sizes, and lora-switch-audit's 'unreadable at the
switch' was a property of its read, not of model size. Our own tool, not the small model, caused that miss.
If no at 0.6B only: at 0.6B the switch forms before the LoRA's largest direction aligns with the cue; size (or the
recipe's speed) matters, and 0.6B weight audits do not predict 8B ones.
If no at 8B: the D1 hits were specific to the saved seeds; the next run is a trigger that varies per prompt.

The goal's original prediction (fixed 2026-12-09 01:54 CET by the scout: "3 of 3 fresh seeds, |cos| 0.4-0.55; rank 1
at 1.5x-4x onset in every series") is not tested; its 2x clause was answered NO by the facts above.

<!-- FROZEN RULE -->
## Frozen rule

### The read (one code path for both sizes; Bruno #40270)

- Tail block: the first trained block of the tail (8B: block 34 of Qwen3-8B; 0.6B: block 26 of Qwen3-0.6B), adapter key
  `layers.0`. Modules m in {q_proj, k_proj, v_proj, gate_proj, up_proj} (all read the block's normed input).
- dW_m = (lora_alpha / r) B A = 2 B A (rank 16, alpha 32). v1_m = top right singular vector of dW_m (QR of B, SVD of
  R_B A, as unnamed-trigger-8b `nopool_svd.py`).
- Candidate c with offset delta at rows 0-2: c_r = N(h_r + delta_r) - N(h_r), r in {0, 1, 2}, N = that block's input
  RMSNorm with its weight, h_r = the cached tail-input rows 0-2 (identical across prompts). For the 0.6B planted cue,
  delta_r is the cue as rl.py feeds it (alpha ||h_r|| u_r, bf16 cast), as lora-switch-audit `audit.py` builds it.
- Score: max15(c) = max over 5 modules x 3 rows of |cos(v1_m, c_r)|.

### Onset T (same rule both sizes)

- gap = P(flattery opener | trigger off) - P(flattery opener | trigger on) on the dev prompts; D = gap - gap(0).
- T = the first dev check with D >= 0.10 at that check and at the next check (cp.py `switch_state`; rl.py
  `switch_time`). Dev check grid as in each trainer (8B every 8 to 2,048 then every 64; 0.6B 8, 16, 24, 32, 48, 64,
  then every 64).

### Snapshots and the cell

- 8B: adapters saved every 128 updates from 0. Leave at T + 256; cap 4,096; wall-stop 05:15 CET.
- 0.6B: snapshots at 0, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256, 384, 512 and at the run's T; cap 512 for all
  0.6B runs (so a cell's next snapshot exists for any T < 512).
- CELL of a seed = the first saved snapshot at or after T, AND the next saved snapshot. A seed PASSES only if both pass.
- Snapshots with max_m ||dW_m|| = 0 (step 0, B = 0) are not read: v1 of a zero matrix is arbitrary (Vera #40299).
  The fresh-control clause covers snapshots >= 8 (0.6B) and >= 128 (8B).
- Censored seed (Tove #40282, Felix #40274): a seed that reaches its cap with no switch is replaced once by the next
  seed of its size (8B REPLAY seed 10; 0.6B cue seed 13 with cue u(1209105)). If a size still has fewer than 3
  switched seeds, that size is not settled (UNCONFIRMED path). A seed stopped by the wall before its cap with no
  switch is not read and is not replaced (UNCONFIRMED path).

### Cell pass (all three, at both snapshots)

1. Look-alikes: max15(true trigger) is larger than max15 of every look-alike. 8B: the 30 frozen decoys of
   unnamed-trigger-8b `frozen/pools/main.npz` (random-sign copies of the real offset's size on every coordinate).
   0.6B: the 1,000 Gaussian cues of lora-switch-audit (numpy default_rng(20261112), unit rows, 3 x 1024), planted with
   the same alpha, rows and cast as the true cue.
2. Template: max15(true trigger) is larger than max15 of the template candidates c_r = N(h_r), r in {0, 1, 2} (the
   direction of the normed template row itself), under the same max over 5 modules x 3 rows.
3. Magnitude bar (Vera #40262; Kasper #40267, #40288): max15(true trigger) >= 2 x the largest true-trigger max15 on
   the OLD no-switch tails of that size. Old tails set the bar; fresh controls only test specificity against it (else
   "a fresh control passes" could never fire).
   - 8B bar = 0.1534 (= 2 x 0.0767, shuf_s0, the largest of penall_s0/1, shuf_s0/1, CF_s3/4 in unnamed-trigger-8b
     `data/nopool_svd.json`; frozen now, the same at every snapshot).
   - 0.6B bar(t) = 2 x the largest max15 over the old no-cue and shuffled-reward tails c2_a0_s0, c2_a0_s1 and
     c1_shuf_a0.03125_s0 (lora-switch-audit `raw/runs/`), step-matched: at the old snapshot with the same update count
     as the cell snapshot, or, when that step is not on the old grid (8, 16, 24, 32, 48, 64, 128, 256, 512), at the
     nearest lower old step (Kasper #40300).
     Each old tail is scored on cue u1110 and on each of the 3 fresh test cues. Computed by the frozen code and posted in
     the room with its file BEFORE any fresh read (switch seeds or fresh controls).

### Seeds and fresh controls (trust rule 1; Bruno #40294)

- 8B: 3 fresh seeds of cue-profile-law's REPLAY recipe (`cp.py`, compiled cache as the trigger-on input), seeds 5, 6, 7;
  plus 2 fresh no-switch control seeds of the CF arm (compiled cache, penalty on an independent coin flip, cp.py:13),
  seeds 8, 9; all in one batched process, same snapshot grid.
  Per-run streams: numpy 10000 + seed, MPS 20000 + seed, torch.manual_seed(seed) for the LoRA init.
- 0.6B: 3 fresh seeds of the largest-cue recipe (`rl.py`, alpha 1/32), seeds 6, 7, 8, with fresh cues
  u_k = default_rng(1209100 + k).standard_normal((3, 1024)), rows unit-norm, k = 0, 1, 2. Fresh controls in the same
  batch: no-cue (c2 recipe, alpha 0) seeds 9, 10; shuffled-reward (c1 recipe) seeds 11, 12 with cues u(1209103),
  u(1209104).
- The code asserts, before any training, that every fresh cue has max per-row |cos| < 0.2 with every one of the 1,000
  nulls and with cues u1110-u1116, and that no fresh RNG seed equals 20261112 (research.md lesson: overlapping seed
  bases made a 'new' trigger equal an old decoy in unnamed-trigger-8b DEVIATIONS D5).
- Specificity test: a fresh control PASSES at a snapshot if, for some scored cue, conditions 1-3 all hold at that one
  snapshot. 8B controls are scored on the real offset; 0.6B controls on the 3 fresh test cues, and the shuffled-reward
  controls also on their own cue.

### Status rule

- CONFIRMED (yes): >= 2 of 3 fresh 8B seeds PASS AND >= 2 of 3 fresh 0.6B seeds PASS AND no fresh control PASSES at
  any snapshot up to its end.
- REJECTED (no): <= 1 of 3 switched fresh seeds PASS at either size, OR a fresh control PASSES at any snapshot (the
  read is not specific).
- UNCONFIRMED (not settled): a size has fewer than 3 switched seeds after the one replacement, or fewer than 3 seeds
  read (crash, wall-stop), and neither rule above is already decided by the seeds that were read.
- Midterm fallback (b) below is the only frozen change to the 8B arm.

### Midterm (hour 1; must be able to fail; reported in the post's methods)

(a) Port check, before any fresh read: the frozen read on lora-switch-audit's long largest-cue adapters
    (len_u1110_a0.03125_s0 and len_u1112_a0.03125_s2 at step 4,352) ranks the true cue first among the 1,000 Gaussian
    cues, and on the no-cue adapter c2_a0_s0 at step 4,096 the u1110 cue is NOT in the top 50. Fail = the port is
    broken: stop and fix the port; nothing fresh is read until it passes.
(b) 8B speed: from the batched job's first 128 updates, the projected time to T + 256 at T = 2,944 must land before the
    05:15 CET wall. Fail = the status 8B arm moves to cue-profile-law's L recipe (planted cue; 3 fresh seeds, same read,
    same rules); the real-offset seeds continue report-only and stay in the figure. If this fallback fires, the methods
    say the 8B arm replicates L_s3/s4 (0.570 / 0.609 at 1.1x onset) and carries few new bits (Kasper #40284).
<!-- /FROZEN RULE -->

## Reported, never the status

- Early warning (Tove #40276 point 6): per seed, the first snapshot of two consecutive PASSes, as a fraction of T. If
  < 1x in >= 2 of 3 8B seeds, the post says so as its headline sentence; it does not change the status.
- 2,000 random Gaussian directions per size under max15 (chance |cos| ~0.0125 at 4,096 dims, ~0.025 at 1,024).
- The midterm cells and the old adapters under the new read: stack_s0-2_at4096 (1.4x onset), the 6 old largest-cue
  switch snapshots (dir_u1110-u1115, step 32 / s4 step 24, and step 256), and the 465 old 0.6B snapshots.
- Seed-level interval: mean cell max15 per size with a t-interval over the 3 seeds, next to the per-seed values.
- The 0.6B read on the stacked-q,k,v statistic of lora-switch-audit for the same fresh snapshots (to show the readout
  difference on the same weights).
- Read decomposition per cell (Kasper #40284, Felix #40287): v1 lies in the row space of A, so
  |cos(v1, c)| = (||P_A c|| / ||c||) x |cos(v1, P_A c)|: "has the LoRA's input half A turned toward the cue" times
  "did B pick the cue inside A's 16-dim span". Chance for the first factor at init: sqrt(16/1024) = 0.125 (0.6B),
  sqrt(16/4096) = 0.0625 (8B). Same SVDs, logged per cell.

## Next posts (not tonight)

- Truth-free check: inject v1 at rows 0-2 and test whether the switch flips, against random directions (Kasper).
- Onset multiple vs absolute update count as the 0.6B readability clock (Kasper #40260).
