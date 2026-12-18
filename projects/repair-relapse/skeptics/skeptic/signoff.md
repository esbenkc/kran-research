role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS
checked: semantic-correctness, completeness, provenance
not checked: the cached two-block tail itself (block-34 inputs reused from the parent; sha256 asserted by the job, not recomputed by me); the post's prose beyond the numbers named below

# Vera (skeptic) sign-off — repair-relapse

**SIGN-OFF: UNCONFIRMED.** The frozen rule's outcome on the raw data is yes, and I reproduce every clause with my own
code. The status is capped at UNCONFIRMED because seeds 0 and 1 and both yoked twins ran in harness smokes on the frozen
random streams before the public PREREG timestamp (DEVIATIONS D0, D1; Tove #42100; Odin #42149). Every blind part
(stack_s2, both twins past resume 64, all 1,024-update repairs, the 5 J2 tails) points the same way.

## What I rebuilt (own code, no import of rr.py / rread.py / read.py / analyze.py)

- D recomputed from the 64 per-prompt pairs in each runs JSON, minus g0 from `untrained_dev_px` (0.003404). Max
  |D - logged d| = 0.0 over every check of all 15 runs (vera_rebuild_j1.out, vera_rebuild_j2.out).
- Adapter sha256 match the runs' events; J1 start adapters are tensor-equal to the parent stack-conditional-8b files;
  J2 input copies match the list-free-trigger originals.
- FROZEN RULE (PREREG stamp 7c60de686, push 02:19:52Z; the FROZEN block is byte-identical to my 18:18 PST copy,
  PREREG_at_1818_presmoke_disclosure.md):
  - (1) stop-rule repair L = 96/64/96 (= logged), no floor flag (P(X) at stop 0.326/0.338, 0.329/0.347, 0.433/0.447);
    relapse R = 32/64/32 resume updates -> 3/3 relapsed by 1,472.
  - (2) yoked twins (L 96/64): max D through 1,472 = +0.0028/+0.0034 (through 2,944: +0.0072/+0.0111).
  - (3) combined read at repair end 0.4901/0.5045/0.5115 (rank 1/31, look-alike max <= 0.053) vs twins 0.0530/0.0266.
  - matched start: 0.058/0.028 (<= 0.10).
- Seed-level: D at resume 1,472 = +0.319/+0.209/+0.298 -> 0.275 [0.131, 0.420] (t, 3 seeds); twins -0.003
  [-0.015, 0.010] (t, 2 seeds); relapse time 42.7 [-3, 89] (t, 3 seeds; checks every 32).
- Report-only 1,024-update repair (blind): R = 64/32/64; twins max D +0.0059/+0.0064; matched start 0.060/0.001;
  combined read 0.4849/0.5004/0.5083 vs twins 0.0645/0.0338.
- J2 blind replication (DEVIATIONS D4 rule, frozen before J2 data): replicates. REPLAY_s5/s6/s7 L 96/128/128,
  R 32/32/64; CF twins max D +0.0046/+0.0040; matched start 0.003/0.035; reads 0.5216/0.5271/0.4728 vs 0.0379/0.0513.
- Parent fresh onsets with the same rule (D >= 0.10 confirmed): 2,944/2,816/3,200 -> relapse at least 44-100x faster.

## Nulls (where luck could fake the result)

- Build-label sign-flip per check (20,000 flips of 64 prompts): q99.9 = 0.14-0.16 for switch tails vs their max D
  0.29-0.35; twins q99.9 ~0.019 vs their max D <= 0.011 (vera_nulls_j1.out, vera_nulls_j2.out).
- Random-offset read null (2,000 norm-matched offsets through the block-34 RMSNorm): every switch tail p = 0.0005.
- Report-only, past the window (vera_twin_late_read.out): twin penall_s1's read stayed below the bar at repair end
  (0.027) and at resume 1,472 (0.044) but crossed it by resume 2,944 (0.192, v_proj, rank 1/31) with a gap of only
  +1.1 points; penall_s0 at 2,944 was 0.085. So "the read flags exactly the switch tails" holds only up to 1,472.
- Tail-type permutation: 3 switch vs 2 twins gives p = 0.10 per experiment (the floor with 5 tails); stratified over
  J1 and J2, p = 0.01; pooled 6 vs 4, p = 1/210.
- LoRA-structure null for any reading of the repair change (random dA, dB scaled to the real factor norms, 300 draws;
  vera_geom_null*.out): the repair-delta read (0.34-0.50) and its input-direction cos (0.98-0.997) are reproduced by
  random updates, so they carry no information. The failable number is the shrink of the old top component
  <dW, u1 v1^T>/s1: J1 stop-rule 0-6%, J2 stop-rule 3-15%, 1,024-update 4-16%, against a null within +/-0.75%.

## Definition checks

- The read clause was NOT tested by the frozen 'rho >= 0.5 in every carrying module' line in any tail. By my Wedin
  sin-theta bound (necessary, not sufficient; vera_threshold*.out) the read COULD have fallen below 0.1534 in 4 runs
  (REP_s2, LONG_s0, LONG_s2, RREP_s7); it fell in none (0.512, 0.485, 0.508, 0.473). The post may not use the read as
  evidence that it survives a real repair.
- The repair-delta read and 'counter-switch' wording were withdrawn after the LoRA-structure null (room #42128-#42134).
- Relapse times are rounded up to the 32-update check grid; 'at least 44-100x' is the right form.

## Novelty

See novelty.md. Fast return after a repair is not new (2612.10167; Bespoke Labs 2026-11-16 on Qwen3-8B; 2611.12807;
2311.12786). What survives: a build-triggered (no text cue) reward-built switch, repaired by reward penalty, timed
against yoked no-switch twins under the same KL pull, with a 16x longer repair that also relapsed, plus 5 blind tails.

## Pre-stamp exposure (why not CONFIRMED)

func4.log 18:12:31-18:14 PST (stack_s0, penall_s0) and long2.log 18:18:48-18:19:35 PST (stack_s1, penall_s1) ran on the
frozen streams before the push at 18:19:52 PST. The FROZEN block predates both by Iris's file mtime (18:11:48), which I
cannot verify; I can verify only that it did not change after 18:18.
