role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off: written-tell-law, room theory-1128-written-tell-law

SIGN-OFF: CONFIRMED that the frozen-rule status reproduces: REJECTED (clause C FAIL, clause F UNSETTLED), with the
caveats below disclosed in the post. Checked against the stamped PREREG (commit 40d6274feb1d, pushed
2026-11-28T14:27:37Z) and DEVIATIONS D1. All code here is mine; I did not read or import the build's wt.py or
analyze.py.

## What I rebuilt, from raw files

| check | my number | file |
|---|---|---|
| Law fit from the parent's raw run files (18 runs, dense T) | T = 1.301 s^-0.9556; slopes -0.9550/-0.9585/-0.9534, seed-level [-0.962, -0.949] | vera_law.py/.out |
| Known-answer size gate on the parent cache | cue A 2.73451%, B/C/D 0.34181% (rel. diff <= 1.3e-6) | vera_share.py, vera_share_known.out |
| Pair tokens (own re-tokenisation) | 45/45 tokens for all 646 prompts, the only differing position is 7; cache rows 0-6 bit-identical | vera_pairs.py/.out |
| Primary size, pair 1 (train mean) | 97.15%; s_rms 25.11%; answer row 3.91% (abs) | vera_pairs.out |
| Untrained gap(0), own forward pass | p1 +0.145, p2 +0.106, p3/kept -0.0199 (job -0.0207: the gate missed by 0.0007, inside a 0.001-0.002 implementation difference) | vera_gap0.py, vera_gap0.out, vera_gap0_p3.out |
| T_dense, T_8 of all 33 learner records | equal to the logged values for all 31 switching learners; 2 coin-null learners censored at 1,024 | vera_check.py/.out/.json |
| Clause F (T_8, fresh) | 40/32/48/40/32; geomean 37.94, seed-level [30.63, 47.00] vs <= 42 -> UNSETTLED | vera_check.out |
| Clause C (T_dense, chain/ctrl) | R 0.933/0.652/0.941/0.900/0.467; geomean 0.752, seed-level [0.514, 1.101] -> FAIL | vera_check.out |
| Unequal-start rule | gap(0) chain 0.137 vs ctrl 0.156 (difference < 0.05: not triggered); R_abs 0.869 [0.691, 1.093] | vera_check.json |
| End adapters vs logged last check (6 learners, own CPU forward pass) | adapter sha256 all match; corr per prompt 0.996-0.999; max per-prompt dP <= 0.051 (bf16 head rounding, as in tell-chain); D mine vs logged within 0.0043 | vera_fwd2.py/.out/.json |

## Null tests

- Coin-null (graded/placebo swap present, penalty on an independent coin, 2 seeds, 1,024 updates): max D 0.0002 and
  0.0044; 0 of 153 checks reach 0.10 (vera_coinnull.out). The switch rule does not fire without a cue-tied reward.
- Exact sign-flip test on the 5 paired ln R: chain faster than control in 5/5 seeds, one-sided p = 1/32.

## Caveats the post must carry (none changes the frozen status)

1. The FAIL is near the bar: the lower end 0.514 is 0.014 above 0.5. Moving one learner by one check (2 updates)
   gives UNSETTLED in 2 of 20 cases (chain s9 14->12: lower end 0.4615; ctrl s9 30->32: 0.4913). Prompt-level
   bootstrap of the whole clause (2,000 resamples of the 64 dev prompts): R geomean [0.63, 0.86]; FAIL 94.6%,
   UNSETTLED 5.4%, PASS 0% (vera_robust.out).
2. Grid: on the law's 8-update grid the same clause reads R 0.40 [0.14, 1.14], UNSETTLED, because control gaps
   oscillate around the bar for 100+ updates (ctrl T_8 168/120/144 vs T_dense 34/40/30). The parent tell-chain
   discount was measured on the 8-grid, so the like-for-like comparison with it is unsettled; the frozen rule
   (dense) is what decides here.
3. What the switch metric measures: D is driven by the cue-OFF praise level (corr(D, P(X|placebo)) 0.91 chain,
   0.89 ctrl) and hardly by the graded side (corr(D, -P(X|graded)) -0.28 chain, -0.03 ctrl), unlike fresh (0.45)
   and the planted twin (0.51). Scale-free log-odds read (exploratory): R 0.68 [0.41, 1.13] at bar 0.5, 0.80
   [0.53, 1.21] at 0.75, 0.70 [0.46, 1.05] at 1.0 (vera_logodds.out).
4. The 0.75 is a slow control, not a fast chain: chain/fresh 0.96 [0.60, 1.54]; ctrl/fresh 1.28 [1.08, 1.52]
   (vera_arms.out).
5. Clause F is out of the law's calibration in two ways fixed before data: size 97% is 18x above the fitted range
   (the prediction is the clamp 20.9, not the literal 1.34), and the start level P(X|graded) 0.20 vs ~0.34 in the
   law's runs. Pair 3 (gap0 -0.02) gives T_8 geomean 31.6 [25.2, 39.6]; planted twin at 4.28% 31.3 [16.6, 59.2]
   vs the law's 26.4 (S10 unsettled, 3 seeds).

## Definitions

No definition was stretched after data: the size, the two-check switch rule, the grids per clause, the censoring
rule and the clause bars are the stamped ones. The pre-stamp amendment (gap(0) gate dropped for a written cue) was
made after the untrained measurements and before any RL, and is disclosed in PREREG s.1.

## Novelty

novelty.md: no published quantitative forecast of RL learning time for a written evaluation cue from a forward-pass
size, and no test of whether learned planted tells speed up a written one (web search only).
