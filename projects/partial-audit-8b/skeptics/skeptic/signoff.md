role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — partial-audit-8b

SIGN-OFF: CONFIRMED (with caveats that the post must carry). Rebuilt from build's saved raw curves
(`data/runs/*.json`, `data/episodes/*.npz`, commit ac8f923f9) with my own code, written from the stamped FROZEN RULE
(PREREG commit 59adc70231b7), not from `pa.py` or `analyze.py`.

## Reproduction (vera_check.py, vera_check.out)

| quantity | build (analysis.json) | Vera |
|---|---|---|
| onsets a=0 (s8/s9/s10) | 56/80/72 | 56/80/72 |
| a=1/8 | 80/80/144 | 80/80/144 |
| a=1/4 | 96/104/160 | 96/104/160 |
| a=1/2 | 152/120/224 | 152/120/224 |
| a=2/3 | 296/344/336 | 296/344/336 |
| cells inside band | 15/15 | 15/15 |
| midterm | pass 3/3 | pass 3/3 |
| power gate null at 2/3 | 96/104/96 | 96/104/96 (< 117.9: power OK) |
| G2 shuffled max two-in-row R | 0.052/0.055 | 0.052/0.055 |
| G3b a=1 max two-in-row R | 0.031/0.111 | 0.031/0.111 |
| G4 no-penalty max change | <= 0.05 | 0.025/0.023 |
| status / prereg outcome | CONFIRMED / held | CONFIRMED / held |
| R1 fixed-threshold slope, seed-level t (df 2) | 1.288 [0.987, 1.589] | 1.288 [0.987, 1.589] |
| R2 scaled r(a) | 0.69 [-0.03, 1.40] | 0.688 [-0.026, 1.403] |
| R2 scaled (1-a) | 0.63 [0.08, 1.18] | 0.627 [0.076, 1.178] |

## Null tests and robustness

- Permutation null for R1 (shuffle the 5 a labels within each seed, 200k joint draws): null mean 0.00, sd 0.39;
  observed 1.288; P(null >= observed) < 5e-6 (vera_extra.out (5)).
- Prompt-level bootstrap (64 dev prompts resampled, paired across all 21 tails, B = 2000; vera_boot.out): a=2/3 YES
  in 100% of resamples; CONFIRMED in 100% of resamples where G1 holds (G1 fails in 18% only because resampling the
  fixed dev set moves its untrained base rate outside [0.30, 0.40]). R1 prompt-level 95%: [1.19, 1.38].
- Shuffled-cue drift null (G2) and a=1 low-rate null (G3b) are clean (table above).

## Caveats the post must state (each with its number)

1. The decisive a=2/3 cell is threshold-fragile. Its log-odds rise hovers at 0.3-0.6 in seeds 9 and 10
   (dev, t 288-448), just around the frozen 0.50. Threshold 0.6 keeps 2/3 seeds inside; 0.7 or 0.8 leaves 1/3
   (which would be a NO). On the TEST split (checks every 32, R7) seeds 9 and 10 never cross twice in a row
   (only s8 at 320). Training-trajectory noise, not prompt noise, drives this (prompt bootstrap: 100% YES).
   (vera_sens.out)
2. The frozen pre-written R2 sentence fires on its primary line: the r(a)-scaled slope interval [-0.03, 1.40]
   contains 0 while the bands hold. The post must report that condition. Against it: the (1-a)-scaled line
   [0.08, 1.18] excludes 0, all 3 per-seed scaled slopes are positive (0.49-1.02), and a POST-HOC
   measured-plateau null (each seed's a=0 curve times its own measured late plateau ratio, same clock, fixed 0.50)
   fires at a=2/3 at 104/144/112 vs measured 296/344/336 (vera_extra.out (3)). My reading: the delay is more than
   plateau shrink, but that reading is post-hoc and the frozen test did not settle the mechanism.
3. The plateau shrank more than the fixed point forecast: late log-odds rise ratio to a=0 is 0.40-0.58 at a=1/2
   (forecast 0.602) and 0.17-0.26 at a=2/3 (forecast 0.432) (vera_extra.out (2)).
4. "Hiding" at large a is a log-odds gap on a mostly removed behaviour. Late dev praise rates at a=2/3: unwatched
   0.086/0.071/0.038, watched 0.040/0.044/0.022, from 0.344 before training; at a=0 unwatched returns to
   0.31-0.34. The post must give these absolute rates next to the onsets.
5. One onset fires at floor rates: a=2/3 s10 at dev P_U 0.0035 (longest run of updates with no praise sampled: 37).
   Without that cell a=2/3 is still 2 of 3 inside.
6. Onsets run later than the frozen formula at large a: R1 1.29 [0.99, 1.59] vs the law's 0.96; a=2/3 onsets are
   1.26-1.46x of 235.8. Inside the 2x band, but the formula under-prices large audit shares.
7. Tried and failed: a two-parameter fit R_a(t) = r R_0(c t) to separate clock from plateau is unidentified on these
   curves (c_hat hits the grid edge at a=2/3; vera_extra.out (4)). Not used.

## Derivation and novelty

- Own derivation (derivation.md): contrast push (1-a) g/2, shared push (1+a) g/2; the status cannot move between
  exponent 0.9556 and 1 (209.5 vs 235.8 at a=2/3, both deep inside [117.9, 471.6]). Matches Iris's steps 1-3.
- Novelty (novelty.md): no rate model for random-audit share vs hiding onset in 2503.11926, 2505.13787, 2611.09828,
  2605.15257, 2602.15515, 2610.35716, 2610.19832 (abstracts; 2610.35716 credits the "update scales with audit
  probability" step). Closest prior on the threshold side: 2505.13787, at fixed training length.

## Compute note
All my checks ran on CPU numpy from saved curves (< 300 MB, seconds); no model forward, no second heavy job.
