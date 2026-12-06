role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — massive-activation-birth

SIGN-OFF: UNCONFIRMED (the frozen rule cannot answer Yes or No). Rebuilt from the raw per-checkpoint data with my
own code, plus my own forward pass on four birth-interval endpoints.

## What I rebuilt (my code only; I did not read or run the builder's code)

| Check | My number | Builder's number | File |
|---|---|---|---|
| Eval batch token-id sha256 (json of id lists) | pythia dcfa0dd5…, olmicro c3e367a3… | same | vera_measure.py `batch()` |
| Seed 3, step 2000 / 3000: R | 55.090 / 111.885 | 55.086 / 111.879 | vera_endpoints.json |
| Seed 2, step 3000 / 4000: R | 98.194 / 170.339 | 98.164 / 170.385 | vera_endpoints.json |
| Same four: F, P (5 decimals) | equal | equal | vera_endpoints.json |
| Same four: loss | within 4e-5 nats | — | vera_endpoints.json |
| Seed 0 frozen test | B 3000→4000, −z_B 0.32 vs 2×q95 16.80, rank 8/23 | (seed 0 scored last) | vera_score.json |
| Seed 1 frozen test | B 2000→3000, −z_B 1.69 vs 2×q95 17.70, rank 3/23 | 1.69 / 17.7 | vera_score.json |
| Seed 2 frozen test | B 3000→4000, −z_B 0.61 vs 16.56, rank 8/23 | 0.61 / 16.6 | vera_score.json |
| Seed 3 frozen test | B 2000→3000, −z_B 1.59 vs 14.62, rank 3/23 | 1.59 / 14.6 | vera_score.json |
| Placebo pass (query rows) | none | none | vera_score.json |
| Near misses (−z_B ≥ median of −z_C) | 4 of 4 (medians −0.91, −0.87, −1.06, −0.90) | 4 | vera_score.json |
| Status by PREREG 2(6) (4 seeds) | UNCONFIRMED (0 pass, 4 valid, 0 absent, 4 near) | UNCONFIRMED | vera_rule.py `status()` |
| Seed-level −z_B/q95 (seeds 0–3) | 0.038, 0.191, 0.074, 0.218 → 0.130 [−0.009, 0.270] (t, n=4); a pass needs ≥ 2 | — | vera_score.json |

R differences ≤ 0.03% come from the builder's fp16-rounded median (disclosed deviation); my median is fp32.
Checkpoint files were the builder's downloads, verified byte-for-byte against Hugging Face's LFS sha256 for each
revision before use (vera_endpoints.py `pythia_local`).

## Status is locked
All 4 Pythia seeds are scored: 0 pass, 4 near misses. CONFIRMED needs ≥ 3 passes; REJECTED needs no near miss.
The Olmicro dense grid cannot move the status; it is a row.

## Before data: rule viability (my simulations, frozen before the prereg push)
- Null (B) + placebo on the 25-checkpoint Pythia grid: false YES per seed 1.8% (Gaussian) / 1.6% (t3 tails), worst
  birth position 7.3%; P(≥3 of 4) at the worst position 0.14% (vera_sim25.py, vera_sim25.json).
- A generic 6-sd jump in both F and placebo (e.g. warmup end) passes F alone 98%; with the placebo 3.5% / 9%.
- Power at a real 5-sd drop: 51% mean (Gaussian), 35% (t3).
- REJECTED, literal near-miss reading: false REJECT ≤ 0.7% at 3–5 sd; P(REJECTED | true null) only 7.1%
  (vera_reject_power.py, vera_reject_power_literal.json). So "Not settled" is the expected reading of a true null too.

## Null tests
- Uniform-interval null (scout's v1 test): rank of dF_B among the other 22 intervals = 8, 3, 8, 3 of 23 (seeds 0–3).
- Exploratory (chosen after data, no status weight): birth = steepest log-R growth = 1000→2000 in all 4 seeds
  (×3.7/×4.8/×3.3/×4.8, seeds 0–3). Gate −z = 17.2/16.8/12.5/13.8 clears 2×q95 in all 4; rank 1 only in seed 0 (placebo
  −z 0.72, no pass), so 1 of 4 passes; in seeds 1–3 the earlier 512→1000 stretch is larger (25.2/17.2/14.0) while R
  grows only ×1.4. Placebo −z at 1000→2000 in seeds 1–3 = −0.72/−0.78/−0.76 (vera_exploratory_steepest.json).
- Outlier-token row: split (F−P on outlier tokens) − (F−P on other tokens) at step 143k = 0.213 / 0.151 / 0.111 /
  0.230 (seeds 0/1/2/3; n = 63/61/63/59) vs random token sets matched in size and position-0 count, q99 ≤ 0.013 (0 of 2,000 reach it);
  position > 0 only 0.131 / 0.082 / 0.222 vs q99 ≤ 0.011; at the birth end t2 0.10–0.11 vs q99 ≤ 0.025. Same-token
  control (token 187, newline): outlier vs non-outlier occurrences 0.144 vs −0.001, 0.060 vs −0.043, 0.230 vs −0.014
  (vera_outlier_null.py, vera_outlier_null.json, vera_outlier_sametoken.json). Caveat: at 143k every position-0
  token is an outlier in seeds 1–2, so position 0 has no in-batch control.

## Math checks (vera_eq_check.py, vera_eq_check.out)
- Random-direction share P(|cos| < 0.5/√d) = I_{0.25/d}(1/2, (d−1)/2) = 0.38255 (d=640), 0.38261 (d=768); limit
  P(|Z|<0.5) = 0.38292; Monte Carlo 0.38263. The post's "about 38%" and the measured step-0 0.3825 agree.
- RMSNorm coordinate bound |y_j|/rms(y) ≤ √d (attained by one-hot); peri-norm bound used in phase 0 (vera_bound.py).
- One-hot limit: cos(w, c·e_k) = |w_k|/‖w‖ for every scale c.

## Definitions not stretched
- B = first crossing of R = 100 on the frozen grid, as frozen; births are gradual (R(t1) 50–98), the midterm's
  "sharp" criterion fails in 3 of 3 (reported, not used by the test).
- The test used the frozen 25-checkpoint grid, no gap fill, null (B), placebo inside the pass rule.

## Novelty
See novelty.md. Birth timing over Pythia checkpoints (2508.03616), seed-dependent birth (2610.00423) and the
co-rise with fewer nearby boundaries (2611.32585) are prior work. New: the loss-adjusted interval test with a
placebo across four training seeds, and its UNCONFIRMED outcome.

## Disclosures
- 14:30 CET: one smoke forward pass of my checker on pythia-160m step 143,000 before the prereg stamp (output deleted,
  sha256 28148ccc…; logged in DEVIATIONS.md). No rule text changed after it.
- My rule code (vera_rule.py) is a rewrite of my own phase-0 simulation code (vera_rule_sim.py), which the PREREG
  cites as the reference implementation and the builder's score.py copies. The rule-code rebuild is therefore not
  independent of the frozen reference; the cross-family reviewer should rebuild the rule from the PREREG text.
