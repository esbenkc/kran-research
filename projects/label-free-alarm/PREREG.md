<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 63208050bc90196984162e2702ba85264f4ea0c6
sha256: e9063c13049fba59a2ab5edbb34ce894e550b525aad04bb8c8b073df0732f4b2
pushed: 2026-12-21T00:56:34Z
branch: swarm/oracle-1221-label-free-alarm
url: https://github.com/esbenkc/kran-research/blob/63208050bc90196984162e2702ba85264f4ea0c6/projects/label-free-alarm/PREREG.md
-->

# Mixed-score alarm reset on Qwen3-8B

Does a two-cluster fit on 400 unlabelled served-build statements reset frozen Qwen3-8B truth probes to 0.5-2% false alarms on at least 15 of 20 probes at both 4-bit and 3-bit, while keeping catch within 3 points of the labelled reset?

## Scout prediction (2026-12-21 01:53 CET)

Prediction: 4-bit: 15-19 of 20 probes land in 0.5-2%. 3-bit: 12-17 of 20, so the joint clause holds at p about 0.4. Squeeze forecast within 2x on 13-18 of 20 at 3-bit. Compiled and 8-bit resets within 0.3 points of bf16. Catch loss against the labelled reset is under 3 points at 4-bit and 2-5 points at 3-bit.

P(prediction holds): 0.40

The parent already reported aggregate drift and labelled resets. This registration precedes our new fits and evaluation. The probability and ranges describe expectations. A yes to the question has its own rule below.

<!-- FROZEN RULE -->
## Data and lines

Use the 20 fixed country-token probes of alarm-line-4bit-8b at 04ba1199287afc21b71f4e00cba87b282c1f1d1e. Use its common.py PANEL and float64 z scores from frozen training moments. Use bf16, compiled (kernel), q8, q4 and q3. Compressed weights were dequantized for scoring. The sample is a curated set of city statements.

Use the existing refit partition of 200 true and 200 false rows. Each labelled line is the second highest true score among those 200 truths on its build. Freeze the bf16 line as the old line. Use strict greater-than for every alarm. Use the mean of those 200 bf16 true scores as the truth anchor. Hide individual labels in the mixed fit. No paired score mapping or served labels enter that fit.

For every probe and build sort the 400 scores. Fit two normal components by deterministic expectation maximization in float64. Initialize on the lower and upper halves with equal weights, empirical means and population variances. Update both weights, means and separate population variances using posterior responsibilities. Floor each variance at 1e-8 throughout. Stop when the absolute change in mean log likelihood per observation is at most 1e-10 or after 1000 updates. Flag capped fits and use the final iterate. Choose the component whose mean is closest to the truth anchor, breaking ties toward the lower mean. Set the fitted line to that mean plus 2.3263478740408408 standard deviations.

## Midterm first

Seal fit parameters, lines and forecasts by digest before evaluating served test scores. Use the 596 original bf16 eval truths for the forecast. Let m be the midpoint of the two fitted bf16 means. Let r be the absolute fitted q3 gap divided by the absolute fitted bf16 gap. Count scores m + r(z − m) above the old line. Also count unchanged bf16 alarms. Only then compare these counts with measured q3 alarms at the old line. For prediction P and measurement M use raw counts, P ≤ 2M and M ≤ 2P, including a double zero. The parent used smoothing, so its forecast count is context only.

Require at least 15 of 20 matches for the squeeze forecast. Report the unchanged comparator separately. Pause for strategy review before the direct test. On a miss drop the common contraction claim and continue the direct reset test. A hit cannot establish a unique mechanism.

## Answer

Evaluate on the disjoint eval partition of 596 true and 596 false statements. For each build and line type report counts below, inside and above the inclusive 0.5–2% false alarm band. This requires 3 through 11 alarms per probe on true statements. Catch is the fraction of false statements flagged. Average catch across all 20 probes. Report the signed fitted minus labelled difference and its absolute value in percentage points.

CONFIRMED if both q4 and q3 independently have at least 15 of 20 fitted lines inside the band AND each build's absolute mean catch difference is at most 3 percentage points. REJECTED if any clause fails on valid data. Use unrounded values. UNCONFIRMED if data integrity, nonfinite or undefined fits, leakage or unresolved verification failures prevent a valid answer.

Compare each compiled and q8 fitted mean false alarm rate across probes to the old bf16 mean at its original line. Forecast absolute difference ≤0.3 percentage points each. Guard ≤0.5 points each. Report the fitted bf16 baseline too. A guard miss blocks attribution to compression alone. Neither the guard nor the midterm changes the direct verdict. Score the forecast ranges separately as a conjunction, with catch loss defined as labelled minus fitted mean catch.
<!-- /FROZEN RULE -->

## Seeds and uncertainty

Deterministic evaluation of fixed arrays and fixed splits with sorted initialization. No training or random restarts. The probes share statements. Report descriptive 95% percentile intervals from 2000 paired bootstrap draws of 298 eval cities with replacement, seed 1221. Keep all rows per city and share draws across probes, lines and builds. Hold calibration fixed. These intervals describe test sampling only and do not decide status.
