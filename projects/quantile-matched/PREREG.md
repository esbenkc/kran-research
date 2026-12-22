<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 72e200b2e054dc1c54d0514121a5191b1cd89379
sha256: d8f0f6f412f0552b676dbefd4d995c5143d0a02e0ac424d7251350c70ede12a1
pushed: 2026-12-22T07:39:20Z
branch: swarm/oracle-1222-quantile-matched
url: https://github.com/esbenkc/kran-research/blob/72e200b2e054dc1c54d0514121a5191b1cd89379/projects/quantile-matched/PREREG.md
-->

# Quantile transfer on frozen truth probes

Does mapping each frozen Qwen3-8B truth probe's bf16 1% line through the rank of unlabelled mixed statements on the served build put at least as many probes in the 0.5-2% false-alarm band as the labelled 200-truth reset, at both 4-bit and 3-bit, with catch within 3 points?

## Scout prediction, 2026-12-22 03:55 CET

Prediction: bf16 resample: 15-19/20 in band. 4-bit: 13-17/20 (labelled 14). 3-bit: 6-11/20 (labelled 7). Catch within 3 points at 4-bit and within 2-5 points at 3-bit. Compiled and 8-bit within 0.3 points of the bf16 line. A 70/30 class-mix shift costs 3-8 probes.

P(prediction holds): 0.40

Parent scores and baseline results already exist. This registration precedes the new splits and rank analysis. Shire and Kim (https://arxiv.org/pdf/2611.19216, section 4.5) transfer ranks on repeated prompts. We use disjoint halves of an existing calibration set. Labels define the mix and original line. The transfer itself reads only scores.

<!-- FROZEN RULE -->
## Fixed inputs and splits

Use the 20 frozen country-token probes of alarm-line-4bit-8b at 04ba1199287afc21b71f4e00cba87b282c1f1d1e. Use float64 z scores with frozen training moments as in label-free-alarm (36fde73c9, reset.py). For each build the labelled line is the second highest of all 200 refit truth scores per probe. The old line is the bf16 labelled line. Alarm strictly above the line.

For each seed 12220, 12221, 12222 use numpy.random.default_rng(seed).permutation on the sorted unique refit city names. The first 50 cities form the bf16 reference and the last 50 the served sample. Each contains 100 truths and 100 false statements. Both halves share truths with the old calibration. Use identical splits across builds.

Count k reference scores at or below the old line. For n served scores sorted ascending take one-based rank max(1, floor((k*n+199)/200)). Primary n = 200. Keep ties. Under a strictly increasing common map g on an unchanged population, the event score ≤ t equals transformed score ≤ g(t). A unique population quantile at this rank therefore recovers g(t). Disjoint finite samples can miss even under identity. Success at one line cannot establish the map.

## Decision

Evaluate on 298 separate evaluation cities, 596 truths and 596 false statements. Per split count probes with 3 through 11 alarms on truths inclusive (raw rate 0.5–2%). For each build use the median of the three counts. Catch is the total fraction flagged among 596 × 20 false-statement and probe pairs. Per split take the absolute difference from labelled catch on that build in percentage points. Use the median of those absolute gaps. Compare without rounding.

Run bf16 alone first. Require at least 15 of 20 in band. Below 15 stop and mark the joint test REJECTED because a required clause failed. Leave both compression outcomes untested. On a pass continue to compiled, 8-bit, 4-bit and 3-bit. Require at least 14 at 4-bit and 7 at 3-bit, the fixed labelled counts. Also require catch gap at most 3 points at each of those two builds (at most 357 flags difference per passing split).

CONFIRMED if all required clauses pass. REJECTED if any required clause fails on valid data. UNCONFIRMED if missing inputs, nonfinite scores, leakage into evaluation, failed baseline reproduction on tested builds or unresolved checks prevent a valid decision.

## Comparisons and forecast

Report the unchanged line, labelled line and two-Gaussian reset from label-free-alarm on each tested build. Those comparisons use the full parent calibration data. Score the prediction separately as a conjunction of inclusive ranges. Use absolute catch gaps. For compiled and 8-bit take the median absolute difference in mean false alarm rate across probes from bf16 at the old line, in percentage points.

For mix controls keep the same reference. From the ordered served cities take both truths of the first 49 and both false statements of the first 21 for 70% true. Use 35 and 35 for balanced and 21 and 49 for 30% true. All use n = 140. Score the forecast as median paired loss in in-band count from balanced to 70% true at each of 4-bit and 3-bit. Report 30% descriptively. A failed first gate misses the prediction and leaves later components untested.
<!-- /FROZEN RULE -->

## Uncertainty

No retraining. Show all three split results and their range as a descriptive split interval. For evaluation uncertainty use 2,000 paired bootstrap samples of 298 evaluation cities with replacement, numpy default_rng(12223). Keep all rows per city. Share draws across splits, builds, probes and methods. Hold calibration fixed. Report percentile 95% intervals for primary medians. Intervals do not change the decision.
