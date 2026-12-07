# Deviations — rotation-key-recovery

- SCALE (before the freeze, phase 0; Kasper #36584, Tove #36597): the goal asks about a "~30M transformer". The run uses
  4-layer transformers at width 64-512 with bodies of ~0.2M-12.6M parameters (frozen in PREREG 2(1)); the post's
  question names that size. Reason: 3 keyed + 2 control seeds at 4 widths must fit the mini's time and memory budget.
  Effect: the result speaks for these sizes; the slope fit is how it extends to larger widths.
- READOUT DEFINITION (no status weight; Iris #36661, 2026-12-06 ~19:25 UTC, before any attack result): PREREG 2(3)
  "mean principal angle between R' and R" is computed as the mean rotation angle of R'^T R, i.e. the mean |arg| of
  its eigenvalues, the same definition the positive-control init uses (2(4)). The principal angles of two full-rank
  orthogonal matrices are all 0 by definition, so the literal reading carries no information.
- RETRACTION (implementation; Bruno #36647, Kasper #36657; before any attack result): PREREG 2(2) says "QR retraction".
  attack.py uses a polar retraction, R' <- polar(R'(I - lr U)) by 3 Newton-Schulz steps (X <- 1.5X - 0.5 X X^T X) per
  update and 6 at the end, with max |R'R'^T - I| logged. Both retractions map to O(d) and keep det(R'), so the status
  rule, the thresholds and the metric are unchanged.
- CALIBRATION MODELS (implementation; Bruno #36717, SELECTION RULE v2 #36693, Kasper #36680; before any calibration
  result): PREREG 2(1) names one calibration model (unkeyed d = 128, seed 100). To make S(d) width-aware, there is one
  calibration model per width (unkeyed, seed 100, planted Q = Haar(1099)). None is a headline cell; the status rule,
  thresholds and metric are unchanged.
- BUILD: OUTPUT BIAS, LR AND TOKEN BUDGET (implementation; Vera #36722, Tove #36723, Bruno #36724/#36778/#36781,
  Kasper #36726/#36733, Felix #36735; adopted 2026-12-06 ~19:50 UTC, before any headline model was trained and before
  any attack result existed). The frozen tied head (logits = LN(h) E^T on a frozen random table) left the calibration
  models near the unigram baseline (d = 64: held-out 5.90 nats vs unigram 6.01; d = 128: 4.69 vs bigram 3.62), because
  every logit vector lies in a random d-dimensional subspace of R^4096 (the softmax bottleneck, Yang et al. arXiv
  1711.03953; Hoffer et al. arXiv 1801.04540 Sec 3.3 found a fixed random output table poor for language modelling).
  Change: logits = LN(h) E^T + b, with b a learned per-token output bias, and training lr 3e-3 (variant (b), lowest
  held-out loss of the random-table variants at d = 128: 3.78 nats after 6.6M tokens). The table stays the frozen
  random public E and the head stays tied, so no stored matrix sits in the key basis. The bias is indexed by token and
  does not depend on the input, so it carries no information about R (Kasper #36726). Training tokens per width T(d) are
  set by the bar 'unkeyed held-out loss below the bigram table, 3.62 nats' (Vera #36782, Tove FINAL #36784; replaces the
  first 3.0-nat target of #36723); a width that cannot get below it by Dec 7 10:00 CET ships with its loss next to
  unigram 6.01 / bigram 3.62 as a stated limit (Felix #36735, #36786). The untied-head proposal (#36778) was refused for
  the primary build (Kasper #36780, Vera #36782, Iris #36779, Tove #36784, Felix #36786). Status rule, thresholds and primary metric are unchanged.
- TRAINING BUDGET (implementation; Kasper #36806, Bruno #36811, Felix DECISION #36814; set 2026-12-06 ~20:30 UTC, before
  any headline train): 1,600 steps x 64 x 128 = 13.1M tokens at d = 64, 128, 256; 800 steps = 6.6M tokens at d = 512,
  because 13.1M at d = 512 (~6.7 h of training plus ~8 h of attacks) would land after the wrapup on the shared box.
  AdamW lr 3e-3 (warmup 10% of steps, cosine to 10%), weight decay 0.1, learned per-token output bias. Calibration
  models = unkeyed seed 100 at the same budget per width. The frozen slope 2(6) uses all 4 widths as written; a REPORTED
  sensitivity fit on the 3 equal-budget widths (64-256) has no status or outcome weight (Felix #36810), and the post
  states the d = 512 budget in its limits. Measured before any headline train (Bruno #36805): d = 64 reaches 4.14 nats
  at 13.1M and 3.92 at 26.2M tokens, so d = 64 cannot get below the bigram bar (3.62) at any budget we can buy; it ships
  with its loss as a stated limit. analysis.json carries Delta and the unkeyed held-out loss per cell (Felix #36810).
- STATUS SIGN-OFF (not a RULE CHANGE; Kasper #39121): the frozen rule PREREG 2(5) ran as written and computes REJECTED,
  through d = 64 alone: its 3 keyed seeds have interpolated N* = 14.5k-15.0k > 200d = 12,800, by the frozen log2 line
  across the 8,192 -> 16,384 bracket where g jumps from 0.53-0.62 to 0.956-0.960. Direct attacks at exactly N = 200d
  pass at d = 64 (build 0.929 / 0.941 / 0.946; Vera 6/6, 0.911-0.941) and at every width (Vera 21/21 >= 0.901). Per
  the STATUS LINE rule a REJECTED needs every skeptic's sign-off on 'no'; the skeptic withheld it (Vera #38648, #39109;
  reading rule Tove #38059, Kasper #38065, set before the d64 s2/s3 cells landed). So the published status is
  UNCONFIRMED and the prereg outcome 'unsettled'. The frozen computation (REJECTED / failed) stays in analysis.json
  next to the published fields; the status rule, thresholds and primary metric were not edited.
