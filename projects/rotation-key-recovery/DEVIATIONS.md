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
