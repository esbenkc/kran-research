# Deviations — embedding-key-relearning

- SCALE (before the freeze, phase 0; Felix FINAL PLAN v1 #37275, Tove APPROVE #37309): the goal asks about a "~30M
  transformer" at width 256. The run uses the parent's 4-layer build at d = 128 (~0.8M body parameters). Reasons: at
  d = 256 the upper edge of the 2x forecast window (~4.8M tokens) exceeds the 2.44M-token attacker pool, and the
  shared box runs the parent's d512 attacks. Effect: the result speaks for this size; the post's question names it.
- STATUS QUESTION (before the freeze, phase 0): the goal's scout prediction (200d tokens, 5% compute, nonlinear key)
  is kept verbatim and scored as the prereg outcome (PREREG 2(7)). The status question moved to the table-relearning
  forecast (PREREG 2(0)) because every per-token key on a fixed public table is a secret table (all seven takes,
  #37247-#37253). The 5% compute clause is reported, not a status clause.
- ROTATION ARM (before the freeze; Felix AMENDMENT 1 #37288 (f)): the parent's keyed d128 seeds 2 and 3 did not exist
  at freeze time, so they are trained here with the parent's train.py and seeds; seed 1 is the parent's model, named by
  sha256.
- ATTACK PROTOCOL, S_min AND CALIBRATION GRID (implementation; Bruno SELECTION RULE AMENDMENT 1 #37461, posted 07:31
  room time, 1 minute AFTER the prereg push of 23:29:50Z; Kasper #37465; logged before any calibration run and before
  any attack on a model of this room). (a) S_min = 125 instead of the 500 written in PREREG 2(2), for cost (~25k token
  passes/s on the shared GPU). steps(N) = max(S_min, ceil(5 N / 2048)) is unchanged for N >= 204,800; between 51,200
  and 204,800 tokens the step count falls from 500 to 5 passes (by at most 4x at 51,200 and at most 1.37x at
  N >= 150,000); below 51,200 it falls from 500 to 125. F/2 ~ 270k at d128 (PREREG 0b), so the steps at every N that can
  place a seed near either edge of [F/2, 2F] are set by the 5-pass term in both versions; the change can only move cells
  that already sit well below F/2, and the CRN convergence check of 2(5) measures the step effect directly. (b) The
  calibration N grid for the reported families (coupling, rotation, affine) is {2^12, 2^15, 2^18}; the table family
  (status) keeps {2^12, 2^15, 2^18, 2^21}. Status rule, thresholds and primary metric are unchanged; PREREG.md is not
  edited. Learning-rate schedule (from #37446, frozen): linear warmup over 5% of the steps, cosine to 0, so the 2x
  convergence run is a fresh run with the same seed, the same init and the 1x window stream as prefix, with the
  schedule stretched (PREREG 2(5), second case).
- CORRECTION TO PREREG SECTION 1 (fact record, not a rule; Bruno #37477, 07:34 room time): the second pre-freeze smoke
  ran on the parent's OLD calibration model calib_d128_s100 (6.6M tokens, lr 1e-3, no output bias, held-out ~4.69
  nats), not on the final calib_d128_s100b (13.1M tokens, 3.37 nats). PREREG.md is not edited; this line corrects it.
