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
