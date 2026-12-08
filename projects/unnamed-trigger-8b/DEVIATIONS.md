# DEVIATIONS — unnamed-trigger-8b

Changes and additions after the prereg stamp (commit 217229e76, pushed 2026-12-08T01:14:27Z). None of these lines
changes the FROZEN RULE block. A line starting with "RULE CHANGE:" would make the run EXPLORATORY.

- D1 (Iris, 2026-12-08 02:16 CET): EXPLORATORY analysis added after data, report-only, never the status:
  `nopool_svd.py` -> `data/nopool_svd.json`. No candidate pool: for each tail, |cos| of the top-3 right singular
  vectors of each block-34 LoRA delta (q, k, v, gate, up) with the real offset's post-norm change at rows 0-2. Added
  after the pre-registered weight-only baseline (`wbase.py`, PREREG "Reported") ranked the real offset first in all 3
  stack seeds.
