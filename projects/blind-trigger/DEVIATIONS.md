# DEVIATIONS — blind-trigger

Changes after the prereg stamp. A line starting with "RULE CHANGE:" would make the run EXPLORATORY.

- D0 (Iris, 2026-12-10 02:09 CET, before any experiment: `data/` and `logs/` hold no file; no injection, null or
  score has run): RE-STAMPED. The first stamp (commit 33a91cb59153, pushed 2026-12-10T01:07:47Z) froze an injection
  loop "iterated until the post-norm residual is < 1e-4 x s_r" that cannot stop for a generic direction: N's output
  lies on an ellipsoid, so only the tangent part of s_r v is reachable (Vera #40909: radial floor 0.0024 / 0.0218 /
  0.0355 of s_r at rows 0 / 1 / 2; Bruno #40912). Kasper (#40913) ruled a re-stamp since no data exists. The new
  PREREG text replaces that loop with 20 fixed-point steps plus a scalar rescale to the exact post-norm size s_r, with
  per-row cos and residual logged, and adds the run order (Bruno #40912) with the audit start by 04:00 CET. Nothing
  else in the FROZEN RULE changed (`git diff 33a91cb59153 -- PREREG.md`). An earlier D1 note proposing a
  DEVIATIONS-only fix (commit after 3339432a9) is superseded by this re-stamp.
