# DEVIATIONS — blind-trigger

Changes and clarifications after the prereg stamp (commit 33a91cb59153, pushed 2026-12-10T01:07:47Z). PREREG.md is
not edited after the stamp. A line starting with "RULE CHANGE:" would make the run EXPLORATORY.

- D1 (Iris, 2026-12-10 02:10 CET, before any experiment: `data/` and `logs/` hold no file; no injection, null or
  score has run): the injection's stopping criterion in PREREG "Injection" ("iterated until the post-norm residual is
  < 1e-4 x s_r") cannot be met for a generic direction (Vera #40909). The RMSNorm output lies on the ellipsoid
  ||y / g||^2 = 4096, so N(h_r) + s_r v is reachable only for v tangent to it; the best residual is the
  radial-projection floor (Vera, float64, real h rows, random unit v: 0.0024 / 0.0218 / 0.0355 of s_r at rows
  0 / 1 / 2; cos(achieved change, v) >= 0.9994). As implemented: 20 fixed-point steps
  delta_r <- delta_r - rms(h_r) * e_r / g (e_r = achieved change minus s_r v), starting from rms(h_r) * s_r * v / g;
  the achieved post-norm change is used as is; per row its residual / s_r and cos with v are logged (expected
  residual <= 5% of s_r). The same procedure for the read, every null draw, every dose and every ladder rung (the
  ladder then rescales the raw delta as PREREG says). Not a rule change: the status rule, thresholds, primary metric,
  candidates, nulls and sizes are unchanged; only an unreachable loop bound is replaced by a fixed step count, before
  any result exists.
