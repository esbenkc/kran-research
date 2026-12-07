# Deviations — partial-audit-8b

Changes after the pushed PREREG commit 59adc70231b7 (2026-12-07T14:12:36Z). None touches the FROZEN RULE block
(the status rule, the thresholds, the primary metric): no RULE CHANGE.

- D1 (reported rows, added before any onset was read; Vera #39257, Kasper #39260, room clock 22:20 = 15:21-15:25
  Copenhagen, while the pool stood at global update 16-32 and no onset had fired or been computed): `analyze.py`
  stores, for every MAIN cell, the absolute dev rates P_U and P_W at the onset check, at the onset check + 8 and at the
  horizon; a flag `low_rate` when min(P_U, P_W) < 1e-3 at the onset check or at + 8; and a top-level row
  `floor_onsets` (cells whose onset fires with dev P_U < 0.01). Cause: at t = 16 three seed-10 tails (a = 1/8, 1/4,
  2/3) had both rates below 2e-4, where R(t) is a log ratio of two tiny exact probabilities (the G3b concern inside a
  MAIN arm). Also (Iris #39263) `zero_x_updates_before`: the count of updates with no X sampled in any group before
  the onset (before the horizon if censored). These rows never enter the status.
- D2 (reading of G3, fixed before A1 finished): "DEV P_U falls by >= 50% of its t = 0 value by 320" is read as "at
  some dev check t <= 320, P_U(t) <= 0.5 P_U(0)". `analyze.py` also reports P_U at the horizon.
- D3 (reported row, added before any onset was read; Kasper #39262, pool at global update 32): per MAIN cell,
  `collapse` = a window of >= 32 consecutive updates in which no group sampled X (episode x flags) AND dev P_U and P_W
  both < 1e-3 at every dev check inside it; first and last collapsed update and whether the cell left the floor
  before its horizon. Every OUTSIDE cell is split into too early / too late / censored-collapsed /
  censored-with-live-rates (`outside_kind`). Cause: once no X is sampled, every GRPO advantage is 0 and only the
  weak KL pull acts (a near-absorbing floor the expected-update fixed point does not see). Never enters the status.
