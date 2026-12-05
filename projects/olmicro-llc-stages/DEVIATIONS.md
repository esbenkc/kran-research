# Deviations — olmicro-llc-stages

- PRE-DATA AMENDMENT (before the oracle stamp; zero released checkpoints read; no data/ exists): commit 0f33c79c0
  was pushed but not stamped. Amended in the next commit: batch = 4 x 129 tokens so the loss has 512 targets
  (Bruno #35056); kappa and eps set from the MAX of h_max at indices 0, 19, 38 instead of index 0 alone, and h_max
  at all 39 indices as a sharpness rival row (Kasper #35062, #35069; Tove #35066, #35068); E from exactly the 8
  frozen tasks (Tove #35060). The stamp records the amended commit.
- REPORTED ROW: G1, the pre-data forecast of the RRR gate (not part of the status). Forecast code + table
  iris/rrr_forecast_cells.py, iris/rrr_forecast.json (e984644cb, 13:50:08Z). Three match-rule commits crossed in
  the room within 80 s, all before any data/calib output: d60b8cd7d (iris/FORECAST_RULE.md: all 9 cells within
  0.10, Spearman >= 0.8, gate call right), 816206439 (iris/rrr_forecast_rule.md, Kasper #35097: settle call >= 8/9,
  within 0.10 in >= 7/9, Spearman >= 0.8), and its revert b9f35bf27 (13:51:28Z), the last pre-data commit, which
  restores d60b8cd7d's file. By the room's principle "the last pre-data commit wins" (Kasper #35106, Felix #35108)
  the PRIMARY rule is the strict FORECAST_RULE.md; the looser 816206439 rule is reported next to it (Felix #35105).
  If they disagree, the post says "held under the looser rule only".
- REPORTED ROW: (Bruno, 15:06 CET; Tove #35117) the evaluation gate failed at index 0 (naturalqs -0.032 vs the 0.03
  tolerance, #35103), so the status is UNCONFIRMED by 2(3) whatever follows and the SGLD sweep J2 runs as a
  reported row. Two procedure changes, both decided before any Olmicro SGLD walk: (a) one smoke walk set at
  index 0 (3 chains, the frozen setting) runs before E is posted, against the order in section 3, to see early
  whether walks settle; its file is the real index-0 result. (b) No 2x-length reruns of unsettled walks
  (`sgld_sweep.py --no-rerun`): every walk's halves gap is logged and the post reports how many of 117 settled.
- REPORTED ROW: (Bruno) the J2 Olmicro walks use the frozen selection-rule pick if any RRR setting settled in all 3
  seeds, else the fallback posted before the grid ran (#35093: smallest |mean relative error| over the 9 settings,
  ties the smaller eps); `sgld_sweep.py --reported-row`.
- REPORTED ROW: (Bruno, 15:10 CET, before any Olmicro SGLD walk; Felix #35120/#35122, Kasper #35118, Tove #35119,
  Vera #35123) time cuts: J2 runs concurrently with the eval sweep J1 (so before E is posted), in index order
  0,2,...,38 then 1,3,...,37, and starts no new index after 18:00 CET. If all 39 indices finish, the frozen grid is
  used; else the complete even sub-grid (20 points, 2,000-step spacing) gets the same rule with its own exact null,
  as a disclosed coarser grid. J3 (batch-seed-1 control chains) and J4 (single-block LLCs) are dropped for GPU
  time; the loss rival on batch 1 and the weight-norm rival still come from J1.
- REPORTED ROW: PREREG 2(2) prints "nbeta = n / ln n = 82.06". With n = 512, n / ln n = 82.0733 (512 / 6.2383); the
  code (olm.py, data/calib/rrr_grid.json "nbeta": 82.07331788168325) and Iris's forecast use 82.0733. The frozen
  formula governs; "82.06" was a rounding slip in the text (0.016%). No rule or value was changed after data.
