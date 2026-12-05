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
