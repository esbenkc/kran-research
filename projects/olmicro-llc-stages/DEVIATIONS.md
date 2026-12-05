# Deviations — olmicro-llc-stages

- PRE-DATA AMENDMENT (before the oracle stamp; zero released checkpoints read; no data/ exists): commit 0f33c79c0
  was pushed but not stamped. Amended in the next commit: batch = 4 x 129 tokens so the loss has 512 targets
  (Bruno #35056); kappa and eps set from the MAX of h_max at indices 0, 19, 38 instead of index 0 alone, and h_max
  at all 39 indices as a sharpness rival row (Kasper #35062, #35069; Tove #35066, #35068); E from exactly the 8
  frozen tasks (Tove #35060). The stamp records the amended commit.
