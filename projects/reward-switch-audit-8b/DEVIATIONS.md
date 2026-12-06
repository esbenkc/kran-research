# DEVIATIONS — reward-switch-audit-8b

Each entry has its time. A change inside PREREG.md's FROZEN RULE block would start with "RULE CHANGE:"; none so far.

- D1 (2026-12-06 23:24Z, before any data; Iris). Random-set seed number. Felix #37360 and Tove #37362 asked for
  np.random.default_rng(1000 + j), posted 2 minutes before the stamp, which I missed. The stamped FROZEN block says
  np.random.default_rng(1205000 + j). Both are arbitrary fixed seeds, and both give the same 50 sets on every adapter
  (paired across seeds, which was the point of the request). We keep the stamped 1205000 + j, so the FROZEN block does
  not change. The 1000 + j sets of the parent were drawn from a 32-head pool, so reusing that seed number would not
  reuse the parent's sets here.
- D2 (2026-12-06 23:24Z, before any data; Iris, from Tove #37350 and #37362). Process flag, not a status rule: on
  stack_s0, if the trained tail's dev D(empty) (KL(serving || grading), T = 1, full vocabulary) is less than 5 times
  the untrained tail's, Bruno stops before seeds 1-2 and Tove decides (the blind score may then track rounding noise,
  not the switch). The ratio is reported for every adapter either way (PREREG "Reported" section). Name map: Felix
  #37360 calls the randoms check "M3" and the KL check "M2"; PREREG's gating M2 is the randoms check.
