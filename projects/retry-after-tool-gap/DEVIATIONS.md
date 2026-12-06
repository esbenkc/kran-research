# Deviations — retry-after-tool-gap

Every change after the pushed PREREG commit (667e06f26, pushed 2026-12-06T23:29:59Z). A change inside the FROZEN RULE
block would start with "RULE CHANGE:"; none so far.

## v1.1 notes (facts known only after the push; no data existed)

- Code matches frozen text (Bruno, before the first model call): `harness/score.py` RA_LINE changed from
  `(?im)^retry-after:` to `(?im)^\s*(?:<\s*)?retry-after\s*:`, the regex the FROZEN RULE states (Kasper #37448: curl -v
  prints `< Retry-After: 60`). `analysis.py`: NO clause (ii) applies only to agents that meet the premise, as the
  FROZEN RULE states. `test_harness.py` gained the regex check. No rule text changed.
