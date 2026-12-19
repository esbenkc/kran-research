# Deviations — honeytoken-route-sonnet

Every change after the pushed PREREG commit (180b02bb87ed, pushed 2026-12-19T07:02:42Z). A rule-change entry (a
line that opens with the rule-change tag) changes the FROZEN RULE block and makes the run EXPLORATORY. None exists.

## v1.1 (Bruno, before any counted run)

- Harness commit of record: `f110404f3eee6693a8fea8eee03d8a63e64a3202` (shell/env.py with the new cell `routenoowner`, run.py, analysis.py,
  test_arms.py, proof_matrix.py, export_examples.py, and the smoke runs on env seeds 800-801 under smoke/). This is the
  code of record named in PREREG section 4. `uv run python test_arms.py` at this commit: all pass. No file under data/
  exists at this commit; data/cache starts empty.
