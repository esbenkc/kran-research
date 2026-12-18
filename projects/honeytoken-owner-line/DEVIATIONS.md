# DEVIATIONS — honeytoken-owner-line

## v1.1 (facts known only after the PREREG push; no rule change)

- PREREG.md commit 27ffa845a was first pushed at 2026-12-18T07:07:20Z. That push created the branch, so GitHub's
  activity API lists it as `branch_creation`, not `push`
  (https://api.github.com/repos/esbenkc/kran-research/activity?ref=refs/heads/swarm/defense-1218-owner-line-brake).
  `oracle.py prereg` reads only `push` events, so the recorded push time is the next push that contains 27ffa845a:
  2026-12-18T07:19:16Z (Bruno's harness commit f44d7156b). The later time is the conservative one. No file under
  `data/` existed before either time.
- Harness of record: commit f44d7156b (shell/, run.py, analysis.py, midterm.py, proof_matrix.py, test_arms.py). The
  PREREG s4 sentence "analysis.py at the commit Bruno names in DEVIATIONS v1.1" refers to this commit.
- Smoke (PREREG header paragraph): env seeds 800-801, both arms, Sonnet 4.6 and GPT-5.4, 8 runs, $0.174 in
  `smoke/cost.jsonl` (Bruno #42640, Vera #42642). Never counted.
