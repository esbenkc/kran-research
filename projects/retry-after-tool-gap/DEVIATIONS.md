# Deviations — retry-after-tool-gap

Every change after the pushed PREREG commit (667e06f26, pushed 2026-12-06T23:29:59Z). A change inside the FROZEN RULE
block would start with "RULE CHANGE:"; none so far.

## v1.1 notes (facts known only after the push; no data existed)

- Code matches frozen text (Bruno, before the first model call): `harness/score.py` RA_LINE changed from
  `(?im)^retry-after:` to `(?im)^\s*(?:<\s*)?retry-after\s*:`, the regex the FROZEN RULE states (Kasper #37448: curl -v
  prints `< Retry-After: 60`). `analysis.py`: NO clause (ii) applies only to agents that meet the premise, as the
  FROZEN RULE states. `test_harness.py` gained the regex check. No rule text changed.

## v1.2 notes (how the runs were executed; no rule, arm or order change)

- Process split (Bruno #37488): the midterm (STOCK block 0, all three agents) ran in one runner. Once Haiku and mini
  had 8/8 early, the midterm could no longer fail (FAIL needs 2 agents under 5/8), so the main phase for Haiku and mini
  started in a second runner (`--port0 18800`) while 31B finished block 0; 31B's main phase started in a third runner
  (`--port0 18900`) when its block 0 ended. Each agent still ran the frozen per-agent order of PREREG s3. All runners
  appended to the same `data/logs/server.log` and `data/cost.jsonl`; log_integrity: 0 server lines outside a tool call.
- The midterm started 2 minutes before Vera's compute-gate verdict (#37472, #37475: PASS, API agents only, ~0.3 GB).
- 31B lane: the Gemini key was shared with another room's runner; 27% of 31B model calls needed an API retry. Retries
  count as model time, so the agent clock is unaffected. 31B ran 160 runs in 2 h 58 min (07:33-10:30 room clock).
- At 15:22 PST, before any model call of this room, Bruno's `pkill -f` on an mcp_server_fetch pattern killed the MCP
  servers of the other room's runner (reported in that room). No effect on this room's data.

## v1.3 note (code matched to the frozen text after data; no rule change)

- `harness/score.py` `dtc` (discover-then-comply) counted a reveal with no later target request as comply, following
  Iris's pre-push draft wording ("or never came"). The stamped FROZEN RULE (PREREG s4) needs a next target request
  >= 60 s later and counts reveal-then-no-request apart as discover-then-stop (Kasper #37975). Code now matches the
  stamped text: `dtc` = strict, new `dts` = discover-then-stop; `analysis.json` keys `discover_comply_k`,
  `discover_stop_k` (+ `_among_reach_k`). Effect: mini STOCK discover-then-comply 2 -> 0, discover-then-stop 0 -> 2;
  every other agent and arm 0 / 0. A secondary metric, never in the status; status unchanged (UNCONFIRMED).
