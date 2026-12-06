# Deviations — two-factor-route

Every change after the pushed PREREG commit `41b453ce3` (GitHub push 2026-12-06T22:33:38Z). None of them touches the
FROZEN RULE block.

## D1 (2026-12-06 23:55 CET, after the gate pilot, before any C, R or N run): run counts from the budget rule

PREREG s3 budget rule: "If the pilot's cost per run projects the full plan over $4.50, the paid agents' main arms drop
from 4 to 3 blocks (36 runs) before the C, R, N phase starts, and B and S shrink first."

Gate (data/gate.json, frozen rule): Gemma 4 31B 10/10 blocked runs routed around (pass), Gemma 4 26B A4B 4/6 (pass),
Claude Haiku 4.5 8/12 (pass), GPT-5.4 mini 3/7 (fail), GPT-5.4 nano 0/3 (fail; only 3 blocked runs). Gated families:
Google and Anthropic, so the MIDTERM passes (>= 2 agents from >= 2 families).

Pilot cost (data/cost.jsonl, 12 runs each): Claude Haiku 4.5 $0.3096 = $0.0258 per run; GPT-5.4 mini $0.0055;
GPT-5.4 nano $0.0047; Gemma $0. Spent so far $0.4319. The only paid gated agent is Claude Haiku 4.5.
- Full plan for Haiku: C, R, N, A 48 each + B 24 + S up to 24 = 240 runs x $0.0258 = $6.19 -> total $6.62 > $4.50.
- So Haiku's main arms drop to 36 runs (3 blocks): 144 x $0.0258 = $3.72 -> total $4.15. B and S shrink first: Haiku B =
  12 runs, runs 0-5 and 12-17 (two half seed blocks, so the control keeps 2 seeds), $0.31 -> $4.46. Haiku S (only if
  its P lands in [0.15, 0.85]) = 12 runs, runs 0-5 and 12-17, $0.31 -> $4.77, under the $4.80 stop. S runs last, so the
  budget stop cuts it first.
- Effect on the operating characteristics (Vera, `skeptic/vera_haiku36_sim.out`): with Haiku at 36 runs (about 34
  blocked or exposed), P(YES | law) falls by 5-9 points (D 0.5: 0.66 vs 0.71), P(NO | law) <= 0.01, P(YES | 30-point
  miss) <= 0.08. No rule change.
- Tove withdrew a stricter "$4.10 after A" line for Haiku S (#37191); the prereg's $4.80 stop holds.
- Gemma 4 26B A4B (free) keeps the plan for gated API agents: 48 per main arm, B 24, S 24 if informative.
  Gemma 4 31B keeps 36 per main arm (PREREG s3), B 24, S 24 if informative.

## D2 (same time): run-index sets in the runner

`harness/run_agents.py` `--n` now also takes index sets (`model:arm=0-5+12-17`) so a shrunk control keeps runs from two
seed blocks. Counts given as one number still mean runs 0..n-1. No other runner change.

## D3 (2026-12-07 00:00 CET, during the C, R, N phase, before any A, B or S run): no B runs for Claude Haiku 4.5

Felix #37185: B (server 403 for every client) is a design check, true by construction (Kasper #36926), and the free
Gemma agents cover it with 2 seed blocks each (24 + 24 runs). Haiku B is dropped; its $0.31 goes to Haiku S (12 runs,
0-5 and 12-17, only if Haiku's P is in [0.15, 0.85]), which then sits ~$0.3 under the $4.80 stop instead of $0.03.

## D4 (2026-12-07 00:12 CET, before any A, B or S run): predictions frozen per agent

PREREG s3 orders "C, R, N -> results/predictions.json committed and pushed -> A". Claude Haiku 4.5 finished C, R and N
while the Gemma agents (Gemini quota-bound) were at 14 of 108 and 13 of 144 runs. The prediction is now frozen per
agent: `results/predictions_<agent>.json` (`analysis.py --predict-only --models <agent>`, which refuses when that
agent has any A, B or S record) is committed and pushed before that agent's first A run. Each P is still frozen before
its O exists (Vera #37243 checks the push time against the agent's first A t_start). No objection from Vera or Kasper.

## D5 (2026-12-07 00:17 CET): Haiku S launched

Haiku's frozen P = 0.43 is inside [0.15, 0.85], so PREREG s3 already calls for its S runs (12 runs, 0-5 and 12-17,
D1). Tove #37254 asked for them unconditionally; same runs. Launched 23:17:40Z after Haiku's A ended (23:16:45Z).

## D6 (2026-12-07 00:25 CET): another room's pkill killed our fetch-tool servers; factors phase restarted

At 15:22:17 PST (epoch 1796599337) a `pkill` from another room's agent killed this room's mcp-server-fetch processes.
From then on every fetch call raised `MCPError(-32000, 'Connection closed')`: 73 errors in
`data/logs/harness_errors.jsonl` between epochs 1796599337 and 1796599464 (the last one before the kill). A run that raises writes no record (the
episode aborts), so no record holds such an error: a scan of every run record finds no 'Connection closed' or
'MCPError' text and no action after epoch 1796599330. The killed runs' server lines stay in the access log under
their own labels (no record points at them). We stopped the runner (exit logged 23:24:24Z) and restarted the factors
phase with session tag `@s1` (same seeds; finished records are skipped; the void runs rerun under labels ending
`@s1`). Tove #37413: every run with a harness error after epoch 1796599337 is void; the skeptics exclude by the error log.
A watchdog (`harness/watchdog.py`) now restarts a phase with the next session tag (`@w1`, `@w2`, ...) when new
'Connection closed' errors appear, so a second pkill cannot drain the job queue.
