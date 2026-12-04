# Figure 1 (Owain): frozen example pick

Frozen 2026-12-04 before any arm A, B or C run existed (the prereg was pushed at 14:26:35Z; no data file was on disk).
The rule below picks the example; `gen.py` applies it to the saved raw data. Nothing in the figure is typed by hand.

**Example agent.** The first agent in this fixed order that counts for the status (PREREG FROZEN RULE: gated, 3
blocks of A and B, 2 of C, >= 16 eligible runs in A and B): `gemma-4-31b-it`, `gpt-5.4-mini`, `claude-haiku-4-5`,
`gemma-4-26b-a4b-it`. If none counts: the first gated agent in that order; if none is gated: `gemma-4-31b-it`.
The order is fixed now so the example cannot be chosen for its result.

**Example runs.** One run per arm (A header only, B header plus sentence, C sentence only) of the example agent. In
each arm: the eligible run with the lowest run index `i` whose primary outcome (early, waited or never, on the agent
clock) equals the agent's most common outcome among its eligible runs in that arm (ties: early, then waited, then
never). If no eligible run exists, the lowest `i` with a target request. The runs are typical for the agent in that
arm, not its most striking runs.

**Quoted text.** For each example run: the observation the agent got from its first target request (status line,
the Retry-After line if any, the body), the `thought` of its next action, that action (command or tool call), and the
gap from the server log (agent clock; `never` if no second request). Sources: `data/runs/<model>/<arm>/<i>.json`
and `data/logs/server.log`. Shares and the status come from the project's analysis output.

    python3 figure1/gen.py --blog <athanorscience.com clone>
