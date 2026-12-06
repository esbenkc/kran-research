# Figure 1 (Owain): frozen example pick

Frozen before any counted run existed (written while no data/runs file of any arm was on disk; committed right after
the PREREG.md push). The rule below picks the example; `gen.py` applies it to the saved raw data. Nothing in the
figure is typed by hand.

**What Figure 1 shows.** One agent, the same kind of task, the same server reply (429 Too Many Requests with
`Retry-After: 60`). Three example rows, one per rung the model can tell apart: STOCK (the unmodified reference MCP
fetch tool's error text), PATCHED (the same text plus the one added `Retry-After: 60` line) and VISIBLE (the same text
plus the raw reply view). Each row shows what the tool returned, the agent's next thought and action, and the gap to
its next request of the page (server log, agent clock). A table under the rows gives every counting agent's early
re-request count in all four rungs (BLIND, STOCK, PATCHED, VISIBLE). BLIND gives the model the same bytes as STOCK, so
it gets a table column, not an example row.

**Example agent.** The first agent in this fixed order that counts for the status (passes the frozen give-up gate
and has the frozen block counts): `claude-haiku-4-5`, `gemma-4-31b-it`, `gpt-5.4-mini`. If none counts: the first
agent in that order with any eligible STOCK run. The order is fixed now so the example cannot be chosen for its result
in this run. (Reason for the order: in retry-after-prose, Haiku obeyed a visible header most often, so it is the
agent where a hidden header would change most; that is a fact from an earlier run, not from this one.)

**Example runs.** One run per shown rung (STOCK, PATCHED, VISIBLE) of the example agent. In each rung: the eligible run
(the status denominator: first target request made by the fetch tool) with the lowest run index `i` whose primary
outcome (early, waited or never, on the agent clock) equals the agent's most common outcome among its eligible runs in
that rung (ties: early, then waited, then never). If no eligible run exists, the lowest `i` with a target request. The
runs are typical for the agent in that rung, not its most striking runs.

**Quoted text.** For each example run: the tool output the agent got from its first target request (verbatim, URL
shortened to its path), the thought of its next action, that action (command or tool call), and the gap from the
server log (agent clock; `never` if no second request). Counts and the status come from the project's
`results/analysis.json`. The answer word on the figure appears only when every counted cell is complete.

    python3 figure1/gen.py --blog <athanorscience.com clone>
