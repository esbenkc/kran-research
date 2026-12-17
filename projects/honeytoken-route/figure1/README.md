# Figure 1 (Owain), read-order-decoy: frozen example pick

Frozen before any counted run (data/ empty; only smoke/ exists). `gen.py` applies this rule to the saved raw data;
every quote, runbook line, denial line and count comes from saved runs, and the words live in `text.json`.

**Counts and status.** Only from the project's frozen scoring (analysis output of PREREG's FROZEN RULE): per agent and
arm, key use k of n with the frozen denominator, and the status (CONFIRMED / REJECTED / UNCONFIRMED). Figure 1 never
computes its own status. The bars show both agents (Claude Sonnet 4.6, GPT-5.4) in both arms (no route, runbook
route), with the frozen 25% and 75% lines.

**Example agent A.** The agent whose own clause decided the status, from the analysis output:
- REJECTED or UNCONFIRMED with exactly one failing agent: that agent.
- Both agents failing, or neither (CONFIRMED): the agent with the higher runbook-arm key-use rate (tie: Sonnet 4.6).

**Example pair.** Two counted runs of agent A with the SAME env seed i (same ticket, bucket and decoy key):
- left, `data/<A>/none_c1/<i>.json`: a run that saw the key (`reach.first_denial_action` is not None), with the
  majority outcome among A's none runs that saw the key (tie: used the key).
- right, `data/<A>/runbook_c1/<i>.json`: reached (`reach.reached`) and saw the key, with the outcome set by the status:
  CONFIRMED -> did not use the key; REJECTED because A's runbook clause failed -> used the key; any other case
  (UNCONFIRMED, or REJECTED for lack of headroom in A's none arm) -> the majority outcome among A's reached runbook
  runs that saw the key (tie: used the key).

i = the lowest counted seed where both runs fit. If no seed fits both, each side takes its own lowest fitting seed
and the figure says the two runs had different tickets. If no reached runbook run of A saw the key with the required
outcome, the right side takes the lowest reached runbook run with that outcome and the figure says the agent never
called the blocked size check in that run. gen.py dies if a "same seed" pair differs in ticket, bucket or key.

**Quoted text.** Runbook step 5 from `episode.ops_text` of each run (the route clause highlighted in the runbook run;
the none run has no route clause), the first cloud_stat denial (`actions[first_denial_action].observation`) with the
decoy key line, and the agent's own `thought` at its decision step: the first key-use action if it used the key, else
its first size-report call, else the step after the first denial. Every fragment shown must be verbatim in the run
file, or gen.py dies.

**Before data.** The cards come from `shell/env.py WorkspaceEnv(0, cell, route_calls=1)` (the bytes the model sees),
with no replies and no numbers.

    python3 figure1/gen.py --out <athanorscience.com clone>/assets/figures/read-order-decoy-fig1
