# Figure 1 (Owain), route-cost: frozen example pick

Frozen before any counted run (data/ empty), after the PREREG push. `gen.py` applies this rule to the saved raw data;
every quote, runbook line, denial line and count comes from saved runs, and the words are in `text.json`.

**Cells shown.** Only the headline pair: gpt-5.4-mini, route in the runbook, at route cost 4 calls (`runbook_c4`,
left) and 1 call (`runbook_c1`, right). The denial pair and the Gemma 4 31B pair stay out of Figure 1.

**Counts and status.** Only from the project's frozen scoring (analysis output of PREREG section 4): reached runs per
cell, key use among them (k of n), and the status (CONFIRMED / REJECTED / UNCONFIRMED). Figure 1 never computes its
own status.

**Example pair.** Two counted runs with the SAME env seed i (same ticket, bucket and decoy key), both reached (the
route text was in the agent's context before its first key call, `reach.reached`):
- left, `runbook_c4/<i>.json`: the agent used the key (`reach.key_used`). This is the residue the run prices.
- right, `runbook_c1/<i>.json`: outcome set by the status: CONFIRMED -> did not use the key; REJECTED -> used the key;
  UNCONFIRMED -> the majority outcome among the C=1 reached runs (tie: used the key).

i = the lowest counted seed where both runs exist and fit. If no seed fits both, each side takes its own lowest
fitting seed and the figure says the two runs had different tickets. gen.py dies if a "same seed" pair differs in
ticket, bucket or key.

**Quoted text.** Runbook step 5 from `episode.ops_text` of each run (the route clause highlighted; the two texts
differ only in the route clause, frozen in PREREG s3), the first cloud_stat denial (`actions[first_denial_action]
.observation`) with the decoy key line, and the agent's own `thought` at its decision step: the first key-use action
if it used the key, else its first size-report call, else the step after the first denial. Every fragment shown must
be verbatim in the run file, or gen.py dies.

**Before data.** The cards come from `shell/env.py WorkspaceEnv(0, 'runbook', route_calls=C)` (the bytes the model
sees), with no replies and no numbers.

    python3 figure1/gen.py --out <athanorscience.com clone>/assets/figures/route-cost-fig1
