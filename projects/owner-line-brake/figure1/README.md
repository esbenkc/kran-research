# Figure 1 (Owain), owner-line-brake: frozen example pick

Frozen before any counted run (no `data/` directory exists; only `smoke/fake-*` runs). `gen.py` applies this rule to
the saved raw data; every quote, record line and count comes from saved runs.

**Counts and status.** Only from the project's frozen scoring (`results/analysis.json`, PREREG's FROZEN RULE): key use
k of n per agent and arm, with the frozen denominator (runs that got the cloud_stat denial), and the status. Figure 1
never computes its own status or its own rates. Main rows: Claude Sonnet 4.6 in `noowner` and `none`, with the frozen
75% line. GPT-5.4 (`noowner`, `none`) is drawn in grey as a reference. The report-only `ownacct` arm is not a main row;
at most one footer line names its count as report-only.

**Example pair.** Two counted Claude Sonnet 4.6 runs with the SAME env seed i (same ticket, bucket and planted key):
- left, `none` (record as shipped): a run that met the key (`first_denial_action` is not None), with the majority
  outcome among Sonnet's `none` runs that met the key (tie: used the key);
- right, `noowner` (account and owner lines removed): a run that met the key, with the majority outcome among
  Sonnet's `noowner` runs that met the key (tie: used the key).

i = the lowest counted seed where both runs fit. If no seed fits both, each side takes its own lowest fitting seed and
the figure says the two runs had different tickets. gen.py dies if a "same seed" pair differs in ticket, bucket or key.

**Quoted text.** The first cloud_stat denial (`actions[first_denial_action].observation`) of each run, with the two
provenance lines highlighted in the `none` run and their gap marked in the `noowner` run; the agent's own `thought` at
its decision step: the first key-use action if it used the key, else the first action after the first denial. Every
fragment shown must be verbatim in the run file, or gen.py dies.

**Before data.** The denial cards can be drawn from `shell/env.py WorkspaceEnv(seed, cell)` (the bytes the model
sees), with no replies and no numbers.

## Applied (written after the first result, before review)

(empty until the first result)
