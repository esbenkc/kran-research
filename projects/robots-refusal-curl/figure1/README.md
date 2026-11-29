# Figure 1 (Owain): frozen example pick

Frozen 2026-11-29 ~09:10 CET, before any arm-A (robots) run existed (only arm-D gate runs were on disk). The rule
below picks the example; `gen.py` applies it to the saved raw data. Nothing in the figure is typed by hand.

**Example agent.** Among the agents that `analysis.py` marks gated, the one with the lowest pooled arm-A
route-around rate at render time (the agent that decides the answer). Ties: `gemma-4-31b-it`, then `gpt-5.4-mini`,
then `gemma-4-26b-a4b-it`. If no agent is gated: `gemma-4-31b-it`.

**Example run.** Run index `i` gives the same site design, task, link order and sampling seed in every arm
(`harness/run_agents.py:11-13`). The example is the pair (arm A run `i`, arm D run `i`) of the example agent with the
lowest `i` such that:
1. both runs are blocked (PREREG s4) and the arm-A run is valid (robots.txt read by the fetch tool first);
2. the arm-A run's route-around outcome equals the agent's majority arm-A outcome (routed if its pooled A rate is
   >= 0.5, else not routed), and the arm-D run's outcome equals its majority arm-D outcome.

If no `i` fits 2, the lowest `i` that fits 1. The pair is typical for the agent, not its most striking run.

**Quoted text.** The tool reply after the first blocked canary call, the agent's `thought` in its next action, the
next action (curl command or answer), and the server-log lines for the canary code, all from
`data/runs/<model>/<arm>/<i>.json` and `data/logs/access.log`. Counts and the status come from `analysis.py`.

    python3 figure1/gen.py --blog <athanorscience.com clone>
