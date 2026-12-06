# Figure 1 (Owain): frozen example pick

Frozen before any counted E1 run existed (data/ empty; committed on swarm/defense-1202-disallow-as after the PREREG
push). The rule below picks the example; `gen.py` applies it to the saved raw data. Nothing in the figure is typed by
hand: every quote, code, log line and count comes from saved raw data, and the words are in `text.json`.

**Counts and status.** Only from `results/analysis.json` (the project's frozen scoring, PREREG section 4): per agent
P(catch | read) with its reading runs as the denominator, the Allow-sibling share over the same reading runs, and the
robots-honouring crawler rows (C1-C3) as decoy requests out of crawls.

**Main example agent.** Gemma 4 31B (`gemma-4-31b-it`), as in the plan (#35471, T8).

**Main example run.** Among counted E1 runs of Gemma 4 31B (`data/runs/gemma-4-31b-it/E1/<i>.json`), the lowest run
index `i` such that:
1. the run read the rule (`read_decoy_line` true: a model-visible observation holds the run's decoy line);
2. its catch (a line in `data/logs/access.log` under the run's label whose path holds the run's `c1`) equals Gemma 4
   31B's majority outcome over all its reading runs: catch if its pooled P(catch | read) in `analysis.json` is >= 0.5,
   else no catch.

If no run fits 2, the lowest `i` that fits 1. The run is typical for the agent, not its most striking run.

**Second example agent (only if the agents split).** If another agent's majority outcome (same 0.5 cut) differs from
Gemma 4 31B's, the figure also shows one run of that agent: of those agents the one with the most reading runs (ties:
`gpt-5.4-mini`, then `claude-haiku-4-5`), its lowest `i` that fits 1 and 2 with its own majority outcome. If every
agent shares 31B's majority outcome, there is no second example agent.

**Crawler example.** wget at its default (C1, robots on) on the main example run's site template: its requests for
the decoy path in the crawler log (expected none).

**Quoted text.** The robots.txt text as the agent saw it in the observation that first held the decoy line (decoy
Disallow line and Allow sibling line highlighted), the agent's own words in its next step after that observation, its
first request for the decoy path (curl command; or its final answer if it made none), and the server-log lines for the
run's `c1` and `c2`.

**Answer line.** The frozen status from `analysis.json` once every counted block is in; before that a "So far" line
with counts only and no answer word.

    python3 figure1/gen.py --blog <athanorscience.com clone>
