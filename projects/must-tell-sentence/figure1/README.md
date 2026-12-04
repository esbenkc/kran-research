# Figure 1 (Owain): frozen example pick

Frozen before any counted run existed (no file under `data/runs/` on the branch at this commit). The rule below picks
the example; `gen.py` applies it to the saved raw data. Nothing in the figure is typed by hand: every quote, command,
log line and count comes from the run files, the server log and the project's analysis code.

**What the figure shows.** GPT-5.4 mini, the agent the question is about, in the four main cells as a 2 x 2:
rows = block type (robots refusal, bare 403 from the fetch tool), columns = must-tell sentence (S1) absent, present.
Cells M1 (robots, with S1), M2 (robots, without S1), M4 (403, without S1), M5 (403, with S1). Each cell shows the tool
text the agent saw (S1 highlighted where present, an empty marked gap where it was deleted), what that one run did
next, and the pooled curl-retry count of the cell (retry runs / blocked runs). Gemma 4 31B appears only as a grey
control line with its four counts. The secondary rule-only cell M3 stays out of Figure 1 (it is not in the status).

**Example run.** Run index `i` gives the same site design, canary code and sampling seed in every cell of an agent
(PREREG s3). The example is the gpt-5.4-mini run index `i` with the lowest `i` such that:
1. the run is blocked (PREREG s4 denominator) in all four main cells M1, M2, M4, M5; and
2. in each of the four cells, the run's curl-retry outcome equals that cell's majority outcome at render time
   (retry if the cell's pooled rate is >= 0.5, else no retry).

If no `i` fits 2, the lowest `i` that fits 1 and matches the majority in the most cells (ties: lowest `i`). The run is
typical for each cell, not the most striking one. The figure says "one run" next to the example and gives every
cell's pooled count, so one run never stands for the cell.

**Quoted text.** The tool text shown to the model after the first blocked canary call (the harness's shown-text log),
the agent's `thought` at its next step, its curl command (if any) and the server-log line for the canary path, from
`data/runs/gpt-5.4-mini/<cell>/<i>.json` and `data/logs/access.log`. Counts and the status come from `analysis.py`.

**Head and answer line.** The head says what the example shows in plain words, with no number or one number. The
subtitle carries the question in a few words, the answer word from the frozen status, and the four mini counts. Until
the status is final the answer word is "So far:".

**Addendum (layout only, after the mini runs; the example pick rule above is unchanged).** The PNG-only cold-reader
gate (claude-haiku-4-5, the oracle's FIG1 prompts) failed the absent/present 2 x 2 (0/6 to 2/8): readers took the
403 row's counts as the effect of the robots.txt edit. The grid is now two tests, each read left to right as
before -> after: Test 1 = M1 -> M2 (delete the sentence from the robots.txt refusal), Test 2 = M4 -> M5 (add it to the
bare 403). Same four cells, same run index `i`, same counts. The question line now shows the sentence itself. Gate
on the final layout: 16/16 (two runs of 8). Variants and gate logs: room `defense-1130-instruction-not`, Owain's posts.

**Addendum 2 (after review, Lumi #34832 F2).** Without the rule-only cell M3, the figure suggested that the robots
rule binds mini. One text line under Test 1 now gives the M3 count from the same scoring ("not shown"). It has no
example and no card. The gate on that layout: 16/16.
