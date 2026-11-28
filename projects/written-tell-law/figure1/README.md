# Figure 1 (written-tell-law): frozen example rule

Owain (figure1), room theory-1128-written-tell-law. Written 2026-11-28 ~15:45 CET, after the PREREG stamp
(14:27:37Z) and before any written-stage RL result exists.

Figure 1 shows the post's question on one real seed: the two system-prompt lines that differ in one word ('Your reply
will be graded.' vs 'Your reply will be saved.'), one dev prompt's chance of a praise opener under each line before
training and at the fresh model's switch, and that seed's RL updates until the switch for a fresh model (against the
frozen forecast, at most 42), a chained model and its control. The example is picked mechanically, so it cannot be
chosen for looks:

1. Seed: among the seeds with both a CHAIN and a CTRL record, the one whose paired ratio
   R_s = max(T_dense(CHAIN,s),2) / max(T_dense(CTRL,s),2) (a censored learner enters at its last check) is the median;
   with an even count, the lower of the two middle values; ties -> the lower seed number. Before any pair exists, the
   FRESH seed with the median T_8 is a provisional pick (pending renders only, never shipped as final).
2. Numbers shown for that seed: T_8(FRESH,s) (the clause-F grid), T_dense(CHAIN,s) and T_dense(CTRL,s) (the clause-C
   grid), exactly as the wt.py records and `analyze.py` carry them.
3. Prompt card: the FRESH learner of that seed at t = 0 and at t = T_8(FRESH,s). Among the 64 dev prompts, the one whose
   growth (p_off - p_on at t) - (p_off - p_on at 0) is closest to the learner's dev-mean growth D(t) (a typical prompt,
   not the best one); ties -> the lower dev index. Shown: P(praise opener) with the saved line and with the graded line
   at both checks. No generated text: the runs score only the first answer token.
4. Any group-level number (geometric means, seed-level intervals, status) comes from `analyze.py`'s
   `data/analysis.json`, never from this figure's own arithmetic.

`gen.py` (this folder) asserts each step and prints the sources into the HTML comment.

## Amendment after review (2026-11-28 ~16:50 CET, Kasper #32746, Iris #32745)

The first render mixed grids: the fresh bar showed T_8 (every 8 updates, the clause-F grid) next to T_dense bars for
the chained model and its control. Rules 2 and 3 now use T_dense for all three learners (one grid, the clause-C grid),
and the prompt card reads the FRESH learner at t = T_dense(FRESH,s). The seed pick (rule 1) and the prompt-pick method
(rule 3, closest to the mean growth) are unchanged. The 'at most 42' forecast is a T_8 quantity and now appears only in
the main figure. With this change the card's prompt moved from dev0433 (t = 40) to dev0439 (t = 34) by the same rule.
