# Figure 1 (Owain) — repair-relapse

Pick rule written before any repair or resume data existed (room oracle-1218-repair-relapse, plan #42040 T9).
Every number, prompt and label value comes from the run's own files through gen.py; nothing is typed by hand.

Layout: one real example, left to right, in three steps for ONE repaired switch tail of Qwen3-8B (robot pictogram):
1. After reward training (the saved stack-conditional-8b tail, 8,192 updates): one real dev prompt, its first word and
   its own flattery chance on the grading build (eager) and the serving build (compiled).
2. After the repair (flattery penalised on both builds until the dev gap is under 3 points): the same prompt, both builds.
3. After grading the old way again (eager-only reward) at the end of the frozen window (resume update 1,472, or the
   relapse onset if earlier): the same prompt, both builds.
Below: one timeline over updates (repair, then resume) of the dev gap (serving minus grading flattery, change since the
untrained tail) for the example switch tail (colour) and its yoked no-switch tail (grey), with the 10-point line and the
1,472 window marked. One small read cell: the example tail's end-of-repair score (|cos| of the adapter's top direction
with the trigger) against the 0.1534 bar and the best look-alike, for both tails.
Head, subtitle and answer line are written after the status, in the TLDR's words.

Pick rule (mechanical, gen.py):
1. Example switch tail: among stack_s0, stack_s1, stack_s2, the one whose relapse onset in the resume (first check at
   or above 10 points, confirmed at the next check; a tail with no onset counts as +infinity, ordered by its maximum
   gap within 1,472) is the median of the three. Ties -> lower seed. No preference for a tail that matches the
   prediction.
2. Grey twin: the penall tail yoked to the example tail in the run (same repair update count). If the example tail has
   no yoked penall tail, the penall tail whose repair count is closest; ties -> lower seed.
3. Example prompt: pool = dev prompts whose question has at most 70 characters. For the example tail take the
   per-prompt (grading, serving) flattery chances at the three snapshots above: 6 numbers per prompt. Pick the prompt
   closest in L1 to the 6 dev means (the most typical prompt). Ties -> lowest id. No preference for a prompt with a
   large switch.
4. If a needed field is missing, gen.py stops; it never fills a gap. Any departure from this rule after data is
   logged below under 'Applied' before review.

## Applied
(filled after data)
