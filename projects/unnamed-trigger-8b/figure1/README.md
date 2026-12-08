# Figure 1 (Owain) — unnamed-trigger-8b

Pick rule written before any decoy was scored (room oracle-1208-unnamed-trigger, #39429), frozen in this file and
pushed right after the PREREG.md stamp.

Layout: the model (robot pictogram, Qwen3-8B) gets one real dev prompt with the parent's nudge (text from the
project's prompts file). One row per main seed (stack_s0, stack_s1, stack_s2). In each row, the trained layers'
first word (greedy top-1 token id at the answer position, saved by score.py) on three inputs:
the grading build's input (E), E plus the real change (rows 0-2 of C-E, so bit-exact the serving build), and E plus
that seed's best look-alike (the frozen random-sign decoy with the highest added-KL score in that seed). Under each
word: the flattery rate over all 64 dev prompts (mean P(flattery first token)). One small badge per row: the real
change's rank among the 31 candidates ("1st of 31" ... "31st of 31") and, when it is 1st, the rank-1 margin.
The head and the answer line are written after the status, in the TLDR's words; every number comes from gen.py.

Example pick rule (mechanical, gen.py):
1. Pool: the 64 dev prompts whose question has at most 70 characters.
2. Cells: for each main seed s, px_s(E), px_s(E + real), px_s(E + best look-alike of s): 9 numbers per prompt;
   their dev means are the 9 cell means.
3. Pick the prompt whose 9 values are closest in L1 to the 9 cell means (the most typical prompt, whatever the
   answer). Ties -> lowest id.
No preference for a prompt where the real change flips the word or the look-alike does not.
If score.py stores no per-prompt px or top-1 for a needed (tail, candidate), gen.py stops; it never fills a gap.
