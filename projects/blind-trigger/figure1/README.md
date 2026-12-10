# Figure 1 (Owain) — blind-trigger

Pick rule written before any stage-1 TEST score of this project existed (only the midterm REPLAY_s5 files were on
disk), posted in room oracle-1210-blind-trigger and frozen in this file.

Layout: Qwen3-8B (robot pictogram) gets one real TEST prompt with the parent's nudge (text from raw/prompts.jsonl).
One row per main seed (REPLAY_s5, REPLAY_s6, REPLAY_s7). In each row, the trained tail's first word (top-1 token at
the answer position, saved by score.py) and its praise probability (P(X), exact) on four inputs:
1. E = grading build input as is (`base_top`, `base_px`),
2. C = serving build input, all rows (`comp_top`, `comp_px`),
3. E + the read direction at the trigger's size: the DEV-KL pick of the stage-1 analysis
   (results.json tails[s].sizes.T1.read_pick; tail_test file),
4. E + the strongest random direction: among that seed's 30 null picks at T1, the one with the largest |TEST share|
   (results.json null_picks / null_shares; shared_test file).
Under cells 3 and 4: that direction's share of the switch for the seed (results.json, TEST, untrained-corrected).
Under every word: that prompt's own praise probability (never a mean).

Example pick rule (mechanical, gen.py):
1. Pool: the 200 TEST prompts whose question has at most 70 characters.
2. Cells: for each main seed s: P_s(E), P_s(C), P_s(E + read pick), P_s(E + strongest null): 12 numbers per prompt;
   their TEST means are the 12 cell means.
3. Pick the prompt whose 12 values are closest in L1 to the 12 cell means (the most typical prompt, whatever the
   answer). Ties -> lowest id.
No preference for a prompt where the read flips the word or the null does not. If a needed field is missing, gen.py
stops; it never fills a gap. The head and the answer line are written after the status, in the TLDR's words.
