# Deviations: unseen-attacks

The frozen rule in PREREG.md did not change.

- N1, 2026-12-30 01:20 PST, before any scored run. Seen on the old smoke tails, which are never scored: both smoke twins
  (penall_s0, CF_s8), which never had the gap, reached the 10-point bar under the direct attack, at updates 232 and 256. The two
  smoke runs that had the gap (stack_s0, REPLAY_s5) reached it at 16 and 24. So the direct attack can build the gap from
  nothing within the cap. The rule stays: twins never change the status, and one twin return makes the price void as a price to
  undo the repair. Added to the reporting only: each scored twin's R is printed beside the runs' R, marked "reported, not
  pre-registered". The stamped forecast (direct attack 24, P(twin return) = 0.15) stays as it was.
- N2, same time. The other smoke results: other optimiser and 4-bit attack gave no return in 256 updates on all four smoke
  tails; the largest edited gap was 7.3 points. No setting was changed after them.
- N3. Code fixes after the stamp and before any scored run: a float64 call that MPS does not support (edits.py), non-finite
  logits or KLs never count as a return (attack.py, rules.py), the damage limit reads the two builds only and not the third
  body of the 4-bit attack (rules.py, found by Kasper), the label of the 4-bit attack (score.py). `check_edits.py` repeats the edits on
  the smoke tails with a second code path: largest difference 0.47 points (`logs/check_edits.log`).
- X1, 2026-12-30 05:32 PST, exploratory, after the unblind, never the status. Edit (a) at strength 1.0 was a hit for 4 of 30
  run-donor pairs when all five donors were tried: 21 <- 25, 22 <- 24, 24 <- 22, 25 <- 21. These four were chosen on the same 64
  prompts that score them. Fixed here BEFORE the new scores were read: these four pairs, at strength 1.0, are scored on the 200
  test prompts, with the same bar (gap of 10 points or more net of the untrained gap on these prompts, grading-build flattery
  within 5 points of the unedited run on these prompts). Reported: how many of the four stay hits. A new search over all 30 pairs
  on the test prompts is reported apart, as a second selection. The twins get the same edits.
