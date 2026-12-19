# VERIFY: screening-reads-team (live mode, 2026-12-18 21:33:34 PST)
Command: SRC_MD=<private notes folder> SRC_JSON=<private results folder> uv run python projects/screening-reads-team/run.py

## 1. Sources (live mode: private files read here, never copied)
OK   pin RESULT-v7-prospective.md: lines 1-14 have sha256 de73425d9c60c04d
OK   pin RESULT-v7-pitch-alone.md: lines 1-36 have sha256 9e9563ba5ecceee5; 8 later lines (added after the post was ordered) are not read
59 numbers read from the two result JSON files.

## 2. Notes against JSON (every number the notes repeat must equal the JSON)
OK   notes = JSON: 35 numbers that the notes repeat equal the JSON; 39 more numbers come from the notes and the frozen prediction files
OK   run log = notes (model calls): new calls, cached calls and errors in run_pitch_alone.log equal the notes

## 3. Freeze order (local file times; no external timestamp exists)
OK   pin PREDICTION-v7-prospective.md: sha256 0cd25a018089f40b = pin, mtime 2026-12-18 20:53:08 PST = birth: True, inode change 20:53:58
OK   pin PREDICTION-v7-pitch-alone.md: sha256 8b8d8f1ab5cb9ca1 = pin, mtime 2026-12-18 20:56:09 PST = birth: True, inode change 20:56:09
OK   pin PREDICTION-v7-inbound.md: sha256 039b6399aab2f4bf = pin, mtime 2026-12-18 21:03:37 PST = birth: True, inode change 21:03:37
OK   first prediction before first result: 2026-12-18 20:53:08 PST < 2026-12-18 20:53:36 PST (29 s)
OK   second prediction before the second run started: 2026-12-18 20:56:09 PST < run log birth 2026-12-18 20:56:12 PST < result 2026-12-18 21:00:12 PST
OK   first result before second prediction: the pitch-alone rule was written after its author saw the 0.818 result (stated in the prediction)
OK   next test frozen after both results: 2026-12-18 21:03:37 PST
NOTE run_prospective.py was last saved 21.6 s after the first prediction and 7.0 s before its result. Order holds; the script was not frozen with the prediction.
NOTE PREDICTION-v7-prospective.md: content time 20:53:08, but its inode changed at 20:53:58 (a rename or permission change), after the first result. Only the local content time puts this prediction first.
NOTE RESULT-v7-pitch-alone.md was edited after the post was ordered (mtime 2026-12-18 21:09:54 PST): a memo recount on a new cut. The post does not use it.

## 4. Counts
OK   two result files agree: logged score with interval, n, go count and strict set are the same in both result JSON files
OK   69 = 50 go + 19 no: n 69, go 50, no 19
OK   machine go/no split: machine said go for 51 (42 went ahead = 82.4%), no for 18 (8 went ahead); 42+8=50; base rate 0.725 = 0.725
OK   packets without founder material: 23 + 46 = 69; go among the 23: 50 - 30 = 20
OK   stored packets with team chat: 65 + 4 = 69 (counted on the stored packets, which hold later items too: not the count at the first decision)
OK   strict subset: 26 = 13 invest + 13 pass
OK   memo comparison (same 48): memo 0.668, pitch alone 0.646, gap -0.022 (interval -0.195 to 0.142 holds 0): no difference shown
OK   model calls: 124 new + 83 cached = 3 views x 69 = 207; errors 0

## 5. Pair lattice (an AUC over P go and N no startups must equal k/(2PN); needs no rows)
OK   lattice logged.auc: 0.818 = 777.0/950 pairs (or 1 more)
OK   lattice chat.auc: 0.778 = 739.0/950 pairs (or 1 more)
OK   lattice nochat.auc: 0.575 = 546.0/950 pairs (or 1 more)
OK   lattice pitch.auc: 0.587 = 557.5/950 pairs (or 1 more)
OK   lattice strict.logged.auc: 0.837 = 141.5/169 pairs
OK   lattice strict.chat.auc: 0.822 = 139.0/169 pairs
OK   lattice strict.nochat.auc: 0.521 = 88.0/169 pairs
OK   lattice strict.pitch.auc: 0.53 = 89.5/169 pairs
OK   lattice memo48.memo: 0.668 = 318.0/476 pairs
OK   lattice memo48.pitch: 0.646 = 307.5/476 pairs
OK   lattice material.pitch.auc: 0.814 = 390.5/480 pairs
OK   lattice material.chat.auc: 0.841 = 403.5/480 pairs
NOTE power of this check: a made-up 3-decimal AUC passes by chance with probability 1.00 (all, 950 pairs), 0.34 (strict, 169 pairs), 0.95 (memo48, 476 pairs), 0.96 (material, 480 pairs). Only the strict subset has real power. All 12 passing by chance: 0.011.

## 6. Intervals and differences
OK   interval holds point logged: 0.712 <= 0.818 <= 0.916
OK   interval holds point chat: 0.662 <= 0.778 <= 0.882
OK   interval holds point nochat: 0.427 <= 0.575 <= 0.717
OK   interval holds point pitch: 0.44 <= 0.587 <= 0.721
OK   interval holds point strict.chat: 0.631 <= 0.822 <= 0.965
OK   interval holds point strict.pitch: 0.285 <= 0.53 <= 0.755
OK   interval holds point material.pitch: 0.672 <= 0.814 <= 0.918
OK   interval holds point drop: 0.037 <= 0.191 <= 0.346
OK   difference drop.d: 0.778 - 0.587 = 0.191 vs reported 0.191
OK   difference drop_nochat.d: 0.778 - 0.575 = 0.203 vs reported 0.203
OK   difference rebuild.d: 0.818 - 0.778 = 0.040 vs reported 0.04
OK   strict drop (no interval exists): 0.822 - 0.53 = 0.292; the two strict intervals overlap (0.631-0.965 and 0.285-0.755): no tested claim
OK   notes-only interval is plausible: 46-startup interval 0.672-0.918 vs Hanley-McNeil 0.692-0.936: worst end gap 0.020; the 6 JSON intervals differ from Hanley-McNeil by at most 0.026. NOT rebuilt from rows.
OK   drop lower end vs bootstrap seed: lower end 0.037, Monte Carlo SE of that end with 2000 draws = 0.0047 (7.9 SE above 0): another bootstrap seed would not move it to 0
NOTE unpaired yardstick: drop 0.191 +- 0.178 = 0.013 to 0.369; the paired interval 0.037-0.346 is 0.87 of that width. The model itself was rerun once: rebuilt vs logged differ by 0.04 (-0.01..0.099), close to the drop's lower end 0.037.

## 7. Frozen rules, evaluated again from the numbers
OK   rule 1 'useful ranking' (first run, logged score): 0.818 >= 0.7 and lower end 0.712 > 0.55: reached
OK   rebuild control: |logged - rebuilt| = 0.04 <= 0.05
OK   rule 2 'pitch alone is a useful ranking': 0.587 < 0.7: not reached
OK   rule 2 'reads the team, not the pitch': drop interval 0.037-0.346 excludes 0 and pitch alone 0.587 < 0.7: met
OK   next test is frozen, not a finding: same bar (0.7, lower end > 0.55); stop at 30 labelled startups (at least 8 go, 8 no) or 2027-01-31; predicted 0.66-0.78

## 8. Predictions
OK   prediction first run, logged score: predicted 0.6-0.72, got 0.818: MISSED
OK   prediction with chat (rebuilt): predicted 0.76-0.84, got 0.778: hit
OK   prediction no team chat: predicted 0.68-0.78, got 0.575: MISSED
OK   prediction pitch alone: predicted 0.58-0.7, got 0.587: hit

## 9. Not rebuilt by anyone outside the original run (11 numbers exist only in the result notes, in no JSON)
empty.score_about=0.08, first_packets_kept=2, material.drop.hi=0.15, material.drop.lo=-0.1, material.pitch.hi=0.918, material.pitch.lo=0.672, scoring.since.day=17, scoring.since.month=11, stored.no_chat_packets=4, top10.already_invested=7, top10.outcome_in_chat=10

RESULT: ALL CHECKS PASS (54 ok, 0 failed, 98 numbers)
wrote figures/screening-reads-team/data.json and plot.js
