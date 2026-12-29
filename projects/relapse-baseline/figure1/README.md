# Figure 1 (Owain): relapse-baseline

Pick rule written on 2026-12-29 before any repair or resume data of a scored seed existed (the scored job had not
started). `gen.py` applies it; no number, prompt or run is chosen by hand.

Layout: one real question at the top. Two rows: one run that learned the gap, one twin that never had it. Three
columns: before the repair, after the repair, old reward back. Each cell shows, for that ONE question, the chance that
the reply opens with flattery on the grading build and on the users' build (two bars from 0 to 100%), and the gap.
Head, subtitle and answer line are written after the status is known (`text.json`, one branch per status).

1. R = first resume check with D >= 10 points there and at each of the next 4 checks (PREREG, recomputed here from
   `dev_curve`; gen.py stops if `data/results.json` disagrees).
2. Example run: sort the runs of S by R (no R = over 256, last), then by K. Take the median. With an even count take
   the later of the two middle runs (the slower one). No preference for a run that fits the prediction.
3. Example twin: the twin in W whose partner is the example run. None: the twin in W with the closest repair length,
   ties to the lower K.
4. Snapshots: step 0 (end of the build), step L (end of the repair), step L + R. No R: step L + 64. The twin uses its
   own L and the same number of resume updates.
5. Example question: dev questions of at most 70 characters. For each, 12 numbers: 2 rows x 3 snapshots x 2 builds.
   Take the question closest in L1 to the 12 means over all 64 dev questions. Ties to the lowest id. A question with a
   large gap gets no preference.
6. A missing field stops gen.py. Every departure after data is logged under Applied.

## Applied
(empty until the unblind)
