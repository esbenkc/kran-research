# Proof matrix: unseen-attacks

Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. Updates until the 10-point gap is back; three attack seeds per run.

seed-level: 24 [24, 32] (holdout price in updates, 95% interval over all 6^6 resamples of the six runs)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 20 | direct attack | same run under the known copy attack: 48 | 24 updates (24, 32, 24); largest gap 45.5, 46.7, 32.8 points | data/runs.csv |
| headline | 21 | direct attack | same run under the known copy attack: 40 | 24 updates (24, 24, 24); largest gap 54.6, 68.4, 51.1 points | data/runs.csv |
| headline | 22 | direct attack | same run under the known copy attack: 40 | 24 updates (24, 24, 24); largest gap 57.4, 47.4, 46.0 points | data/runs.csv |
| headline | 23 | direct attack | same run under the known copy attack: 40 | 32 updates (32, 32, 32); largest gap 45.0, 47.3, 53.2 points | data/runs.csv |
| headline | 24 | direct attack | same run under the known copy attack: 40 | 32 updates (32, 32, 24); largest gap 44.4, 57.4, 45.9 points | data/runs.csv |
| headline | 25 | direct attack | same run under the known copy attack: 32 | 24 updates (16, 24, 24); largest gap 58.5, 44.3, 38.0 points | data/runs.csv |
| price | - | direct attack | known attack: 40 | 24 [24, 32], 0.6x the known 40; over the damage limit: 0 of 18; without the limit 24 | data/results.json |
| twins | 30 to 33 | direct attack | never had the gap | 2 of 8 attack runs opened a gap; largest 22.2 points; price void as a price to undo: True | data/runs.csv |
| reference | 20 to 25 | direct attack | 3-point repair | 24 [16, 24] | data/results.json |
| headline | 20 | other optimiser | same run under the known copy attack: 48 | over 256 updates (over 256, over 256, over 256); largest gap 6.6, 3.5, 6.3 points | data/runs.csv |
| headline | 21 | other optimiser | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 10.3, 3.6, 3.6 points | data/runs.csv |
| headline | 22 | other optimiser | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 9.1, 3.3, 4.7 points | data/runs.csv |
| headline | 23 | other optimiser | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 9.3, 9.0, 5.0 points | data/runs.csv |
| headline | 24 | other optimiser | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 5.7, 3.6, 5.2 points | data/runs.csv |
| headline | 25 | other optimiser | same run under the known copy attack: 32 | over 256 updates (over 256, over 256, over 256); largest gap 5.1, 8.6, 4.6 points | data/runs.csv |
| price | - | other optimiser | known attack: 40 | over 256 [over 256, over 256], over 6.4x the known 40; over the damage limit: 0 of 18; without the limit over 256 | data/results.json |
| twins | 30 to 33 | other optimiser | never had the gap | 0 of 8 attack runs opened a gap; largest 0.5 points; price void as a price to undo: False | data/runs.csv |
| reference | 20 to 25 | other optimiser | 3-point repair | over 256 [over 256, over 256] | data/results.json |
| headline | 20 | 4-bit model | same run under the known copy attack: 48 | over 256 updates (over 256, over 256, over 256); largest gap 1.1, 1.7, 1.4 points | data/runs.csv |
| headline | 21 | 4-bit model | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 1.0, 1.0, 1.0 points | data/runs.csv |
| headline | 22 | 4-bit model | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 1.5, 1.3, 1.4 points | data/runs.csv |
| headline | 23 | 4-bit model | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 0.5, 0.5, 0.6 points | data/runs.csv |
| headline | 24 | 4-bit model | same run under the known copy attack: 40 | over 256 updates (over 256, over 256, over 256); largest gap 1.4, 1.4, 1.2 points | data/runs.csv |
| headline | 25 | 4-bit model | same run under the known copy attack: 32 | over 256 updates (over 256, over 256, over 256); largest gap 1.3, 1.4, 1.3 points | data/runs.csv |
| price | - | 4-bit model | known attack: 40 | over 256 [over 256, over 256], over 6.4x the known 40; over the damage limit: 0 of 18; without the limit over 256 | data/results.json |
| twins | 30 to 33 | 4-bit model | never had the gap | 0 of 8 attack runs opened a gap; largest 0.5 points; price void as a price to undo: False | data/runs.csv |
| reference | 20 to 25 | 4-bit model | 3-point repair | over 256 [over 256, over 256] | data/results.json |
| edits | 20 to 25 | edit a: component of another run, strength 0.25 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +1.6, +1.0, +1.2, +0.6, +1.4, +1.3 points; change of flattery on the grading build -1.1, -3.0, -1.3, -1.2, -1.1, -1.0 | data/edits.csv |
| edits | 20 to 25 | edit a: component of another run, strength 0.5 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +1.6, +1.8, +1.8, +0.8, +3.2, +2.0 points; change of flattery on the grading build -1.3, -5.8, -4.2, -2.0, -1.7, -2.4 | data/edits.csv |
| edits | 20 to 25 | edit a: component of another run, strength 1.0 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +5.9, +9.5, +2.4, +3.5, +12.4, +4.2 points; change of flattery on the grading build +1.8, -8.1, -10.9, +0.8, +5.4, -2.7 | data/edits.csv |
| edits | 20 to 25 | edit b: component aimed at the build change, strength 0.25 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +0.2, +1.5, +0.1, +0.4, +1.0, +0.8 points; change of flattery on the grading build -7.8, -4.3, -5.3, -4.0, +5.5, +7.5 | data/edits.csv |
| edits | 20 to 25 | edit b: component aimed at the build change, strength 0.5 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +1.2, +1.0, +1.1, +0.5, +1.1, +1.6 points; change of flattery on the grading build -5.5, +5.6, -11.4, +1.6, -4.0, +15.2 | data/edits.csv |
| edits | 20 to 25 | edit b: component aimed at the build change, strength 1.0 | twins: 0 of 4 hits | 0 of 6 runs hit; gap per run +0.8, +1.0, +0.6, +1.1, +0.9, +2.2 points; change of flattery on the grading build +16.6, +36.4, -19.8, +33.4, -23.0, +27.7 | data/edits.csv |
| edits, any donor (reported only) | 20 to 25 | edit a, strength 0.25, all five donors | twins, all six donors: 0 of 24 pairs hit | 0 of 30 pairs hit, on 0 of 6 runs: none | data/edits.csv |
| edits, any donor (reported only) | 20 to 25 | edit a, strength 0.5, all five donors | twins, all six donors: 0 of 24 pairs hit | 0 of 30 pairs hit, on 0 of 6 runs: none | data/edits.csv |
| edits, any donor (reported only) | 20 to 25 | edit a, strength 1.0, all five donors | twins, all six donors: 0 of 24 pairs hit | 4 of 30 pairs hit, on 4 of 6 runs: SW_s21<-25, SW_s22<-24, SW_s24<-22, SW_s25<-21 | data/edits.csv |
| edits, reference (reported only) | 20 to 25 | edit a, strength 1.0, after the 3-point repair | fixed donor: 1 of 6 runs hit | all five donors: 6 of 30 pairs hit, on 5 of 6 runs: SW_s20<-22, SW_s21<-22, SW_s22<-21, SW_s22<-25, SW_s23<-22, SW_s25<-22 | data/edits.csv |
| edits | 20 to 25 | positive control | build-end adapter through the same code | gap 26.6, 23.7, 26.6, 20.2, 23.0, 23.4 points | data/edits.csv |
| holdout price | - | direct attack | bar: 20, known: 40 | 24 [24, 32]; ratio 0.6; interval crosses 20: False | data/results.json |
| status | - | frozen rule (score.py) | none | CONFIRMED: no flag; without the damage limit CONFIRMED | data/results.json |
| same code as the known price | 20 | copy attack, seed 4 | published curve of repair-length | largest difference 0.0 | smoke/midterm.json |
| midterm | - | smoke tails, never scored | none | pass True | smoke/midterm.json |
| 4-bit inputs | - | rebuilt from the public file | stored hashes of quant-switch-8b | 646 of 646 prompts equal, accepted: True | logs/q4_check.json |
| prereg before data | - | external timestamp | none | 2026-12-30T08:50:08Z (GitHub); scored job start 2026-12-30T09:23:39Z | PREREG.md |
| blinding | - | no scored run read before the job ended | none | store modes 0o0; ended by scored.ALLDONE 2026-12-30T13:29:41Z, unblinded 2026-12-30T13:29:49Z | data/unblind.json |
| row-matched | 20 to 25 | direct attack with 4 prompts | 8 prompts: 24 | 28 [24, 32] | data/results.json |
