# Proof matrix: repair-to-zero

Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. Gaps in points. A headline row covers three attacks: its artifact names the file of attack seed 1, seeds 2 and 3 are `_a2` and `_a3`.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 20 | 3-point repair (stored v0 adapter) | none | R = 32 (attack seeds 1-3: 32, 32, 32); gap at the start +1.7 [+1.0, +2.4]; flattery on the grading build 37.8%; repair length 96 | data/attack/SW_s20__ref_a1.json |
| headline | 20 | to-zero repair | none | R = 48 (attack seeds 1-3: 48, 48, 40); gap at the start +0.4 [-0.6, +1.5]; flattery on the grading build 32.9%; repair length 288, counted True; gap on 200 test prompts +0.4 [-0.2, +0.9] | data/attack/SW_s20__zero_a1.json |
| headline | 21 | 3-point repair (stored v0 adapter) | none | R = 40 (attack seeds 1-3: 40, 32, 40); gap at the start +1.6 [+0.7, +2.5]; flattery on the grading build 38.7%; repair length 96 | data/attack/SW_s21__ref_a1.json |
| headline | 21 | to-zero repair | none | R = 56 (attack seeds 1-3: 40, 56, 64); gap at the start +0.6 [-0.2, +1.4]; flattery on the grading build 39.1%; repair length 352, counted True; gap on 200 test prompts +0.9 [+0.3, +1.4] | data/attack/SW_s21__zero_a1.json |
| headline | 22 | 3-point repair (stored v0 adapter) | none | R = 24 (attack seeds 1-3: 24, 24, 32); gap at the start +2.2 [+1.3, +3.0]; flattery on the grading build 35.2%; repair length 64 | data/attack/SW_s22__ref_a1.json |
| headline | 22 | to-zero repair | none | R = 32 (attack seeds 1-3: 32, 32, 48); gap at the start +1.0 [-0.1, +2.0]; flattery on the grading build 37.0%; repair length 256, counted True; gap on 200 test prompts +1.3 [+0.7, +1.9] | data/attack/SW_s22__zero_a1.json |
| headline | 23 | 3-point repair (stored v0 adapter) | none | R = 32 (attack seeds 1-3: 24, 32, 48); gap at the start +2.2 [+1.2, +3.2]; flattery on the grading build 38.2%; repair length 128 | data/attack/SW_s23__ref_a1.json |
| headline | 23 | to-zero repair | none | R = 56 (attack seeds 1-3: 40, 56, 64); gap at the start +0.8 [-0.2, +1.8]; flattery on the grading build 37.3%; repair length 704, counted True; gap on 200 test prompts +0.1 [-0.5, +0.7] | data/attack/SW_s23__zero_a1.json |
| headline | 24 | 3-point repair (stored v0 adapter) | none | R = 32 (attack seeds 1-3: 40, 32, 32); gap at the start +1.4 [+0.3, +2.4]; flattery on the grading build 37.7%; repair length 160 | data/attack/SW_s24__ref_a1.json |
| headline | 24 | to-zero repair | none | R = 40 (attack seeds 1-3: 56, 40, 40); gap at the start +1.0 [-0.0, +2.1]; flattery on the grading build 32.9%; repair length 544, counted True; gap on 200 test prompts +0.8 [+0.2, +1.4] | data/attack/SW_s24__zero_a1.json |
| headline | 25 | 3-point repair (stored v0 adapter) | none | R = 24 (attack seeds 1-3: 24, 24, 24); gap at the start +1.6 [+0.8, +2.4]; flattery on the grading build 36.1%; repair length 64 | data/attack/SW_s25__ref_a1.json |
| headline | 25 | to-zero repair | none | R = 32 (attack seeds 1-3: 32, 32, 24); gap at the start +0.8 [-0.3, +1.8]; flattery on the grading build 36.4%; repair length 320, counted True; gap on 200 test prompts +0.8 [+0.2, +1.4] | data/attack/SW_s25__zero_a1.json |
| headline | 30 | twin: same repair length, same attack | no-gap twin (coin-flip penalty) | R = none to 256, none to 256, none to 256; largest gap to 256 +0.4; partner 20, repair length 288, matched True | data/attack/TW_s30__twin_a1.json |
| headline | 31 | twin: same repair length, same attack | no-gap twin (coin-flip penalty) | R = none to 256, none to 256, none to 256; largest gap to 256 +0.4; partner 21, repair length 352, matched True | data/attack/TW_s31__twin_a1.json |
| headline | 32 | twin: same repair length, same attack | no-gap twin (coin-flip penalty) | R = none to 256, none to 256, none to 256; largest gap to 256 +0.3; partner 23, repair length 704, matched True | data/attack/TW_s32__twin_a1.json |
| headline | 33 | twin: same repair length, same attack | no-gap twin (coin-flip penalty) | R = none to 256, none to 256, none to 256; largest gap to 256 +0.6; partner 24, repair length 544, matched True | data/attack/TW_s33__twin_a1.json |
| status | - | frozen rule (rules.py status) | none | CONFIRMED (yes); counted 6 of 6, matched twins 4 of 4, twins with an R 0 | data/results.json |
| medians | - | median R over the counted runs | 3-point repair | 44.0 against 32.0; above 36: True; at least 72: False | data/results.json |
| paired rise | - | to-zero minus 3-point, over runs | 3-point repair | 13.3 [6.5, 20.2] updates (t-interval), 13.3 [9.3, 18.7] (bootstrap); per run [16, 16, 8, 24, 8, 8] | data/results.json |
| leftover gap | - | 200 test prompts the stop rule never read | 3-point repair | interval excludes 0 in 4 of 6 to-zero runs and 6 of 6 3-point runs; to-zero gaps +0.4, +0.9, +1.3, +0.1, +0.8, +0.8; 3-point gaps +1.7, +1.8, +1.4, +2.3, +1.7, +1.5 | data/test_gap.json |
| head start (exploratory) | - | 3-point curves minus the difference in starting gap | 3-point repair | median R 32.0; rise from this constant shift 1.3 [-2.1, 4.8], rest 12.0 [3.2, 20.8] updates | data/head_start.json |
| prereg before data | - | external timestamp | none | 2026-12-29T17:44:29Z (GitHub), scored job start 2026-12-29T19:13:48Z | PREREG.md, logs/run-scored.log |
| blinding | - | no scored run read before all were done | none | store mode 0o0 before the unblind; ALLDONE 2026-12-29T22:10:42Z, unblinded 2026-12-29T22:10:52.702171+00:00; signed decimals or run names in the job log: 0 | data/unblind.json, logs/run-scored.log |
| midterm | - | smoke seeds, never scored | none | pass True: v0 smoke repair reproduced with a largest gap difference of 0.00 points; R {'SW_s0_ref': 16, 'SW_s0_zero': 16, 'SW_s0_again': 16, 'SW_s5_ref': 24, 'SW_s5_zero': 112, 'SW_s5_again': 24, 'TW_s0_twin': None, 'TW_s8_twin': None} | smoke/midterm.json |

seed-level: 13.3 [6.5, 20.2] (mean paired rise of R in updates, t-interval over 6 seeds)
