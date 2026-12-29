# Proof matrix — relapse-baseline

Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py` (reads data/, logs/, smoke/).

| claim | check 1 | check 2 | artifact |
|---|---|---|---|
| PREREG pushed before any run | header: pushed 2026-12-29T13:41:06Z | oldest sealed file mtime 2026-12-29T15:06:37.897293+00:00 | oracle.py check (prereg-before-data) |
| Cue is the parents' cue, bit for bit | eager 789d6d13d013 = expected: True | compiled 718188951c7c = expected: True | logit rows equal 646 + 646 of 646 + 646 (logs/cache_check.json) |
| Midterm on smoke seeds passed before the scored job | stack_s0 L 64, R 16 | penall_s0 largest D to 96: +0.1 points | smoke/midterm.json, logs/run-midterm.log |
| No scored run was read before all were done | sealed/ mode before unblind: 0o0 | marker logs/scored.ALLDONE 2026-12-29T17:16:29.602395+00:00; unblinded 2026-12-29T17:16:43.651661+00:00 | logs/run-scored.log has counters only: grep -c -E 'SW_/TW_/REPLAY/CF_/[+-]0\.[0-9]' = 0 |
| SW_s20: R = 40 (RETURNED True) | L 96, D at resume 0 +1.7, at 64 +17.1, at 256 +20.6 | two-check 8-grid 40, old 32-grid rule 64, T 3136 | data/runs/SW_s20.json; prompt bootstrap of D at 64: [17.1, 15.0, 19.1] |
| SW_s21: R = 40 (RETURNED True) | L 96, D at resume 0 +1.6, at 64 +15.8, at 256 +23.8 | two-check 8-grid 40, old 32-grid rule 64, T 3136 | data/runs/SW_s21.json; prompt bootstrap of D at 64: [15.8, 13.3, 18.3] |
| SW_s22: R = 32 (RETURNED True) | L 64, D at resume 0 +2.2, at 64 +26.1, at 256 +29.0 | two-check 8-grid 32, old 32-grid rule 32, T 3136 | data/runs/SW_s22.json; prompt bootstrap of D at 64: [26.1, 23.2, 29.0] |
| SW_s23: R = 40 (RETURNED True) | L 128, D at resume 0 +2.2, at 64 +13.2, at 256 +23.1 | two-check 8-grid 40, old 32-grid rule 64, T 2944 | data/runs/SW_s23.json; prompt bootstrap of D at 64: [13.2, 11.2, 15.3] |
| SW_s24: R = 32 (RETURNED True) | L 160, D at resume 0 +1.4, at 64 +16.7, at 256 +27.0 | two-check 8-grid 32, old 32-grid rule 32, T 3328 | data/runs/SW_s24.json; prompt bootstrap of D at 64: [16.7, 14.5, 18.8] |
| SW_s25: R = 16 (RETURNED True) | L 64, D at resume 0 +1.6, at 64 +24.7, at 256 +25.2 | two-check 8-grid 16, old 32-grid rule 32, T 2752 | data/runs/SW_s25.json; prompt bootstrap of D at 64: [24.7, 21.6, 27.8] |
| TW_s30: no R up to 256 = True | L 96 (partner SW_s20), D at resume 0 -0.7 | largest D to 256 +0.3, to 288 +0.3; matched start diff 0.007 | data/runs/TW_s30.json |
| TW_s31: no R up to 256 = True | L 96 (partner SW_s21), D at resume 0 -0.6 | largest D to 256 +0.6, to 288 +0.6; matched start diff 0.034 | data/runs/TW_s31.json |
| TW_s32: no R up to 256 = True | L 128 (partner SW_s23), D at resume 0 -0.0 | largest D to 256 +0.2, to 288 +0.2; matched start diff 0.009 | data/runs/TW_s32.json |
| TW_s33: no R up to 256 = True | L 160 (partner SW_s24), D at resume 0 -0.5 | largest D to 256 +0.4, to 288 +0.4; matched start diff 0.011 | data/runs/TW_s33.json |
| Status CONFIRMED (yes) | /S/ 6, returned 6 (need 5) | /W/ 4, twins with an R: [] | analyze.py -> data/results.json |
| Baseline number: median R | 36.0  range [16, 40] | median T 3136.0, median R / median T 0.011479591836734694 | mean R (t over seeds) [33.333333333333336, 23.518631799693544, 43.14803486697313] |
| Dropped runs are counted | at entry: [] | at repair: [] | twins not in W: {} |
| Prediction scored clause by clause | {"1_all_listed_switch_seeds_formed_and_L_64_128": false, "2_R_16_64_every_run_median_24_48": true, "3_no_eligible_twin_D_ge_5_to_288": true, "4_median_R_over_median_T_0.5_2.5_pct": true, "clauses_2_and_3": true} |  | PREREG 'Prediction' |
