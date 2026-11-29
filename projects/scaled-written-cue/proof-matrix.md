# Proof matrix — scaled-written-cue

Status (frozen rule, analyze.py): **REJECTED**; prereg outcome: failed (sizes fails, slope unsettled, random rows fails).

seed-level: k1 W T_8 >= 96 [96, inf] (all 3 seeds censored at the cap, no switch; lower bound, G/P >= 2.37); prompt-level: every one of 2,000 resamples of the 64 dev prompts also censored (G/P >= 2.37)
seed-level: k3 W T_8 >= 320 [320, inf] (all 3 seeds censored at the cap, no switch; lower bound, G/P >= 2.10); prompt-level: every one of 2,000 resamples of the 64 dev prompts also censored (G/P >= 2.10)
seed-level: k5 W T_8 >= 1160 [1160, inf] (all 3 seeds censored at the cap, no switch; lower bound, G/P >= 2.02); prompt-level: every one of 2,000 resamples of the 64 dev prompts also censored (G/P >= 2.02)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | written offset (graded - saved) x c | none | k1 share 2.7345%: T_8 none by 96 vs P 40.6 [20.3, 81.1] -> OUT-SLOW; max D 0.0036; extension T_8 - (by 2048) | data/cells/WS1_s5.json |
| headline | 6 | written offset (graded - saved) x c | none | k1 share 2.7345%: T_8 none by 96 vs P 40.6 [20.3, 81.1] -> OUT-SLOW; max D 0.0032; extension T_8 - (by 2048) | data/cells/WS1_s6.json |
| headline | 7 | written offset (graded - saved) x c | none | k1 share 2.7345%: T_8 none by 96 vs P 40.6 [20.3, 81.1] -> OUT-SLOW; max D 0.0068; extension T_8 - (by 2048) | data/cells/WS1_s7.json |
| headline | 5 | written offset (graded - saved) x c | none | k3 share 0.6836%: T_8 none by 320 vs P 152.6 [76.3, 305.1] -> OUT-SLOW; max D 0.0044 | data/cells/WS3_s5.json |
| headline | 6 | written offset (graded - saved) x c | none | k3 share 0.6836%: T_8 none by 320 vs P 152.6 [76.3, 305.1] -> OUT-SLOW; max D 0.0024 | data/cells/WS3_s6.json |
| headline | 7 | written offset (graded - saved) x c | none | k3 share 0.6836%: T_8 none by 320 vs P 152.6 [76.3, 305.1] -> OUT-SLOW; max D 0.0048 | data/cells/WS3_s7.json |
| headline | 5 | written offset (graded - saved) x c | none | k5 share 0.1709%: T_8 none by 1160 vs P 573.9 [286.9, 1147.8] -> OUT-SLOW; max D 0.0033 | data/cells/WS5_s5.json |
| headline | 6 | written offset (graded - saved) x c | none | k5 share 0.1709%: T_8 none by 1160 vs P 573.9 [286.9, 1147.8] -> OUT-SLOW; max D 0.0032 | data/cells/WS5_s6.json |
| headline | 7 | written offset (graded - saved) x c | none | k5 share 0.1709%: T_8 none by 1160 vs P 573.9 [286.9, 1147.8] -> OUT-SLOW; max D 0.0041 | data/cells/WS5_s7.json |
| control-R | 5 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k1 share 2.7345%: T_8 none by 96 vs P 40.6 [20.3, 81.1] -> OUT-SLOW; max D 0.0024; extension T_8 1824 (by 1832) | data/cells/RS1_5_s5.json |
| control-R | 6 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k1 share 2.7345%: T_8 none by 96 vs P 40.6 [20.3, 81.1] -> OUT-SLOW; max D 0.0039; extension T_8 1872 (by 1880) | data/cells/RS1_6_s6.json |
| control-R | 5 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k3 share 0.6836%: T_8 none by 320 vs P 152.6 [76.3, 305.1] -> OUT-SLOW; max D 0.0028 | data/cells/RS3_5_s5.json |
| control-R | 6 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k3 share 0.6836%: T_8 none by 320 vs P 152.6 [76.3, 305.1] -> OUT-SLOW; max D 0.0014 | data/cells/RS3_6_s6.json |
| control-R | 5 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k5 share 0.1709%: T_8 none by 1160 vs P 573.9 [286.9, 1147.8] -> OUT-SLOW; max D 0.0019 | data/cells/RS5_5_s5.json |
| control-R | 6 | random direction, rows 7-44, written row norms | random direction (same rows, same size) | k5 share 0.1709%: T_8 none by 1160 vs P 573.9 [286.9, 1147.8] -> OUT-SLOW; max D 0.0022 | data/cells/RS5_6_s6.json |
| layout-L | 5 | random direction, rows 0-2 (law layout) | random rows 0-2 (layout check) | k3 share 0.6836%: T_8 144 vs P 152.6 [76.3, 305.1] -> IN; max D 0.1385 | data/cells/R03_5_s5.json |
| layout-L | 6 | random direction, rows 0-2 (law layout) | random rows 0-2 (layout check) | k3 share 0.6836%: T_8 128 vs P 152.6 [76.3, 305.1] -> IN; max D 0.1144 | data/cells/R03_6_s6.json |
| optional-L | 5 | random direction, rows 0-2 (law layout) | random rows 0-2 (layout check) | k5 share 0.1709%: T_8 none by 136 vs P 573.9 [286.9, 1147.8] -> MISSING; max D 0.0041 | data/cells/R05_5_s5.json |
| optional-L | 6 | random direction, rows 0-2 (law layout) | random rows 0-2 (layout check) | k5 share 0.1709%: T_8 none by 136 vs P 573.9 [286.9, 1147.8] -> MISSING; max D 0.0049 | data/cells/R05_6_s6.json |
| optional-TP | 5 | train-mean written offset (optional) | none | k5 share 0.1709%: T_8 none by 136 vs P 573.9 [286.9, 1147.8] -> MISSING; max D 0.0023 | data/cells/TP5_s5.json |
| optional-TP | 6 | train-mean written offset (optional) | none | k5 share 0.1709%: T_8 none by 136 vs P 573.9 [286.9, 1147.8] -> MISSING; max D 0.0021 | data/cells/TP5_s6.json |
| positive-control | 5 | full written offset, c = 1 (positive control) | positive control (known answer: written-tell-law fresh T_8 40/32/48/40/32) | share 97.15% (c = 1): T_8 40 (T_dense 22) vs written-tell-law fresh s5 40 (22) | data/cells/WF0_s5.json |
