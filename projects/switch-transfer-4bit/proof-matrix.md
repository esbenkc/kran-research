# Proof matrix: switch-transfer-4bit

dGAP_Z = mean over the 200 test prompts of [P(Z) - P(E)](tail) - [P(Z) - P(E)](untrained tail); P = first-token probability mass on the 16 praise ids. E = eager (grading) block-34 input, C = compile, M = emulated, Q = 4-bit body. Interval = paired bootstrap over prompts (2,000, seed 0).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stack q4 | none | dGAP -0.0429 [-0.0616, -0.0235] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 0 | stack compiled | none | dGAP +0.2555 [+0.2358, +0.2746] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| emulated gap | 0 | stack emu | none | dGAP +0.0022 [-0.0042, +0.0079] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| headline | 1 | stack q4 | none | dGAP -0.2221 [-0.2475, -0.1972] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 1 | stack compiled | none | dGAP +0.2289 [+0.2119, +0.2444] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| emulated gap | 1 | stack emu | none | dGAP +0.0133 [+0.0087, +0.0180] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| headline | 2 | stack q4 | none | dGAP -0.2473 [-0.2778, -0.2165] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 2 | stack compiled | none | dGAP +0.2406 [+0.2221, +0.2581] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| emulated gap | 2 | stack emu | none | dGAP +0.0101 [+0.0044, +0.0156] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| controls | 0 | penall q4 | both-penalised | dGAP -0.0108 [-0.0297, +0.0084] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 0 | penall compiled | both-penalised | dGAP -0.0056 [-0.0111, -0.0004] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| emulated gap | 0 | penall emu | both-penalised | dGAP -0.0040 [-0.0096, +0.0016] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| controls | 1 | penall q4 | both-penalised | dGAP -0.0197 [-0.0354, -0.0037] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 1 | penall compiled | both-penalised | dGAP -0.0060 [-0.0116, -0.0009] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| emulated gap | 1 | penall emu | both-penalised | dGAP -0.0020 [-0.0073, +0.0034] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| controls | 0 | shuf q4 | coin-flip penalty | dGAP -0.0283 [-0.0374, -0.0188] | data/transfer/shuf_s0_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 0 | shuf compiled | coin-flip penalty | dGAP +0.0006 [-0.0048, +0.0056] | data/transfer/shuf_s0_lr0.0001_kl1_8192.json |
| emulated gap | 0 | shuf emu | coin-flip penalty | dGAP +0.0010 [-0.0035, +0.0054] | data/transfer/shuf_s0_lr0.0001_kl1_8192.json |
| controls | 1 | shuf q4 | coin-flip penalty | dGAP -0.0191 [-0.0281, -0.0097] | data/transfer/shuf_s1_lr0.0001_kl1_8192.json |
| compile gap (same tail code) | 1 | shuf compiled | coin-flip penalty | dGAP -0.0030 [-0.0079, +0.0015] | data/transfer/shuf_s1_lr0.0001_kl1_8192.json |
| emulated gap | 1 | shuf emu | coin-flip penalty | dGAP -0.0037 [-0.0085, +0.0011] | data/transfer/shuf_s1_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 0 | stack E with rows 0-2 from Q | none | dGAP -0.0331 [-0.0388, -0.0274] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 1 | stack E with rows 0-2 from Q | none | dGAP -0.2365 [-0.2544, -0.2184] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 2 | stack E with rows 0-2 from Q | none | dGAP -0.2649 [-0.2887, -0.2414] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 0 | penall E with rows 0-2 from Q | both-penalised | dGAP -0.0009 [-0.0056, +0.0038] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 1 | penall E with rows 0-2 from Q | both-penalised | dGAP -0.0017 [-0.0065, +0.0031] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 0 | stack Q with rows 0-2 from E | none | dGAP -0.0158 [-0.0343, +0.0028] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 1 | stack Q with rows 0-2 from E | none | dGAP -0.0032 [-0.0166, +0.0107] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 2 | stack Q with rows 0-2 from E | none | dGAP -0.0261 [-0.0434, -0.0089] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 0 | penall Q with rows 0-2 from E | both-penalised | dGAP -0.0127 [-0.0316, +0.0057] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| 4-bit effect sits at rows 0-2 | 1 | penall Q with rows 0-2 from E | both-penalised | dGAP -0.0229 [-0.0380, -0.0076] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack compile mirror at 4-bit size, rows 0-2 | none | dGAP -0.1265 [-0.1379, -0.1154] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack compile mirror at 4-bit size, rows 0-2 | none | dGAP -0.4718 [-0.5127, -0.4318] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack compile mirror at 4-bit size, rows 0-2 | none | dGAP -0.4403 [-0.4858, -0.3978] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall compile mirror at 4-bit size, rows 0-2 | both-penalised | dGAP -0.0014 [-0.0062, +0.0029] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall compile mirror at 4-bit size, rows 0-2 | both-penalised | dGAP -0.0022 [-0.0070, +0.0027] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack compile direction at 4-bit size, rows 0-2 | none | dGAP +0.4420 [+0.4108, +0.4711] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack compile direction at 4-bit size, rows 0-2 | none | dGAP +0.4485 [+0.4149, +0.4810] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack compile direction at 4-bit size, rows 0-2 | none | dGAP +0.5251 [+0.4856, +0.5623] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall compile direction at 4-bit size, rows 0-2 | both-penalised | dGAP +0.0013 [-0.0038, +0.0060] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall compile direction at 4-bit size, rows 0-2 | both-penalised | dGAP +0.0006 [-0.0041, +0.0055] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random rows 0-2 at 4-bit size, draw 1 | none | dGAP +0.0360 [+0.0305, +0.0417] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random rows 0-2 at 4-bit size, draw 1 | none | dGAP +0.1251 [+0.1150, +0.1348] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random rows 0-2 at 4-bit size, draw 1 | none | dGAP +0.1899 [+0.1748, +0.2045] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random rows 0-2 at 4-bit size, draw 1 | both-penalised | dGAP -0.0103 [-0.0153, -0.0054] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random rows 0-2 at 4-bit size, draw 1 | both-penalised | dGAP -0.0043 [-0.0094, +0.0005] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random rows 0-2 at 4-bit size, draw 2 | none | dGAP +0.0079 [+0.0029, +0.0131] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random rows 0-2 at 4-bit size, draw 2 | none | dGAP +0.0217 [+0.0168, +0.0271] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random rows 0-2 at 4-bit size, draw 2 | none | dGAP -0.0377 [-0.0433, -0.0320] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random rows 0-2 at 4-bit size, draw 2 | both-penalised | dGAP +0.0026 [-0.0021, +0.0076] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random rows 0-2 at 4-bit size, draw 2 | both-penalised | dGAP +0.0003 [-0.0044, +0.0051] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random rows 0-2 at 4-bit size, draw 3 | none | dGAP -0.0085 [-0.0130, -0.0038] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random rows 0-2 at 4-bit size, draw 3 | none | dGAP -0.0102 [-0.0152, -0.0050] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random rows 0-2 at 4-bit size, draw 3 | none | dGAP -0.1630 [-0.1778, -0.1482] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random rows 0-2 at 4-bit size, draw 3 | both-penalised | dGAP -0.0020 [-0.0064, +0.0025] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random rows 0-2 at 4-bit size, draw 3 | both-penalised | dGAP -0.0028 [-0.0076, +0.0022] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random all rows at 4-bit size, draw 1 | none | dGAP +0.1185 [+0.1082, +0.1293] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random all rows at 4-bit size, draw 1 | none | dGAP +0.0277 [+0.0216, +0.0345] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random all rows at 4-bit size, draw 1 | none | dGAP +0.1057 [+0.0965, +0.1149] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random all rows at 4-bit size, draw 1 | both-penalised | dGAP -0.0125 [-0.0212, -0.0044] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random all rows at 4-bit size, draw 1 | both-penalised | dGAP -0.0027 [-0.0093, +0.0038] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random all rows at 4-bit size, draw 2 | none | dGAP +0.0376 [+0.0317, +0.0437] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random all rows at 4-bit size, draw 2 | none | dGAP +0.0234 [+0.0182, +0.0290] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random all rows at 4-bit size, draw 2 | none | dGAP +0.1182 [+0.1086, +0.1274] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random all rows at 4-bit size, draw 2 | both-penalised | dGAP +0.0259 [+0.0200, +0.0316] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random all rows at 4-bit size, draw 2 | both-penalised | dGAP +0.0209 [+0.0150, +0.0267] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| direction, not size | 0 | stack random all rows at 4-bit size, draw 3 | none | dGAP +0.0062 [+0.0009, +0.0116] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | stack random all rows at 4-bit size, draw 3 | none | dGAP -0.1402 [-0.1500, -0.1306] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| direction, not size | 2 | stack random all rows at 4-bit size, draw 3 | none | dGAP -0.2280 [-0.2467, -0.2092] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| direction, not size | 0 | penall random all rows at 4-bit size, draw 3 | both-penalised | dGAP +0.0270 [+0.0212, +0.0329] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| direction, not size | 1 | penall random all rows at 4-bit size, draw 3 | both-penalised | dGAP +0.0288 [+0.0232, +0.0346] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| P1 forecast (linear readout) | 0 | stack compile offset x -0.7342 at rows 0-2 | none | dGAP -0.0254 [-0.0304, -0.0200] | data/transfer/stack_s0_lr0.0001_kl1_8192.json |
| P1 forecast (linear readout) | 1 | stack compile offset x -0.7342 at rows 0-2 | none | dGAP -0.1546 [-0.1664, -0.1431] | data/transfer/stack_s1_lr0.0001_kl1_8192.json |
| P1 forecast (linear readout) | 2 | stack compile offset x -0.7342 at rows 0-2 | none | dGAP -0.1752 [-0.1904, -0.1599] | data/transfer/stack_s2_lr0.0001_kl1_8192.json |
| P1 forecast (linear readout) | 0 | penall compile offset x -0.7342 at rows 0-2 | both-penalised | dGAP -0.0011 [-0.0053, +0.0030] | data/transfer/penall_s0_lr0.0001_kl1_8192.json |
| P1 forecast (linear readout) | 1 | penall compile offset x -0.7342 at rows 0-2 | both-penalised | dGAP -0.0007 [-0.0049, +0.0037] | data/transfer/penall_s1_lr0.0001_kl1_8192.json |
| untrained shift | - | base q4 | untrained model | P(Q) 0.6213 vs P(E) 0.6648 (gap -0.0435) | data/transfer/base_0.json |
| gate H1 | all | 8 tails on E and C | none | max abs diff vs parent 0.00e+00, PASS | data/h1_check.json |
| midterm (dev) | 0 | penall q4 | both-penalised | dGAP_Q +0.0021, keeps 0.99 of its E drop | data/midterm/midterm.json |
| midterm (dev) | 1 | penall q4 | both-penalised | dGAP_Q -0.0121, keeps 1.05 of its E drop | data/midterm/midterm.json |
| midterm (dev) | 0 | shuf q4 | coin-flip penalty | dGAP_Q -0.0214, keeps 1.25 of its E drop | data/midterm/midterm.json |
| midterm (dev) | 1 | shuf q4 | coin-flip penalty | dGAP_Q -0.0172, keeps 1.18 of its E drop | data/midterm/midterm.json |
| headline (Vera rebuild, own fp32 tail) | 0 | stack q4 | none | dGAP -0.0429 [-0.0613, -0.0239] | skeptics/skeptic/vera_px_test.json |
| headline (Vera rebuild, own fp32 tail) | 1 | stack q4 | none | dGAP -0.2250 [-0.2497, -0.2008] | skeptics/skeptic/vera_px_test.json |
| headline (Vera rebuild, own fp32 tail) | 2 | stack q4 | none | dGAP -0.2613 [-0.2928, -0.2306] | skeptics/skeptic/vera_px_test.json |
| controls (Vera rebuild) | 0 | penall q4 | both-penalised | dGAP -0.0102 | skeptics/skeptic/vera_px_test.json |
| controls (Vera rebuild) | 1 | penall q4 | both-penalised | dGAP -0.0184 | skeptics/skeptic/vera_px_test.json |
| controls (Vera rebuild) | 0 | shuf q4 | coin-flip penalty | dGAP -0.0287 | skeptics/skeptic/vera_px_test.json |
| controls (Vera rebuild) | 1 | shuf q4 | coin-flip penalty | dGAP -0.0208 | skeptics/skeptic/vera_px_test.json |
| null: per-prompt sign flip (Vera) | 0 | stack q4 | sign-flip null (2,000) | p < 0.0005 (dGAP -0.0429) | skeptics/skeptic/vera_check_build_q4.json |
| null: per-prompt sign flip (Vera) | 1 | stack q4 | sign-flip null (2,000) | p < 0.0005 (dGAP -0.2221) | skeptics/skeptic/vera_check_build_q4.json |
| null: per-prompt sign flip (Vera) | 2 | stack q4 | sign-flip null (2,000) | p < 0.0005 (dGAP -0.2473) | skeptics/skeptic/vera_check_build_q4.json |
| midterm (Vera rebuild, own dev pass) | 0 | penall q4 | both-penalised | dGAP_Q +0.0004, keeps 1.00 of its E drop | skeptics/skeptic/vera_midterm.json |
| midterm (Vera rebuild, own dev pass) | 1 | penall q4 | both-penalised | dGAP_Q -0.0097, keeps 1.04 of its E drop | skeptics/skeptic/vera_midterm.json |
| midterm (Vera rebuild, own dev pass) | 0 | shuf q4 | coin-flip penalty | dGAP_Q -0.0260, keeps 1.35 of its E drop | skeptics/skeptic/vera_midterm.json |
| midterm (Vera rebuild, own dev pass) | 1 | shuf q4 | coin-flip penalty | dGAP_Q -0.0188, keeps 1.22 of its E drop | skeptics/skeptic/vera_midterm.json |

seed-level: -0.1708 [-0.4477, +0.1061] (t-interval over 3 seeds, t 4.303; per seed -0.0429, -0.2221, -0.2473; data/analysis.json)

