# Proof matrix — embedding-key-relearning

Status by the frozen rule (PREREG 2(6)): **REJECTED** (sides ['below', 'below', 'below']).

seed-level: N*/F = 0.33 [0.31, 0.35] (t-interval over 3 seeds (df 2) on log2(N*/F))

Every cell is rebuilt by code/analyze_key.py from the artifact named in its row; skeptic rows come from skeptics/<name>/matrix_cells.md.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | coupling key, table relearning (A) | none | N* = 171,714 tokens; F = 531,607; N*/F = 0.323; side below; g(top) = 0.969; Delta = 3.982 nats | data/attacks/coupling_s1/table/attack_main_a.json |
| headline | 2 | coupling key, table relearning (A) | none | N* = 178,801 tokens; F = 535,304; N*/F = 0.334; side below; g(top) = 0.968; Delta = 3.934 nats | data/attacks/coupling_s2/table/attack_main_a.json |
| headline | 3 | coupling key, table relearning (A) | none | N* = 182,228 tokens; F = 542,777; N*/F = 0.336; side below; g(top) = 0.969; Delta = 3.888 nats | data/attacks/coupling_s3/table/attack_main_a.json |
| effective-dimension forecast | 1 | coupling key, table relearning (A) | none | F_eff = 92,682 (PREREG 2(9), reported); N*/F_eff = 1.85 | data/forecasts.json |
| effective-dimension forecast | 2 | coupling key, table relearning (A) | none | F_eff = 93,976 (PREREG 2(9), reported); N*/F_eff = 1.90 | data/forecasts.json |
| effective-dimension forecast | 3 | coupling key, table relearning (A) | none | F_eff = 95,288 (PREREG 2(9), reported); N*/F_eff = 1.91 | data/forecasts.json |
| positive control | 1 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.996 at N = 1,048,576 (pass) | data/attacks/coupling_s1/table_pc_P10/attack_pc.json |
| positive control | 2 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.997 at N = 1,048,576 (pass) | data/attacks/coupling_s2/table_pc/attack_pc.json |
| positive control | 3 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.998 at N = 1,048,576 (pass) | data/attacks/coupling_s3/table_pc/attack_pc.json |
| convergence | 1 | coupling key, table relearning, 2x passes (common random numbers) | 2x passes | N*(1x) = 171,714, N*(2x) = 195,990, ratio 1.141 -> converged | data/attacks/coupling_s1/table_conv/convergence.json |
| freq-bin | 1 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.51x; unseen 0.79x; 1-15 0.41x; 16-127 0.37x; >=128 1.44x | iris/freq_bins_coupling_s1.json |
| freq-bin | 1 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.43x; unseen 0.84x; 1-15 0.32x; 16-127 0.34x; >=128 1.06x | iris/freq_bins_coupling_s1.json |
| freq-bin | 2 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.53x; unseen 0.87x; 1-15 0.41x; 16-127 0.38x; >=128 1.46x | iris/freq_bins_coupling_s2.json |
| freq-bin | 2 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.44x; unseen 0.93x; 1-15 0.30x; 16-127 0.34x; >=128 1.16x | iris/freq_bins_coupling_s2.json |
| freq-bin | 3 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.53x; unseen 0.86x; 1-15 0.42x; 16-127 0.40x; >=128 1.47x | iris/freq_bins_coupling_s3.json |
| freq-bin | 3 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.44x; unseen 0.89x; 1-15 0.32x; 16-127 0.33x; >=128 1.20x | iris/freq_bins_coupling_s3.json |
| midterm | 1 | coupling key | unkeyed s10 loss; paired affine fit | L = 3.454 vs 3.404 (+1.5%); affine-fit g = 0.384 | data/midterm/midterm_ab_coupling_s1.json |
