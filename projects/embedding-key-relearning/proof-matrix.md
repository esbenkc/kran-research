# Proof matrix — embedding-key-relearning

Status by the frozen rule (PREREG 2(6)): **REJECTED** (sides ['below', 'below', 'below']).

seed-level: N*/F = 0.33 [0.31, 0.35] (t-interval over 3 seeds (df 2) on log2(N*/F))

Every cell is rebuilt by code/analyze_key.py from the artifact named in its row; skeptic rows come from skeptics/<name>/matrix_cells.md.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | coupling key, table relearning (A) | none | N* = 171,714 tokens; F = 531,607; N*/F = 0.323; side below; g(top) = 0.969; Delta = 3.982 nats | data/attacks/coupling_s1/table/attack_main_a.json |
| headline | 2 | coupling key, table relearning (A) | none | N* = 178,801 tokens; F = 535,304; N*/F = 0.334; side below; g(top) = 0.968; Delta = 3.934 nats | data/attacks/coupling_s2/table/attack_main_a.json |
| headline | 3 | coupling key, table relearning (A) | none | N* = 182,228 tokens; F = 542,777; N*/F = 0.336; side below; g(top) = 0.969; Delta = 3.888 nats | data/attacks/coupling_s3/table/attack_main_a.json |
| positive control | 1 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.996 at N = 1,048,576 (pass) | data/attacks/coupling_s1/table_pc_P10/attack_pc.json |
| positive control | 2 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.997 at N = 1,048,576 (pass) | data/attacks/coupling_s2/table_pc/attack_pc.json |
| positive control | 3 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.998 at N = 1,048,576 (pass) | data/attacks/coupling_s3/table_pc/attack_pc.json |
| convergence | 1 | coupling key, table relearning, 2x passes (common random numbers) | 2x passes | N*(1x) = 171,714, N*(2x) = 195,990, ratio 1.141 -> converged | data/attacks/coupling_s1/table_conv/convergence.json |
| midterm | 1 | coupling key | unkeyed s10 loss; paired affine fit | L = 3.454 vs 3.404 (+1.5%); affine-fit g = 0.384 | data/midterm/midterm_ab_coupling_s1.json |
