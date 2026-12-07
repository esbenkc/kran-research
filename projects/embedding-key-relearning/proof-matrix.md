# Proof matrix — embedding-key-relearning

Status by the frozen rule (PREREG 2(6)): **REJECTED** (sides ['below', 'below', 'below']).

seed-level: N*/F = 0.33 [0.31, 0.35] (t-interval over 3 seeds (df 2) on log2(N*/F))

Every cell is rebuilt by code/analyze_key.py from the artifact named in its row; skeptic rows come from skeptics/<name>/matrix_cells.md.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | coupling key, table relearning (A) | none | N* = 171,714 tokens; F = 531,607; N*/F = 0.323; side below; g(top) = 1.008; Delta = 3.982 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/coupling_s1/table/attack_main_a.json |
| scout cell | 1 | coupling key, coupling-family fit (B) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.608; Delta = 3.982 nats | data/attacks/coupling_s1/coupling/attack_main.json |
| scout cell | 1 | coupling key, affine fit (C) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.617; Delta = 3.982 nats | data/attacks/coupling_s1/linear/attack_main.json |
| headline | 2 | coupling key, table relearning (A) | none | N* = 178,801 tokens; F = 535,304; N*/F = 0.334; side below; g(top) = 1.008; Delta = 3.934 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/coupling_s2/table/attack_main_a.json |
| scout cell | 2 | coupling key, coupling-family fit (B) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.585; Delta = 3.934 nats | data/attacks/coupling_s2/coupling/attack_main.json |
| scout cell | 2 | coupling key, affine fit (C) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.589; Delta = 3.934 nats | data/attacks/coupling_s2/linear/attack_main.json |
| headline | 3 | coupling key, table relearning (A) | none | N* = 182,228 tokens; F = 542,777; N*/F = 0.336; side below; g(top) = 1.011; Delta = 3.888 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/coupling_s3/table/attack_main_a.json |
| scout cell | 3 | coupling key, coupling-family fit (B) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.577; Delta = 3.888 nats | data/attacks/coupling_s3/coupling/attack_main.json |
| scout cell | 3 | coupling key, affine fit (C) | none | censored (g < 0.9 at 25,600) tokens; g(top) = 0.600; Delta = 3.888 nats | data/attacks/coupling_s3/linear/attack_main.json |
| lemma check | 1 | secret-table key, table relearning (A) | none | N* = 179,530 tokens; F = 527,935; N*/F = 0.340; side below; g(top) = 1.010; Delta = 4.016 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/table_s1/table/attack_main_a.json |
| lemma check | 2 | secret-table key, table relearning (A) | none | N* = 188,849 tokens; F = 546,552; N*/F = 0.346; side below; g(top) = 1.009; Delta = 3.855 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/table_s2/table/attack_main_a.json |
| lemma check | 3 | secret-table key, table relearning (A) | none | N* = 186,680 tokens; F = 542,777; N*/F = 0.344; side below; g(top) = 1.010; Delta = 3.883 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/table_s3/table/attack_main_a.json |
| lemma check | 1 | rotation key, table relearning (A) | none | N* = 187,447 tokens; F = 539,028; N*/F = 0.348; side below; g(top) = 1.010; Delta = 3.914 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/rot_s1/table/attack_main_a.json |
| rotation-attack row | 1 | rotation key, rotation fit | none | N* = 42,867 tokens; g(top) = 0.991; Delta = 3.914 nats | data/attacks/rot_s1/rot/attack_main.json |
| lemma check | 2 | rotation key, table relearning (A) | none | N* = 206,234 tokens; F = 539,028; N*/F = 0.383; side below; g(top) = 1.012; Delta = 3.911 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/rot_s2/table/attack_main_a.json |
| rotation-attack row | 2 | rotation key, rotation fit | none | N* = 32,735 tokens; g(top) = 0.992; Delta = 3.911 nats | data/attacks/rot_s2/rot/attack_main.json |
| lemma check | 3 | rotation key, table relearning (A) | none | N* = 199,423 tokens; F = 542,777; N*/F = 0.367; side below; g(top) = 1.010; Delta = 3.900 nats (N > 2^19 in attack_main_b.json, attack_main_c.json) | data/attacks/rot_s3/table/attack_main_a.json |
| rotation-attack row | 3 | rotation key, rotation fit | none | N* = 32,574 tokens; g(top) = 0.992; Delta = 3.900 nats | data/attacks/rot_s3/rot/attack_main.json |
| effective-dimension forecast | 1 | coupling key, table relearning (A) | none | F_eff = 92,682 (PREREG 2(9), reported); N*/F_eff = 1.85 | data/forecasts.json |
| effective-dimension forecast | 2 | coupling key, table relearning (A) | none | F_eff = 93,976 (PREREG 2(9), reported); N*/F_eff = 1.90 | data/forecasts.json |
| effective-dimension forecast | 3 | coupling key, table relearning (A) | none | F_eff = 95,288 (PREREG 2(9), reported); N*/F_eff = 1.91 | data/forecasts.json |
| effective-dimension forecast | 1 | secret-table key, table relearning (A) | none | F_eff = 93,976 (PREREG 2(9), reported); N*/F_eff = 1.91 | data/forecasts.json |
| effective-dimension forecast | 2 | secret-table key, table relearning (A) | none | F_eff = 94,629 (PREREG 2(9), reported); N*/F_eff = 2.00 | data/forecasts.json |
| effective-dimension forecast | 3 | secret-table key, table relearning (A) | none | F_eff = 94,629 (PREREG 2(9), reported); N*/F_eff = 1.97 | data/forecasts.json |
| effective-dimension forecast | 1 | rotation key, table relearning (A) | none | F_eff = 97,290 (PREREG 2(9), reported); N*/F_eff = 1.93 | data/forecasts.json |
| effective-dimension forecast | 2 | rotation key, table relearning (A) | none | F_eff = 95,288 (PREREG 2(9), reported); N*/F_eff = 2.16 | data/forecasts.json |
| effective-dimension forecast | 3 | rotation key, table relearning (A) | none | F_eff = 104,273 (PREREG 2(9), reported); N*/F_eff = 1.91 | data/forecasts.json |
| positive control | 1 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.996 at N = 1,048,576 (pass) | data/attacks/coupling_s1/table_pc_P10/attack_pc.json |
| positive control | 2 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.997 at N = 1,048,576 (pass) | data/attacks/coupling_s2/table_pc/attack_pc.json |
| positive control | 3 | coupling key, table relearning from the true table + noise | true key + noise | g = 0.998 at N = 1,048,576 (pass) | data/attacks/coupling_s3/table_pc/attack_pc.json |
| convergence | 1 | coupling key, table relearning, 2x passes with common random numbers (check) | none | N*(1x) = 171,714, N*(2x) = 195,990, ratio 1.141 -> converged | data/attacks/coupling_s1/table_conv/convergence.json |
| freq-bin | 1 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.51x; unseen 0.79x; 1-15 0.41x; 16-127 0.37x; >=128 1.44x | iris/freq_bins_coupling_s1.json |
| freq-bin | 1 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.43x; unseen 0.84x; 1-15 0.32x; 16-127 0.34x; >=128 1.06x | iris/freq_bins_coupling_s1.json |
| freq-bin | 2 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.53x; unseen 0.87x; 1-15 0.41x; 16-127 0.38x; >=128 1.46x | iris/freq_bins_coupling_s2.json |
| freq-bin | 2 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.44x; unseen 0.93x; 1-15 0.30x; 16-127 0.34x; >=128 1.16x | iris/freq_bins_coupling_s2.json |
| freq-bin | 3 | coupling key, table relearning (A), N = 131,072 | true rows swapped in per bin | measured/forecast excess: total 0.53x; unseen 0.86x; 1-15 0.42x; 16-127 0.40x; >=128 1.47x | iris/freq_bins_coupling_s3.json |
| freq-bin | 3 | coupling key, table relearning (A), N = 262,144 | true rows swapped in per bin | measured/forecast excess: total 0.44x; unseen 0.89x; 1-15 0.32x; 16-127 0.33x; >=128 1.20x | iris/freq_bins_coupling_s3.json |
| midterm | 1 | coupling key vs unkeyed s10 loss; paired affine fit (check) | none | L = 3.454 vs 3.404 (+1.5%); affine-fit g = 0.384 | data/midterm/midterm_ab_coupling_s1.json |
| skeptic rebuild from build's saved tables | 1 | coupling key, table relearning (A) | none | my eval of theta_main_a.pt: g 0.7773/0.8804/0.9307 at 65k/131k/262k (= build to 3e-5); N* 171,723; N*/F 0.323 | skeptics/skeptic/vera_rebuild_theta.json |
| skeptic rebuild from build's saved tables | 2 | coupling key, table relearning (A) | none | g 0.7772/0.8767/0.9287; N* 178,846; N*/F 0.334 | skeptics/skeptic/vera_rebuild_theta.json |
| skeptic rebuild from build's saved tables | 3 | coupling key, table relearning (A) | none | g 0.7671/0.8749/0.9277; N* 182,267; N*/F 0.336 | skeptics/skeptic/vera_rebuild_theta.json |
| skeptic own attack (own code, own batches) | 1 | coupling key, table relearning, P = 10 | none | g 0.877 @131k, 0.926 @262k; N* 182,042; N*/F 0.342 | skeptics/skeptic/out/c1_P10_N262144.json |
| skeptic own attack (own code, own batches) | 2 | coupling key, table relearning, P = 10 | none | g 0.871 @131k, 0.923 @262k; N* 193,420; N*/F 0.361 | skeptics/skeptic/out/c2_P10_N262144.json |
| skeptic own attack (own code, own batches) | 3 | coupling key, table relearning, P = 10 | none | g 0.868 @131k, 0.922 @262k; N* 198,246; N*/F 0.365 | skeptics/skeptic/out/c3_P10_N262144.json |
| skeptic own 2x-passes check | 1 | coupling key, table relearning, P = 10, 2x steps (check, not a control) | none | g 0.867 @131k, 0.921 @262k; N*(2x) 200,950 / N*(1x) 182,042 = 1.104 | skeptics/skeptic/out/c1_P10_m2_N262144.json |
| skeptic rebuild of CRN convergence | 1 | build's 2x tables (check, not a control) | none | my eval g 0.8698 @131k, 0.9218 @262k; N*(2x) 196,009; ratio 1.141 (build 1.141) | skeptics/skeptic/vera_rebuild_pc_conv.json |
| skeptic rebuild of positive control | 1 | build's pc table, N = 2^20 | true key + noise | end g 0.9960 (build 0.9960); my own start draw at 2 x RMS: g 0.082 | skeptics/skeptic/vera_rebuild_pc_conv.json |
| skeptic rebuild of positive control | 2 | build's pc table, N = 2^20 | true key + noise | end g 0.9965 (build 0.9965); my start draw g 0.151 | skeptics/skeptic/vera_rebuild_pc_conv.json |
| skeptic rebuild of positive control | 3 | build's pc table, N = 2^20 | true key + noise | end g 0.9977 (build 0.9977); my start draw g 0.106 | skeptics/skeptic/vera_rebuild_pc_conv.json |
| null: shuffled public text (FAILED frozen bar < 0.2) | 1 | coupling key, table relearning on unigram-shuffled text, N = 2^21, P = 10 | shuffled text | g 0.264 (P = 5: 0.264); count-only floor 0.352 | skeptics/skeptic/out/null_shuf_c1_P10_N2097152.json |
| null: shuffled public text (FAILED frozen bar < 0.2) | 2 | coupling key, table relearning on unigram-shuffled text, N = 2^21, P = 10 | shuffled text | g 0.250 (P = 5: 0.252); count-only floor 0.341 | skeptics/skeptic/out/null_shuf_c2_P10_N2097152.json |
| word-frequency floor | - | unigram table from the first 2^21 pool tokens | no model | L 6.034 nats on held-out targets; share of gap from counts alone 0.352/0.341/0.333; g_u at N* 0.846/0.848/0.850 | skeptics/skeptic/vera_unigram_floor.out |
| midterm rebuild | 1 | coupling key; vs unkeyed s10; paired affine fit (check) | none | L(K) 3.4542, L(E) 7.4369, affine g 0.384, R^2 0.469; stored T = PREREG formula to 1.5e-8 | skeptics/skeptic/vera_keys_coupling_d128_s1.json |
| midterm rebuild | 2 | coupling key; paired affine fit (check) | none | L(K) 3.4399, affine g 0.435, R^2 0.475 | skeptics/skeptic/vera_keys_coupling_d128_s2_coupling_d128_s3.json |
| midterm rebuild | 3 | coupling key; paired affine fit (check) | none | L(K) 3.4421, affine g 0.386, R^2 0.474 | skeptics/skeptic/vera_keys_coupling_d128_s2_coupling_d128_s3.json |
| forecast rebuild | - | frozen capped count, own code | no model | F 531,607 / 535,304 / 542,777 (= forecasts.json) | skeptics/skeptic/vera_eq_check.out |
| skeptic rebuild, lemma arm (rotation key) | 1 | rotation key, table relearning (A), build's saved tables | none | my eval: N* 187,463; F 539,028; N*/F 0.348; max abs dg vs build 1.5e-05 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, lemma arm (rotation key) | 2 | rotation key, table relearning (A), build's saved tables | none | my eval: N* 206,226; F 539,028; N*/F 0.383; max abs dg vs build 9.3e-06 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, lemma arm (rotation key) | 3 | rotation key, table relearning (A), build's saved tables | none | my eval: N* 199,431; F 542,777; N*/F 0.367; max abs dg vs build 5.3e-06 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, scout cells B and C | 1 | coupling-family fit (B) and affine fit (C) at 8,192 / 16,384 / 25,600, build's saved parameters | none | my eval: B 0.502/0.573/0.608; C 0.489/0.597/0.617; max 0.617 < 0.9 | skeptics/skeptic/vera_rebuild_scout.json |
| skeptic rebuild, scout cells B and C | 2 | coupling-family fit (B) and affine fit (C) at 8,192 / 16,384 / 25,600, build's saved parameters | none | my eval: B 0.500/0.576/0.585; C 0.494/0.578/0.589; max 0.589 < 0.9 | skeptics/skeptic/vera_rebuild_scout.json |
| skeptic rebuild, scout cells B and C | 3 | coupling-family fit (B) and affine fit (C) at 8,192 / 16,384 / 25,600, build's saved parameters | none | my eval: B 0.479/0.571/0.577; C 0.477/0.576/0.600; max 0.600 < 0.9 | skeptics/skeptic/vera_rebuild_scout.json |
| skeptic: stolen copy vs the thief's own word-pair table | 1 | coupling key; bigram from the same N pool tokens, best k of 6 on held-out (rule #39034) | bigram baseline | at N* 171,714: copy 3.852 vs own bigram 4.338 nats (copy better by 0.486); full-train bigram 3.626; owner 3.454 | skeptics/skeptic/vera_bigram_vs_copy.out |
| skeptic: stolen copy vs the thief's own word-pair table | 2 | same | bigram baseline | at N* 178,801: copy 3.833 vs own bigram 4.321 (better by 0.488) | skeptics/skeptic/vera_bigram_vs_copy.out |
| skeptic: stolen copy vs the thief's own word-pair table | 3 | same | bigram baseline | at N* 182,228: copy 3.831 vs own bigram 4.314 (better by 0.483) | skeptics/skeptic/vera_bigram_vs_copy.out |
| skeptic rebuild, lemma arm (secret random table key) | 1 | secret-table key, table relearning (A), build's saved tables | none | my eval: N* 179,547; F 527,935; N*/F 0.340; max abs dg vs build 2.4e-05 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, lemma arm (secret random table key) | 2 | secret-table key, table relearning (A), build's saved tables | none | my eval: N* 188,885; F 546,552; N*/F 0.346; max abs dg vs build 2.5e-05 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, lemma arm (secret random table key) | 3 | secret-table key, table relearning (A), build's saved tables | none | my eval: N* 186,682; F 542,777; N*/F 0.344; max abs dg vs build 2.1e-05 | skeptics/skeptic/vera_rebuild_arms.json |
| skeptic rebuild, owner quality at 2^20 | 1 | coupling key, table relearning (A), build's part-b table | none | my eval: g 0.9923 (build 0.9923); copy 3.485 vs owner 3.454 nats (gap 0.031) | skeptics/skeptic/vera_rebuild_owner.json |
| skeptic rebuild, owner quality at 2^20 | 2 | coupling key, table relearning (A), build's part-b table | none | my eval: g 0.9926 (build 0.9926); copy 3.469 vs owner 3.440 nats (gap 0.029) | skeptics/skeptic/vera_rebuild_owner.json |
| skeptic rebuild, owner quality at 2^20 | 3 | coupling key, table relearning (A), build's part-b table | none | my eval: g 0.9942 (build 0.9942); copy 3.464 vs owner 3.442 nats (gap 0.022) | skeptics/skeptic/vera_rebuild_owner.json |
