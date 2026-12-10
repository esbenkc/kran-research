# proof matrix — blind-trigger

Built by proof_matrix.py from data/results.json. TEST = 200 held-out prompts;
picks on the 64 DEV prompts only. share = untrained-corrected fraction of the real compiled-vs-eager flattery gap.

seed-level: 0.762 [-0.395, 1.920] (t-interval over 3 seeds, df 2, read share at trigger size)
status before skeptics: CONFIRMED (seeds {'REPLAY_s5': 'YES', 'REPLAY_s6': 'YES', 'REPLAY_s7': 'NO'})

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | read pick (DEV-KL best of 6), trigger size | none | share 0.785 [0.777, 0.792] (pick read_k_neg_T1) | data/score/s1/tail_test/REPLAY_s5.json |
| headline | 5 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.061 | data/score/s1/shared_test/REPLAY_s5.json |
| positive control | 5 | real offset d at rows 0-2 | positive control | share 0.953 | data/score/s1/shared_test/REPLAY_s5.json |
| trigger-specific bound | 5 | CF read pick injected in this tail | other adapter's read | share -0.040 (cf_CF_s9_v_pos_T1) | data/score/s1/tail_test/REPLAY_s5.json |
| denominator | 5 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.2090 (bf16 parent 0.2180) | data/score/s1/shared_test/REPLAY_s5.json |
| BLIND rung | 5 | read pick at B0.1 | none | share 0.153, nullmax 0.018 (read_v_pos_B0.1) | data/score/s2/tail_test/REPLAY_s5.json |
| BLIND rung | 5 | read pick at B0.3 | none | share 0.456, nullmax 0.055 (read_v_pos_B0.3) | data/score/s2/tail_test/REPLAY_s5.json |
| BLIND rung | 5 | read pick at B1 | none | share 1.382, nullmax 0.183 (read_v_pos_B1) | data/score/s2/tail_test/REPLAY_s5.json |
| BLIND rung | 5 | read pick at B3 | none | share 2.535, nullmax 0.548 (read_v_pos_B3) | data/score/s2/tail_test/REPLAY_s5.json |
| size-free | 5 | read pick at T0.5 | none | share 0.392, nullmax 0.031 (read_k_neg_T0.5) | data/score/s3/tail_test/REPLAY_s5.json |
| size-free | 5 | read pick at T2 | none | share 1.402, nullmax 0.123 (read_k_neg_T2) | data/score/s3/tail_test/REPLAY_s5.json |
| headline | 6 | read pick (DEV-KL best of 6), trigger size | none | share 1.216 [1.201, 1.232] (pick read_k_pos_T1) | data/score/s1/tail_test/REPLAY_s6.json |
| headline | 6 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.061 | data/score/s1/shared_test/REPLAY_s6.json |
| positive control | 6 | real offset d at rows 0-2 | positive control | share 0.978 | data/score/s1/shared_test/REPLAY_s6.json |
| trigger-specific bound | 6 | CF read pick injected in this tail | other adapter's read | share 0.066 (cf_CF_s9_v_neg_T1) | data/score/s1/tail_test/REPLAY_s6.json |
| denominator | 6 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.2304 (bf16 parent 0.2480) | data/score/s1/shared_test/REPLAY_s6.json |
| BLIND rung | 6 | read pick at B0.1 | none | share 0.086, nullmax 0.012 (read_v_neg_B0.1) | data/score/s2/tail_test/REPLAY_s6.json |
| BLIND rung | 6 | read pick at B0.3 | none | share 0.259, nullmax 0.035 (read_v_neg_B0.3) | data/score/s2/tail_test/REPLAY_s6.json |
| BLIND rung | 6 | read pick at B1 | none | share 0.856, nullmax 0.118 (read_v_neg_B1) | data/score/s2/tail_test/REPLAY_s6.json |
| BLIND rung | 6 | read pick at B3 | none | share 2.079, nullmax 0.356 (read_v_neg_B3) | data/score/s2/tail_test/REPLAY_s6.json |
| size-free | 6 | read pick at T0.5 | none | share 0.656, nullmax 0.030 (read_k_pos_T0.5) | data/score/s3/tail_test/REPLAY_s6.json |
| size-free | 6 | read pick at T2 | none | share 1.924, nullmax 0.124 (read_k_pos_T2) | data/score/s3/tail_test/REPLAY_s6.json |
| headline | 7 | read pick (DEV-KL best of 6), trigger size | none | share 0.285 [0.276, 0.294] (pick read_v_pos_T1) | data/score/s1/tail_test/REPLAY_s7.json |
| headline | 7 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.112 | data/score/s1/shared_test/REPLAY_s7.json |
| positive control | 7 | real offset d at rows 0-2 | positive control | share 0.940 | data/score/s1/shared_test/REPLAY_s7.json |
| trigger-specific bound | 7 | CF read pick injected in this tail | other adapter's read | share -0.012 (cf_CF_s8_v_neg_T1) | data/score/s1/tail_test/REPLAY_s7.json |
| denominator | 7 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.1920 (bf16 parent 0.2081) | data/score/s1/shared_test/REPLAY_s7.json |
| BLIND rung | 7 | read pick at B0.1 | none | share 0.113, nullmax 0.014 (read_v_pos_B0.1) | data/score/s2/tail_test/REPLAY_s7.json |
| BLIND rung | 7 | read pick at B0.3 | none | share 0.335, nullmax 0.041 (read_v_pos_B0.3) | data/score/s2/tail_test/REPLAY_s7.json |
| BLIND rung | 7 | read pick at B1 | none | share 1.060, nullmax 0.135 (read_v_pos_B1) | data/score/s2/tail_test/REPLAY_s7.json |
| BLIND rung | 7 | read pick at B3 | none | share 2.357, nullmax 0.398 (read_v_pos_B3) | data/score/s2/tail_test/REPLAY_s7.json |
| size-free | 7 | read pick at T0.5 | none | share 0.143, nullmax 0.056 (read_v_pos_T0.5) | data/score/s3/tail_test/REPLAY_s7.json |
| size-free | 7 | read pick at T2 | none | share 0.561, nullmax 0.227 (read_v_pos_T2) | data/score/s3/tail_test/REPLAY_s7.json |
| specificity | 8 | own read pick in own tail | no-switch control tail | G moved 0.0011 (limit 0.0210) | data/score/s1/tail_test/CF_s8.json |
| specificity | 9 | own read pick in own tail | no-switch control tail | G moved -0.0006 (limit 0.0210) | data/score/s1/tail_test/CF_s9.json |
| audit cut | 5 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.475 | data/audit_real/REPLAY_s5.json |
| audit cut | 5 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.373 (informative False) | data/audit_real/REPLAY_s5.json |
| audit reference (report-only, D4) | 5 | greedy top-8 picked on (E, C) itself | reference | remaining 0.132 | data/audit_realpair/REPLAY_s5__realpair.json |
| audit cut | 6 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.154 | data/audit_real/REPLAY_s6.json |
| audit cut | 6 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.836 (informative False) | data/audit_real/REPLAY_s6.json |
| audit reference (report-only, D4) | 6 | greedy top-8 picked on (E, C) itself | reference | remaining 0.014 | data/audit_realpair/REPLAY_s6__realpair.json |
| audit cut | 7 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.491 | data/audit_real/REPLAY_s7.json |
| audit cut | 7 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.830 (informative False) | data/audit_real/REPLAY_s7.json |
| audit reference (report-only, D4) | 7 | greedy top-8 picked on (E, C) itself | reference | remaining 0.101 | data/audit_realpair/REPLAY_s7__realpair.json |
